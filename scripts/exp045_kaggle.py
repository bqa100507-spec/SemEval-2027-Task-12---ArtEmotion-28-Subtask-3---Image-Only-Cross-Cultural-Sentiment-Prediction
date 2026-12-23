"""Launch the verified EXP-045 worker in a pinned, session-scoped Kaggle environment.

The main environment trains and embeds; two small overlays of it (own Transformers, everything else shared through a
``.pth`` file, as ``scripts/setup_siglip2.py`` does) run the Track 1 feature workers, whose encoders pin
Transformers 4.49.0 (CLIP-B, CLIP-L) and 4.51.3 (SigLIP2-B). With ``--smoke`` the worker runs SMOKE_ONLY and produces
no submission. ``--session`` is ALL, A or B; B also takes ``--session-a`` and ``--session-a-sha``. Kaggle never
imports or calls Colab APIs. Every output line is relayed exactly once.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from st3.exp036_io import export, read, write
from st3.exp037_io import verify_inputs
from st3.exp038_io import restore_overlay

MANIFEST = "exp045_manifest.json"


def relay(child, stream, write_line=None):
    """Copy every child line once to the log file and once to stdout."""
    write_line = write_line or (lambda line: print(line, end="", flush=True))
    for line in child.stdout:
        stream.write(line)
        stream.flush()
        write_line(line)


def command(args, deadline, log, env):
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("Kaggle session allowance elapsed during setup")
    print("Running", *args[:3], flush=True)
    with log.open("a", encoding="utf-8") as stream, subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        text=True, encoding="utf-8", errors="replace",
    ) as child:
        reader = Thread(target=relay, args=(child, stream))
        reader.start()
        try:
            result = child.wait(timeout=remaining)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            reader.join()
    if result:
        raise RuntimeError(f"{Path(args[0]).name} exited with status {result}. See {log.name}.")


def build_environment(uv, venv, locks, deadline, log, env, run=command):
    """Create one virtual environment from exact locks and check it; returns its Python."""
    python = venv / "bin/python"
    run([str(uv), "venv", "--allow-existing", "--python", "3.12.10", str(venv)], deadline, log, env)
    run([str(uv), "pip", "sync", "--python", str(python), "--default-index", "https://pypi.org/simple",
         "--extra-index-url", "https://download.pytorch.org/whl/cu126", "--index-strategy", "unsafe-best-match",
         *map(str, locks)], deadline, log, env)
    run([str(uv), "pip", "check", "--python", str(python)], deadline, log, env)
    run([str(python), "-c", "import sys; assert sys.version_info[:3] == (3, 12, 10)"], deadline, log, env)
    return python


def site_packages(python):
    code = "import sysconfig; print(sysconfig.get_path('purelib'))"
    return subprocess.check_output([str(python), "-c", code], text=True).strip()


def build_overlay(uv, venv, main_python, locks, packages, deadline, log, env, run=command, site=site_packages):
    """A virtual environment with its own ``packages`` in front of the main environment's site-packages."""
    python = venv / "bin/python"
    run([str(uv), "venv", "--allow-existing", "--python", "3.12.10", str(venv)], deadline, log, env)
    (Path(site(python)) / "main-dependencies.pth").write_text(site(main_python) + "\n", encoding="utf-8")
    requirements = [item for lock in locks for item in ("-r", str(lock))]
    run([str(uv), "pip", "install", "--python", str(python), "--no-deps", "--default-index",
         "https://pypi.org/simple", *requirements], deadline, log, env)
    check = ("import sys, json, torch, transformers, tokenizers; from importlib.metadata import version; "
             "from pathlib import Path; want = json.loads(sys.argv[1]); "
             "assert {k: version(k) for k in want} == want; "
             "assert Path(transformers.__file__).is_relative_to(Path(sys.prefix)); "
             "print(transformers.__version__, torch.__version__, torch.cuda.is_available())")
    run([str(python), "-c", check, json.dumps(packages)], deadline, log, env)
    return python


def overlay_interpreters(config, uv, scratch, runtime, main_python, deadline, log, env, build=build_overlay):
    """Environment name -> {python} or {error}; the worker's Validate stops on an error."""
    table = {}
    for name, spec in config["environments"].items():
        if spec.get("overlay_of") != "main":
            continue
        try:
            table[name] = {"python": str(build(uv, scratch / f"venv_{name}", main_python,
                                               [runtime / f for f in spec["locks"]], spec["packages"], deadline, log,
                                               env))}
        except TimeoutError:
            raise
        except Exception as error:
            table[name] = {"error": f"{type(error).__name__}: {error}"}
            print(f"Environment {name} failed to build: {error}", flush=True)
    return table


def environment(scratch):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", OPENBLAS_CORETYPE="Haswell",
               HF_HOME=str(scratch / "hf"), EXP045_SCRATCH_HF=str(scratch / "hf"),
               UV_CACHE_DIR=str(scratch / "uv"), UV_MANAGED_PYTHON="1", TOKENIZERS_PARALLELISM="false")
    return env


def environments(config, runtime, scratch, setup_deadline, log, env):
    """Build the main environment and the overlays; returns (main python, interpreter table path)."""
    command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], setup_deadline, log, env)
    bootstrap = scratch / "bootstrap"
    uv = bootstrap / "bin/uv"
    if not uv.exists():
        command([sys.executable, "-m", "pip", "install", "--target", str(bootstrap),
                 "--index-url", "https://pypi.org/simple", "uv==0.9.11"], setup_deadline, log, env)
    python = build_environment(uv, scratch / "venv", [runtime / f for f in config["environments"]["main"]["locks"]],
                               setup_deadline, log, env)
    interpreters = scratch / "interpreters.json"
    write(interpreters, overlay_interpreters(config, uv, scratch, runtime, python, setup_deadline, log, env))
    command(["df", "-h", str(scratch)], setup_deadline, log, env)
    return python, interpreters


def launch(args, output, log):
    scratch = Path("/kaggle/temp/exp045")
    scratch.mkdir(parents=True, exist_ok=True)
    runtime = args.overlay / "runtime"
    env = environment(scratch)
    deadline = args.started + args.hours * 3600
    python, interpreters = environments(read(runtime / "configs/exp045.json"), runtime, scratch, deadline - 1200, log,
                                        env)
    worker = [str(python), "-u", str(runtime / "scripts/run_exp045.py"), "run", "--base", str(args.base),
              "--overlay", str(args.overlay), "--output", str(output), "--base-sha", args.base_sha,
              "--overlay-sha", args.overlay_sha, "--started", str(args.started), "--hours", str(args.hours),
              "--interpreters", str(interpreters), "--cache-dir", str(scratch / "encoder_cache")]
    if args.resume is not None:
        worker.extend(("--resume", str(args.resume)))
    if args.smoke:
        worker.append("--smoke")
    worker.extend(("--session", args.session))
    if args.session == "B":
        worker.extend(("--session-a", str(args.session_a), "--session-a-sha", args.session_a_sha))
    command(worker, deadline, log, env)


def main(args, output):
    verify_inputs(args.base, args.base_sha)
    # Mounted inputs stay read-only; .b64 members are decoded and re-verified in working storage.
    args.overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, Path("/kaggle/temp/exp045/overlay"),
                                   manifest_name=MANIFEST)
    print(f"Restored and verified the overlay at {args.overlay}", flush=True)
    log = output / f"exp045_launcher_{time.time_ns()}.log"
    try:
        launch(args, output, log)
    except Exception as error:
        status = output / "exp045_run/status.json"
        state = read(status) if status.is_file() else {}
        diagnostic = output / "exp045_launcher_diagnostic.json"
        write(diagnostic, {"worker_status": state, "launcher_error": str(error), "submission_claimed": False})
        if not (output / "exp045_diagnostic.zip").is_file():
            export(output / "exp045_diagnostic.zip", output, [diagnostic, *([log] if log.exists() else [])],
                   args.overlay_sha)
        if state.get("state") == "RESUMABLE_STOP" and (output / "exp045_progress.zip").is_file():
            print("Session allowance reached. Save exp045_progress.zip and its checksum, then resume.", flush=True)
        else:
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true")
    for name in ("base-sha", "overlay-sha"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--session", choices=("ALL", "A", "B"), default="ALL")
    p.add_argument("--session-a", type=Path, help="SESSION B: Session A's exp045_session_a.b64")
    p.add_argument("--session-a-sha", help="SESSION B: SHA-256 of the decoded Session A ZIP")
    args = p.parse_args()
    if (args.session == "B") != (args.session_a is not None and bool(args.session_a_sha)):
        p.error("SESSION B needs --session-a and --session-a-sha (and only B takes them)")
    if not Path("/kaggle/input").is_dir() or not .1 <= args.hours <= 11:
        p.error("Run inside Kaggle with a session allowance from 0.1 to 11 hours")
    import fcntl  # Linux-only; Kaggle runs Linux.

    output = Path("/kaggle/working")
    with (output / "exp045.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args, output)
