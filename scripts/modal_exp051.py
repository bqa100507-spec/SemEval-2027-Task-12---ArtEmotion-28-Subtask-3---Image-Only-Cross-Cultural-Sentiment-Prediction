#!/usr/bin/env python3
"""EXP-051 on Modal through the Research Hub (``D:/ML/HUB_WORKFLOW.md``).

    build TASK | plan TASK | run TASK

Every start goes through the hub, which refuses a job whose time limit costs more than the free credit. ``run`` starts
one task, watches it, downloads its output folder and stops at the first failure. It never restarts a task.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from modal_exp049 import ACCOUNT, CLI, PROJECT, hub  # noqa: E402

WORK = "/tmp/job"
BUNDLE, VOLUME, DATA = "exp051_bundle", "m-gpux-exp051-outputs", "exp051-art"
CPU = {"gpu": "none", "cpu": 8, "memory": 16384, "apt": ["curl"], "pip": ["pandas==2.2.3", "Pillow==11.2.1"]}
GPU = {"cpu": 8, "memory": 32768, "pip": ["numpy==2.2.6"]}
EMBED = "scripts/exp051_embed.py "
TASKS = {"prepare": CPU | {"command": "scripts/exp051_prepare.py", "timeout": "100m"},
         "votes": CPU | {"cpu": 2, "memory": 4096, "command": "scripts/exp051_votes.py", "timeout": "10m"},
         "clip": GPU | {"command": EMBED + "clip", "gpu": "A10", "timeout": "45m"},
         "bench_a10": GPU | {"command": EMBED + "bench", "gpu": "A10", "timeout": "25m"},
         "bench_a100": GPU | {"command": EMBED + "bench", "gpu": "A100-40GB", "timeout": "20m"},
         "v2": {**GPU, "cpu": 32, "memory": 65536, "command": EMBED + "v2", "gpu": "A100-40GB", "gpu_count": 4,
                "timeout": "35m"}}
RETRY = 3 * 3600
QUOTA = "Quota exceeded"
CODE = ("configs/exp051.json", "configs/exp010.json", "configs/exp045.json", "scripts", "src")


def toml(task, repo):
    spec = dict(TASKS[task])
    command = f"mkdir -p {WORK} && tar xf {BUNDLE}/job.tar -C {WORK} && python -u {WORK}/{spec.pop('command')}"
    exclude = sorted(p.name for p in repo.iterdir() if p.name != BUNDLE)
    values = {"command": command, "python": "3.12", "hf_cache": False, "retries": 0, "exclude": exclude} | spec
    return ("# Written by scripts/modal_exp051.py (EXP-051).\n[project]\nname = \"exp051\"\n\n" + f"[tasks.{task}]\n"
            + "".join(f"{k} = {json.dumps(v)}\n" for k, v in values.items()) + f'volumes = {{ "/art" = "{DATA}" }}\n')


def build(task, repo, extra=None):
    """Flat tars: the hub's exclude patterns also match inside folders."""
    target = repo / BUNDLE
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir()
    with tarfile.open(target / "job.tar", "w") as tar:
        for name in CODE:
            tar.add(ROOT / name, name, filter=lambda i: None if "__pycache__" in i.name else i)
        if extra:
            tar.add(extra, "data")
    (repo / "mgpux.toml").write_text(toml(task, repo), encoding="utf-8", newline="\n")


class Quota(RuntimeError):
    """Google Drive refused the file for now."""


def fetch(run, folder):
    folder.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([str(CLI), "volume", "get", "--env", "main", VOLUME, "--force", f"{run}/0", str(folder)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    if done.returncode:
        raise RuntimeError(f"the download failed: {(done.stderr or done.stdout)[-400:]}")


def run(task, folder, say, poll=60):
    started = hub("launch", {"project": PROJECT, "task": task, "account": ACCOUNT, "args": []})
    say(f"{task}: started, at most {started['cost_estimate']:.2f} USD")
    while True:
        time.sleep(poll)
        try:
            state = hub("run", id=started["id"])
        except (OSError, RuntimeError) as error:
            say(f"{task}: the hub did not answer: {str(error)[:150]}")
            continue
        if state["status"] != "running":
            break
    lines = hub("logs", id=started["id"])["lines"]
    (folder / f"modal_{task}.log").write_text("\n".join(lines), encoding="utf-8")
    failed = state["status"] != "done" or any(r.get("exit_code") for r in state["results"])
    try:
        fetch(state["mgpux_run_id"], folder / "modal" / (f"{task}_partial" if failed else task))
    except RuntimeError as error:
        if not failed:
            raise
        say(f"{task}: nothing to fetch: {str(error)[:120]}")
    if failed:
        raise (Quota if QUOTA in "\n".join(lines) else RuntimeError)(f"{task}: failed; see modal_{task}.log")
    say(f"{task}: finished; {state.get('reported_gpus')}, {state.get('elapsed_s')} s, "
        f"about {state.get('cost_estimate') or 0:.2f} USD")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "plan", "run"))
    p.add_argument("task", choices=TASKS)
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp051")
    p.add_argument("--repo", type=Path, default=ROOT.parents[1] / "exp049/review", help="The folder the hub reads")
    p.add_argument("--retry-quota-until", help="YYYY-MM-DDTHH:MM; again every 3 hours after a Drive quota refusal only")
    p.add_argument("--data", type=Path, help="Extra input folder, uploaded as data/")
    args = p.parse_args()

    def say(text):
        print(f"[{time.strftime('%d/%m %H:%M')}] {text}", flush=True)

    if args.command == "build":
        build(args.task, args.repo, args.data)
    elif args.command == "plan":
        upload = hub("launch", {"project": PROJECT, "task": args.task, "account": ACCOUNT, "dry_run": True})["upload"]
        price = hub("estimate", project=PROJECT, task=args.task, account=ACCOUNT)
        say(f"{args.task}: {upload['file_count']} files, {upload['size_bytes'] / 1e6:.0f} MB, warnings {upload['warnings']}; "
            f"at most {price['cost_estimate']:.2f} of {price['spendable']:.2f} USD, allowed: {price['allowed']}")
    else:
        until = time.mktime(time.strptime(args.retry_quota_until, "%Y-%m-%dT%H:%M")) if args.retry_quota_until else 0
        while True:
            try:
                return run(args.task, args.folder, say)
            except Quota:
                if time.time() + RETRY > until:
                    say("STOPPED: Google Drive still refuses the file; no more tries")
                    raise SystemExit(3) from None
                say("Google Drive refuses the file; next try in 3 hours")
                time.sleep(RETRY)
            except Exception as error:  # noqa: BLE001
                say(f"STOPPED: {error}")
                raise SystemExit(2) from None


if __name__ == "__main__":
    main()
