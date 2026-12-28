#!/usr/bin/env python3
"""EXP-049 on Modal through the Research Hub (``D:/ML/HUB_WORKFLOW.md``): build the bundle, check it, run, fetch.

    build | plan | run TASK...

Every start goes through the hub's local API, which refuses a job whose time limit costs more than the free credit.
``run`` starts the named tasks one after another, watches each, downloads its sealed results and verifies them.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from kaggle_exp049 import unpack  # noqa: E402

HUB, PROJECT, ACCOUNT = "http://127.0.0.1:8765/api/modal", "semeval-st3", "canhan"
TASKS = {"v27": (["V_V27"], "100m"), "vg": (["V_VG"], "75m"), "v32": (["V_V32"], "75m"),
         "smoke": (["C32_smoke"], "45m"), "vw": (["V_VW"], "45m")}
TASKS |= {f"fold{k}": ([f"C32_fold{k}"], "150m") for k in range(1, 6)}  # smoke: at most 1.65 h plus the download
BUNDLE = "modal_bundle"
VOLUME = "m-gpux-exp049-outputs"
CLI = Path("D:/ML/research-hub-data/tools/m-gpux/Scripts/modal.exe")


def toml(names):
    """``mgpux.toml``: only the flat bundle folder is uploaded; no model cache volume, so nothing is billed afterwards."""
    exclude = json.dumps(sorted(n for n in names if n != BUNDLE))
    head = f'''# Written by scripts/modal_exp049.py (EXP-049). One A100 80 GB or RTX PRO 6000 per task.
[project]
name = "exp049"

[defaults]
gpu = ["A100-80GB", "RTX-PRO-6000"]
python = "3.12"
cpu = 4
memory = 40960
hf_cache = false
retries = 0
exclude = {exclude}
'''
    return head + "".join(f'\n[tasks.{t}]\ncommand = "python {BUNDLE}/exp049_modal.py {" ".join(jobs)}"\ntimeout = "{limit}"\n'
                          for t, (jobs, limit) in TASKS.items())


def build(handoff, repo):
    target = repo / BUNDLE
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir()
    for name in ("code.tar", "data.tar", "requests.json"):
        shutil.copyfile(handoff / name, target / name)
    shutil.copyfile(ROOT / "scripts/exp049_modal.py", target / "exp049_modal.py")
    (repo / "mgpux.toml").write_text(toml({p.name for p in repo.iterdir()} | {"mgpux.toml"}), encoding="utf-8", newline="\n")


def hub(action, body=None, **query):
    url = f"{HUB}/{action}" + ("?" + "&".join(f"{k}={v}" for k, v in query.items()) if query else "")
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"X-Hub": "1", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"the hub refused: {error.read().decode('utf-8', 'replace')[:500]}") from None


def fetch(run, jobs, folder):
    """The sealed results of one run from its output volume into gpu/<job>."""
    for job in jobs:
        target = folder / "modal_outputs" / run
        target.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([str(CLI), "volume", "get", "--env", "main", VOLUME, f"{run}/0/{job}", str(target)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
        if done.returncode:
            raise RuntimeError(f"{job}: the download failed: {(done.stderr or done.stdout)[-400:]}")
        unpack(target / job, folder / "gpu", job)


def run(task, folder, say, poll=60):
    jobs = TASKS[task][0]
    started = hub("launch", {"project": PROJECT, "task": task, "account": ACCOUNT, "args": []})
    say(f"{task}: started, at most {started['cost_estimate']:.2f} USD of GPU time")
    while True:
        time.sleep(poll)
        try:
            state = hub("run", id=started["id"])
        except (OSError, RuntimeError) as error:
            say(f"{task}: the hub did not answer: {str(error)[:150]}")
            continue
        if state["status"] != "running":
            break
    if state["status"] != "done" or any(r.get("exit_code") for r in state["results"]):
        lines = hub("logs", id=started["id"])["lines"]
        (folder / f"modal_{task}.log").write_text("\n".join(lines), encoding="utf-8")
        raise RuntimeError(f"{task}: {state['status']}; see modal_{task}.log")
    fetch(state["mgpux_run_id"], jobs, folder)
    say(f"{task}: finished and verified; {state.get('reported_gpus')}, {state.get('elapsed_s')} s, "
        f"about {state.get('cost_estimate') or 0:.2f} USD")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "plan", "run"))
    p.add_argument("tasks", nargs="*", choices=[[], *TASKS])
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp049")
    p.add_argument("--handoff", default="handoff3")
    args = p.parse_args()

    def say(text):
        print(f"[{time.strftime('%d/%m %H:%M')}] {text}", flush=True)

    if args.command == "build":
        build(args.folder / args.handoff, args.folder / "review")
    elif args.command == "plan":
        for task in args.tasks or TASKS:
            upload = hub("launch", {"project": PROJECT, "task": task, "account": ACCOUNT, "dry_run": True})["upload"]
            price = hub("estimate", project=PROJECT, task=task, account=ACCOUNT)
            say(f"{task}: {upload['file_count']} files, {upload['size_bytes'] / 1e6:.0f} MB, warnings {upload['warnings']}; "
                f"at most {price['cost_estimate']:.2f} of {price['spendable']:.2f} USD, allowed: {price['allowed']}")
    else:
        for task in args.tasks:
            try:
                if all((args.folder / "gpu" / job).exists() for job in TASKS[task][0]):
                    say(f"{task}: already here from another platform")
                    continue
                run(task, args.folder, say)
            except Exception as error:  # noqa: BLE001 - never start the next paid task after a failure
                say(f"STOPPED: {error}")
                raise SystemExit(2) from None


if __name__ == "__main__":
    main()
