#!/usr/bin/env python3
"""Run the EXP-049 GPU jobs on Colab with Google's ``colab`` CLI (run this in WSL; standard library only).

Every session, resumed ones included, must pass the hardware gate of ``st3.exp049_gate`` before anything is uploaded;
a refused one is stopped at once and requested again later (``next_round``). A GPU type the account is
not entitled to is not requested again. One session is held at a time. A finished
job is downloaded, checked against its hashes and never run again. The session is always stopped at the end.

Exit: 0 all jobs done; 2 a job failed; 3 no big GPU before the deadline; 4 not entitled or no compute units;
5 the forecast is above the balance.
"""

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/st3"))

import exp049_gate as gate  # noqa: E402

SESSION = "exp049"
REMOTE = "/content/exp049"
REQUESTS = (("--gpu", "G4"), ("--gpu", "A100", "--high-mem"), ("--gpu", "H100"))
SMALL_REQUESTS = (("--gpu", "L4"),)  # ``--small-gpu``: only for requests that allow it (V_VW)
# Owner request 2026-12-28: ask more often than on 2026-12-27 (45-55 min quiet, 4-4.5 h busy), still less in the busy hours.
# Google publishes no schedule. The quiet hours here are the US evening and night (03:00-12:00 UTC).
ZONE = datetime.timezone(datetime.timedelta(hours=7))
QUIET = (10, 19)  # local hours
QUIET_WAIT, BUSY_WAIT = (20 * 60, 25 * 60), (60 * 60, 75 * 60)
PART = 12 * 1024 * 1024
MARK = "@@EXP049@@"


class Stop(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class SessionLost(Exception):
    pass


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def next_round(last, spread=random.uniform):
    """The time of the round after one at ``last``: 20-25 min later in the quiet hours, 60-75 min later in the busy ones,
    but not later than the first 15 minutes of the next quiet window."""
    local = datetime.datetime.fromtimestamp(last, ZONE)
    if QUIET[0] <= local.hour < QUIET[1]:
        return last + spread(*QUIET_WAIT)
    start = local.replace(hour=QUIET[0], minute=0, second=0, microsecond=0)
    if local.hour >= QUIET[0]:
        start += datetime.timedelta(days=1)
    return max(last + QUIET_WAIT[0], min(last + spread(*BUSY_WAIT), start.timestamp() + spread(0, 900)))


class Colab:
    """The few CLI calls this script needs. Session records live in their own file, apart from other projects."""

    def __init__(self, binary, sessions, log):
        self.base, self.log = [str(binary), "--config", str(sessions)], log

    def call(self, *args, text=None, timeout=300):
        try:
            # Without this the CLI repeats one refused request three more times by itself.
            env = os.environ | {"COLAB_CLI_ASSIGN_RETRIES": "0"}
            done = subprocess.run([*self.base, *args], env=env, input=text, capture_output=True, text=True, timeout=timeout,
                                  encoding="utf-8", errors="replace", **({} if text is not None else {
                                      "stdin": subprocess.DEVNULL}))
            code, out = done.returncode, done.stdout + done.stderr
        except subprocess.TimeoutExpired:
            code, out = 124, f"local timeout after {timeout}s"
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(f"[{now()}] {' '.join(args)} -> {code}\n")
            if code:
                stream.write(re.sub(r"https?://\S+", "<url>", out)[-1500:] + "\n")
        return code, out

    def remote(self, code, timeout=180):
        """Run Python on the VM; its last marked line is returned as JSON."""
        status, out = self.call("exec", "-s", SESSION, "--timeout", str(timeout), text=code, timeout=timeout + 60)
        lines = [l.split(MARK, 1)[1] for l in out.splitlines() if MARK in l]
        if status or not lines:
            raise RuntimeError(f"remote code failed ({status}): {out[-400:]}")
        return json.loads(lines[-1])

    def endpoints(self, accelerator=""):
        """{endpoint} of the account's live sessions (other projects included) on this accelerator."""
        code, out = self.call("sessions")
        if code:
            raise RuntimeError("cannot list the sessions")
        found = re.finditer(r"^\[[^\]]*\]\s+(\S+)\s+\|\s*Hardware:([^|]*)", out, re.M)
        return {m.group(1) for m in found if accelerator in m.group(2)}

    def alive(self):
        code, out = self.call("sessions")
        return code != 0 or f"[{SESSION}]" in out  # an unreadable list is not a lost session

    def usage(self):
        code, out = self.call("usage")
        balance, rate = (re.search(p, out) for p in (r"balance:\s*([\d.,]+)", r"rate:\s*([\d.,]+)"))
        if code or not balance:
            return None
        return {"time": now(), "balance": float(balance.group(1).replace(",", "")),
                "rate": float(rate.group(1).replace(",", "")) if rate else None}


def emit(expression):
    return f"import json\nprint({MARK!r} + json.dumps({expression}))\n"


PROBE = "try:\n    import subprocess\n    r = subprocess.run(%r, capture_output=True, text=True)\n    v = {'code': " \
        "r.returncode, 'text': r.stdout}\nexcept OSError as e:\n    v = {'code': 127, 'text': ''}\n" % (
            list(gate.QUERY),) + emit("v")


class Controller:
    def __init__(self, cli, state_path, results, deadline, sleep=time.sleep, clock=time.time, say=print,
                 small=False):
        self.cli, self.path, self.results, self.deadline = cli, Path(state_path), Path(results), deadline
        self.sleep, self.clock, self.say, self.small = sleep, clock, say, small
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {
            "attempts": [], "usage": [], "jobs": {}, "forecasts": []}
        self.uploaded = {}

    def save(self):
        scratch = self.path.with_suffix(".tmp")
        scratch.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")
        scratch.replace(self.path)

    def tell(self, text):
        self.say(f"[{datetime.datetime.now():%d/%m %H:%M}] {text}", flush=True)

    def usage(self, label):
        value = self.cli.usage()
        if value:
            self.state["usage"].append(value | {"label": label})
            self.save()
        return value

    # Sessions.

    def stop(self, reason):
        self.uploaded = {}
        for _ in range(3):
            self.cli.call("stop", "-s", SESSION)
            if not self.listed():
                break
            self.sleep(10)
        else:
            self.tell(f"WARNING: could not confirm that session {SESSION} stopped ({reason})")

    def listed(self):
        code, out = self.cli.call("sessions")
        return code != 0 or f"[{SESSION}]" in out

    def check(self, requested):
        """The gate on the live session. Refused or unreadable sessions are stopped here."""
        entry = {"time": now(), "requested": requested, "received": None, "accepted": False}
        try:
            seen = self.cli.remote(PROBE)
            verdict = gate.gate(seen["text"] if seen["code"] == 0 else "", self.small)
            entry |= {"received": verdict["gpus"], "accepted": verdict["accepted"], "reason": verdict["reason"]}
        except (RuntimeError, ValueError) as error:
            entry["reason"] = f"the probe failed: {str(error)[:200]}"
        self.state["attempts"].append(entry)
        self.save()
        if not entry["accepted"]:
            self.stop("gate refused")
        return entry["accepted"]

    def request(self, flags):
        """One ``colab new``. True only for a session that passed the gate."""
        label, before = " ".join(flags[1:]), self.cli.endpoints()
        code, out = self.cli.call("new", "-s", SESSION, *flags, timeout=420)
        if code == 0:
            return self.check(label)
        reason = "not entitled" if "quota or entitlement" in out else next(
            (l.strip() for l in reversed(out.splitlines()) if l.strip()), "no message")[:200]
        self.state["attempts"].append({"time": now(), "requested": label, "received": None, "accepted": False,
                                       "reason": reason})
        self.save()
        for endpoint in self.endpoints_after(flags[1]) - before:  # assigned on the server although the request failed
            self.cli.call("stop", "-s", endpoint)
        if reason == "not entitled":
            return None
        return False

    def endpoints_after(self, accelerator):
        """The sessions after a failed request. The network may be down: a hidden session must still be found."""
        for _ in range(20):
            try:
                return self.cli.endpoints(accelerator)
            except RuntimeError:
                self.sleep(30)
        self.tell("WARNING: could not list the sessions after a request; check for a hidden session in Colab")
        return self.cli.endpoints(accelerator)

    def pause(self):
        """Seconds still to wait after the last refused request, also across restarts of this script."""
        refused = [a["time"] for a in self.state["attempts"] if not a["accepted"]
                   and (a.get("requested") == "L4") == self.small]
        if not refused:
            return 0
        return max(0., next_round(datetime.datetime.fromisoformat(refused[-1]).timestamp()) - self.clock())

    def acquire(self):
        """Hold one accepted session; a session left from an earlier run is checked again first."""
        if self.cli.alive() and self.listed() and self.check("resumed session"):
            return
        turn = 0
        self.sleep(self.pause())
        while True:
            balance = self.usage("before request")
            if balance and balance["balance"] < 1:
                raise Stop(4, "the compute-unit balance is empty")
            refused = {a["requested"] for a in self.state["attempts"] if a.get("reason") == "not entitled"}
            answers = []
            for flags in (f for f in (SMALL_REQUESTS if self.small else REQUESTS) if " ".join(f[1:]) not in refused):
                if self.clock() > self.deadline:
                    raise Stop(3, "no big GPU before the deadline of this arm")
                try:
                    answers.append(self.request(flags))
                except RuntimeError as error:
                    answers.append(False)
                    self.tell(f"request {flags[1]}: {error}")
                if answers[-1]:
                    got = self.state["attempts"][-1]["received"][0]
                    self.tell(f"GPU obtained: {got[0]}, {got[1]} MiB")
                    self.usage("session accepted")
                    return
            if all(a is None for a in answers):
                raise Stop(4, "the account is not entitled to any GPU on the list")
            wait = next_round(self.clock()) - self.clock()
            turn += 1
            if turn == 1 or turn % 6 == 0:
                self.tell(f"no big GPU yet (round {turn}); next try in {wait / 60:.0f} min")
            self.sleep(wait)

    # Files.

    def upload(self, archive):
        """Send one tar in parts and unpack it under REMOTE once per session."""
        archive = Path(archive)
        digest = sha(archive)
        if self.uploaded.get(archive.name) == digest:
            return
        self.cli.remote(f"import os\nos.makedirs('{REMOTE}/inbox', exist_ok=True)\n" + emit("True"))
        names = []
        with archive.open("rb") as stream, Scratch(self.results) as folder:
            while chunk := stream.read(PART):
                part = folder / f"{archive.name}.{len(names):04d}"
                part.write_bytes(chunk)
                self.retry("upload", str(part), f"{REMOTE}/inbox/{part.name}")
                names.append(part.name)
                part.unlink()
        found = self.cli.remote(f"""
import hashlib, os, tarfile
names, target = {names!r}, '{REMOTE}/inbox/{archive.name}'
with open(target, 'wb') as out:
    for n in names:
        with open('{REMOTE}/inbox/' + n, 'rb') as f:
            out.write(f.read())
        os.remove('{REMOTE}/inbox/' + n)
digest = hashlib.file_digest(open(target, 'rb'), 'sha256').hexdigest()
if digest == {digest!r}:
    tarfile.open(target).extractall('{REMOTE}', filter='data')
os.remove(target)
""" + emit("digest"), timeout=600)
        if found != digest:
            raise RuntimeError(f"{archive.name} arrived damaged")
        self.uploaded[archive.name] = digest

    def retry(self, *args, tries=3):
        for attempt in range(tries):
            code, out = self.cli.call(args[0], "-s", SESSION, *args[1:], timeout=900)
            if code == 0:
                return
            self.sleep(10 * (attempt + 1))
        raise RuntimeError(f"{args[0]} failed: {out[-200:]}")

    def download(self, job, manifest):
        """The job's tar, part by part with hashes, unpacked to results/<job> only when its seal is right."""
        target = self.results / job
        with Scratch(self.results) as folder:
            archive = folder / "job.tar"
            with archive.open("wb") as out:
                for part in manifest["parts"]:
                    local = folder / part["name"]
                    for _ in range(3):
                        self.retry("download", f"{REMOTE}/outbox/{job}/{part['name']}", str(local))
                        data = local.read_bytes()
                        if sha_bytes(data) == part["sha256"]:
                            break
                    else:
                        raise RuntimeError(f"{job}/{part['name']} is damaged")
                    out.write(data)
                    local.unlink()
            if sha(archive) != manifest["sha256"]:
                raise RuntimeError(f"{job} arrived damaged")
            with tarfile.open(archive) as tar:
                tar.extractall(folder, filter="data")
            verify(folder / job, job)
            if target.exists():
                raise RuntimeError(f"{target} exists already")
            shutil.move(folder / job, target)

    # Jobs.

    def done(self, request):
        folder = self.results / request["job"]
        if not folder.exists():
            return False
        verify(folder, request["job"])
        return True

    def start(self, request):
        path = f"{REMOTE}/requests/{request['job']}.json"
        request = {k: v for k, v in request.items() if k != "archives"}  # local paths stay local
        code = f"""
import json, os, subprocess, sys
os.makedirs('{REMOTE}/requests', exist_ok=True)
os.makedirs('{REMOTE}/logs', exist_ok=True)
json.dump(json.loads({json.dumps(request)!r}), open('{path}', 'w'))
status = '{REMOTE}/status/{request["job"]}.json'
if os.path.exists(status):
    os.remove(status)
log = open('{REMOTE}/logs/{request["job"]}.log', 'w')
p = subprocess.Popen([sys.executable, '-u', '{REMOTE}/code/scripts/exp049_worker.py', '--root', '{REMOTE}',
                      '--request', '{path}'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
""" + emit("p.pid")
        return self.cli.remote(code)

    def look(self, job, pid):
        return self.cli.remote(f"""
import json, os
def text(p, n=0):
    try:
        return open(p, errors='replace').read()[-n:]
    except OSError:
        return ''
def running(pid):
    try:
        return open(f'/proc/{{pid}}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False
v = {{'status': text('{REMOTE}/status/{job}.json'), 'log': text('{REMOTE}/logs/{job}.log', 3000),
     'size': os.path.getsize('{REMOTE}/logs/{job}.log'), 'running': running({pid})}}
""" + emit("v"))

    def watch(self, request, pid, poll=90, quiet_limit=5400):
        """Wait for the worker's DONE. The worker's own state decides; silence and a dead process are failures."""
        job, misses, size, moved = request["job"], 0, -1, self.clock()
        while True:
            self.sleep(poll)
            try:
                seen = self.look(job, pid)
                misses = 0
            except (RuntimeError, ValueError):
                misses += 1
                if misses >= 3 and not self.cli.alive():
                    raise SessionLost(job) from None
                if misses >= 20:
                    raise SessionLost(job) from None
                continue
            (self.results / f"{job}.log").write_text(seen["log"], encoding="utf-8")
            status = json.loads(seen["status"]) if seen["status"] else {"state": "STARTING"}
            if status["state"] == "DONE":
                return status
            if status["state"] in ("FAILED", gate.WRONG_GPU):
                raise Stop(2, f"{job}: {status['state']} {status.get('error', '')}")
            if not seen["running"]:
                raise Stop(2, f"{job}: the worker died; see {job}.log")
            if seen["size"] != size:
                size, moved = seen["size"], self.clock()
            elif self.clock() - moved > quiet_limit:
                raise Stop(2, f"{job}: no output for {quiet_limit // 60} minutes")

    def run(self, requests):
        """``requests``: ordered jobs with their input archives. The session is stopped whatever happens."""
        if self.small and not all(r.get("small_gpu") for r in requests):
            raise ValueError("only V_VW may use a small GPU")
        pending = [r for r in requests if not self.done(r)]
        code = 0
        try:
            while pending:
                request = pending[0]
                self.acquire()
                try:
                    for archive in request["archives"]:
                        self.upload(archive)
                    before, tick = self.usage(f"start {request['job']}"), self.clock()
                    self.tell(f"{request['job']} started")
                    status = self.watch(request, self.start(request))
                    self.download(request["job"], status["manifest"])
                except SessionLost:
                    self.tell(f"the VM vanished during {request['job']}; it will be run again")
                    self.uploaded = {}
                    continue
                after = self.usage(f"end {request['job']}")
                spent = round(before["balance"] - after["balance"], 2) if before and after else None
                self.state["jobs"][request["job"]] = {
                    "finished": now(), "seconds": self.clock() - tick, "timing": status["timing"],
                    "units": spent, "gpu": status["gate"]["gpus"][0], "sha256": status["manifest"]["sha256"]}
                self.save()
                self.tell(f"{request['job']} finished and verified ({(self.clock() - tick) / 60:.0f} min, {spent} units)")
                pending.pop(0)
                self.forecast(request, pending, after)
        except Stop as error:
            self.tell(f"STOPPED: {error}")
            code = error.code
        except Exception as error:  # noqa: BLE001 - the session must be released and the reason reported
            self.tell(f"STOPPED: {type(error).__name__}: {error}")
            code = 2
        finally:
            if self.listed():
                self.stop("end of run")
            self.usage("session stopped")
        return code

    def forecast(self, request, pending, usage):
        """After the C32 smoke: hours and units of the folds that are still to run, against the balance."""
        if request["job"] != "C32_smoke" or not usage:
            return
        result = json.loads((self.results / "C32_smoke/result.json").read_text(encoding="utf-8"))
        folds = [r for r in pending if r["job"].startswith("C32_fold")]
        plan = fold_forecast(result, len(folds), usage["rate"] or 0)
        self.state["forecasts"].append(plan | {"time": now(), "balance": usage["balance"]})
        self.save()
        self.tell(f"C32 forecast: {plan['hours_per_fold']:.1f} h per fold, {plan['units']:.0f} units for {len(folds)} "
                  f"folds; balance {usage['balance']:.0f}")
        problems = smoke_problems(result)
        if problems:
            raise Stop(2, f"C32 smoke: {problems}")
        if plan["units"] > usage["balance"]:
            raise Stop(5, "the C32 forecast is above the balance")


class Scratch:
    def __init__(self, parent):
        self.path = Path(parent) / f".tmp_{time.time_ns()}"

    def __enter__(self):
        self.path.mkdir(parents=True)
        return self.path

    def __exit__(self, *_):
        shutil.rmtree(self.path, ignore_errors=True)


def verify(folder, job):
    """A downloaded job is complete, unchanged and the right one."""
    seal = json.loads((folder / "seal.json").read_text(encoding="utf-8"))
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} - {"seal.json"}
    if seal["job"] != job or files != set(seal["files"]) or any(sha(folder / n) != d for n, d in seal["files"].items()):
        raise RuntimeError(f"{folder} does not match its seal")


def smoke_problems(result):
    bad = {"the batch does not fit": not result.get("fits_one_gpu"), "a loss is not finite": not result.get("finite"),
           "two passes differ by more than 1e-3": max(result.get("max_loss_difference", 1),
                                                      result.get("max_weight_difference", 1)) > 1e-3}
    return [name for name, failed in bad.items() if failed]


def fold_forecast(result, folds, rate, epochs=16, overhead_hours=0.5):
    """Upper forecast: every epoch of A4, B6 and C6 at the stage-C speed, plus loading and prediction."""
    hours = (result.get("seconds_per_step") or 0) * result["steps_per_epoch"] * epochs / 3600 + overhead_hours
    return {"hours_per_fold": hours, "folds": folds, "rate": rate, "units": hours * folds * rate}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--handoff", type=Path, required=True, help="Folder of package_exp049.py")
    parser.add_argument("--output", type=Path, required=True, help="runs/exp049")
    parser.add_argument("--deadline", required=True, help="Local ISO time; no new session is requested after it")
    parser.add_argument("--small-gpu", action="store_true", help="Request an L4 (owner approval, V_VW only)")
    parser.add_argument("--binary", type=Path, default=Path.home() / ".local/bin/colab")
    args = parser.parse_args()
    plan = json.loads((args.handoff / "requests.json").read_text(encoding="utf-8"))
    requests = [plan[j] | {"archives": [str(args.handoff / a) for a in plan[j]["archives"]]} for j in args.jobs]
    results = args.output / "gpu"
    results.mkdir(parents=True, exist_ok=True)
    local = Path.home() / "exp049/colab"
    local.mkdir(parents=True, exist_ok=True)
    cli = Colab(args.binary, local / "sessions.json", args.output / "colab_cli.log")
    deadline = datetime.datetime.fromisoformat(args.deadline).timestamp()
    raise SystemExit(Controller(cli, args.output / "colab_state.json", results, deadline,
                                small=args.small_gpu).run(requests))


if __name__ == "__main__":
    main()
