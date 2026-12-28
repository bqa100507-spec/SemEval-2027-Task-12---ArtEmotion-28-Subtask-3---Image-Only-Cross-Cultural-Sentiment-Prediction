"""EXP-049 GPU gate, Colab controller and worker with fakes (no network, no GPU)."""

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import colab_exp049 as colab  # noqa: E402
import exp049_worker as worker  # noqa: E402

gate = colab.gate
HEAD = "name, memory.total [MiB]\n"
GOOD = {"G4": "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB", "A100": "NVIDIA A100-SXM4-80GB, 81920 MiB",
        "H100": "NVIDIA H100 80GB HBM3, 81559 MiB"}
BAD = {"T4": "Tesla T4, 15360 MiB", "L4": "NVIDIA L4, 23034 MiB", "A100-40": "NVIDIA A100-SXM4-40GB, 40960 MiB",
       "V100": "Tesla V100-SXM2-16GB, 16384 MiB", "other": "NVIDIA B200, 183359 MiB"}


@pytest.mark.parametrize("line", GOOD.values(), ids=GOOD)
def test_gate_accepts_the_three_big_gpus(line):
    assert gate.gate(HEAD + line + "\n")["accepted"]


@pytest.mark.parametrize("text", [*(HEAD + v for v in BAD.values()), "", HEAD, "NVIDIA-SMI has failed",
                                  HEAD + GOOD["A100"] + "\n" + GOOD["A100"], HEAD + "NVIDIA A100-SXM4-80GB, [N/A]"])
def test_gate_refuses_everything_else(text):
    verdict = gate.gate(text)
    assert not verdict["accepted"] and verdict["reason"]


def test_probe_refuses_a_missing_or_failing_nvidia_smi():
    def missing(*_, **__):
        raise FileNotFoundError

    assert not gate.probe(missing)["accepted"]
    assert not gate.probe(lambda *_, **__: subprocess.CompletedProcess([], 9, HEAD + GOOD["A100"], ""))["accepted"]
    assert gate.probe(lambda *_, **__: subprocess.CompletedProcess([], 0, HEAD + GOOD["A100"], ""))["accepted"]


@pytest.mark.parametrize("line", [BAD["T4"], BAD["L4"], BAD["A100-40"]])
def test_worker_stops_with_wrong_gpu_before_anything_is_downloaded(tmp_path, monkeypatch, line):
    monkeypatch.setattr(worker.gate, "probe", lambda **_: gate.gate(HEAD + line))
    monkeypatch.setattr(worker, "environment", lambda *_: pytest.fail("the environment was built"))
    request = tmp_path / "r.json"
    request.write_text(json.dumps({"job": "V_V32"}))
    monkeypatch.setattr(sys, "argv", ["w", "--root", str(tmp_path), "--request", str(request)])
    with pytest.raises(SystemExit):
        worker.main()
    assert json.loads((tmp_path / "status/V_V32.json").read_text())["state"] == "WRONG_GPU"


def test_worker_packs_a_sealed_job_in_parts_that_rebuild_it(tmp_path):
    folder = tmp_path / "jobs/X"
    folder.mkdir(parents=True)
    (folder / "a.bin").write_bytes(bytes(range(256)) * 50)
    worker.seal(folder, "X", {})
    manifest = worker.pack(folder, tmp_path / "out", part=4096)
    joined = b"".join((tmp_path / "out" / p["name"]).read_bytes() for p in manifest["parts"])
    assert len(manifest["parts"]) > 2 and colab.sha_bytes(joined) == manifest["sha256"]


# The controller against a fake account.

class FakeColab:
    """``answers``: what each ``new`` gives: an nvidia-smi line, "refuse", "entitlement" or "ghost"."""

    def __init__(self, answers, tmp_path, balance=500., live=None, failures=()):
        self.answers, self.balance, self.live, self.calls = list(answers), balance, live, []
        self.vm, self.ghosts, self.failures, self.started = tmp_path / "vm", {"other-project"}, dict(failures), []

    def call(self, *args, text=None, timeout=300):
        self.calls.append(args)
        if args[0] == "new":
            answer = self.answers.pop(0) if self.answers else "refuse"
            if answer == "refuse":
                return 1, "Backend returned HTTP 503"
            if answer == "entitlement":
                return 1, "Backend rejected accelerator 'G4'. may not have quota or entitlement"
            if answer == "ghost":
                self.ghosts.add("ghost")
                return 1, "timed out"
            self.live = answer
            return 0, "ok"
        if args[0] == "stop":
            if args[2] == colab.SESSION:
                self.live = None
            self.ghosts.discard(args[2])
            return 0, ""
        if args[0] == "sessions":
            lines = [f"[?] {g} | Hardware: G4 | Shape: x" for g in self.ghosts]
            return 0, "\n".join(lines + ([f"[{colab.SESSION}] mine | Hardware: G4"] if self.live else []))
        if args[0] == "upload":
            return 0, ""
        if args[0] == "download":
            source = self.vm / args[3].removeprefix(colab.REMOTE + "/")
            Path(args[4]).write_bytes(source.read_bytes())
            return 0, ""
        raise AssertionError(args)

    endpoints, alive = colab.Colab.endpoints, colab.Colab.alive

    def usage(self):
        return {"time": "t", "balance": self.balance, "rate": 12.}

    def remote(self, code, timeout=180):
        if "nvidia-smi" in code:
            return {"code": 0, "text": HEAD + self.live}
        return True


def controller(cli, tmp_path, deadline=1e12):
    clock = {"now": 0.}

    def sleep(seconds):
        clock["now"] += seconds

    c = colab.Controller(cli, tmp_path / "state.json", tmp_path / "gpu", deadline, sleep, lambda: clock["now"],
                         lambda *_, **__: None)
    (tmp_path / "gpu").mkdir(exist_ok=True)
    c.time = clock
    return c


def job_on_vm(cli, job, extra=None):
    folder = cli.vm / "jobs" / job
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(extra or {"ok": 1}))
    worker.seal(folder, job, {})
    return worker.pack(folder, cli.vm / "outbox" / job)


def runnable(cli, tmp_path, monkeypatch, **options):
    """A controller whose jobs finish at once; the list of started jobs is ``cli.started``."""
    c = controller(cli, tmp_path, **options)
    monkeypatch.setattr(c, "upload", lambda archive: None)
    monkeypatch.setattr(c, "start", lambda request: cli.started.append(request["job"]) or 1)

    def watch(request, pid):
        failure = cli.failures.pop(request["job"], None)
        if failure:
            if isinstance(failure, colab.SessionLost):
                cli.live = None
            raise failure
        extra = cli.smoke if request["job"] == "C32_smoke" else None
        return {"timing": {}, "gate": gate.gate(HEAD + cli.live), "manifest": job_on_vm(cli, request["job"], extra)}

    monkeypatch.setattr(c, "watch", watch)
    return c


def jobs(*names):
    return [{"job": n, "archives": []} for n in names]


def test_small_gpus_are_stopped_at_once_and_the_request_order_is_kept(tmp_path):
    cli = FakeColab([BAD["T4"], "refuse", BAD["A100-40"], GOOD["A100"]], tmp_path)
    c = controller(cli, tmp_path)
    c.acquire()
    new = [a[3:] for a in cli.calls if a[0] == "new"]
    assert new == [("--gpu", "G4"), ("--gpu", "A100", "--high-mem"), ("--gpu", "H100"), ("--gpu", "G4")]
    first = [a[0] for a in cli.calls]
    assert "stop" in first[first.index("new"):first.index("new", first.index("new") + 1)]
    attempts = json.loads((tmp_path / "state.json").read_text())["attempts"]
    assert [a["accepted"] for a in attempts] == [False, False, False, True] and c.time["now"] > 0
    assert attempts[0]["received"] == [["Tesla T4", 15360]] and attempts[0]["requested"] == "G4"


def test_the_deadline_ends_the_search(tmp_path):
    c = controller(FakeColab([], tmp_path), tmp_path, deadline=40000)
    waits, sleep = [], c.sleep
    c.sleep = lambda s: (waits.append(s), sleep(s))
    with pytest.raises(colab.Stop) as stop:
        c.acquire()
    assert stop.value.code == 3 and waits[0] == 0 and len(waits) > 2 and min(waits[1:]) >= 165


def test_a_type_without_entitlement_is_not_requested_again(tmp_path):
    cli = FakeColab(["refuse", "refuse", "entitlement", "refuse", GOOD["A100"]], tmp_path)
    controller(cli, tmp_path).acquire()
    assert [a[4] for a in cli.calls if a[0] == "new"] == ["G4", "A100", "H100", "G4", "A100"]
    cli = FakeColab(["refuse", "refuse", GOOD["G4"]], tmp_path)
    controller(cli, tmp_path).acquire()
    assert [a[4] for a in cli.calls if a[0] == "new"] == ["G4", "A100", "G4"]


def test_a_restart_waits_for_the_next_round(tmp_path, monkeypatch):
    monkeypatch.setattr(colab, "next_round", lambda last: last + 3600)
    c = controller(FakeColab([], tmp_path), tmp_path)
    c.state["attempts"].append({"time": "2026-12-27T14:00:00+07:00", "accepted": False})
    last = colab.datetime.datetime.fromisoformat("2026-12-27T14:00:00+07:00").timestamp()
    c.clock = lambda: last + 600
    assert c.pause() == 3000
    c.clock = lambda: last + 9000
    assert c.pause() == 0


def test_rounds_are_about_three_minutes_apart():
    assert all(165 <= colab.next_round(1000.) - 1000 <= 195 for _ in range(100))


def test_the_cli_does_not_repeat_a_refused_request(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(colab.subprocess, "run", lambda *a, **k: seen.update(k) or subprocess.CompletedProcess(a, 1, "", ""))
    colab.Colab("colab", "s.json", tmp_path / "log").call("new", "-s", "x")
    assert seen["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"


def test_a_resumed_session_is_checked_again(tmp_path):
    cli = FakeColab([GOOD["H100"]], tmp_path, live=BAD["L4"])
    controller(cli, tmp_path).acquire()
    state = json.loads((tmp_path / "state.json").read_text())["attempts"]
    assert state[0]["requested"] == "resumed session" and not state[0]["accepted"] and state[1]["accepted"]


def test_a_session_left_by_a_failed_request_is_stopped_and_other_projects_are_not(tmp_path):
    cli = FakeColab(["ghost", GOOD["A100"]], tmp_path)
    controller(cli, tmp_path).acquire()
    assert cli.ghosts == {"other-project"}
    assert not any("--all" in a for a in cli.calls)


def test_finished_jobs_are_never_run_again(tmp_path, monkeypatch):
    cli = FakeColab([GOOD["A100"]], tmp_path)
    assert runnable(cli, tmp_path, monkeypatch).run(jobs("A", "B")) == 0
    assert cli.started == ["A", "B"] and cli.live is None
    again = FakeColab([GOOD["A100"]], tmp_path)
    assert runnable(again, tmp_path, monkeypatch).run(jobs("A", "B", "C")) == 0
    assert again.started == ["C"]
    done = FakeColab([], tmp_path)
    assert runnable(done, tmp_path, monkeypatch).run(jobs("A", "B", "C")) == 0
    assert not any(a[0] == "new" for a in done.calls)


def test_a_lost_vm_repeats_only_the_open_job_after_a_new_gate(tmp_path, monkeypatch):
    cli = FakeColab([GOOD["A100"], BAD["T4"], GOOD["H100"]], tmp_path, failures={"B": colab.SessionLost("B")})
    assert runnable(cli, tmp_path, monkeypatch).run(jobs("A", "B")) == 0
    assert cli.started == ["A", "B", "B"] and cli.live is None


def test_a_failed_job_stops_the_session(tmp_path, monkeypatch):
    for error in (colab.Stop(2, "bad"), RuntimeError("x")):
        cli = FakeColab([GOOD["A100"]], tmp_path, failures={"F": error})
        assert runnable(cli, tmp_path, monkeypatch).run(jobs("F", "G")) == 2
        assert cli.live is None and cli.started == ["F"]


def test_a_changed_download_is_refused(tmp_path):
    cli = FakeColab([], tmp_path)
    c = controller(cli, tmp_path)
    manifest = job_on_vm(cli, "A")
    part = cli.vm / "outbox/A/part0000"
    part.write_bytes(part.read_bytes()[:-1] + b"x")
    with pytest.raises(RuntimeError, match="damaged"):
        c.download("A", manifest)
    assert not (tmp_path / "gpu/A").exists()


SMOKE = {"fits_one_gpu": True, "finite": True, "max_loss_difference": 0, "max_weight_difference": 0,
         "seconds_per_step": 5., "steps_per_epoch": 134}


@pytest.mark.parametrize("change,balance,code", [({}, 500., 0), ({}, 30., 5), ({"finite": False}, 500., 2),
                                                 ({"max_loss_difference": .1}, 500., 2)])
def test_the_smoke_forecast_decides_whether_the_folds_start(tmp_path, monkeypatch, change, balance, code):
    cli = FakeColab([GOOD["A100"]], tmp_path, balance=balance)
    cli.smoke = SMOKE | change
    assert runnable(cli, tmp_path, monkeypatch).run(jobs("C32_smoke", "C32_fold1", "C32_fold2")) == code
    assert cli.started == (["C32_smoke"] if code else ["C32_smoke", "C32_fold1", "C32_fold2"])
    forecast = json.loads((tmp_path / "state.json").read_text())["forecasts"][0]
    assert forecast["folds"] == 2 and forecast["hours_per_fold"] == pytest.approx(5 * 134 * 16 / 3600 + .5)


def test_code_sent_to_the_vm_is_valid_python():
    seen = []

    class Recorder:
        def remote(self, code, timeout=0):
            compile(code, "vm", "exec")
            seen.append(code)
            return {"status": "", "log": "", "size": 0, "running": True}

    c = colab.Controller(Recorder(), "none.json", ".", 0)
    c.start({"job": "A", "archives": ["C:/Users/someone/x.tar"], "body": {"t": "it's \"quoted\"\n"}})
    c.look("A", 12)
    compile(colab.PROBE, "vm", "exec")
    assert "someone" not in seen[0]


def test_the_probe_reports_through_its_marked_line():
    done = subprocess.run([sys.executable, "-c", colab.PROBE], capture_output=True, text=True, timeout=60)
    value = json.loads(done.stdout.split(colab.MARK)[1])
    assert set(value) == {"code", "text"}


def test_the_handoff_requests_cover_the_plan_and_never_the_gold(tmp_path):
    spec = importlib.util.spec_from_file_location("package_exp049", ROOT / "scripts/package_exp049.py")
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    load = lambda n: json.loads((ROOT / f"configs/{n}.json").read_text(encoding="utf-8"))  # noqa: E731
    plan = package.requests(load("exp049"), load("exp049_pins"), load("exp045"), load("competition_semantic_vlm"), "x", 1.)
    assert list(plan) == ["V_VW", "V_V27", "V_VG", "V_V32", "C32_smoke", *(f"C32_fold{i}" for i in range(1, 6))]
    assert not any(f in json.dumps(plan) for f in ("scoring", "dev_gold"))
    assert plan["V_VW"]["body"]["spec"]["min_pixels"] == 65536 and plan["V_V32"]["body"]["spec"]["min_pixels"] == 4096
    assert plan["C32_fold1"]["body"]["runtime"]["torch"] == "2.7.1+cu128" and not plan["V_V32"]["drop_weights"]
    with tarfile.open(tmp_path / "t.tar", "w") as tar, pytest.raises(ValueError, match="must not leave"):
        package.add(tar, "data/base/scoring/dev_gold.csv", b"")


def test_a_hidden_session_is_found_after_the_network_returns(tmp_path):
    cli = FakeColab(["ghost"], tmp_path)
    real, down = cli.call, {"n": 0}

    def call(*args, **kwargs):
        if args[0] == "sessions" and "ghost" in cli.ghosts and down["n"] < 4:
            down["n"] += 1
            return 1, "ConnectionError"
        return real(*args, **kwargs)
    cli.call = call
    assert controller(cli, tmp_path).request(("--gpu", "G4")) is False
    assert cli.ghosts == {"other-project"} and down["n"] == 4


L4 = "NVIDIA L4, 23034 MiB"


def test_the_l4_exception_is_exact():
    assert gate.gate(HEAD + L4, small=True)["accepted"] and not gate.gate(HEAD + L4)["accepted"]
    for other in ("NVIDIA L40S, 46068 MiB", "Tesla T4, 15360 MiB", "NVIDIA L4, 11000 MiB"):
        assert not gate.gate(HEAD + other, small=True)["accepted"]
    assert gate.probe(lambda *_, **__: subprocess.CompletedProcess([], 0, HEAD + L4, ""), small=True)["accepted"]


def test_a_round_asks_for_the_l4_last_and_only_for_the_allowed_job(tmp_path):
    for small, wanted in ((True, ["G4", "A100", "H100", "L4"]), (False, ["G4", "A100", "H100"])):
        cli = FakeColab(["refuse"] * 3 + [L4 if small else GOOD["A100"]], tmp_path)
        c = controller(cli, tmp_path)
        c.small = small
        c.acquire()
        assert [a[4] for a in cli.calls if a[0] == "new"][:len(wanted)] == wanted
        assert cli.live == (L4 if small else GOOD["A100"])


def test_the_l4_is_given_back_before_a_job_that_needs_a_big_gpu(tmp_path, monkeypatch):
    cli = FakeColab(["refuse"] * 3 + [L4, GOOD["A100"]], tmp_path)
    c, used = controller(cli, tmp_path), []
    monkeypatch.setattr(c, "upload", lambda archive: None)
    monkeypatch.setattr(c, "start", lambda request: used.append((request["job"], cli.live)))

    def watch(request, pid):
        return {"timing": {}, "gate": gate.gate(HEAD + cli.live, True), "manifest": job_on_vm(cli, request["job"])}
    monkeypatch.setattr(c, "watch", watch)
    jobs = [{"job": "V_VW", "archives": [], "small_gpu": True}, {"job": "V_V27", "archives": [], "small_gpu": False}]
    assert c.run(jobs) == 0 and used == [("V_VW", L4), ("V_V27", GOOD["A100"])] and cli.live is None


T4 = "Tesla T4, 15360 MiB\n"


def test_the_kaggle_gate_takes_exactly_two_t4():
    assert gate.kaggle_gate(HEAD + T4 * 2)["accepted"]
    for text in (T4, T4 * 3, T4 + L4, L4, GOOD["A100"]):
        assert not gate.kaggle_gate(HEAD + text)["accepted"]
    assert not gate.gate(HEAD + T4 * 2, small=True)["accepted"]


def test_a_kaggle_result_is_checked_and_unpacked(tmp_path):
    kaggle = pytest.importorskip("kaggle_exp049")
    folder = tmp_path / "jobs/V_VW"
    folder.mkdir(parents=True)
    (folder / "a.bin").write_bytes(b"x" * 9000)
    worker.seal(folder, "V_VW", {})
    worker.pack(folder, tmp_path / "out", part=4096)
    kaggle.unpack(tmp_path / "out", tmp_path / "gpu")
    assert (tmp_path / "gpu/V_VW/a.bin").stat().st_size == 9000
    (tmp_path / "out/part0000").write_bytes(b"changed")
    with pytest.raises(ValueError, match="damaged"):
        kaggle.unpack(tmp_path / "out", tmp_path / "gpu2")


def test_the_two_gpu_map_covers_every_layer_once():
    from st3.exp049_gpu import two_gpu_map
    split = two_gpu_map(32)
    layers = [split[f"model.language_model.layers.{i}"] for i in range(32)]
    assert layers == [0] * 16 + [1] * 16 and split["model.visual"] == 0 and split["lm_head"] == 1


@pytest.mark.parametrize(("flags", "gpus", "passes"), [({"kaggle": True}, T4 * 2, True), ({}, T4 * 2, False),
                                                       ({"small_gpu": True}, L4, True), ({}, L4, False)])
def test_the_worker_and_the_job_apply_the_same_gate(tmp_path, monkeypatch, flags, gpus, passes):
    """Kaggle run 1 failed because the job checked the GPU again without the exception."""
    from st3 import exp049_gpu as gpu
    ran = []

    def probe(small=False, kaggle=False):
        text = HEAD + gpus
        return gate.kaggle_gate(text) if kaggle else gate.gate(text, small)

    def run(command, env=None, **_):
        if "st3.exp049_gpu" in command:
            assert env["USE_HUB_KERNELS"] == "NO"  # Modal run 1 failed on these downloads
            gpu.main(command[-2:])
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr(worker.gate, "probe", probe)
    monkeypatch.setattr(gpu, "probe", probe)
    monkeypatch.setattr(gpu.importlib, "import_module", lambda name: None)
    monkeypatch.setattr(gpu, "COMMANDS", {"features": lambda body: ran.append(body) or {"ok": 1}})
    monkeypatch.setattr(worker, "environment", lambda root, name: Path("python"))
    monkeypatch.setattr(worker.subprocess, "run", run)
    (tmp_path / "r.json").write_text(json.dumps({"job": "V_VW", "command": "features", "environment": "wemm",
                                                 "identity": {}, "body": {}} | flags))
    monkeypatch.setattr(sys, "argv", ["worker", "--root", str(tmp_path), "--request", str(tmp_path / "r.json")])
    if passes:
        worker.main()
        assert len(ran) == 1 and (tmp_path / "outbox/V_VW/manifest.json").is_file()
    else:
        with pytest.raises(SystemExit):
            worker.main()
        assert not ran


def modal_bundle(tmp_path):
    """A bundle whose worker only seals a small result; the gate module is the real one."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    fake = tmp_path / "fake.py"
    fake.write_text("import json, sys\nfrom pathlib import Path\nroot, request = Path(sys.argv[2]), Path(sys.argv[4])\n"
                    "job = json.loads(request.read_text())['job']\nout = root / 'outbox' / job\n"
                    "out.mkdir(parents=True)\n(out / 'manifest.json').write_text('{}')\n"
                    "sys.exit(1 if job == 'BAD' else 0)\n")
    with tarfile.open(bundle / "code.tar", "w") as tar:
        tar.add(fake, "code/scripts/exp049_worker.py")
        tar.add(ROOT / "src/st3/exp049_gate.py", "code/src/st3/exp049_gate.py")
    with tarfile.open(bundle / "data.tar", "w") as tar:
        tar.add(fake, "data/x")
    (bundle / "requests.json").write_text(json.dumps({j: {"job": j, "archives": []} for j in ("ONE", "BAD", "TWO")}))
    return bundle


def test_modal_stores_each_result_and_stops_at_a_failure(tmp_path, monkeypatch):
    import exp049_gate

    import exp049_modal as modal
    bundle, saves = modal_bundle(tmp_path), []
    monkeypatch.setattr(exp049_gate, "probe", lambda: exp049_gate.gate(HEAD + GOOD["A100"]))
    with pytest.raises(SystemExit):
        modal.main(["ONE", "BAD", "TWO"], bundle, tmp_path / "root", tmp_path / "out", lambda: saves.append(1))
    assert [p.name for p in (tmp_path / "out").iterdir() if p.is_dir()] == ["ONE"] and len(saves) == 2
    monkeypatch.setattr(exp049_gate, "probe", lambda: exp049_gate.gate(HEAD + L4))
    with pytest.raises(SystemExit) as stop:
        modal.main(["ONE"], bundle, tmp_path / "root2", tmp_path / "out2")
    assert stop.value.code == 3 and not (tmp_path / "out2").exists()


def test_modal_starts_no_second_task_after_a_failure(tmp_path, monkeypatch):
    import modal_exp049 as local
    calls = []

    def hub(action, body=None, **query):
        calls.append((action, (body or {}).get("task")))
        return {"launch": {"id": "a" * 32, "cost_estimate": 1.}, "logs": {"lines": ["x"]},
                "run": {"status": "failed", "results": []}}[action]
    monkeypatch.setattr(local, "hub", hub)
    monkeypatch.setattr(local.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["x", "run", "v27", "vg", "--folder", str(tmp_path)])
    with pytest.raises(SystemExit) as stop:
        local.main()
    assert stop.value.code == 2 and [t for a, t in calls if a == "launch"] == ["v27"]
    calls.clear()  # a result that Colab delivered in the meantime is not paid for again
    (tmp_path / "gpu/V_V27").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["x", "run", "v27", "--folder", str(tmp_path)])
    local.main()
    assert calls == []


def test_the_modal_file_uploads_the_bundle_alone():
    import tomllib

    import modal_exp049 as local
    data = tomllib.loads(local.toml({"src", "configs", local.BUNDLE}))
    assert data["defaults"]["exclude"] == ["configs", "src"] and data["defaults"]["retries"] == 0
    assert data["defaults"]["gpu"] == ["A100-80GB", "RTX-PRO-6000"] and set(data["tasks"]) == set(local.TASKS)


@pytest.mark.parametrize("change, code, started", [({}, 0, ["C32_fold1"]), ({"finite": False}, 2, [])])
def test_a_smoke_finished_on_modal_during_the_wait_still_decides_the_folds(tmp_path, monkeypatch, change, code, started):
    cli = FakeColab([GOOD["A100"]], tmp_path)
    cli.smoke = SMOKE | change
    c = runnable(cli, tmp_path, monkeypatch)
    acquire = c.acquire

    def wait_for_a_gpu():
        acquire()
        folder = c.results / "C32_smoke"
        if not folder.exists():  # the other platform's sealed result arrives while the controller waits
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(json.dumps(cli.smoke))
            worker.seal(folder, "C32_smoke", {})
    said = []
    monkeypatch.setattr(c, "acquire", wait_for_a_gpu)
    monkeypatch.setattr(c, "tell", said.append)
    assert c.run(jobs("C32_smoke", "C32_fold1")) == code
    assert cli.started == started
    assert "C32_smoke is already here from another platform" in said
    assert any("a loss is not finite" in line for line in said) == bool(code)


@pytest.mark.parametrize("code, tries", [(429, 3), (404, 1)])
def test_the_model_download_waits_only_for_the_request_limit(tmp_path, monkeypatch, code, tries):
    from st3 import exp038_gpu
    from st3 import exp049_gpu as gpu
    seen = []

    def fetch(spec):
        seen.append(1)
        if len(seen) < 3:
            error = RuntimeError("refused")
            error.response = type("Response", (), {"status_code": code})()
            raise error
        return tmp_path, {"path": str(tmp_path)}
    monkeypatch.setattr(exp038_gpu, "fetch_snapshot", fetch)
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    if code == 429:
        assert gpu.snapshot({"model": "a/b"}, tmp_path / "cache") == tmp_path
    else:
        with pytest.raises(RuntimeError):
            gpu.snapshot({"model": "a/b"}, tmp_path / "cache")
    assert len(seen) == tries


@pytest.mark.parametrize("call", ["smoke", "fold"])
def test_the_c32_setup_takes_the_arguments_of_both_callers(monkeypatch, call):
    """Modal run 2 failed because the wrapper had renamed ``qwen``; the pinned backbone must win for both callers."""
    import contextlib

    from st3 import exp043_gpu, exp044_gpu
    from st3 import exp049_gpu as gpu
    seen, shape = [], {"qwen_width": 5120, "qwen_layers": 64, "qwen_tail": 14}
    monkeypatch.setattr(gpu, "bf16", contextlib.nullcontext)
    monkeypatch.setattr(gpu, "qwen_config", lambda spec, runtime: "pinned")
    monkeypatch.setattr(exp044_gpu, "derived_shape", lambda path: {k: shape[k] for k in ("qwen_width", "qwen_layers")})
    monkeypatch.setattr(exp043_gpu, "c6_setup", lambda b, d, qwen=None, config_override=None: seen.append((qwen, config_override)))
    with gpu.backbone({"shape": shape, "spec": {}, "runtime": {}, "qwen": "x"}):
        if call == "smoke":
            exp043_gpu.c6_setup({}, 0, qwen=None, config_override=None)
        else:
            exp043_gpu.c6_setup({}, 0)
    assert seen == [("pinned", shape)]
