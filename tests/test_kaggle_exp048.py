import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kaggle_exp048 as k  # noqa: E402


class Fake:
    """A Kaggle CLI that answers from a script of kernel states and session results."""

    def __init__(self, sessions=(), slots=2):
        self.sessions, self.slots, self.calls, self.status = list(sessions), slots, [], {}

    def __call__(self, *args, timeout=0):
        args = [str(a) for a in args]
        self.calls.append(args)
        if args[:2] == ["config", "view"]:
            return "Configuration values\n- username: someone\n- path: None"
        if args[:2] == ["kernels", "push"]:
            meta = json.loads((Path(args[3]) / "kernel-metadata.json").read_text())
            if sum(s == "RUNNING" for s in self.status.values()) >= self.slots:
                return "Kernel push error: Maximum batch GPU session count of 2 reached."
            self.status[meta["id"]] = "RUNNING"
            return "Kernel version 1 successfully pushed.  Please check progress at https://x"
        if args[:2] == ["kernels", "status"]:
            if args[2] not in self.status:
                raise k.CliError("403 Client Error: Forbidden")
            return f'{args[2]} has status "KernelWorkerStatus.{self.status[args[2]]}"'
        if args[:2] == ["kernels", "output"]:
            folder, status = Path(args[4]), self.sessions.pop(0)
            if status is not None:
                arm = next(a for a in k.ARMS if args[2].endswith(k.slug(a)))
                content = b"zip"
                digest = hashlib.sha256(content).hexdigest()
                (folder / f"{k.ARMS[arm][1]}.zip").write_bytes(content)
                (folder / f"{k.ARMS[arm][1]}.zip.sha256").write_text(f"{digest}  x\n")
                (folder / "exp048_status.json").write_text(json.dumps(status | {"export": {"sha256": digest}}))
            return ""
        raise AssertionError(args)

    def pushes(self):
        return [c for c in self.calls if c[:2] == ["kernels", "push"]]


def runs(tmp_path, fake):
    out = k.Runs(tmp_path, cli=fake)
    out.state["base"] = "someone/exp037-inputs"
    return out


@pytest.mark.parametrize("arm", k.ARMS)
def test_only_the_authorization_changes(arm):
    text = (ROOT / "notebooks" / k.ARMS[arm][0]).read_text(encoding="utf-8")
    new = k.authorized(text)
    changed = [(a, b) for a, b in zip(text.splitlines(), new.splitlines(), strict=True) if a != b]
    assert len(changed) == 1 and changed[0][1] == changed[0][0].replace("False", "True")
    json.loads(new)
    for bad in (new, text + text):
        with pytest.raises(ValueError):
            k.authorized(bad)


@pytest.mark.parametrize("arm", k.ARMS)
def test_metadata_is_private_and_the_title_gives_the_slug(arm):
    meta = k.metadata("someone", arm, "someone/exp037-inputs")
    assert meta["is_private"] is meta["enable_gpu"] is meta["enable_internet"] is True
    assert meta["id"] == "someone/" + meta["title"].lower().replace(" ", "-")
    assert meta["dataset_sources"] == ["someone/exp048-inputs", "someone/exp037-inputs"] and not meta["kernel_sources"]
    assert k.metadata("someone", arm, "b", resume=True)["kernel_sources"] == [meta["id"]]


def test_cli_answers():
    assert k.run_state('a/b has status "KernelWorkerStatus.COMPLETE"') == k.run_state('a/b has status "complete"')
    assert k.pushed_version("Kernel version 12 successfully pushed.") == 12
    with pytest.raises(k.SessionLimit):
        k.pushed_version("Kernel push error: Maximum batch GPU session count of 2 reached.")
    for bad in ("Kernel push error: x", "The following are not valid dataset sources: a/b\nKernel version 1 successfully "
                "pushed."):
        with pytest.raises(k.CliError):
            k.pushed_version(bad)
    assert k.rows_of("Next Page Token = 3\nref,title\na/b,x\n") == [{"ref": "a/b", "title": "x"}]
    with pytest.raises(SystemExit):
        k.username("- username: None")


def test_poll_queues_resumes_and_survives_a_restart(tmp_path):
    stop = {"state": "RESUMABLE_STOP", "missing": ["fold5"]}
    fake = Fake([stop, *[{"state": "COMPLETE", "missing": []}] * 3])
    first = runs(tmp_path, fake)
    first.queue(k.ARMS)
    assert not first.step()
    assert [r["state"] for r in first.state["arms"].values()] == ["PUSHED", "PUSHED", "WAITING"]
    fake.status["someone/exp048-h1"] = "COMPLETE"
    second = k.Runs(tmp_path, cli=fake)  # a new process reads the state file
    second.step()
    h1 = second.state["arms"]["H1"]
    assert h1["resumes"] == 1 and h1["versions"][-1]["resume"] and len(fake.pushes()) == 5  # one refused retry included
    meta = json.loads((tmp_path / "kaggle_push/H1/kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["someone/exp048-h1"]
    for _ in range(4):
        fake.status = {key: "COMPLETE" for key in fake.status}
        if second.step():
            break
    assert {r["state"] for r in second.state["arms"].values()} == {"DONE"}


@pytest.mark.parametrize("session", [None, {"state": "FAILED", "missing": []},
                                     {"state": "RESUMABLE_STOP", "missing": ["fold4"], "errors": ["fold4: x"]}])
def test_a_failed_or_empty_session_is_not_pushed_again(tmp_path, session):
    fake = Fake([session])
    r = runs(tmp_path, fake)
    r.push("H1")
    fake.status["someone/exp048-h1"] = "ERROR"
    assert r.step() and r.state["arms"]["H1"]["state"] == "FAILED" and len(fake.pushes()) == 1
    with pytest.raises(SystemExit):
        r.push("H1")


def test_an_unknown_kernel_on_kaggle_stops_the_push(tmp_path):
    fake = Fake()
    fake.status["someone/exp048-h1"] = "RUNNING"
    with pytest.raises(SystemExit, match="Ask the owner"):
        runs(tmp_path, fake).push("H1")
    assert not fake.pushes()


def test_a_new_dataset_may_answer_403_and_is_never_created_twice(tmp_path, monkeypatch):
    (tmp_path / "handoff").mkdir()
    (tmp_path / "handoff/exp048_inputs.zip").write_bytes(b"zip")
    (tmp_path / "handoff/exp048_handoff.json").write_text(
        json.dumps({"archive_sha256": hashlib.sha256(b"zip").hexdigest()}))
    created, answers = [], ["403 Client Error: Forbidden", "ready", "ready"]

    def cli(*args, timeout=0):
        if args[:2] == ("datasets", "create"):
            created.append(args)
        if args[:2] == ("datasets", "status"):
            if "403" in (answer := answers.pop(0)):
                raise k.CliError(answer)
            return answer
        return "username: someone"

    monkeypatch.setattr(k.time, "sleep", lambda _: None)
    k.Runs(tmp_path, cli=cli).upload()
    k.Runs(tmp_path, cli=cli).upload()
    assert len(created) == 1 and "--public" not in created[0] and not answers


def test_a_refusal_with_an_exit_code_is_still_a_session_limit(monkeypatch):
    answer = k.subprocess.CompletedProcess([], 1, "", "Kernel push error: Maximum batch GPU session count of 2 reached.")
    monkeypatch.setattr(k, "executable", lambda: "kaggle")
    monkeypatch.setattr(k.subprocess, "run", lambda *a, **b: answer)
    with pytest.raises(k.SessionLimit):
        k.kaggle("kernels", "push")
    answer.stderr = "Kernel push error: something else"
    with pytest.raises(k.CliError) as error:
        k.kaggle("kernels", "push")
    assert not isinstance(error.value, k.SessionLimit)


@pytest.mark.parametrize("result, end", [("COMPLETE", {"DONE"}), ("FAILED", {"FAILED", "RUNNING"})])
def test_poll_returns_only_at_the_end_or_at_a_failure(tmp_path, monkeypatch, result, end):
    fake = Fake([{"state": result, "missing": []}, {"state": "COMPLETE", "missing": []}])
    r = runs(tmp_path, fake)
    r.queue(["H1", "H2_204811"])
    waits, ids = [], ["someone/exp048-h1", "someone/exp048-h2-204811"]

    def sleep(_):
        waits.append(1)
        if len(waits) > 1:
            fake.status[ids[len(waits) - 2]] = "COMPLETE"

    monkeypatch.setattr(k.time, "sleep", sleep)
    r.poll(30)
    assert {x["state"] for x in r.state["arms"].values()} == end and len(waits) == (3 if result == "COMPLETE" else 2)
