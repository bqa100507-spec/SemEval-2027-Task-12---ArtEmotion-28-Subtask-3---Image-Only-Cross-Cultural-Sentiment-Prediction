#!/usr/bin/env python3
"""Build the private EXP-042 overlay beside the existing EXP-037 base dataset (pre-upload checklist).

Contents:
- every input member of the exact EXP-041 overlay, without its runtime and its V1/V3/V4 audit files and licenses;
- the reused EXP-041 members (the sealed V2 cache and the EXP-041 V2 replay references), read from the pinned
  EXP-041 results ZIP and checked against configs/exp042.json;
- the worker source at one commit.

Archive-like members are stored as .b64 text. The packager refuses archive extensions or ZIP magic, checks every
hash pin format, and verifies a full restore. No Evaluation data.
"""

import argparse
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from package_exp039 import digest  # noqa: E402
from st3.contrast_study import new_output  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp037_io import safe_members  # noqa: E402
from st3.exp038_io import archive_like, check_config_pins, encode_members, restore_overlay, unpack_overlay  # noqa: E402

MANIFEST = "exp042_manifest.json"
PREFIX = "exp042_inputs/"
SOURCES = ["src/st3", "configs", "scripts", "requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt",
           "requirements-exp038-kaggle.txt", "requirements-exp038-cpu-preflight.txt",
           "requirements-exp041-v1-kaggle.lock.txt", "requirements-exp041-v3-kaggle.lock.txt",
           "requirements-exp041-v4-kaggle.lock.txt"]  # Kept so the shipped EXP-041 code stays importable.
DROPPED = ("runtime/", "keys/V1", "keys/V3", "keys/V4", "licenses/")
DROPPED_FILES = {"exp041_manifest.json", "restore_receipt.json"}


def reused_members(results_zip, config):
    """The EXP-041 results members EXP-042 reuses, each checked against its pin in the config."""
    from make_exp042_config import REUSED

    pins = config["reuse"]["V2"]["files_sha256"]
    if sha(results_zip) != config["reuse"]["exp041_results_zip_sha256"]:
        raise ValueError("EXP-041 results ZIP differs from its pin")
    members = {}
    with ZipFile(results_zip) as z:
        for source, target in REUSED.items():
            content = z.read(source)
            if digest(content) != pins[target]:
                raise ValueError(f"Reused EXP-041 member differs from its pin: {source}")
            members[target] = content
    return members


def carried_members(restored):
    members = {}
    for path in sorted(Path(restored).rglob("*")):
        rel = path.relative_to(restored).as_posix()
        if path.is_file() and not rel.startswith(DROPPED) and rel not in DROPPED_FILES:
            members[rel] = path.read_bytes()
    for required in ("exp038/incumbent_submission.zip", "exp038/features/E1/features.npz",
                     "exp038/features/E3/features.npz", "reference/exp037_c6_standalone/predictions.csv",
                     "keys/V2/config.json", "keys/V2_checkpoint_keys.json"):
        if required not in members:
            raise ValueError(f"EXP-041 overlay lacks {required}")
    return members


def write_overlay(members, destination, manifest):
    stored, encoded = encode_members(members)
    files = {name: digest(content) for name, content in sorted(stored.items())}
    content = (json.dumps(manifest | {"files": files, "encoded": encoded}, indent=2, sort_keys=True) + "\n").encode("ascii")
    safe_members([*(PREFIX + name for name in stored), PREFIX + MANIFEST])
    for name, payload in stored.items():
        if archive_like(name, payload):
            raise ValueError(f"Archive-like member survived encoding: {name}")
    from zipfile import ZIP_DEFLATED

    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, payload in sorted(stored.items()):
            z.writestr(PREFIX + name, payload)
        z.writestr(PREFIX + MANIFEST, content)
    with ZipFile(destination) as z:  # Recheck the whole written overlay, member by member.
        bad = [name for name in z.namelist() if archive_like(name, z.read(name))]
        if bad:
            raise ValueError(f"Overlay ZIP contains archive-like members: {bad[:5]}")
    return digest(content), encoded


def package(args):
    config = read(ROOT / "configs/exp042.json")
    check_config_pins(config)  # Refuse to build with a truncated or malformed hash pin.
    refs = config["references"]
    if sha(args.exp041_overlay) != refs["exp041_overlay_zip_sha256"]:
        raise ValueError("EXP-041 overlay ZIP differs from its pin")
    source = subprocess.check_output(["git", "rev-parse", f"{args.source}^{{commit}}"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "archive", "--format=zip", source, *SOURCES], cwd=ROOT)
    with ZipFile(io.BytesIO(tree)) as runtime:
        if json.loads(runtime.read("configs/exp042.json")) != config:
            raise ValueError("Committed EXP-042 config differs from the working copy")
        runtime_members = {f"runtime/{n}": runtime.read(n) for n in runtime.namelist() if not n.endswith("/")}
    with tempfile.TemporaryDirectory() as scratch, new_output(args.output) as stage:
        mounted = unpack_overlay(args.exp041_overlay, Path(scratch) / "m41", refs["exp041_overlay_manifest_sha256"],
                                 refs["exp041_overlay_zip_sha256"], manifest_name="exp041_manifest.json",
                                 prefix="exp041_inputs/")
        restored = restore_overlay(mounted, refs["exp041_overlay_manifest_sha256"], refs["base_manifest_sha256"],
                                   Path(scratch) / "r41", manifest_name="exp041_manifest.json")
        manifest41 = read(restored / "exp041_manifest.json")
        if {k: v for k, v in refs.items() if not k.startswith("exp041_overlay")} != manifest41["references"]:
            raise ValueError("EXP-042 reference pins differ from the EXP-041 overlay's")
        members = carried_members(restored) | reused_members(args.exp041_results, config) | runtime_members
        manifest = {"experiment": "EXP-042", "source": source, "packaging": "patch-2 rules: archive-like members as .b64",
                    "base": {"zip_sha256": refs["base_inputs_zip_sha256"], "manifest_sha256": refs["base_manifest_sha256"]},
                    "references": refs, "exp041_overlay_zip_sha256": sha(args.exp041_overlay),
                    "population": manifest41["population"],
                    "models": {arm: [s.get("model"), s.get("revision"), s.get("license")]
                               for arm, s in config["arms"].items()}, "evaluation_data": "none"}
        archive = stage / "exp042_inputs.zip"
        manifest_sha, encoded = write_overlay(members, archive, manifest)
        with tempfile.TemporaryDirectory() as check:
            m42 = unpack_overlay(archive, Path(check) / "m", manifest_sha, sha(archive), manifest_name=MANIFEST,
                                 prefix=PREFIX)
            restored42 = restore_overlay(m42, manifest_sha, refs["base_manifest_sha256"], Path(check) / "r",
                                         manifest_name=MANIFEST)
            receipt = read(restored42 / "restore_receipt.json")["restored"]
        with ZipFile(archive) as z:
            (stage / MANIFEST).write_bytes(z.read(PREFIX + MANIFEST))
            files = len(json.loads(z.read(PREFIX + MANIFEST))["files"])
        write(stage / "exp042_handoff.json", {"archive_sha256": sha(archive), "manifest_sha256": manifest_sha,
                                              "archive_bytes": archive.stat().st_size, "source": source,
                                              "files": files, "restored_archives": receipt,
                                              "base_zip_sha256": refs["base_inputs_zip_sha256"],
                                              "base_manifest_sha256": refs["base_manifest_sha256"],
                                              "models": manifest["models"]})
    print(json.dumps({k: v for k, v in read(args.output / "exp042_handoff.json").items() if k != "restored_archives"},
                     indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--exp041-overlay", type=Path, required=True, help="The exact EXP-041 overlay ZIP")
    parser.add_argument("--exp041-results", type=Path, required=True, help="The pinned EXP-041 results ZIP")
    parser.add_argument("--output", type=Path, required=True)
    package(parser.parse_args())
