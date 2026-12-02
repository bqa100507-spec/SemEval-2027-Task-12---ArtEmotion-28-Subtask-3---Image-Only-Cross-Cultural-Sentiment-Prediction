#!/usr/bin/env python3
"""Build the private EXP-041 overlay beside the existing EXP-037 base dataset (pre-upload checklist).

Contents: every input member of the exact EXP-040 overlay (references, P2 folds, the sealed EXP-038 E1/E2/E3
caches, P2 OOF, Development predictions, CS-CVA-3 and incumbent ZIPs, the saved C6 predictions) without its
runtime, the EXP-041 audit files collected by ``prepare_exp041_pins.py``, the license texts, and the worker source
at one commit. Archive-like members are stored as .b64 text; the packager refuses archive extensions or ZIP magic,
checks every hash pin format and every audit file's git blob, and verifies a full restore. No Evaluation data.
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
from prepare_exp041_pins import audit_files, git_blob  # noqa: E402
from st3.contrast_study import new_output  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp037_io import safe_members  # noqa: E402
from st3.exp038_io import archive_like, check_config_pins, encode_members, restore_overlay, unpack_overlay  # noqa: E402

MANIFEST = "exp041_manifest.json"
PREFIX = "exp041_inputs/"
SOURCES = ["src/st3", "configs", "scripts", "requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt",
           "requirements-exp038-kaggle.txt", "requirements-exp038-cpu-preflight.txt",
           "requirements-exp041-v1-kaggle.lock.txt", "requirements-exp041-v3-kaggle.lock.txt",
           "requirements-exp041-v4-kaggle.lock.txt"]
DROPPED = ("runtime/", "keys/")
DROPPED_FILES = {"exp040_manifest.json", "restore_receipt.json"}


def audit_members(pins, config):
    """keys/<arm>/ (pinned code and config), recorded tensor names and license texts, checked against the config."""
    members = {}
    for arm in ("V1", "V2", "V3", "V4"):
        spec = config["arms"][arm]
        pinned = read(pins / arm / "pins.json")
        if any(pinned[k] != spec[k] for k in ("model", "revision", "weights_sha256", "metadata_git_blobs")):
            raise ValueError(f"{arm} pins differ from the config")
        for name, content in audit_files(pins / arm).items():
            if git_blob(content) != spec["metadata_git_blobs"].get(name):
                raise ValueError(f"{arm} audit file differs from its pinned git blob: {name}")
            members[f"keys/{arm}/{name}"] = content
        for kind in ("checkpoint", "class", "adapter"):
            path = pins / arm / f"{kind}_keys.json"
            if path.is_file():
                members[f"keys/{arm}_{kind}_keys.json"] = path.read_bytes()
        if "license_file_sha256" in spec:
            content = (pins / arm / "files/LICENSE").read_bytes()
            if digest(content) != spec["license_file_sha256"]:
                raise ValueError(f"{arm} LICENSE differs from its pin")
            members[f"licenses/{arm}_LICENSE.txt"] = content
    required = {"keys/V1_class_keys.json", "keys/V2_checkpoint_keys.json", "keys/V3_class_keys.json",
                "keys/V3_adapter_keys.json", "keys/V4_class_keys.json", "licenses/V3_LICENSE.txt"}
    if not required <= set(members):
        raise ValueError(f"Missing audit members: {sorted(required - set(members))}")
    return members


def carried_members(restored):
    members = {}
    for path in sorted(Path(restored).rglob("*")):
        rel = path.relative_to(restored).as_posix()
        if path.is_file() and not rel.startswith(DROPPED) and rel not in DROPPED_FILES:
            members[rel] = path.read_bytes()
    for required in ("exp038/incumbent_submission.zip", "exp038/features/E1/features.npz",
                     "exp038/features/E3/features.npz", "reference/exp037_c6_standalone/predictions.csv"):
        if required not in members:
            raise ValueError(f"EXP-040 overlay lacks {required}")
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
    config = read(ROOT / "configs/exp041.json")
    check_config_pins(config)  # Refuse to build with a truncated or malformed hash pin.
    refs = config["references"]
    if sha(args.exp040_overlay) != refs["exp040_overlay_zip_sha256"]:
        raise ValueError("EXP-040 overlay ZIP differs from its pin")
    source = subprocess.check_output(["git", "rev-parse", f"{args.source}^{{commit}}"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "archive", "--format=zip", source, *SOURCES], cwd=ROOT)
    with ZipFile(io.BytesIO(tree)) as runtime:
        if json.loads(runtime.read("configs/exp041.json")) != config:
            raise ValueError("Committed EXP-041 config differs from the working copy")
        runtime_members = {f"runtime/{n}": runtime.read(n) for n in runtime.namelist() if not n.endswith("/")}
    with tempfile.TemporaryDirectory() as scratch, new_output(args.output) as stage:
        mounted = unpack_overlay(args.exp040_overlay, Path(scratch) / "m40", refs["exp040_overlay_manifest_sha256"],
                                 refs["exp040_overlay_zip_sha256"], manifest_name="exp040_manifest.json",
                                 prefix="exp040_inputs/")
        restored = restore_overlay(mounted, refs["exp040_overlay_manifest_sha256"], refs["base_manifest_sha256"],
                                   Path(scratch) / "r40", manifest_name="exp040_manifest.json")
        manifest40 = read(restored / "exp040_manifest.json")
        if {k: v for k, v in refs.items() if not k.startswith("exp040_overlay")} != manifest40["references"]:
            raise ValueError("EXP-041 reference pins differ from the EXP-040 overlay's")
        members = carried_members(restored) | audit_members(args.pins, config) | runtime_members
        manifest = {"experiment": "EXP-041", "source": source, "packaging": "patch-2 rules: archive-like members as .b64",
                    "base": {"zip_sha256": refs["base_inputs_zip_sha256"], "manifest_sha256": refs["base_manifest_sha256"]},
                    "references": refs, "exp040_overlay_zip_sha256": sha(args.exp040_overlay),
                    "population": manifest40["population"],
                    "models": {arm: [s.get("model"), s.get("revision"), s.get("license")]
                               for arm, s in config["arms"].items()}, "evaluation_data": "none"}
        archive = stage / "exp041_inputs.zip"
        manifest_sha, encoded = write_overlay(members, archive, manifest)
        with tempfile.TemporaryDirectory() as check:
            m41 = unpack_overlay(archive, Path(check) / "m", manifest_sha, sha(archive), manifest_name=MANIFEST,
                                 prefix=PREFIX)
            restored41 = restore_overlay(m41, manifest_sha, refs["base_manifest_sha256"], Path(check) / "r",
                                         manifest_name=MANIFEST)
            receipt = read(restored41 / "restore_receipt.json")["restored"]
        with ZipFile(archive) as z:
            (stage / MANIFEST).write_bytes(z.read(PREFIX + MANIFEST))
            files = len(json.loads(z.read(PREFIX + MANIFEST))["files"])
        write(stage / "exp041_handoff.json", {"archive_sha256": sha(archive), "manifest_sha256": manifest_sha,
                                              "archive_bytes": archive.stat().st_size, "source": source,
                                              "files": files, "restored_archives": receipt,
                                              "base_zip_sha256": refs["base_inputs_zip_sha256"],
                                              "base_manifest_sha256": refs["base_manifest_sha256"],
                                              "models": manifest["models"]})
    print(json.dumps({k: v for k, v in read(args.output / "exp041_handoff.json").items() if k != "restored_archives"},
                     indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--exp040-overlay", type=Path, required=True, help="The exact EXP-040 overlay ZIP")
    parser.add_argument("--pins", type=Path, required=True, help="Output of prepare_exp041_pins.py")
    parser.add_argument("--output", type=Path, required=True)
    package(parser.parse_args())
