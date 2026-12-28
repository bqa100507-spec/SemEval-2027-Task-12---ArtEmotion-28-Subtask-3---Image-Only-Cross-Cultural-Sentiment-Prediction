"""EXP-049 GPU gate: accept only one big GPU, judged by the hardware itself. Standard library only.

The controller (before anything is uploaded) and the VM worker (as its first action, before any download) both call
``gate``. The requested accelerator and the session label are never used.
"""

import subprocess

QUERY = ("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv")
MIN_MIB = 75_000
NAMES = ("RTX PRO 6000", "A100", "H100")
WRONG_GPU = "WRONG_GPU"
# Owner approval 2026-12-28, for the 9B WeMM job (V_VW) alone: 18.8 GB of bf16 weights on one L4.
SMALL_NAME, SMALL_MIB = "NVIDIA L4", 22_000
# Owner approval 2026-12-28, for the same job alone: Kaggle's two T4, the model split over both.
KAGGLE_NAME, KAGGLE_MIB = "Tesla T4", 15_000


def parse(text):
    """[(name, MiB)] from the CSV of ``QUERY``; anything unreadable gives no GPU."""
    gpus = []
    for line in text.splitlines():
        name, _, memory = line.rpartition(",")
        amount = memory.strip().removesuffix("MiB").strip()
        if name and amount.isdigit():
            gpus.append((name.strip(), int(amount)))
    return gpus


def gate(text, small=False):
    """{"accepted", "gpus", "reason"} for one ``nvidia-smi`` output. ``small`` also accepts one L4."""
    gpus = parse(text)
    if len(gpus) != 1:
        reason = f"expected exactly one GPU, found {len(gpus)}"
    elif small and gpus[0][0] == SMALL_NAME and gpus[0][1] >= SMALL_MIB:
        reason = None
    elif not any(n in gpus[0][0] for n in NAMES):
        reason = f"{gpus[0][0]} is not on the list"
    elif gpus[0][1] < MIN_MIB:
        reason = f"{gpus[0][0]} has {gpus[0][1]} MiB, less than {MIN_MIB}"
    else:
        reason = None
    return {"accepted": reason is None, "gpus": gpus, "reason": reason}


def kaggle_gate(text):
    """As ``gate``, for exactly two T4."""
    gpus = parse(text)
    good = len(gpus) == 2 and all(n == KAGGLE_NAME and m >= KAGGLE_MIB for n, m in gpus)
    return {"accepted": good, "gpus": gpus, "reason": None if good else f"expected two {KAGGLE_NAME}, found {gpus}"}


def probe(run=subprocess.run, small=False, kaggle=False):
    """The gate on this machine; a missing or failing ``nvidia-smi`` is a refusal."""
    try:
        result = run(QUERY, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        return {"accepted": False, "gpus": [], "reason": f"nvidia-smi did not run: {type(error).__name__}"}
    if result.returncode:
        return {"accepted": False, "gpus": [], "reason": f"nvidia-smi failed with status {result.returncode}"}
    return kaggle_gate(result.stdout) if kaggle else gate(result.stdout, small)
