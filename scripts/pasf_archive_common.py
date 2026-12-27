"""Lightweight archive paths; importing statistics does not require PyTorch."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
ROOTS = {"usleep": ROOT / "runs/pasf_shared_energy_multiseed",
         "cnn_transformer": ROOT / "runs/cnn_transformer_pasf_shared_energy_multiseed"}
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
