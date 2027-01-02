"""Resolve and verify the external inputs used by the historical benchmark."""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path


for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from eb_data import EmeraldBayDataset
from harness import PREREG_JSON, evaluate_entrant, sha256_file


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
RECEIPTS = ROOT / "docs/emeraldbay/receipts"
CODE_PATH = ROOT / "src/emeraldbay.py"
sys.path.insert(0, str(ROOT))
from src.emeraldbay import _LegacyEmeraldBay  # shared arithmetic, historical operand order


ENTRANT = "OPAL_V2_EMERALDBAY"
SEALED_RECEIPT_SHA256 = "5bd8370479f744734d1f0ebcd8af4def555047a7f6647a51e387c950ab76ea1f"
HISTORICAL_CODE_SHA256 = "87b74bad4059f31c1d70cd9370967b8083f3a4129e18e55c617aa70c3dd54d3a"
SPLITS = TOOLS / "splits_locked.json"
INPUT_HASHES = {
    "group_counts": "54a3deaee2a45363a94594d69d64e0cdac1044e6bc87def534528d032c6796b7",
    "drug_metadata": "0c2dde239e719e418db765f391cc64bc940bfee64cda128a26a5b2a64f34864d",
    "cell_line_metadata": "8cd0e9198b2ea94c2e11cc6a5fbe1e6fb9681905bf489566c18ee29373f40cd2",
}
EXTERNAL_FLAGS = {
    "data_npz": "external emeraldbay_full_2048.npz aggregates",
    "group_counts": "external group_counts.parquet aggregates index",
    "drug_metadata": "pinned upstream metadata/drug_metadata.parquet",
    "cell_line_metadata": "pinned upstream metadata/cell_line_metadata.parquet",
}


def replay_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    for name, help_text in EXTERNAL_FLAGS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True, help=help_text)
    return parser


def require_hash(parser: argparse.ArgumentParser, path: Path, expected: str) -> None:
    if not path.is_file():
        parser.error(f"missing replay input: {path}")
    actual = sha256_file(path)
    if actual != expected:
        parser.error(f"SHA-256 mismatch for {path} (expected {expected}, got {actual})")


def verify_inputs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    receipt_path = RECEIPTS / f"{ENTRANT}__sealed.json"
    require_hash(parser, receipt_path, SEALED_RECEIPT_SHA256)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    hashes = receipt["receipt_hashes"]
    require_hash(parser, SPLITS, hashes["splits_sha256"])
    require_hash(parser, PREREG_JSON, hashes["prereg_sha256"])
    require_hash(parser, args.data_npz, hashes["data_npz_sha256"])
    for name, expected in INPUT_HASHES.items():
        require_hash(parser, getattr(args, name), expected)
    return receipt


def load_dataset(args: argparse.Namespace, *, use_2048: bool = False) -> EmeraldBayDataset:
    dataset = EmeraldBayDataset(
        **{name: getattr(args, name) for name in EXTERNAL_FLAGS},
        splits_path=SPLITS,
        use_2048=use_2048,
    )
    dataset.estimate_single = lru_cache(maxsize=None)(dataset.estimate_single)
    return dataset


def evaluate_replay(args: argparse.Namespace, split: str, use_2048: bool = False) -> dict:
    name = f"{ENTRANT}_2048" if use_2048 else ENTRANT
    return evaluate_entrant(
        name, _LegacyEmeraldBay, load_dataset(args, use_2048=use_2048),
        split=split, code_path=CODE_PATH,
    )
