"""Collect and verify all locked best_valid checkpoints from Kaggle outputs.

Zero-leakage: this script NEVER opens or evaluates test.GENIA.json.
It downloads/copies checkpoint artifacts into ``Pyramid/final_eval/checkpoints/<run_id>/``
and prints a complete inventory checklist before final TEST evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
FINAL_EVAL_DIR = Path(__file__).resolve().parent
CHECKPOINTS_ROOT = FINAL_EVAL_DIR / "checkpoints"

# Complete 37-run thesis matrix:
# - RQ1: B0_convergence (3 seeds), R0 (3 seeds), R1 (3 seeds)
# - RQ2: O1/O2/O3 Basic (9 runs) + Full_L{4,8,32}_noLM (9 runs) [plus R0/R1 at L=16]
# - RQ3: H1..H6 (6 runs, seed 42)
# - RQ4: A1..A5, T1..T2 (7 runs, seed 42)
RUN_SPECS = [
    # RQ1 Baseline (unified min_epochs=30, patience=20)
    {"run_id": "B0_convergence_seed42", "group": "RQ1", "family": "B0_convergence", "kind": "b0", "account": "nhtminhhunh", "slug": "pyramid-genia-b0-convergence-seed42"},
    {"run_id": "B0_convergence_seed43", "group": "RQ1", "family": "B0_convergence", "kind": "b0", "account": "ngccunghunh", "slug": "pyramid-genia-b0-convergence-seed43"},
    {"run_id": "B0_convergence_seed44", "group": "RQ1", "family": "B0_convergence", "kind": "b0", "account": "nhtminhhunh", "slug": "pyramid-genia-b0-convergence-seed44"},
    # RQ1 / RQ2 Basic L=16 (R0)
    {"run_id": "R0_seed42", "group": "RQ1/RQ2", "family": "R0_Basic_L16", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-basic-full-seed42"},
    {"run_id": "R0_seed43", "group": "RQ1/RQ2", "family": "R0_Basic_L16", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-r0-full-seed43"},
    {"run_id": "R0_seed44", "group": "RQ1/RQ2", "family": "R0_Basic_L16", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-r0-full-seed44"},
    # RQ1 / RQ2 Full L=16 (R1)
    {"run_id": "R1_seed42", "group": "RQ1/RQ2", "family": "R1_Full_L16", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-r1-full-seed42",
     "local_dir": "Pyramid_Kaggle_Full_V1_Upload/r1_completed_output/runs/results/R1/seed42"},
    {"run_id": "R1_seed43", "group": "RQ1/RQ2", "family": "R1_Full_L16", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-r1-full-seed43"},
    {"run_id": "R1_seed44", "group": "RQ1/RQ2", "family": "R1_Full_L16", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-r1-full-seed44"},
    # RQ2 Basic L=4 (O1)
    {"run_id": "O1_seed42", "group": "RQ2", "family": "O1_Basic_L4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o1-full-seed42",
     "local_dir": "Pyramid_Kaggle_Full_V1_Upload/o1_completed_output/runs/results/O1/seed42"},
    {"run_id": "O1_seed43", "group": "RQ2", "family": "O1_Basic_L4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o1-full-seed43"},
    {"run_id": "O1_seed44", "group": "RQ2", "family": "O1_Basic_L4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o1-full-seed44"},
    # RQ2 Basic L=8 (O2)
    {"run_id": "O2_seed42", "group": "RQ2", "family": "O2_Basic_L8", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o2-full-seed42",
     "local_dir": "Pyramid_Kaggle_Full_V1_Upload/o2_completed_output/runs/results/O2/seed42"},
    {"run_id": "O2_seed43", "group": "RQ2", "family": "O2_Basic_L8", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o2-full-seed43"},
    {"run_id": "O2_seed44", "group": "RQ2", "family": "O2_Basic_L8", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o2-full-seed44"},
    # RQ2 Basic L=32 (O3)
    {"run_id": "O3_seed42", "group": "RQ2", "family": "O3_Basic_L32", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o3-full-seed42",
     "local_dir": "Pyramid_Kaggle_Full_V1_Upload/o3_completed_output/runs/results/O3/seed42"},
    {"run_id": "O3_seed43", "group": "RQ2", "family": "O3_Basic_L32", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o3-full-seed43"},
    {"run_id": "O3_seed44", "group": "RQ2", "family": "O3_Basic_L32", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-o3-full-seed44"},
    # RQ2 Full L=4 (Inverse Pyramid)
    {"run_id": "Full_L4_noLM_seed42", "group": "RQ2", "family": "Full_L4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-full-l4-nolm-seed42"},
    {"run_id": "Full_L4_noLM_seed43", "group": "RQ2", "family": "Full_L4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-full-l4-nolm-seed43"},
    {"run_id": "Full_L4_noLM_seed44", "group": "RQ2", "family": "Full_L4", "kind": "pyramid", "account": "alexnguyen20", "slug": "pyramid-genia-full-l4-nolm-seed44"},
    # RQ2 Full L=8 (Inverse Pyramid)
    {"run_id": "Full_L8_noLM_seed42", "group": "RQ2", "family": "Full_L8", "kind": "pyramid", "account": "alexnguyen20", "slug": "pyramid-genia-full-l8-nolm-seed42"},
    {"run_id": "Full_L8_noLM_seed43", "group": "RQ2", "family": "Full_L8", "kind": "pyramid", "account": "alexnguyen20", "slug": "pyramid-genia-full-l8-nolm-seed43"},
    {"run_id": "Full_L8_noLM_seed44", "group": "RQ2", "family": "Full_L8", "kind": "pyramid", "account": "alexnguyen20", "slug": "pyramid-genia-full-l8-nolm-seed44"},
    # RQ2 Full L=32 (Inverse Pyramid)
    {"run_id": "Full_L32_noLM_seed42", "group": "RQ2", "family": "Full_L32", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-full-l32-nolm-seed42"},
    {"run_id": "Full_L32_noLM_seed43", "group": "RQ2", "family": "Full_L32", "kind": "pyramid", "account": "alexnguyen20", "slug": "pyramid-genia-full-l32-nolm-seed43"},
    {"run_id": "Full_L32_noLM_seed44", "group": "RQ2", "family": "Full_L32", "kind": "pyramid", "account": "alexnguyen20", "slug": "pyramid-genia-full-l32-nolm-seed44"},
    # RQ3 Contextual LMs (seed 42)
    {"run_id": "H1_seed42", "group": "RQ3", "family": "H1", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-h1-full-seed42", "pkl": "H1.pkl"},
    {"run_id": "H2_seed42", "group": "RQ3", "family": "H2", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-h2-full-seed42", "pkl": "H2.pkl"},
    {"run_id": "H3_seed42", "group": "RQ3", "family": "H3", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-h3-full-seed42", "pkl": "H3.pkl"},
    {"run_id": "H4_seed42", "group": "RQ3", "family": "H4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-h4-full-seed42", "pkl": "H4.pkl"},
    {"run_id": "H5_seed42", "group": "RQ3", "family": "H5", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-h5-full-seed42", "pkl": "H5.pkl"},
    {"run_id": "H6_seed42", "group": "RQ3", "family": "H6", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-h6-full-seed42", "pkl": "H3.pkl"},
    # RQ4 Ablation & Tagging (seed 42)
    {"run_id": "A1_seed42", "group": "RQ4", "family": "A1", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-a1-full-seed42"},
    {"run_id": "A2_seed42", "group": "RQ4", "family": "A2", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-a2-full-seed42"},
    {"run_id": "A3_seed42", "group": "RQ4", "family": "A3", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-a3-full-seed42"},
    {"run_id": "A4_seed42", "group": "RQ4", "family": "A4", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-a4-full-seed42"},
    {"run_id": "A5_seed42", "group": "RQ4", "family": "A5", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-a5-full-seed42"},
    {"run_id": "T1_seed42", "group": "RQ4", "family": "T1", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-t1-full-seed42"},
    {"run_id": "T2_seed42", "group": "RQ4", "family": "T2", "kind": "pyramid", "account": "ngccunghunh", "slug": "pyramid-genia-t2-full-seed42"},
]

PYRAMID_REQUIRED = (
    "best_valid.pt",
    "best_valid.json",
    "best_valid.vocab.pkl",
    "best_valid.char_vocab.pkl",
    "best_valid.tag_vocab.pkl",
)
B0_REQUIRED = ("best_valid.pt", "history.json", "tracking_state.json")
OPTIONAL_FILES = ("valid_throughput.json", "run_manifest.json", "best_valid.history.json")


def check_run_dir(run_dir: Path, kind: str) -> tuple[bool, list[str]]:
    req = B0_REQUIRED if kind == "b0" else PYRAMID_REQUIRED
    missing = [f for f in req if not (run_dir / f).is_file()]
    if kind == "b0" and not missing:
        ts = json.loads((run_dir / "tracking_state.json").read_text(encoding="utf-8"))
        if ts.get("stop_reason") != "EARLY_STOP":
            missing.append(f"stop_reason={ts.get('stop_reason')} (expected EARLY_STOP)")
    return (len(missing) == 0), missing


def copy_checkpoint_bundle(src_dir: Path, dst_dir: Path, kind: str) -> bool:
    req = B0_REQUIRED if kind == "b0" else PYRAMID_REQUIRED
    if not all((src_dir / f).is_file() for f in req):
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in (*req, *OPTIONAL_FILES):
        src = src_dir / fname
        if src.is_file():
            shutil.copy2(src, dst_dir / fname)
    return True


def sync_local_fallbacks() -> int:
    copied = 0
    for spec in RUN_SPECS:
        local_rel = spec.get("local_dir")
        if not local_rel:
            continue
        dst = CHECKPOINTS_ROOT / spec["run_id"]
        ok, _ = check_run_dir(dst, spec["kind"])
        if ok:
            continue
        src = WORKSPACE_ROOT / local_rel
        if src.is_dir() and copy_checkpoint_bundle(src, dst, spec["kind"]):
            copied += 1
            print(f"[LOCAL SYNC] {spec['run_id']} <- {local_rel}")
    return copied


def _pull_one(spec: dict, account: str, tmp_root: Path) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    rid = spec["run_id"]
    dst = CHECKPOINTS_ROOT / rid
    slug_ref = f"{account}/{spec['slug']}"
    tmp_dir = tmp_root / rid
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PULL-FAST] {rid} <- {slug_ref} ...", flush=True)
    file_pattern = (
        r"(^|/)(best_valid\.(pt|json|vocab\.pkl|char_vocab\.pkl|tag_vocab\.pkl|history\.json)"
        r"|valid_throughput\.json|run_manifest\.json|history\.json|tracking_state\.json)$"
    )
    try:
        api = KaggleApi()
        api.authenticate()
        api.kernels_output(
            slug_ref,
            path=str(tmp_dir),
            file_pattern=file_pattern,
            force=True,
            quiet=True,
            page_size=200,
        )
    except Exception as exc:
        print(f"  WARN: pull failed for {rid}: {exc}", flush=True)
        return
    hits = list(tmp_dir.rglob("best_valid.pt"))
    if len(hits) != 1:
        print(f"  WARN: expected 1 best_valid.pt for {rid}, found {len(hits)}", flush=True)
        return
    copied = copy_checkpoint_bundle(hits[0].parent, dst, spec["kind"])
    ok_after, missing = check_run_dir(dst, spec["kind"])
    print(f"  -> {rid}: copied={copied} ready={ok_after} missing={missing}", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def pull_from_kaggle(account: str, only_run_ids: set[str] | None = None, workers: int = 4) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tmp_root = FINAL_EVAL_DIR / "_tmp_kaggle_pull"
    tmp_root.mkdir(parents=True, exist_ok=True)
    todo = []
    for spec in RUN_SPECS:
        rid = spec["run_id"]
        if spec["account"] != account or not spec["slug"]:
            continue
        if only_run_ids and rid not in only_run_ids:
            continue
        dst = CHECKPOINTS_ROOT / rid
        ok, _ = check_run_dir(dst, spec["kind"])
        if not ok:
            todo.append(spec)
    if not todo:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda s: _pull_one(s, account, tmp_root), todo))


def print_inventory() -> tuple[int, int]:
    ready = 0
    total = len(RUN_SPECS)
    print(f"\n=== FINAL TEST CHECKPOINT INVENTORY ({CHECKPOINTS_ROOT}) ===")
    for spec in RUN_SPECS:
        rid = spec["run_id"]
        dst = CHECKPOINTS_ROOT / rid
        ok, missing = check_run_dir(dst, spec["kind"])
        tp = (dst / "valid_throughput.json").is_file()
        if ok:
            ready += 1
            tag = "READY"
        else:
            tag = f"MISSING({', '.join(missing[:3])})"
        print(f"  {rid:24s} | {spec['group']:7s} | {spec['account']:12s} | {tag:34s} | throughput={'YES' if tp else 'no'}")
    print(f"Summary: {ready}/{total} checkpoints ready for final TEST evaluation.\n")
    return ready, total


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect and verify locked best_valid checkpoints.")
    parser.add_argument("--pull-account", choices=["ngccunghunh", "alexnguyen20", "nhtminhhunh"],
                        help="Pull missing checkpoints belonging to the currently active Kaggle CLI account.")
    parser.add_argument("--runs", nargs="*", help="Optional subset of run_ids to pull.")
    args = parser.parse_args()

    CHECKPOINTS_ROOT.mkdir(parents=True, exist_ok=True)
    sync_local_fallbacks()
    if args.pull_account:
        pull_from_kaggle(args.pull_account, set(args.runs) if args.runs else None)
    ready, total = print_inventory()
    return 0 if ready == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
