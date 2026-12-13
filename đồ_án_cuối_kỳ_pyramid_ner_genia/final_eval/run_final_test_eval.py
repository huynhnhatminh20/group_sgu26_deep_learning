"""Locked one-shot final TEST evaluator for all 40 thesis runs (protocol_clean_v1).

Safety / Zero-Leakage Design:
- Without ``--confirm-final-test``, this script runs in DRY-RUN mode only:
  it verifies checkpoint inventory, model configs, and contextual .pkl files,
  and NEVER opens or reads ``test.GENIA.json``.
- With ``--confirm-final-test``, it verifies exact SHA-256 digests of the
  locked ``protocol_clean_v1`` splits and each checkpoint, evaluates TEST once
  using each model's official final-evaluation-only path, and exports JSON,
  CSV, and grouped Markdown/LaTeX-ready mean +/- std summary tables.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PYRAMID_ROOT = WORKSPACE_ROOT / "Pyramid"
FINAL_EVAL_DIR = Path(__file__).resolve().parent
CHECKPOINTS_ROOT = FINAL_EVAL_DIR / "checkpoints"
RESULTS_ROOT = FINAL_EVAL_DIR / "results"
DATA_DIR = PYRAMID_ROOT / "datasets" / "protocol_clean_v1"

EXPECTED_SPLIT_SHA256 = {
    "train": "eba3e319c4fd27cb069c503c970c377dec43fa9377a214565eecf0fc89c92c5a",
    "valid": "1c3d4bb3166f8a89f47bdbaff3f8e3789c6d4ac0c5035a1adaafe4663f5a9a92",
    "test": "f103ea7c1120cac98149cf9d11f9b50ce3a66b52bcaf59c01902f41d445d24ac",
}

CONTEXTUAL_LOCAL_MAP = {
    "H1.pkl": WORKSPACE_ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h1_v1" / "H1.pkl",
    "H2.pkl": WORKSPACE_ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h2_v1" / "H2.pkl",
    "H3.pkl": WORKSPACE_ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h3_v1" / "H3.pkl",
    "H4.pkl": WORKSPACE_ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h4_v1" / "H4.pkl",
    "H5.pkl": WORKSPACE_ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h5_v1" / "H5.pkl",
}

sys.path.insert(0, str(FINAL_EVAL_DIR))
from collect_all_checkpoints import RUN_SPECS, check_run_dir  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_pkl(pkl_name: str, extra_pkl_dir: Path | None = None) -> Path | None:
    if extra_pkl_dir:
        cand = extra_pkl_dir / pkl_name
        if cand.is_file():
            return cand
        hits = list(extra_pkl_dir.rglob(pkl_name))
        if hits:
            return hits[0]
    default_cand = CONTEXTUAL_LOCAL_MAP.get(pkl_name)
    if default_cand and default_cand.is_file():
        return default_cand
    return None


def read_throughput(run_dir: Path) -> float | None:
    tp_path = run_dir / "valid_throughput.json"
    if not tp_path.is_file():
        return None
    data = json.loads(tp_path.read_text(encoding="utf-8"))
    return data.get("sentences_per_second_median")


def evaluate_pyramid_test(run_dir: Path, spec: dict, device: str,
                          extra_pkl_dir: Path | None) -> dict:
    import torch
    from models import BiPyramidNestNER, Config, PyramidNestNER

    ckpt_prefix = run_dir / "best_valid"
    cfg_raw = json.loads(ckpt_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    if cfg_raw.get("genia_protocol") != "cleaned":
        raise ValueError(f"{spec['run_id']}: expected genia_protocol='cleaned', got {cfg_raw.get('genia_protocol')}")
    if cfg_raw.get("dataset_hashes") != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"{spec['run_id']}: checkpoint dataset_hashes mismatch")

    state = torch.load(str(ckpt_prefix) + ".pt", map_location="cpu", weights_only=True)
    model_cls = BiPyramidNestNER if "split_layer.conv.weight" in state else PyramidNestNER

    cfg = dict(cfg_raw)
    cfg["device"] = device
    if spec.get("pkl"):
        pkl_path = resolve_pkl(spec["pkl"], extra_pkl_dir)
        if pkl_path is None:
            raise FileNotFoundError(f"{spec['run_id']}: missing contextual file {spec['pkl']}")
        cfg["lm_emb_path"] = str(pkl_path)

    model = model_cls(Config(**cfg))
    model.load_ckpt(str(ckpt_prefix))
    model.eval()

    trainer_cls = model.get_default_trainer_class()
    trainer = trainer_cls(
        model=model,
        train_path=str(DATA_DIR / "train.GENIA.json"),
        valid_path=str(DATA_DIR / "valid.GENIA.json"),
        test_path=str(DATA_DIR / "test.GENIA.json"),
        batch_size=64,
        tag_form=model.config.tag_form,
        num_workers=0,
        max_depth=model.config.max_depth,
        final_evaluation_mode=True,
    )
    res = trainer.evaluate_model(test_type="test")
    return {
        "model_class": model_cls.__name__,
        "L": model.config.max_depth + 1,
        "precision": float(res["precision"]),
        "recall": float(res["recall"]),
        "f1": float(res["f1"]),
    }


def evaluate_b0_test(run_dir: Path, device: str) -> dict:
    from baselines.ju2018.train import final_evaluate

    res = final_evaluate(run_dir / "best_valid.pt", data_dir=DATA_DIR, batch_size=10, device=device)
    return {
        "model_class": "JuLayeredBiLSTMCRF",
        "L": None,
        "precision": float(res["precision"]),
        "recall": float(res["recall"]),
        "f1": float(res["f1"]),
    }


def write_summary_markdown(rows: list[dict], out_path: Path) -> None:
    lines = [
        "# Final Locked GENIA TEST Results (`protocol_clean_v1`)",
        "",
        f"- Generated: `{dt.datetime.now().astimezone().isoformat(timespec='seconds')}`",
        f"- Locked `test.GENIA.json` SHA-256: `{EXPECTED_SPLIT_SHA256['test']}`",
        "",
        "## 1. Per-Run TEST Exact-Match Micro Scores",
        "",
        "| Run ID | Group | Family | Model | L | Precision (%) | Recall (%) | F1 (%) | T4 Throughput (sent/s) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        tp = f"{r['valid_throughput_sent_s']:.2f}" if r.get("valid_throughput_sent_s") is not None else "—"
        L_str = str(r["L"]) if r["L"] is not None else "—"
        lines.append(
            f"| `{r['run_id']}` | {r['group']} | `{r['family']}` | `{r['model_class']}` | {L_str} | "
            f"{r['precision']*100:.2f} | {r['recall']*100:.2f} | **{r['f1']*100:.2f}** | {tp} |"
        )

    # Grouped mean +/- std table
    by_family: dict[str, list[dict]] = {}
    for r in rows:
        by_family.setdefault(r["family"], []).append(r)

    lines.extend([
        "",
        "## 2. Grouped Mean ± Std Summary (Ready for LaTeX / Thesis Tables)",
        "",
        "| Family | Group | N | Test P (%) | Test R (%) | Test F1 Mean ± Std (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for fam, items in by_family.items():
        n = len(items)
        f1s = [x["f1"] * 100.0 for x in items]
        ps = [x["precision"] * 100.0 for x in items]
        rs = [x["recall"] * 100.0 for x in items]
        if n > 1:
            f1_str = f"**{statistics.mean(f1s):.2f} ± {statistics.stdev(f1s):.2f}**"
        else:
            f1_str = f"**{f1s[0]:.2f}**"
        lines.append(
            f"| `{fam}` | {items[0]['group']} | {n} | {statistics.mean(ps):.2f} | "
            f"{statistics.mean(rs):.2f} | {f1_str} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Locked one-shot final TEST evaluator.")
    parser.add_argument("--confirm-final-test", action="store_true",
                        help="REQUIRED to unlock and evaluate test.GENIA.json once.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Allow evaluating a subset when fewer than all 40 checkpoints are ready.")
    parser.add_argument("--device", default="cpu", help="Torch device (e.g. cpu or cuda:0).")
    parser.add_argument("--pkl-dir", type=Path, help="Optional directory containing H1.pkl..H5.pkl.")
    parser.add_argument("--runs", nargs="*", help="Optional subset of run_ids.")
    args = parser.parse_args()

    selected = [s for s in RUN_SPECS if not args.runs or s["run_id"] in set(args.runs)]

    # Phase 1: Safe pre-flight inventory (NEVER opens test.GENIA.json)
    ready_specs = []
    missing_specs = []
    for spec in selected:
        run_dir = CHECKPOINTS_ROOT / spec["run_id"]
        ok, missing = check_run_dir(run_dir, spec["kind"])
        if ok and spec.get("pkl"):
            if resolve_pkl(spec["pkl"], args.pkl_dir) is None:
                ok = False
                missing.append(f"missing {spec['pkl']}")
        if ok:
            ready_specs.append(spec)
        else:
            missing_specs.append((spec["run_id"], missing))

    print(f"DRY-RUN / PRE-FLIGHT CHECK: {len(ready_specs)}/{len(selected)} runs ready.")
    if missing_specs:
        print("Missing / incomplete runs:")
        for rid, miss in missing_specs[:15]:
            print(f"  - {rid}: {', '.join(miss)}")
        if len(missing_specs) > 15:
            print(f"  ... and {len(missing_specs) - 15} more.")

    if not args.confirm_final_test:
        print("\n[LOCKED] --confirm-final-test not set. test.GENIA.json was NOT opened or scored.")
        return 0

    if missing_specs and not args.allow_partial:
        print("\n[REFUSED] Incomplete checkpoint inventory. Wait until all runs finish or pass --allow-partial.")
        return 2

    # Phase 2: Unlocked one-shot TEST evaluation
    for split, expected in EXPECTED_SPLIT_SHA256.items():
        actual = sha256_file(DATA_DIR / f"{split}.GENIA.json")
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {split}.GENIA.json: {actual} != {expected}")

    sys.path.insert(0, str(PYRAMID_ROOT))
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_ROOT / "final_test_results_v1.json"
    csv_path = RESULTS_ROOT / "final_test_results_v1.csv"
    md_path = RESULTS_ROOT / "final_test_summary_tables.md"

    existing_by_id: dict[str, dict] = {}
    if json_path.is_file():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            existing_by_id[r["run_id"]] = r

    t0 = time.perf_counter()

    def flush_outputs() -> None:
        ordered = [existing_by_id[s["run_id"]] for s in RUN_SPECS if s["run_id"] in existing_by_id]
        payload = {
            "protocol": "protocol_clean_v1",
            "evaluated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "device": args.device,
            "dataset_sha256": EXPECTED_SPLIT_SHA256,
            "total_runs_evaluated": len(ordered),
            "total_seconds": round(time.perf_counter() - t0, 2),
            "results": ordered,
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if ordered:
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(ordered[0].keys()))
                writer.writeheader()
                writer.writerows(ordered)
            write_summary_markdown(ordered, md_path)

    for spec in ready_specs:
        rid = spec["run_id"]
        if rid in existing_by_id:
            print(f"[SKIP] {rid} already evaluated (F1={existing_by_id[rid]['f1']*100:.2f}%)", flush=True)
            continue
        run_dir = CHECKPOINTS_ROOT / rid
        print(f"[FINAL TEST] Evaluating {rid} on {args.device} ...", flush=True)
        t_run = time.perf_counter()
        metrics = (
            evaluate_b0_test(run_dir, args.device)
            if spec["kind"] == "b0"
            else evaluate_pyramid_test(run_dir, spec, args.device, args.pkl_dir)
        )
        row = {
            "run_id": rid,
            "group": spec["group"],
            "family": spec["family"],
            "model_class": metrics["model_class"],
            "L": metrics["L"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "valid_throughput_sent_s": read_throughput(run_dir),
            "checkpoint_sha256": sha256_file(run_dir / "best_valid.pt"),
            "eval_seconds": round(time.perf_counter() - t_run, 2),
        }
        existing_by_id[rid] = row
        flush_outputs()
        print(
            f"  -> P={row['precision']*100:.2f}%  R={row['recall']*100:.2f}%  "
            f"F1={row['f1']*100:.2f}% ({row['eval_seconds']}s)",
            flush=True,
        )

    flush_outputs()
    print(f"\n[DONE] Saved final TEST results ({len(existing_by_id)} runs) to:\n  - {json_path}\n  - {csv_path}\n  - {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
