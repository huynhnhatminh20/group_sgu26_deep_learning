"""Build the offline experiment workbook from locked manifests and real artifacts.

Usage: python excel/update_workbook.py [--output excel/GENIA_Experiments.xlsx]
This script is never imported by training and never contacts W&B or Kaggle.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
FINAL_PACKAGE = "pyramid_full_v1_3435844c649b.zip"
FINAL_PACKAGE_SHA256 = "a3fcb2ed6f8aa195aadfcb9d4b7390fe2e075ec95b40c2f66ee7679f1c9f1e0f"
sys.path.insert(0, str(ROOT))
from runs.full_matrix import rows, BIO_SHA256


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def source_paths(root):
    external = root.parent / "Pyramid_Kaggle_Pilot_V1_Upload"
    return {
        "B0_seed42": (external / "b0_full_output/b0_full_seed42/history.json",
                      external / "b0_full_output/b0_full_seed42/result.json"),
        "R0_seed42": (external / "pyramid_full_output/pilot_runs/basic_full_seed42/best_valid.history.json",
                      None),
    }


def architecture_rows():
    """Descriptions tied to existing code paths; no experimental metrics."""
    return [
        ("B0", "Flow", "TRAIN tokens -> word+character embeddings -> repeated BiLSTM+CRF -> entity merge -> nested spans", "baselines/ju2018/model.py", "B0 seeds 42/43/44", "Source-guided PyTorch port; CRF Viterbi and layer stopping"),
        ("B0", "Input", "Train-only word/character/tag vocabulary; frozen BioWordVec 200d; character BiLSTM", "baselines/ju2018/data.py", "B0", "BIO tiers are inside-first; repeated gold occurrences are set-deduplicated for evaluation"),
        ("B0", "Layers and loss", "BiLSTM -> projection -> linear-chain CRF -> mean-merged entity states -> next layer", "baselines/ju2018/model.py", "B0", "Sum of CRF losses; stop when no entity is predicted"),
        ("Basic", "Flow", "TRAIN tokens -> word+character (+optional LM) embeddings -> BiLSTM -> upward pyramid -> shared decoder -> nested spans", "models/pyramid_nest_ner.py", "R0, O1/O2/O3, H1-H5, A1-A5, T1/T2", "Depth L controls represented span lengths"),
        ("Basic", "Input", "Train-only vocabulary, frozen BioWordVec 200d; optional author contextual features", "layers/encodings/embeddings.py", "R0/O/H/A/T", "GENIA protocol_clean_v1 TRAIN/VALID"),
        ("Basic", "Upward pyramid", "Adjacent states -> linear combine -> layer norm -> shared decoder -> tag logits", "models/pyramid_nest_ner.py", "R0/O/H/A/T", "Masked token cross-entropy across available layers; exact typed span decoding"),
        ("Full", "Flow", "Basic upward pyramid -> inverse downward pyramid -> concatenate both directions -> tag logits -> nested spans", "models/pyramid_nest_ner.py", "R1 seeds 42/43/44, H6", "BiPyramidNestNER uses NGramEncoding split layer"),
        ("H1-H6", "Contextual input", "Author generator pickle -> token-aligned LM features -> Pyramid embedding path", "runs/gen_*_emb.py; runs/validate_contextual_v1.py", "H1-H6", "BioBERT, ALBERT, Flair; H6 reuses H3 artifact; H6 uses Full"),
        ("O1-O3", "Depth variants", "Basic upward pyramid with L=4, 8, 32 versus R0 L=16", "runs/full_matrix.py", "O1-O3", "No new model implementation"),
        ("A1-A5", "Ablations", "Basic with no_char, no_layernorm, independent_decoder, mean_pool, max_pool", "models/pyramid_nest_ner.py; runs/full_matrix.py", "A1-A5", "Variants are selected by explicit configuration; default Basic stays unchanged"),
        ("T1-T2", "Learning rate", "Basic L=16 with LR=0.005 or LR=0.02", "runs/full_matrix.py", "T1-T2", "Only learning rate differs from R0"),
        ("All", "Training and evaluation", "TRAIN optimizer steps -> VALID exact entity micro F1 -> best checkpoint; TEST reserved for final evaluation", "baselines/ju2018/train.py; data/base.py", "31 runs", "B0 and Pyramid retain distinct locked stopping rules"),
    ]


def build(output, root=ROOT):
    output = Path(output)
    dataset = read(root / "datasets/protocol_clean_v1/build_manifest.json")
    hashes = dataset["outputs"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                            capture_output=True, text=True, check=True).stdout.strip()
    wb = Workbook()
    run_sheet = wb.active
    run_sheet.title = "Runs_31"
    history_sheet = wb.create_sheet("Training_History")
    debug_sheet = wb.create_sheet("Network_Debug")
    ablation_sheet = wb.create_sheet("Ablation_Results")
    summary_sheet = wb.create_sheet("Summary")
    provenance_sheet = wb.create_sheet("Provenance")
    log_sheet = wb.create_sheet("Run_Log")
    architecture_sheet = wb.create_sheet("Architecture")
    run_sheet.append(["Run", "ID", "Seed", "Model", "L", "Ablation", "Status",
                      "Checkpoint reference", "History reference", "Result reference", "Preflight evidence",
                      "Kaggle preflight status", "Final source SHA-256", "Kaggle notebook", "Contextual dataset"])
    history_sheet.append(["Run", "Epoch", "TRAIN loss mean/batch", "VALID precision",
                          "VALID recall", "VALID F1", "Learning rate", "History source"])
    debug_sheet.append(["Run", "Step", "Loss", "Global grad preclip", "Global grad postclip",
                        "Clip limit", "Clipped", "Learning rates", "Gradient norms by group",
                        "Weight norms by group", "Activation stats", "Parameter update samples",
                        "Activation nonfinite", "Parameter/grad nonfinite",
                        "Missing trainable gradients", "Expected inactive trainable", "Source",
                        "Gold spans", "Correct spans", "Exact", "Diagnostic status",
                        "Runtime seconds", "Optimizer steps"])
    ablation_sheet.append(["Run", "Ablation", "Status", "Best VALID F1", "Best epoch"])
    summary_sheet.append(["Run", "Status", "Best VALID F1", "Best epoch", "Epochs observed",
                          "Stopping reason", "First TRAIN loss", "Last TRAIN loss", "Last VALID F1"])
    provenance_sheet.append(["Run", "Current repository HEAD", "Architecture source commit", "Protocol",
                             "TRAIN SHA-256", "VALID SHA-256", "TEST SHA-256",
                             "BioWordVec SHA-256", "Contextual SHA-256", "Model", "Config"])
    log_sheet.append(["Run", "Outcome", "Raw status", "State file updated UTC",
                      "Reported runtime seconds", "Error", "Traceback", "W&B run ID",
                      "Checkpoint", "Stop reason", "Evidence source"])
    architecture_sheet.append(["Family", "Stage", "Data flow / component", "Implementation",
                               "Runs", "Notes"])
    for row in architecture_rows():
        architecture_sheet.append(row)
    artifacts = source_paths(root)
    for run in rows():
        key = f"{run['id']}_seed{run['seed']}"
        history_path, result_path = artifacts.get(key, (None, None))
        if history_path is None:
            directory = root / run["output_dir"]
            history_path = (directory / "history.json" if run["id"] == "B0"
                            else directory / "best_valid.history.json")
            result_path = directory / "result.json"
        history_raw = read(history_path) if history_path else None
        result = read(result_path) if result_path else None
        history = (history_raw.get("history") if isinstance(history_raw, dict)
                   else history_raw) or []
        local_checkpoint = history_path.with_name("best_valid.pt") if history_path else None
        checkpoint = (result.get("checkpoint") if result and result.get("checkpoint") else
                      str(local_checkpoint) if local_checkpoint and local_checkpoint.is_file() else None)
        preflight = read(root / "excel/kaggle_preflight_evidence.json") or {}
        evidence = preflight.get(key, {})
        verified = (evidence.get("status") == "PASS" and
                    evidence.get("source_sha256") == FINAL_PACKAGE_SHA256)
        status = "COMPLETED" if history and checkpoint else "READY" if verified else "BLOCKED"
        tracking = read(root / run["output_dir"] / "tracking_state.json")
        reference = tracking.get("wandb_run_id") if tracking else None
        state_path = root / run["output_dir"] / "tracking_state.json"
        if tracking or (history and checkpoint):
            raw_status = tracking.get("status") if tracking else (
                result.get("stop_reason") if result else
                "EARLY_STOP" if key == "R0_seed42" else "COMPLETED")
            outcome = ("SUCCESS" if raw_status in
                       ("COMPLETED", "EARLY_STOPPED", "EARLY_STOP", "MAX_EPOCH_REACHED")
                       else raw_status)
            updated = (datetime.fromtimestamp(state_path.stat().st_mtime, timezone.utc).isoformat()
                       if state_path.is_file() else None)
            local_ckpt = history_path.with_name("best_valid.pt") if history_path else None
            log_sheet.append([key, outcome, raw_status, updated,
                              result.get("runtime_seconds") if result else None,
                              tracking.get("failure_reason") if tracking else None,
                              tracking.get("traceback") if tracking else None,
                              reference,
                              str(local_ckpt) if local_ckpt and local_ckpt.is_file() else checkpoint,
                              tracking.get("stop_reason") if tracking else
                              result.get("stop_reason") if result else
                              "EARLY_STOP" if key == "R0_seed42" else None,
                              str(state_path) if tracking else str(result_path or history_path)])
        run_sheet.append([key, run["id"], run["seed"], run["model"], run["L"],
                          run["ablation"], status, checkpoint,
                          str(history_path) if history else None,
                          str(result_path) if result else reference,
                          evidence.get("evidence"), evidence.get("status", "UNVERIFIED"),
                          FINAL_PACKAGE_SHA256 if verified else None, evidence.get("notebook"),
                          evidence.get("contextual_dataset")])
        for row in history:
            valid = row.get("valid", {})
            history_sheet.append([key, row.get("epoch"), row.get("train_loss_mean_batch"),
                                  valid.get("precision"), valid.get("recall"), valid.get("f1"),
                                  run["lr"] if run["id"] == "B0" else None,
                                  str(history_path)])
        best = max(history, key=lambda item: item.get("valid", {}).get("f1", -1)) if history else None
        stop_reason = result.get("stop_reason") if result else None
        if key == "R0_seed42" and history_path:
            training_log = history_path.with_name("train.log")
            if training_log.is_file() and "early stopping at epoch" in training_log.read_text(encoding="utf-8", errors="replace"):
                stop_reason = "EARLY_STOP"
        summary_sheet.append([key, status, best["valid"]["f1"] if best else None,
                              best["epoch"] if best else None, len(history) if history else None,
                              stop_reason,
                              history[0].get("train_loss_mean_batch") if history else None,
                              history[-1].get("train_loss_mean_batch") if history else None,
                              history[-1].get("valid", {}).get("f1") if history else None])
        if run["id"].startswith("A"):
            ablation_sheet.append([key, run["ablation"], status,
                                   best["valid"]["f1"] if best else None,
                                   best["epoch"] if best else None])
        contextual = None
        if run["lm_components"]:
            artifact = "H3" if run["id"] == "H6" else run["id"]
            sidecar = read(root.parent / f"Pyramid_Pretrained_V1/contextual/{artifact}.pkl.json")
            contextual = sidecar.get("embedding_sha256") if sidecar else None
        provenance_sheet.append([key, commit, ("403ddf669824be22464e432791e5242d5d049c2f"
                                                 if run["id"] == "B0" else
                                                 "d94ed0e63a6eb2fb79118834a0911628ddda38a3"),
                                 run["protocol"], *(hashes[f"datasets/protocol_clean_v1/{split}.GENIA.json"]
                                                    for split in ("train", "valid", "test")),
                                 BIO_SHA256, contextual, run["model"], json.dumps(run, sort_keys=True)])
        debug_files = [root / run["output_dir"] / "network_debug.jsonl",
                       root / run["output_dir"] / "best_valid.network_debug.jsonl"]
        for debug_file in debug_files:
            if not debug_file.is_file():
                continue
            for line in debug_file.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                debug_sheet.append([key, item.get("step"), item.get("loss"),
                                    item.get("global_gradient_norm_preclip"),
                                    item.get("global_gradient_norm_postclip"), item.get("clip_limit"),
                                    item.get("clipped"), json.dumps(item.get("learning_rates")),
                                    json.dumps(item.get("gradient_norm_by_group")),
                                    json.dumps(item.get("weight_norm_by_group")),
                                    json.dumps(item.get("activations")),
                                    json.dumps(item.get("parameter_samples")),
                                    json.dumps(item.get("activation_nonfinite")),
                                    json.dumps(item.get("nonfinite_parameters_or_gradients")),
                                    json.dumps(item.get("missing_trainable_gradients")),
                                    json.dumps(item.get("expected_inactive_trainable_parameters")),
                                    str(debug_file)])
    for debug_file in sorted((root / "excel/debug_diagnostics").glob("*_network.jsonl")):
        key = "DEBUG_" + debug_file.stem.removesuffix("_network")
        for line in debug_file.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            debug_sheet.append([key, item.get("step"), item.get("loss"),
                                item.get("global_gradient_norm_preclip"),
                                item.get("global_gradient_norm_postclip"), item.get("clip_limit"),
                                item.get("clipped"), json.dumps(item.get("learning_rates")),
                                json.dumps(item.get("gradient_norm_by_group")),
                                json.dumps(item.get("weight_norm_by_group")),
                                json.dumps(item.get("activations")),
                                json.dumps(item.get("parameter_samples")),
                                json.dumps(item.get("activation_nonfinite")),
                                json.dumps(item.get("nonfinite_parameters_or_gradients")),
                                json.dumps(item.get("missing_trainable_gradients")),
                                json.dumps(item.get("expected_inactive_trainable_parameters")),
                                str(debug_file)])
    for result_file in sorted((root / "excel/debug_diagnostics").glob("small_overfit_two_*.json")):
        for result in read(result_file):
            last = result["trace"][-1]
            debug_sheet.append(["DEBUG_TWO_" + result["model"] +
                                f"_cap{result['max_steps']}", last["step"],
                                last["loss"], None, last["gradient_norm_postclip"],
                                None, None, None, None, None, None, None, None,
                                None, None, None, str(result_file),
                                sum(map(len, result["gold"])),
                                sum(last["correct_spans"]), last["exact"],
                                result["status"], result["runtime_seconds"],
                                result["optimizer_steps"]])
    # Plot only observed VALID F1 values from the two historical full runs.
    for key in ("B0_seed42", "R0_seed42"):
        observed = [(r[1], r[5]) for r in history_sheet.iter_rows(min_row=2, values_only=True)
                    if r[0] == key and r[5] is not None]
        if not observed:
            continue
        column = 11 if key.startswith("B0") else 14
        summary_sheet.cell(1, column, "Epoch")
        summary_sheet.cell(1, column + 1, f"{key} VALID F1")
        for index, (epoch, f1) in enumerate(observed, 2):
            summary_sheet.cell(index, column, epoch)
            summary_sheet.cell(index, column + 1, f1)
        chart = LineChart()
        chart.title = f"{key} observed VALID F1"
        chart.y_axis.title = "F1"
        chart.x_axis.title = "Epoch"
        chart.add_data(Reference(summary_sheet, min_col=column + 1, min_row=1,
                                 max_row=len(observed) + 1), titles_from_data=True)
        chart.set_categories(Reference(summary_sheet, min_col=column, min_row=2,
                                       max_row=len(observed) + 1))
        summary_sheet.add_chart(chart, "Q2" if key.startswith("B0") else "Q18")
    for sheet in wb:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
        for column in sheet.columns:
            letter = column[0].column_letter
            sheet.column_dimensions[letter].width = min(52, max(12, max(len(str(c.value or "")) for c in column[:100]) + 2))
    architecture_sheet.column_dimensions["C"].width = 90
    architecture_sheet.column_dimensions["F"].width = 75
    for row in architecture_sheet.iter_rows(min_row=2):
        architecture_sheet.row_dimensions[row[0].row].height = 48
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    log_sheet.column_dimensions["G"].width = 75
    for row in log_sheet.iter_rows(min_row=2):
        log_sheet.row_dimensions[row[0].row].height = 45
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "excel/GENIA_Experiments.xlsx")
    args = parser.parse_args()
    built = build(args.output)
    print(built.relative_to(ROOT) if built.is_relative_to(ROOT) else built.name)
