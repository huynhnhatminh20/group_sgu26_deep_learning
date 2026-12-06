"""Training and final-only evaluation for the Ju PyTorch port."""

import argparse
import json
from pathlib import Path
import random
import os
import time

import numpy as np
import torch

from .data import BIO_SHA256, Vocab, file_sha256, load_biowordvec, load_rows
from .evaluate import evaluate_model
from .model import JuLayeredBiLSTMCRF, ModelConfig
from runs.wandb_tracking import log_epoch, tracking_run, set_stop_reason, set_run_metadata
from runs.checkpointing import load_last, save_last, write_json_atomic


REFERENCE_COMMIT = "403ddf669824be22464e432791e5242d5d049c2f"
PROTOCOL = "protocol_clean_v1"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "datasets" / PROTOCOL


def make_model(vocab, config):
    return JuLayeredBiLSTMCRF(len(vocab.word_to_id), len(vocab.char_to_id),
                              vocab.id_to_tag, vocab.max_layers, config)


def save_checkpoint(path, model, vocab, config, hashes, epoch, valid_metrics):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save({
        "protocol": PROTOCOL,
        "reference_commit": REFERENCE_COMMIT,
        "model_state": model.state_dict(),
        "vocab": vocab.to_dict(),
        "config": vars(config),
        "dataset_sha256": hashes,
        "epoch": epoch,
        "valid_metrics": valid_metrics,
        "word_weights_frozen": not model.word_embedding.weight.requires_grad,
    }, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, data_dir=DEFAULT_DATA, verify_test=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["protocol"] != PROTOCOL or state["reference_commit"] != REFERENCE_COMMIT:
        raise ValueError("Checkpoint protocol/reference mismatch")
    for split, expected in state["dataset_sha256"].items():
        if split == "test" and not verify_test:
            continue
        actual = file_sha256(Path(data_dir) / f"{split}.GENIA.json")
        if actual != expected:
            raise ValueError(f"Checkpoint {split} data SHA-256 mismatch")
    vocab = Vocab.from_dict(state["vocab"])
    config = ModelConfig(**state["config"])
    model = make_model(vocab, config)
    model.load_state_dict(state["model_state"])
    model.word_embedding.weight.requires_grad_(False)
    if not state["word_weights_frozen"]:
        raise ValueError("Checkpoint does not contain frozen word weights")
    return model, vocab, state


def train(data_dir, embeddings, output, epochs=20, batch_size=10, seed=0,
          config=None, learning_rate=0.0001, grad_clip=5.0, weight_decay=0.0001,
          device="cpu", resume_from=None):
    """Read TRAIN and VALID only; choose checkpoint by VALID exact-match F1."""
    started = time.perf_counter()
    data_dir = Path(data_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_path = data_dir / "train.GENIA.json"
    valid_path = data_dir / "valid.GENIA.json"
    train_rows = load_rows(train_path)
    valid_rows = load_rows(valid_path)
    vocab = Vocab.fit(train_rows)
    singleton_rng = random.Random(seed)
    train_data = [vocab.encode(row, train=True, rng=singleton_rng) for row in train_rows]
    valid_data = [vocab.encode(row) for row in valid_rows]
    model_config = config or ModelConfig()
    model = make_model(vocab, model_config)
    embedding_stats = load_biowordvec(model, vocab, embeddings, BIO_SHA256)
    model.to(device)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=learning_rate, weight_decay=weight_decay)
    from runs.network_debug import enabled, NetworkMonitor
    monitor = (NetworkMonitor(model, optimizer, output / 'network_debug.jsonl')
               if enabled() else None)
    hashes = {"train": file_sha256(train_path), "valid": file_sha256(valid_path)}
    manifest = json.loads((data_dir / "build_manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("GENIA build manifest protocol mismatch")
    for split in ("train", "valid"):
        if manifest["outputs"][f"datasets/{PROTOCOL}/{split}.GENIA.json"] != hashes[split]:
            raise ValueError(f"GENIA {split} manifest SHA-256 mismatch")
    # Read the TEST digest from the locked manifest, not the TEST JSON itself.
    hashes["test"] = manifest["outputs"][f"datasets/{PROTOCOL}/test.GENIA.json"]
    history = []
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    resume_config = {"protocol": PROTOCOL, "reference_commit": REFERENCE_COMMIT,
                     "git_sha": os.getenv("GIT_COMMIT_SHA", "UNVERIFIED"),
                     "model": vars(model_config), "seed": seed, "batch_size": batch_size,
                     "learning_rate": learning_rate, "grad_clip": grad_clip,
                     "weight_decay": weight_decay, "epochs": epochs}
    resume_hashes = {**hashes, "biowordvec": BIO_SHA256}
    first_epoch = 1
    if resume_from is not None:
        state = load_last(resume_from, model, optimizer, resume_config, resume_hashes)
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))["history"]
        history = history[:state["epoch"]]
        if len(history) != state["epoch"]:
            raise ValueError("Resume history is shorter than the checkpoint epoch")
        best_f1, best_epoch, stale_epochs = (state[key] for key in
                                             ("best_f1", "best_epoch", "stale_epochs"))
        first_epoch = state["epoch"] + 1
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        order = list(range(len(train_data)))
        random.shuffle(order)
        total_loss = 0.0
        batches = 0
        for offset in range(0, len(order), batch_size):
            batch = [train_data[i] for i in order[offset:offset + batch_size]]
            optimizer.zero_grad()
            if monitor is not None:
                monitor.start()
            loss = model(batch)["loss"]
            loss.backward()
            if monitor is not None:
                monitor.capture_preclip()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if monitor is not None:
                monitor.finish(loss, clip_limit=grad_clip)
            total_loss += float(loss.detach())
            batches += 1
        valid = evaluate_model(model, valid_data, batch_size)
        row = {"epoch": epoch, "train_loss_mean_batch": total_loss / batches,
               "valid": valid}
        history.append(row)
        if valid["f1"] > best_f1:
            best_f1 = valid["f1"]
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(output / "best_valid.pt", model, vocab, model_config,
                            hashes, epoch, valid)
        else:
            stale_epochs += 1
        write_json_atomic(output / "history.json",
                          {"history": history, "biowordvec": embedding_stats})
        print(json.dumps(row), flush=True)
        log_epoch(epoch, row["train_loss_mean_batch"], valid)
        save_last(output / "last_resume.pt", model, optimizer, epoch,
                  best_f1, best_epoch, stale_epochs, resume_config, resume_hashes,
                  step=epoch * batches)
        # src/early_stopping_trigger.py, eps=0, patience=5: stop only when
        # five consecutive recent VALID scores are monotonically non-increasing.
        if len(history) > 5:
            recent = [item["valid"]["f1"] for item in history[-5:]]
            if recent == sorted(recent, reverse=True):
                break
    set_stop_reason("MAX_EPOCH_REACHED" if len(history) == epochs else "EARLY_STOP")
    set_run_metadata({"runtime_seconds": time.perf_counter() - started,
                      "peak_allocated_gpu_mib": (torch.cuda.max_memory_allocated(device) / 1048576
                                                 if str(device).startswith("cuda") else None),
                      "best_checkpoint": str(output / "best_valid.pt"),
                      "last_resume_checkpoint": str(output / "last_resume.pt")})
    write_json_atomic(output / "history.json",
                      {"history": history, "biowordvec": embedding_stats})
    if monitor is not None:
        monitor.close()
    return history


def final_evaluate(checkpoint, data_dir=DEFAULT_DATA, batch_size=10, device="cpu"):
    """Only this entry point reads TEST and scores its entities."""
    model, vocab, _ = load_checkpoint(checkpoint, data_dir, verify_test=True)
    model.to(device)
    test_rows = load_rows(Path(data_dir) / "test.GENIA.json")
    encoded = [vocab.encode(row) for row in test_rows]
    return evaluate_model(model, encoded, batch_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--final-eval-only", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if args.final_eval_only:
        if args.checkpoint is None:
            parser.error("--final-eval-only requires --checkpoint")
        print(json.dumps(final_evaluate(args.checkpoint, args.data_dir, args.batch_size,
                                        args.device), indent=2))
    else:
        if args.embeddings is None or args.output is None:
            parser.error("training requires --embeddings and --output")
        config = {"experiment_id": f"B0_seed{args.seed}", "seed": args.seed,
                  "model": "JuLayeredBiLSTMCRF", "protocol": PROTOCOL,
                  "reference_commit": REFERENCE_COMMIT,
                  "git_sha": os.getenv("GIT_COMMIT_SHA", "UNVERIFIED"),
                  "epochs_max": args.epochs, "batch_size": args.batch_size,
                  "learning_rate": 0.0001, "word_embeddings_frozen": True,
                  "biowordvec_sha256": BIO_SHA256,
                  "dataset_sha256": {split: file_sha256(args.data_dir / f"{split}.GENIA.json")
                                     for split in ("train", "valid")}}
        with tracking_run(args.output, config["experiment_id"], config):
            print(json.dumps(train(args.data_dir, args.embeddings, args.output,
                                   args.epochs, args.batch_size, args.seed,
                                   device=args.device, resume_from=args.resume_from), indent=2))


if __name__ == "__main__":
    main()
