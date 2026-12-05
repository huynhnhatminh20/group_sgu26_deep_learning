"""CPU-only, one-TRAIN-sentence diagnostic; never touches official run outputs."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from runs.network_debug import NetworkMonitor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/protocol_clean_v1"
BIO = ROOT.parent / "BioWordVec/bio_embedding_extrinsic"
OUTPUT = ROOT / "excel/debug_diagnostics"


def nested(row):
    spans = [tuple(entity["span"]) for entity in row["entities"]]
    return any(a != b and a[0] <= b[0] and b[1] <= a[1]
               for a in spans for b in spans)


def select_row(rows):
    return next((i, row) for i, row in enumerate(rows)
                if len(row["tokens"]) <= 15 and nested(row))


def pyramid(kind, row, index, steps):
    from data.pyramid_nest_ner_data import PyramidNestNERTrainer
    from models import Config
    from models.pyramid_nest_ner import PyramidNestNER, BiPyramidNestNER

    cls = PyramidNestNER if kind == "Basic" else BiPyramidNestNER
    config = Config(token_emb_dim=200, char_emb_dim=60, hidden_dim=200,
                    max_depth=15, vocab_size=20000, vocab_file=None,
                    tag_vocab_size=100, tag_form="iob2", cased=True,
                    device="cpu", dropout=0.4, optimizer="sgd", lr=0.01,
                    char_encoder="lstm", freeze_wv=True,
                    genia_protocol="cleaned", ablation="none")
    model = cls(config)
    trainer = PyramidNestNERTrainer(
        train_path=str(DATA / "train.GENIA.json"),
        valid_path=str(DATA / "valid.GENIA.json"),
        test_path=str(DATA / "test.GENIA.json"),
        model=model, batch_size=64, shuffle=False, num_workers=0,
        tag_form="iob2", max_depth=15)
    model.token_embedding.load_biowordvec(BIO)
    assert not model.token_embedding.token_embedding.weight.requires_grad
    gold = {(e["entity_type"], *e["span"]) for e in row["entities"]}
    monitor = NetworkMonitor(model, model.optimizer,
                             OUTPUT / f"{kind}_{steps}_network.jsonl", every=5)
    model._network_debug = monitor
    losses = []
    for step in range(1, steps + 1):
        batch = trainer.train.collate_fn([row])
        loss = model.train_step(batch)["loss"]
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        prediction = model.predict_step(trainer.train.collate_fn([row]))["pred_set"][0]
    monitor.close()
    model._network_debug = None
    return {"model": kind, "steps": steps, "losses": losses,
            "gold": sorted(map(list, gold)), "predictions": sorted(map(list, prediction)),
            "exact_memorized": prediction == gold,
            "loss_decreased": losses[-1] < losses[0],
            "train_row_index": index, "tokens": row["tokens"]}


def ju(row, index, steps):
    from baselines.ju2018.data import BIO_SHA256, Vocab, load_biowordvec, load_rows
    from baselines.ju2018.train import make_model
    from baselines.ju2018.model import ModelConfig

    train_rows = load_rows(DATA / "train.GENIA.json")
    vocab = Vocab.fit(train_rows)
    model = make_model(vocab, ModelConfig(word_dim=200, char_dim=25, dropout=0.5))
    load_biowordvec(model, vocab, BIO, BIO_SHA256)
    assert not model.word_embedding.weight.requires_grad
    encoded = vocab.encode(row)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=0.0001, weight_decay=0.0001)
    monitor = NetworkMonitor(model, optimizer, OUTPUT / f"B0_{steps}_network.jsonl", every=5)
    losses = []
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad()
        monitor.start()
        loss = model([encoded])["loss"]
        loss.backward()
        monitor.capture_preclip()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        monitor.finish(loss, clip_limit=5.0)
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        prediction = model([encoded], compute_loss=False)["entities"][0]
    gold = encoded["gold"]
    monitor.close()
    return {"model": "B0", "steps": steps, "losses": losses,
            "gold": sorted(map(list, gold)), "predictions": sorted(map(list, prediction)),
            "exact_memorized": set(prediction) == set(gold),
            "loss_decreased": losses[-1] < losses[0],
            "train_row_index": index, "tokens": row["tokens"]}


def canonical(entities, ju_format=False):
    """Use (start, exclusive end, type) for exact entity comparison."""
    if ju_format:
        return {tuple(entity) for entity in entities}
    return {(start, end, entity_type) for entity_type, start, end in entities}


def two_sentence_diagnostic(kind, rows, selected, max_steps):
    """Isolated CPU diagnostic with the locked optimizer and two TRAIN rows."""
    from baselines.ju2018.data import (BIO_SHA256, Vocab, decode_bio,
                                       gold_entities, layer_gold, load_biowordvec)
    from baselines.ju2018.model import ModelConfig
    from baselines.ju2018.train import make_model
    from data.pyramid_nest_ner_data import PyramidNestNERTrainer
    from models import Config
    from models.pyramid_nest_ner import PyramidNestNER, BiPyramidNestNER
    from utils.data import tag2span

    chosen = [rows[index] for index in selected]
    gold = [gold_entities(row) for row in chosen]
    for row, expected in zip(chosen, gold):
        recovered = set().union(*(decode_bio(tags) for tags in layer_gold(row)))
        assert recovered == expected, "Ju BIO gold round-trip failed"
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    if kind == "B0":
        vocab = Vocab.fit(rows)
        model = make_model(vocab, ModelConfig(word_dim=200, char_dim=25, dropout=0.5))
        load_biowordvec(model, vocab, BIO, BIO_SHA256)
        rng = random.Random(42)
        train_batch = [vocab.encode(row, train=True, rng=rng) for row in chosen]
        eval_batch = [vocab.encode(row) for row in chosen]
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=0.0001, weight_decay=0.0001)
        frozen = not model.word_embedding.weight.requires_grad
        parameter = model.projection.weight
        word_ids = [item["words"] for item in eval_batch]
        labels = [layer_gold(row) for row in chosen]
    else:
        cls = PyramidNestNER if kind == "Basic" else BiPyramidNestNER
        config = Config(token_emb_dim=200, char_emb_dim=60, hidden_dim=200,
                        max_depth=15, vocab_size=20000, vocab_file=None,
                        tag_vocab_size=100, tag_form="iob2", cased=True,
                        device="cpu", dropout=0.4, optimizer="sgd", lr=0.01,
                        char_encoder="lstm", freeze_wv=True,
                        genia_protocol="cleaned", ablation="none")
        model = cls(config)
        trainer = PyramidNestNERTrainer(
            train_path=str(DATA / "train.GENIA.json"),
            # This diagnostic only uses TRAIN; the trainer requires these
            # arguments but neither validation nor final evaluation is run.
            valid_path=str(DATA / "train.GENIA.json"),
            test_path=str(DATA / "train.GENIA.json"),
            model=model, batch_size=64, shuffle=False, num_workers=0,
            tag_form="iob2", max_depth=15)
        model.token_embedding.load_biowordvec(BIO)
        optimizer = model.optimizer
        frozen = not model.token_embedding.token_embedding.weight.requires_grad
        parameter = model.logits_layer.weight
        batch = trainer.train.collate_fn(chosen)
        word_matrix = batch["_tokens"][1]
        word_ids = [word_matrix[i, :len(row["tokens"])].tolist()
                    for i, row in enumerate(chosen)]
        assert [word_matrix[i].ne(0).sum().item() for i in range(len(chosen))] == [
            len(row["tokens"]) for row in chosen], "Pyramid padding mask mismatch"
        labels = batch["labels"]
        for row, tiers, expected in zip(chosen, labels, gold):
            recovered = set()
            for depth, tags in enumerate(tiers):
                spans, types = tag2span(tags, True)
                for (start, end), entity_types in zip(spans, types):
                    for entity_type in entity_types.split("|"):
                        recovered.add((start, end + depth, entity_type))
            assert recovered == expected, "Pyramid layered gold round-trip failed"
        assert all(len(row["tokens"]) <= 16 for row in chosen)
    assert frozen, "BioWordVec is not frozen"
    assert all(len(item) == len(row["tokens"]) for item, row in zip(word_ids, chosen))
    diagnostic_path = OUTPUT / f"{kind}_two_{max_steps}_network.jsonl"
    diagnostic_path.unlink(missing_ok=True)
    monitor = NetworkMonitor(model, optimizer, diagnostic_path, every=10)
    if kind != "B0":
        model._network_debug = monitor
    trace = []
    consecutive_exact = 0
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        before = parameter.detach().clone() if step == 1 else None
        model.train()
        if kind == "B0":
            optimizer.zero_grad()
            monitor.start()
            loss = model(train_batch)["loss"]
            loss.backward()
            monitor.capture_preclip()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            monitor.finish(loss, clip_limit=5.0)
        else:
            loss = model.train_step(trainer.train.collate_fn(chosen))["loss"]
        if step == 1:
            assert not torch.equal(before, parameter.detach()), "Optimizer did not update projection"
        grad_norm = sum(float(p.grad.detach().float().norm()) ** 2
                        for p in model.parameters() if p.grad is not None) ** 0.5
        model.eval()
        with torch.no_grad():
            if kind == "B0":
                eval_loss = float(model(eval_batch)["loss"])
                predictions = [canonical(x, True) for x in
                               model(eval_batch, compute_loss=False)["entities"]]
                outer_tag = None
            else:
                eval_batch = trainer.train.collate_fn(chosen)
                eval_loss = float(model(eval_batch)["loss"])
                decoded = model.predict_step(trainer.train.collate_fn(chosen))
                predictions = [canonical(x) for x in
                               decoded["pred_set"]]
                outer_logits = decoded["logits_list"][4][0, 0]
                outer_gold_id = int(eval_batch["_labels"][4][0, 0])
                outer_pred_id = int(outer_logits.argmax())
                outer_tag = {"gold_id": outer_gold_id, "pred_id": outer_pred_id,
                             "gold_margin": float(outer_logits[outer_gold_id] -
                                                  outer_logits.max())}
        correct = [len(pred & expected) for pred, expected in zip(predictions, gold)]
        exact = all(pred == expected for pred, expected in zip(predictions, gold))
        trace.append({"step": step, "loss": float(loss.detach()),
                      "eval_loss": eval_loss, "outer_span_tag": outer_tag,
                      "gradient_norm_postclip": grad_norm,
                      "correct_spans": correct,
                      "predictions": [sorted(map(list, pred)) for pred in predictions],
                      "exact": exact})
        consecutive_exact = consecutive_exact + 1 if exact else 0
        if step >= 30 and consecutive_exact >= 3:
            break
    monitor.close()
    if kind != "B0":
        model._network_debug = None
    return {"model": kind, "train_row_indices": list(selected),
            "tokens": [row["tokens"] for row in chosen],
            "gold": [sorted(map(list, expected)) for expected in gold],
            "word_ids": word_ids, "labels": labels, "frozen_word_embeddings": frozen,
            "max_steps": max_steps, "optimizer_steps": len(trace),
            "stop_rule": "3 consecutive exact eval() predictions after >=30 steps, cap max_steps",
            "status": "PASS" if consecutive_exact >= 3 else "FAIL",
            "runtime_seconds": time.perf_counter() - t0,
            "trace": trace, "network_log": str(diagnostic_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--two-sentence", action="store_true")
    parser.add_argument("--model", choices=("B0", "Basic", "Full"))
    args = parser.parse_args()
    if not 1 <= args.steps <= (600 if args.two_sentence else 100):
        parser.error("Debug budget exceeds the diagnostic cap")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.two_sentence:
        rows = json.loads((DATA / "train.GENIA.json").read_text(encoding="utf-8"))
        selected = (42, 67)
        assert all(len(rows[i]["tokens"]) <= 15 and nested(rows[i]) for i in selected)
        kinds = (args.model,) if args.model else ("B0", "Basic", "Full")
        results = [two_sentence_diagnostic(kind, rows, selected, args.steps)
                   for kind in kinds]
        suffix = f"_{args.model}" if args.model else ""
        path = OUTPUT / f"small_overfit_two_{args.steps}{suffix}.json"
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps([{"model": item["model"], "status": item["status"],
                           "steps": item["optimizer_steps"],
                           "initial_loss": item["trace"][0]["loss"],
                           "final_loss": item["trace"][-1]["loss"],
                           "correct_spans": item["trace"][-1]["correct_spans"],
                           "runtime_seconds": item["runtime_seconds"]}
                          for item in results], indent=2))
        return
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rows = json.loads((DATA / "train.GENIA.json").read_text(encoding="utf-8"))
    index, row = select_row(rows)
    results = [ju(row, index, args.steps)]
    for kind in ("Basic", "Full"):
        results.append(pyramid(kind, row, index, args.steps))
    path = OUTPUT / f"small_overfit_{args.steps}.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"model": r["model"], "steps": r["steps"],
                       "initial_loss": r["losses"][0], "final_loss": r["losses"][-1],
                       "loss_decreased": r["loss_decreased"],
                       "exact_memorized": r["exact_memorized"],
                       "predicted": len(r["predictions"]), "gold": len(r["gold"])}
                      for r in results], indent=2))


if __name__ == "__main__":
    main()
