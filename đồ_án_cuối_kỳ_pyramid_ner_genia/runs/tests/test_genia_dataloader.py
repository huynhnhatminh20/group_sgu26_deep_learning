"""Regression checks for Pyramid's original GENIA collation and indexing."""

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.pyramid_nest_ner_data import PyramidNestNERDataLoader, PyramidNestNERTrainer
from models import Config
from models.pyramid_nest_ner import PyramidNestNER


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


paths = [ROOT / "datasets" / folder / f"{split}.GENIA.json"
         for folder in ("unified", "protocol_clean_v1")
         for split in ("train", "valid", "test")]
before = {str(path): sha256(path) for path in paths}
model = PyramidNestNER(Config(vocab_file=None, maxlen=None, max_depth=31,
                              token_emb_dim=8, char_emb_dim=0, hidden_dim=16,
                              vocab_size=50000, tag_form="iob2", device=torch.device("cpu")))


def has_nested(row):
    spans = [tuple(entity["span"]) for entity in row["entities"]]
    return any(a != b and a[0] <= b[0] and b[1] <= a[1]
               for a in spans for b in spans)


def has_multitype(row):
    types = {}
    for entity in row["entities"]:
        types.setdefault(tuple(entity["span"]), set()).add(entity["entity_type"])
    return any(len(value) > 1 for value in types.values())


for path in paths:
    rows = json.loads(path.read_text(encoding="utf-8"))
    selected = [rows[0], rows[1], max(rows, key=lambda row: len(row["tokens"])),
                next(row for row in rows if has_nested(row)),
                next(row for row in rows if has_multitype(row))]
    assert len({len(row["tokens"]) for row in selected}) > 1
    for limit in (4, 8, 16, 32):
        loader = PyramidNestNERDataLoader(path, model=model, batch_size=len(selected),
                                          max_depth=limit - 1, shuffle=False,
                                          allow_vocab_update=True)  # structural test: fit behaviour
        batch = loader._collect_fn(selected)
        if limit == 16:
            iterated = next(iter(loader))
            assert len(iterated["_labels"]) == limit
        mask = batch["_tokens"][1].ne(0)
        assert batch["tokens"] == [row["tokens"] for row in selected]
        assert batch["original_entities"] == [row["entities"] for row in selected]
        assert len(batch["_labels"]) == limit
        for depth, indexed in enumerate(batch["_labels"]):
            layer_mask = mask[:, depth:]
            assert indexed.shape == layer_mask.shape
            assert indexed.dtype == torch.int64
            assert torch.all(indexed[~layer_mask] == 0)
            for item, raw in enumerate(batch["labels"]):
                restored = model.pyramid_tag_indexing.tag_indexing.inv(
                    indexed[item, :len(raw[depth])].tolist())
                assert restored == raw[depth]
        gold_sets = [{(e["entity_type"], *e["span"]) for e in entities}
                     for entities in batch["original_entities"]]
        metrics = PyramidNestNERTrainer.get_metrics(
            None, batch["tokens"], gold_sets, batch["original_entities"])
        assert abs(metrics["f1"] - 1.0) < 1e-6
        print(path.parent.name, path.name, f"L={limit}",
              "batch", len(selected), "width", mask.shape[1], "PASS")

assert all(sha256(path) == before[str(path)] for path in paths)
print("GENIA JSON checksums unchanged: PASS")

rows = json.loads(paths[0].read_text(encoding="utf-8"))
pair = [rows[0], next(row for row in rows if len(row["tokens"]) != len(rows[0]["tokens"]))]
model.max_depth = 3
loader = PyramidNestNERDataLoader(paths[0], model=model, batch_size=2, max_depth=3)
model.eval()
with torch.no_grad():
    output = model(loader._collect_fn(pair))
assert torch.isfinite(output["loss"])
assert all(label.shape == mask.shape for label, mask in
           zip(output["_labels"], output["mask_list"]))
print("CPU forward/loss and model masks on unequal lengths: PASS")
