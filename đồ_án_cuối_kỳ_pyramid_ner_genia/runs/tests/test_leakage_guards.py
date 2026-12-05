"""Regression guards for the GENIA leakage controls (Phase 3).

This script never trains. It builds models, indexes data, saves and reloads a
checkpoint, but it never calls an optimizer step, never runs an epoch, and
never performs a forward/backward pass for a metric.

What is locked here
-------------------
1. `PyramidNestNERDataLoader` is secure by default: reading VALID or TEST with
   a loader that did not opt in cannot grow word/char/tag vocabularies.
2. The trainer's TRAIN fitting path is the only opt-in and produces a word
   vocabulary that contains TRAIN tokens plus the 5 specials, and no token that
   appears only in VALID/TEST (no L2 feature leakage).
3. TEST is refused unless the trainer is in final-evaluation mode.
4. A reloaded checkpoint has every indexer frozen (`update_vocab=False`).
5. `datasets/protocol_clean_v1` keeps its counts, hashes, moves and document
   disjointness.
6. `train_ner.py` / `runs/reduce_wv.py` keep the protocol, seed, final-only and
   TRAIN-only guards.
7. The measured train-only `[UNK]` rates are stable: VALID 3.3047 % and TEST
   4.0562 % (2,049 of 50,515 TEST tokens). This is expected behaviour, not a
   defect.

Run from the Pyramid root:

    ..\\.venv-pyramid-isolated\\Scripts\\python.exe runs\\test_leakage_guards.py
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.pyramid_nest_ner_data import (  # noqa: E402
    PyramidNestNERDataLoader,
    PyramidNestNERTrainer,
)
from models import Config  # noqa: E402
from models.pyramid_nest_ner import PyramidNestNER  # noqa: E402

DATA = ROOT / "datasets" / "protocol_clean_v1"
PREPROCESSED = ROOT / "datasets" / "preprocessed" / "genia-parser"
SPLITS = ("train", "valid", "test")
MAX_DEPTH = 15  # L = 16, the documented smoke configuration
EXPECTED = {"train": (15028, 46995), "valid": (1649, 4450), "test": (1869, 5651)}
EXPECTED_DOCS = {"train": 1599, "valid": 186, "test": 214}  # unique ids per split
EXPECTED_BLOCKS = {"train": 1600, "valid": 186, "test": 214}  # 97218353 has 2 blocks
EXPECTED_WORD_VOCAB = 17388  # 17,383 TRAIN tokens + 5 specials
UNK_EXPECTED = {"valid": (1399, 42334), "test": (2049, 50515)}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(split):
    return json.loads((DATA / f"{split}.GENIA.json").read_text(encoding="utf-8"))


def build_model():
    return PyramidNestNER(Config(
        vocab_file=None, maxlen=None, max_depth=15,
        token_emb_dim=8, char_emb_dim=4, hidden_dim=16,
        vocab_size=50000, tag_vocab_size=200, tag_form="iob2", cased=True,
        device=torch.device("cpu"),
    ))


def vocab_sizes(model):
    return (
        len(model.token_embedding.token_indexing.vocab),
        len(model.token_embedding.char_indexing.vocab),
        len(model.pyramid_tag_indexing.tag_indexing.vocab),
    )


def flags(model):
    return (
        model.token_embedding.token_indexing.update_vocab,
        model.token_embedding.char_indexing.update_vocab,
        model.pyramid_tag_indexing.tag_indexing.update_vocab,
    )


# ---------------------------------------------------------------------------
# 1. Locked dataset invariants
# ---------------------------------------------------------------------------
manifest = json.loads((DATA / "build_manifest.json").read_text(encoding="utf-8"))
invariants = manifest["invariants"]
assert manifest["protocol"] == "protocol_clean_v1"
assert invariants["sentences_total"] == 18546
assert invariants["annotations_total"] == 57096
assert invariants["article_blocks"] == 2000
assert invariants["unique_document_ids"] == 1999
assert invariants["documents_spanning_splits"] == 0
assert invariants["document_ids_spanning_splits"] == 0
assert invariants["notices_kept"] == 27
assert invariants["notice_annotations"] == 0
assert invariants["duplicate_block_97218353_sentences"] == 22
assert invariants["duplicate_block_97218353_splits"] == ["train"]

rows = {split: load_split(split) for split in SPLITS}
for split in SPLITS:
    sentences, annotations = EXPECTED[split]
    assert len(rows[split]) == sentences, (split, len(rows[split]))
    assert sum(len(row["entities"]) for row in rows[split]) == annotations, split
assert sum(len(rows[split]) for split in SPLITS) == 18546
assert sum(len(row["entities"]) for split in SPLITS for row in rows[split]) == 57096
print("locked counts (18,546 sentences / 57,096 annotations): PASS")

sentence_map = json.loads((DATA / "sentence_map.json").read_text(encoding="utf-8"))
assert len(sentence_map) == 18546
assert sorted(row["source_index"] for row in sentence_map) == list(range(18546))

docs_by_split = {}
blocks_by_split = {}
for row in sentence_map:
    docs_by_split.setdefault(row["final_split"], set()).add(row["document_id"])
    blocks_by_split.setdefault(row["final_split"], set()).add(row["document_index"])
for split in SPLITS:
    assert len(docs_by_split[split]) == EXPECTED_DOCS[split], split
    assert len(blocks_by_split[split]) == EXPECTED_BLOCKS[split], split
assert sum(len(value) for value in blocks_by_split.values()) == 2000
assert len(set().union(*docs_by_split.values())) == 1999

doc_splits = {}
for row in sentence_map:
    doc_splits.setdefault(row["document_id"], set()).add(row["final_split"])
spanning = {doc: splits for doc, splits in doc_splits.items() if len(splits) > 1}
assert not spanning, spanning
print("document boundary disjointness (2,000 blocks / 1,999 ids / 0 spanning): PASS")

moves_doc = json.loads((DATA / "moves.json").read_text(encoding="utf-8"))
moves = moves_doc["moves"]
assert moves_doc["total_moves"] == 6
assert len(moves) == 6
assert Counter(move["rule"] for move in moves) == Counter({"R1": 2, "R2": 1, "R3": 3})
assert {move["document_id"] for move in moves} == {
    "MEDLINE:93136418", "MEDLINE:91291757", "MEDLINE:97334204",
    "MEDLINE:92193465", "MEDLINE:93246027", "MEDLINE:93129206",
}
declined = {item["document_id"]: item["split"]
            for item in moves_doc["declined_moves"]}
assert declined == {"MEDLINE:92185243": "valid"}
assert moves_doc["sentence_delta_by_split"] == {
    "train": {"before": 15022, "after": 15028},
    "valid": {"before": 1669, "after": 1649},
    "test": {"before": 1855, "after": 1869},
}
kept = {item["document_id"]: item["split"] for item in invariants["keep"]}
assert kept == {"MEDLINE:92185243": "valid"}
print("six evidence-backed moves + 92185243 kept in VALID: PASS")

for relative, expected_hash in manifest["outputs"].items():
    path = ROOT / relative
    assert path.exists(), path
    assert sha256(path) == expected_hash, relative
print("protocol_clean_v1 output SHA-256 manifest: PASS")


# ---------------------------------------------------------------------------
# 2. Technical notices are kept and carry no gold
# ---------------------------------------------------------------------------
notices = json.loads((PREPROCESSED / "removed_notices.json").read_text(encoding="utf-8"))
assert len(notices) == 27
by_source = {row["source_index"]: row for row in sentence_map}
for notice in notices:
    mapped = by_source[notice["source_index"]]
    sentence = rows[mapped["final_split"]][mapped["final_index"]]
    assert " ".join(sentence["tokens"]) == notice["text"].strip(), notice
    assert sentence["entities"] == [], notice
print("27 technical notices kept, 0 annotations on them: PASS")


# ---------------------------------------------------------------------------
# 3. Static source guards
# ---------------------------------------------------------------------------
data_src = (ROOT / "data" / "pyramid_nest_ner_data.py").read_text(encoding="utf-8")
assert "allow_vocab_update=False" in data_src
assert "def _vocab_scope" in data_src
assert "allow_vocab_update=True" in data_src
assert "TEST is available only in final-evaluation mode" in data_src
assert data_src.count("with self._vocab_scope():") == 1

basics_src = (ROOT / "data" / "basics.py").read_text(encoding="utf-8")
assert basics_src.count("open(json_path, 'r', encoding='utf-8')") == 4

train_src = (ROOT / "train_ner.py").read_text(encoding="utf-8")
assert "--final_eval_only" in train_src
assert "--final_eval_only requires --model_read_ckpt" in train_src
assert "GENIA requires an explicit --seed" in train_src
assert "BIOWORDVEC_SHA256" in train_src
assert "final_evaluation_mode'] = args.final_eval_only" in train_src
assert "folder = 'protocol_clean_v1'" in train_src
assert "unified_cleaned" not in train_src

reduce_src = (ROOT / "runs" / "reduce_wv.py").read_text(encoding="utf-8")
assert "--genia_protocol" in reduce_src
assert "train.{flag}.json" in reduce_src
assert not re.search(r"(valid|test)\.\{flag\}\.json", reduce_src)
assert "protocol_clean_v1" in reduce_src
print("static guards (loader opt-in, TEST final-only, seed, TRAIN-only reduction): PASS")


# ---------------------------------------------------------------------------
# 4. TRAIN fitting is the only vocabulary growth path
# ---------------------------------------------------------------------------
model = build_model()
assert vocab_sizes(model) == (5, 2, 1)
trainer = PyramidNestNERTrainer(
    str(DATA / "train.GENIA.json"),
    str(DATA / "test.GENIA.json"),
    str(DATA / "valid.GENIA.json"),
    batch_size=64, shuffle=False, model=model, num_workers=0,
    tag_form="iob2", max_depth=MAX_DEPTH,
)
word_size, char_size, tag_size = vocab_sizes(model)
assert word_size == EXPECTED_WORD_VOCAB, word_size
assert char_size == 58
assert flags(model) == (False, False, False)
assert trainer.test is None

train_tokens = {token for row in rows["train"] for token in row["tokens"]}
other_tokens = {token for split in ("valid", "test")
                for row in rows[split] for token in row["tokens"]}
vocab = model.token_embedding.token_indexing.vocab
assert set(vocab) == train_tokens | {"[PAD]", "[MASK]", "[CLS]", "[SEP]", "[UNK]"}
assert not (set(vocab) & (other_tokens - train_tokens))
assert model.token_embedding.token_embedding.num_embeddings == EXPECTED_WORD_VOCAB
assert model.token_embedding.token_indexing.token2idx("GENIA_UNSEEN_WORD_☃") == vocab["[UNK]"]
assert model.token_embedding.char_indexing.token2idx("☃") == 1
try:
    model.pyramid_tag_indexing([[["B-NOT_A_GENIA_TAG"]]])
except ValueError as error:
    assert "Unknown Pyramid tag" in str(error)
else:
    raise AssertionError("unknown tag was silently accepted")
assert vocab_sizes(model) == (word_size, char_size, tag_size)
print(f"TRAIN-only word vocab ({word_size} = {len(train_tokens)} tokens + 5 specials): PASS")
print("no VALID/TEST-only token entered the vocabulary: PASS")
print("word/character OOV -> [UNK]; unknown tag -> clear error: PASS")


# ---------------------------------------------------------------------------
# 5. Raw VALID/TEST loaders cannot grow a fitted model
# ---------------------------------------------------------------------------
before = vocab_sizes(model)
for split in ("valid", "test"):
    loader = PyramidNestNERDataLoader(
        DATA / f"{split}.GENIA.json", model=model, batch_size=64,
        shuffle=False, max_depth=MAX_DEPTH,
    )
    assert loader.allow_vocab_update is False
    batches = 0
    for _ in loader:
        batches += 1
    assert batches > 0
    assert vocab_sizes(model) == before, (split, vocab_sizes(model), before)
    assert flags(model) == (False, False, False)
print("raw VALID/TEST loaders leave fitted vocab untouched: PASS")


# ---------------------------------------------------------------------------
# 6. A fresh, unfitted word vocabulary stays at 5 specials on TEST
# ---------------------------------------------------------------------------
probe = build_model()
probe.pyramid_tag_indexing.tag_indexing.vocab = dict(
    model.pyramid_tag_indexing.tag_indexing.vocab)
probe.pyramid_tag_indexing.tag_indexing.update_inv_vocab()
assert vocab_sizes(probe) == (5, 2, tag_size)
loader = PyramidNestNERDataLoader(
    DATA / "test.GENIA.json", model=probe, batch_size=64,
    shuffle=False, max_depth=MAX_DEPTH,
)
for _ in loader:
    pass
assert vocab_sizes(probe) == (5, 2, tag_size), vocab_sizes(probe)
assert flags(probe) == (True, True, True)  # never mutated, not even restored to False
print("direct TEST load with an unfitted word vocab: still 5 specials: PASS")


# ---------------------------------------------------------------------------
# 7. TEST is unreachable outside final-evaluation mode
# ---------------------------------------------------------------------------
try:
    trainer.evaluate_model(test_type="test")
except RuntimeError as error:
    assert "final-evaluation mode" in str(error)
else:
    raise AssertionError("TEST evaluation was not blocked during training mode")
assert trainer.test is None

final_trainer = PyramidNestNERTrainer(
    str(DATA / "train.GENIA.json"),
    str(DATA / "test.GENIA.json"),
    str(DATA / "valid.GENIA.json"),
    batch_size=64, model=model, num_workers=0,
    tag_form="iob2", max_depth=MAX_DEPTH, final_evaluation_mode=True,
)
assert final_trainer.train is None and final_trainer.valid is None
assert final_trainer.test is None
assert vocab_sizes(model) == before
print("TEST evaluation blocked outside --final_eval_only: PASS")


# ---------------------------------------------------------------------------
# 8. Checkpoint reload keeps every indexer frozen
# ---------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as temp_dir:
    checkpoint = str(Path(temp_dir) / "guard_model")
    model.config.genia_protocol = "cleaned"
    model.config.dataset_hashes = {
        split: manifest["outputs"][f"datasets/protocol_clean_v1/{split}.GENIA.json"]
        for split in SPLITS
    }
    model.save(checkpoint)
    reloaded = PyramidNestNER.load(checkpoint)
    tiny_test = Path(temp_dir) / "test.GENIA.json"
    tiny_test.write_text(json.dumps(rows["test"][:2]), encoding="utf-8")
    final_trainer = PyramidNestNERTrainer(
        str(DATA / "train.GENIA.json"), str(tiny_test),
        str(DATA / "valid.GENIA.json"), model=reloaded,
        batch_size=2, num_workers=0, max_depth=MAX_DEPTH,
        final_evaluation_mode=True,
    )
    weights_before = {name: value.detach().clone()
                      for name, value in reloaded.state_dict().items()}
    final_trainer.evaluate_model(test_type="test")
    assert all(torch.equal(value, weights_before[name])
               for name, value in reloaded.state_dict().items())
    wrong_protocol = subprocess.run([
        sys.executable, str(ROOT / "train_ner.py"), "--dataset", "GENIA",
        "--genia_protocol", "original", "--model_class", "PyramidNestNER",
        "--seed", "0", "--final_eval_only", "--model_read_ckpt", checkpoint,
        "--device", "cpu", "--num_workers", "0",
    ], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert wrong_protocol.returncode != 0
    assert "Checkpoint protocol or dataset checksums differ" in wrong_protocol.stderr
    config_path = Path(checkpoint + ".json")
    saved_config = config_path.read_text(encoding="utf-8")
    wrong_hash_config = json.loads(saved_config)
    wrong_hash_config["dataset_hashes"]["test"] = "0" * 64
    config_path.write_text(json.dumps(wrong_hash_config), encoding="utf-8")
    wrong_hash = subprocess.run([
        sys.executable, str(ROOT / "train_ner.py"), "--dataset", "GENIA",
        "--genia_protocol", "cleaned", "--model_class", "PyramidNestNER",
        "--seed", "0", "--final_eval_only", "--model_read_ckpt", checkpoint,
        "--device", "cpu", "--num_workers", "0",
    ], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert wrong_hash.returncode != 0
    assert "Checkpoint protocol or dataset checksums differ" in wrong_hash.stderr
    config_path.write_text(saved_config, encoding="utf-8")
assert vocab_sizes(reloaded) == before
assert flags(reloaded) == (False, False, False)
loader = PyramidNestNERDataLoader(
    DATA / "test.GENIA.json", model=reloaded, batch_size=64,
    shuffle=False, max_depth=MAX_DEPTH,
)
next(iter(loader))
assert vocab_sizes(reloaded) == before
print("checkpoint reload freezes word/char/tag vocabularies: PASS")
print("final-only smoke leaves weights unchanged; wrong protocol/hash rejected: PASS")


# ---------------------------------------------------------------------------
# 9. Train-only [UNK] rates (expected consequence, not a bug)
# ---------------------------------------------------------------------------
unk_report = {}
for split in ("valid", "test"):
    total = unseen = 0
    for row in rows[split]:
        for token in row["tokens"]:
            total += 1
            if token not in vocab:
                unseen += 1
    expected_unseen, expected_total = UNK_EXPECTED[split]
    assert (unseen, total) == (expected_unseen, expected_total), (split, unseen, total)
    rate = 100.0 * unseen / total
    unk_report[split] = rate
    print(f"{split.upper()} [UNK]: {unseen:,}/{total:,} tokens = {rate:.4f} %")

assert abs(unk_report["valid"] - 3.3047) < 0.0001
assert abs(unk_report["test"] - 4.0562) < 0.0001
print("train-only [UNK] rates are stable and expected: PASS")

print("\nLEAKAGE GUARDS: ALL PASS (no training, no optimizer step, no epoch)")
