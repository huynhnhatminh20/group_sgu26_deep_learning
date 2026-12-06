"""GENIA V1 input and BIO columns for the Ju layered model."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch


BIO_SHA256 = "8ccc18c568dd9b754e622af2aaa116b8c200537da38d2119cbc89a15714bf050"
SPECIAL_WORDS = ("<UNK>",)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    for row in rows:
        tokens = row["tokens"]
        if not tokens:
            raise ValueError("Empty GENIA sentence")
        for entity in row["entities"]:
            start, end = entity["span"]
            if not 0 <= start < end <= len(tokens):
                raise ValueError(f"Invalid gold span: {entity}")
    return rows


def gold_entities(row):
    """Sentence-local exact-match set; repeated annotation occurrences count once."""
    return {(e["span"][0], e["span"][1], e["entity_type"])
            for e in row["entities"]}


def normalize_word(word, lowercase=False, replace_digit=True):
    value = re.sub(r"\d", "0", word) if replace_digit else word
    return value.lower() if lowercase else value


def make_bio_tags(entity_types):
    """Source IDs: O=0, I-type=2k+1, B-type=2k+2."""
    id_to_tag = ["O"]
    for entity_type in sorted(entity_types):
        id_to_tag.extend((f"I-{entity_type}", f"B-{entity_type}"))
    return id_to_tag, {tag: idx for idx, tag in enumerate(id_to_tag)}


def layer_gold(row):
    """Inside-first BIO columns from laminar spans; all distinct (span,type) survive.

    The Chainer package reads pre-layered columns but does not include their
    construction. This deterministic conversion follows the paper's detection
    order and non-duplicate rules; it is documented as a port-specific step.
    """
    entities = sorted(gold_entities(row), key=lambda e: (e[1] - e[0], e[0], e[1], e[2]))
    tiers = []
    for start, end, entity_type in entities:
        for other_start, other_end, _ in entities:
            if start < other_start < end < other_end or other_start < start < other_end < end:
                raise ValueError("Crossing gold spans cannot be represented by layered BIO")
        depth = 0
        while depth < len(tiers) and any(start < b and a < end for a, b, _ in tiers[depth]):
            depth += 1
        if depth == len(tiers):
            tiers.append([])
        tiers[depth].append((start, end, entity_type))
    labels = []
    for tier in tiers:
        tags = ["O"] * len(row["tokens"])
        for start, end, entity_type in tier:
            tags[start] = f"B-{entity_type}"
            for pos in range(start + 1, end):
                tags[pos] = f"I-{entity_type}"
        labels.append(tags)
    return labels


def decode_bio(tags):
    entities = set()
    start = None
    current_type = None
    for pos, tag in enumerate([*tags, "O"]):
        prefix, sep, entity_type = tag.partition("-")
        if start is not None and (prefix != "I" or entity_type != current_type):
            entities.add((start, pos, current_type))
            start, current_type = None, None
        if prefix == "B" or (prefix == "I" and start is None):
            start, current_type = pos, entity_type
    return entities


@dataclass
class Vocab:
    word_to_id: dict
    char_to_id: dict
    tag_to_id: dict
    id_to_tag: list
    word_counts: dict
    max_layers: int
    lowercase: bool = False
    replace_digit: bool = True

    @classmethod
    def fit(cls, rows, lowercase=False, replace_digit=True):
        words = Counter(normalize_word(t, lowercase, replace_digit)
                        for row in rows for t in row["tokens"])
        chars = Counter(c for row in rows for token in row["tokens"]
                        for c in normalize_word(token, lowercase, replace_digit))
        types = {entity_type for row in rows for _, _, entity_type in gold_entities(row)}
        id_to_tag, tag_to_id = make_bio_tags(types)
        ordered_words = sorted(words, key=lambda w: (-words[w], w))
        ordered_chars = sorted(chars, key=lambda c: (-chars[c], c))
        word_to_id = {"<UNK>": 0}
        for word in ordered_words:
            if word not in word_to_id:
                word_to_id[word] = len(word_to_id)
        char_to_id = {"<UNK_CHAR>": 0}
        for char in ordered_chars:
            if char not in char_to_id:
                char_to_id[char] = len(char_to_id)
        max_layers = max((len(layer_gold(row)) for row in rows), default=0) + 1
        return cls(word_to_id, char_to_id, tag_to_id, id_to_tag,
                   dict(words), max_layers, lowercase, replace_digit)

    def encode(self, row, train=False, rng=None):
        tokens = row["tokens"]
        normalized = [normalize_word(t, self.lowercase, self.replace_digit) for t in tokens]
        labels = layer_gold(row)
        if any(tag not in self.tag_to_id for tier in labels for tag in tier):
            raise ValueError("Gold entity type absent from TRAIN tag vocabulary")
        if len(labels) > self.max_layers:
            raise ValueError("Sentence has more gold layers than TRAIN supports")
        padded = labels + [["O"] * len(tokens) for _ in range(self.max_layers - len(labels))]
        word_ids = [self.word_to_id.get(w, 0) for w in normalized]
        if train:
            if rng is None:
                raise ValueError("TRAIN singleton replacement requires a seeded RNG")
            word_ids = [0 if self.word_counts.get(word, 0) == 1 and rng.random() < 0.5 else idx
                        for word, idx in zip(normalized, word_ids)]
        return {
            "tokens": tokens,
            "words": word_ids,
            "chars": [[self.char_to_id.get(c, self.char_to_id.get(".", 0)) for c in w] or [0]
                      for w in normalized],
            "tags": [[self.tag_to_id[tag] for tag in tier] for tier in padded],
            "gold": gold_entities(row),
        }

    def to_dict(self):
        return {key: getattr(self, key) for key in
                ("word_to_id", "char_to_id", "tag_to_id", "id_to_tag",
                 "word_counts", "max_layers", "lowercase", "replace_digit")}

    @classmethod
    def from_dict(cls, state):
        return cls(**state)


def load_biowordvec(model, vocab, path, expected_sha256=BIO_SHA256):
    """Stream the official binary; exact, lowercase, then digit-zero lookup."""
    if file_sha256(path) != expected_sha256:
        raise ValueError("BioWordVec SHA-256 mismatch")
    targets = {}
    for word, idx in vocab.word_to_id.items():
        if word in SPECIAL_WORDS:
            continue
        for priority, candidate in enumerate((word, word.lower(), re.sub(r"\d", "0", word.lower()))):
            targets.setdefault(candidate, []).append((idx, priority))
    best = {}
    with open(path, "rb") as stream, torch.no_grad():
        header = stream.readline().split()
        if len(header) != 2:
            raise ValueError("Invalid BioWordVec header")
        count, dim = map(int, header)
        if dim != 200 or model.word_embedding.embedding_dim != dim:
            raise ValueError("BioWordVec must match 200-dimensional word embedding")
        for _ in range(count):
            word = bytearray()
            while True:
                char = stream.read(1)
                if not char:
                    raise ValueError("Truncated BioWordVec token")
                if char == b" ":
                    break
                if char in (b"\n", b"\r") and not word:
                    continue
                word.extend(char)
            vector = stream.read(dim * 4)
            if len(vector) != dim * 4:
                raise ValueError("Truncated BioWordVec vector")
            name = word.decode("utf-8", errors="replace")
            for idx, priority in targets.get(name, ()):
                if priority <= best.get(idx, 3):
                    values = torch.from_numpy(np.frombuffer(vector, dtype="<f4").copy())
                    model.word_embedding.weight[idx].copy_(values.to(model.word_embedding.weight.device))
                    best[idx] = priority
    model.word_embedding.weight.requires_grad_(False)
    return {"matched": len(best), "vocab_size": len(vocab.word_to_id),
            "embedding_dim": dim, "source_words": count, "sha256": expected_sha256}
