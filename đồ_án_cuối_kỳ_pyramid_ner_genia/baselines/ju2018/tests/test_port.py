"""Small deterministic checks for the source-guided PyTorch translation."""

import itertools
import json
import math
import random
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch
import numpy as np
from runs.checkpointing import load_last, save_last

from baselines.ju2018.data import (Vocab, decode_bio, file_sha256, gold_entities,
                                   layer_gold, load_biowordvec, load_rows)
from baselines.ju2018.evaluate import micro_f1
from baselines.ju2018.model import JuLayeredBiLSTMCRF, LinearChainCRF, ModelConfig
from baselines.ju2018.train import final_evaluate, load_checkpoint, save_checkpoint


DATA = Path(__file__).resolve().parents[3] / "datasets" / "protocol_clean_v1"


class PortTests(unittest.TestCase):
    @staticmethod
    def example():
        return {"tokens": ["A", "B", "C"], "entities": [
            {"span": [0, 2], "entity_type": "G#protein"},
            {"span": [0, 3], "entity_type": "G#protein"}]}

    def test_atomic_resume_state_matches_continuous_cpu(self):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        def make():
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
            return model, optimizer, scheduler

        def step(model, optimizer, scheduler):
            inputs = torch.randn(4, 3) + random.random() + float(np.random.rand())
            optimizer.zero_grad()
            model(inputs).square().sum().backward()
            optimizer.step()
            scheduler.step()

        continuous, optimizer, scheduler = make()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            for _ in range(2):
                step(continuous, optimizer, scheduler)
            save_last(path, continuous, optimizer, 2, 0.4, 2, 0,
                      {"seed": 42}, {"train": "digest"}, scheduler, step=20)
            for _ in range(2):
                step(continuous, optimizer, scheduler)
            next_random = (random.random(), float(np.random.rand()), torch.rand(1))
            resumed, resumed_optimizer, resumed_scheduler = make()
            state = load_last(path, resumed, resumed_optimizer,
                              {"seed": 42}, {"train": "digest"}, resumed_scheduler)
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["step"], 20)
            self.assertEqual((state["best_f1"], state["best_epoch"], state["stale_epochs"]),
                             (0.4, 2, 0))
            for _ in range(2):
                step(resumed, resumed_optimizer, resumed_scheduler)
            for left, right in zip(continuous.parameters(), resumed.parameters()):
                self.assertTrue(torch.equal(left, right))
            self.assertEqual(scheduler.state_dict(), resumed_scheduler.state_dict())
            left_state = optimizer.state_dict()
            right_state = resumed_optimizer.state_dict()
            self.assertEqual(left_state["param_groups"], right_state["param_groups"])
            for index, values in left_state["state"].items():
                for key, value in values.items():
                    other = right_state["state"][index][key]
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(value, other))
                    else:
                        self.assertEqual(value, other)
            self.assertEqual(random.random(), next_random[0])
            self.assertEqual(float(np.random.rand()), next_random[1])
            self.assertTrue(torch.equal(torch.rand(1), next_random[2]))

    def test_gold_layers_and_nested_decode(self):
        row = self.example()
        labels = layer_gold(row)
        self.assertEqual(len(labels), 2)
        self.assertEqual({e for tier in labels for e in decode_bio(tier)}, gold_entities(row))
        duplicate = {"tokens": ["A"], "entities": [
            {"span": [0, 1], "entity_type": "G#DNA"},
            {"span": [0, 1], "entity_type": "G#DNA"},
            {"span": [0, 1], "entity_type": "G#protein"}]}
        self.assertEqual(len(gold_entities(duplicate)), 2)
        self.assertEqual(len(layer_gold(duplicate)), 2)

    def test_crf_against_brute_force(self):
        crf = LinearChainCRF(["O", "I-X", "B-X"])
        with torch.no_grad():
            crf.transitions.zero_()
            crf.transitions[0, 1] = -10000
            crf.transitions[2, 1] = 0.3
        emissions = torch.tensor([[0.2, -0.1, 0.4], [0.1, 0.8, 0.0]], requires_grad=True)
        paths = list(itertools.product(range(3), repeat=2))
        scores = torch.stack([emissions[0, a] + emissions[1, b] + crf.transitions[a, b]
                              for a, b in paths])
        gold = torch.tensor([2, 1])
        self.assertTrue(torch.allclose(crf.loss([emissions], [gold]),
                                       torch.logsumexp(scores, 0) - crf.score(emissions, gold)))
        self.assertEqual(crf.viterbi(emissions), list(paths[int(scores.argmax())]))
        crf.loss([emissions], [gold]).backward()
        self.assertIsNotNone(crf.transitions.grad)
        self.assertIsNotNone(emissions.grad)

    def test_chainer_initialization_rules(self):
        torch.manual_seed(42)
        model = JuLayeredBiLSTMCRF(12, 10, ["O", "I-X", "B-X"], 2)
        for lstm in (model.char_lstm, model.word_lstm):
            for direction in ("", "_reverse"):
                for side in ("ih", "hh"):
                    bias = getattr(lstm, f"bias_{side}_l0{direction}")
                    hidden = bias.numel() // 4
                    expected = torch.zeros_like(bias)
                    expected[hidden:2 * hidden] = 1.0
                    self.assertTrue(torch.equal(bias, expected))
                    weight = getattr(lstm, f"weight_{side}_l0{direction}")
                    target_std = 1.0 / math.sqrt(weight.shape[1])
                    self.assertEqual(weight.shape[0], 4 * hidden)
                    self.assertAlmostEqual(float(weight.detach().std()), target_std,
                                           delta=0.15 * target_std)
        projection_std = 1.0 / math.sqrt(model.projection.in_features)
        self.assertAlmostEqual(float(model.projection.weight.detach().std()), projection_std,
                               delta=0.15 * projection_std)
        self.assertTrue(torch.equal(model.projection.bias,
                                    torch.zeros_like(model.projection.bias)))

    def test_merging_stopping_and_gradients(self):
        row = self.example()
        vocab = Vocab.fit([row])
        model = JuLayeredBiLSTMCRF(len(vocab.word_to_id), len(vocab.char_to_id),
                                    vocab.id_to_tag, vocab.max_layers,
                                    ModelConfig(word_dim=4, char_dim=2, dropout=0.0))
        example = vocab.encode(row)
        paths = [[2, 1, 0], [2, 1], [0]]
        with patch.object(model.crf, "viterbi", side_effect=paths):
            result = model([example])
        self.assertEqual(result["layers_executed"], 3)
        self.assertEqual(result["entities"], [gold_entities(row)])
        result["loss"].backward()
        self.assertIsNotNone(model.char_lstm.weight_ih_l0.grad)
        self.assertIsNotNone(model.word_lstm.weight_ih_l0.grad)
        self.assertIsNotNone(model.crf.transitions.grad)
        self.assertIsNone(model.word_embedding.weight.grad)
        frozen_before = model.word_embedding.weight.detach().clone()
        trainable_before = model.word_lstm.weight_ih_l0.detach().clone()
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=0.001)
        self.assertFalse(any(p is model.word_embedding.weight for group in optimizer.param_groups
                             for p in group["params"]))
        optimizer.step()
        self.assertTrue(torch.equal(model.word_embedding.weight, frozen_before))
        self.assertFalse(torch.equal(model.word_lstm.weight_ih_l0, trainable_before))

    def test_multilayer_loss_is_sum_and_all_o_stops(self):
        row = self.example()
        vocab = Vocab.fit([row])
        model = JuLayeredBiLSTMCRF(len(vocab.word_to_id), len(vocab.char_to_id),
                                    vocab.id_to_tag, vocab.max_layers,
                                    ModelConfig(word_dim=4, char_dim=2, dropout=0.0))
        example = vocab.encode(row)
        with patch.object(model.crf, "viterbi", side_effect=[[2, 1, 0], [2, 1], [0]]), \
             patch.object(model.crf, "loss", side_effect=[torch.tensor(1.),
                                                          torch.tensor(2.), torch.tensor(3.)]):
            result = model([example])
        self.assertEqual(result["layers_executed"], 3)
        self.assertEqual(float(result["loss"]), 6.0)
        with patch.object(model.crf, "viterbi", return_value=[0, 0, 0]), \
             patch.object(model.crf, "loss", return_value=torch.tensor(4.)) as crf_loss:
            result = model([example])
        self.assertEqual(result["layers_executed"], 1)
        self.assertEqual(float(result["loss"]), 4.0)
        self.assertEqual(crf_loss.call_count, 1)

    def test_merge_averages_context_vectors_for_next_layer(self):
        row = self.example()
        vocab = Vocab.fit([row])
        model = JuLayeredBiLSTMCRF(len(vocab.word_to_id), len(vocab.char_to_id),
                                    vocab.id_to_tag, vocab.max_layers,
                                    ModelConfig(word_dim=4, char_dim=2, dropout=0.0))
        original = model._run_lstm
        captured = []
        word_calls = 0

        def inspect_lstm(lstm, sequences):
            nonlocal word_calls
            if lstm is not model.word_lstm:
                return original(lstm, sequences)
            word_calls += 1
            if word_calls == 1:
                return [torch.tensor([[1.] * 8, [3.] * 8, [5.] * 8])]
            captured.append(sequences[0].detach().clone())
            return [torch.zeros((len(sequences[0]), 8))]

        with patch.object(model, "_run_lstm", side_effect=inspect_lstm), \
             patch.object(model.crf, "viterbi", side_effect=[[2, 1, 0], [0, 0]]):
            model([vocab.encode(row)], compute_loss=False)
        self.assertEqual(word_calls, 2)
        self.assertTrue(torch.equal(captured[0], torch.tensor([[2.] * 8, [5.] * 8])))

    def test_biowordvec_alignment_and_freeze(self):
        row = {"tokens": ["Gene", "unknown"], "entities": []}
        vocab = Vocab.fit([row], replace_digit=False)
        model = JuLayeredBiLSTMCRF(len(vocab.word_to_id), len(vocab.char_to_id),
                                    vocab.id_to_tag, vocab.max_layers,
                                    ModelConfig(word_dim=200, char_dim=2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bio.bin"
            with path.open("wb") as stream:
                stream.write(b"2 200\n")
                stream.write(b"gene " + struct.pack("<200f", *([0.25] * 200)) + b"\n")
                stream.write(b"irrelevant " + struct.pack("<200f", *([0.75] * 200)) + b"\n")
            stats = load_biowordvec(model, vocab, path, file_sha256(path))
        self.assertEqual(stats["matched"], 1)
        self.assertTrue(torch.allclose(model.word_embedding.weight[vocab.word_to_id["Gene"]],
                                       torch.full((200,), 0.25)))
        self.assertFalse(model.word_embedding.weight.requires_grad)
        self.assertTrue(model.char_embedding.weight.requires_grad)

    def test_vocab_checkpoint_and_test_isolation(self):
        row = self.example()
        vocab = Vocab.fit([row])
        before = (len(vocab.word_to_id), len(vocab.char_to_id), len(vocab.tag_to_id))
        unseen = {"tokens": ["unseen", "β"], "entities": []}
        self.assertEqual(vocab.encode(unseen)["words"], [0, 0])
        self.assertEqual(before, (len(vocab.word_to_id), len(vocab.char_to_id), len(vocab.tag_to_id)))
        config = ModelConfig(word_dim=4, char_dim=2)
        model = JuLayeredBiLSTMCRF(len(vocab.word_to_id), len(vocab.char_to_id),
                                    vocab.id_to_tag, vocab.max_layers, config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "valid", "test"):
                (root / f"{split}.GENIA.json").write_text(json.dumps([row]), encoding="utf-8")
            hashes = {split: file_sha256(root / f"{split}.GENIA.json")
                      for split in ("train", "valid", "test")}
            path = root / "best_valid.pt"
            save_checkpoint(path, model, vocab, config, hashes, 1, {"f1": 0.5})
            (root / "test.GENIA.json").write_text("changed", encoding="utf-8")
            loaded, restored, _ = load_checkpoint(path, root)
            self.assertEqual(restored.word_to_id, vocab.word_to_id)
            self.assertFalse(loaded.word_embedding.weight.requires_grad)
            with self.assertRaisesRegex(ValueError, "test data SHA-256 mismatch"):
                load_checkpoint(path, root, verify_test=True)
            with self.assertRaisesRegex(ValueError, "test data SHA-256 mismatch"):
                final_evaluate(path, root)
            (root / "valid.GENIA.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid data SHA-256 mismatch"):
                load_checkpoint(path, root)

    def test_exact_match_micro_f1(self):
        result = micro_f1([{(0, 2, "X"), (0, 2, "X")}, set()],
                          [{(0, 2, "X"), (0, 3, "X")}, set()])
        self.assertEqual((result["predicted"], result["gold"], result["correct"]), (1, 2, 1))
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_full_genia_v1_integrity_and_vocab(self):
        splits = {split: load_rows(DATA / f"{split}.GENIA.json")
                  for split in ("train", "valid", "test")}
        self.assertEqual(sum(map(len, splits.values())), 18546)
        self.assertEqual(sum(len(row["entities"]) for rows in splits.values() for row in rows), 57096)
        self.assertEqual(sum(len(gold_entities(row)) for rows in splits.values() for row in rows), 57063)
        same_span_different_type = 0
        for rows in splits.values():
            for row in rows:
                by_span = {}
                for start, end, entity_type in gold_entities(row):
                    by_span.setdefault((start, end), set()).add(entity_type)
                same_span_different_type += sum(len(types) > 1 for types in by_span.values())
        self.assertEqual(same_span_different_type, 31)
        vocab = Vocab.fit(splits["train"])
        sizes = (len(vocab.word_to_id), len(vocab.char_to_id), len(vocab.tag_to_id))
        for rows in splits.values():
            for row in rows:
                encoded = vocab.encode(row)
                self.assertEqual(len(encoded["words"]), len(row["tokens"]))
                self.assertEqual(len(encoded["tags"]), vocab.max_layers)
                self.assertEqual({entity for tier in layer_gold(row)
                                  for entity in decode_bio(tier)}, gold_entities(row))
        self.assertEqual(sizes, (len(vocab.word_to_id), len(vocab.char_to_id),
                                 len(vocab.tag_to_id)))


if __name__ == "__main__":
    unittest.main()
