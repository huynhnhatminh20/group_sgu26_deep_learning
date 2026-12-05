"""CPU contract checks for the 31-run configuration and isolated ablations."""

import unittest
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import json
import hashlib
import pickle

import numpy as np
import torch

from models import BiPyramidNestNER, Config, PyramidNestNER
from data.pyramid_nest_ner_data import PyramidNestNERTrainer
from data.pyramid_nest_ner_data import PyramidNestNERDataLoader
from runs.full_matrix import ABLATIONS, H_VARIANTS, command, contextual_command, validate_rows
from runs.measure_throughput_v1 import measure
from runs.validate_contextual_v1 import validate as validate_contextual


class MatrixTests(unittest.TestCase):
    def test_all_run_ids_outputs_and_commands(self):
        rows = validate_rows()
        self.assertEqual(len(rows), 31)
        self.assertEqual(sum(row["status"] == "COMPLETED" for row in rows), 2)
        commands = []
        for row in rows:
            ctx = "contextual/input.pkl" if row["lm_components"] else None
            cmd = command(row, "python", ".", "bio.bin", "out", ctx)
            commands.append(cmd)
            self.assertIn(str(row["seed"]), cmd)
            self.assertNotIn("--final_eval_only", cmd)
            self.assertNotIn("--final-eval-only", cmd)
            target = str(Path("out") / row["id"] / f"seed{row['seed']}")
            self.assertTrue(any(target in arg for arg in cmd))
            if row["id"] != "B0":
                self.assertEqual(cmd[cmd.index("--max_depth") + 1], str(row["L"] - 1))
                self.assertEqual(cmd[cmd.index("--ablation") + 1], row["ablation"])
                self.assertEqual(cmd[cmd.index("--lm_emb_dim") + 1], str(row["lm_emb_dim"]))
        self.assertEqual(len(commands), 31)
        self.assertEqual(len(H_VARIANTS), 6)
        self.assertEqual(H_VARIANTS["H5"][1], ("biobert", "albert"))
        self.assertEqual(len(ABLATIONS), 5)
        for row in rows:
            if row["lm_components"]:
                prep = contextual_command(row, "python", ".", "embedding.pkl")
                self.assertIn("datasets/protocol_clean_v1", " ".join(prep).replace("\\", "/"))
                self.assertEqual(prep[prep.index("--splits") + 1:
                                      prep.index("--lm_emb_save_path")], ["train", "valid"])


class AblationTests(unittest.TestCase):
    @staticmethod
    def model(ablation):
        torch.manual_seed(3)
        config = Config(token_emb_dim=8, char_emb_dim=0 if ablation == "no_char" else 4,
                        hidden_dim=8, vocab_size=20, tag_vocab_size=20,
                        max_depth=1, dropout=0, device="cpu", vocab_file=None,
                        ablation=ablation)
        model = PyramidNestNER(config)
        model.token_embedding.token_indexing.update_vocab = False
        model.token_embedding.char_indexing.update_vocab = False
        return model

    def test_switches_and_backward(self):
        inputs = {
            "tokens": [["A", "B", "C"], ["D", "E"]],
            "labels": [[["O", "B-G#protein", "O"], ["O", "O"]],
                       [["B-G#DNA", "O"], ["O"]]],
        }
        for name in ("none", *ABLATIONS.values()):
            with self.subTest(name=name):
                model = self.model(name)
                result = model({"tokens": inputs["tokens"], "labels": inputs["labels"]})
                self.assertEqual([tuple(x.shape[:2]) for x in result["logits_list"]],
                                 [(2, 3), (2, 2)])
                self.assertTrue(torch.isfinite(result["loss"]))
                result["loss"].backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for p in model.parameters() if p.requires_grad))
                self.assertEqual(hasattr(model.token_embedding, "char_embedding"),
                                 name != "no_char")
                self.assertEqual(isinstance(model.norm, torch.nn.Identity),
                                 name == "no_layernorm")
                self.assertEqual(hasattr(model, "decoder_layers"),
                                 name == "independent_decoder")
                self.assertEqual(hasattr(model, "combine_layer"),
                                 name not in ("mean_pool", "max_pool"))
                if name == "independent_decoder":
                    self.assertIsNot(model.decoder_layers[0], model.decoder_layers[1])
                    self.assertTrue(all(any(p.grad is not None for p in layer.parameters())
                                        for layer in model.decoder_layers))
                else:
                    self.assertTrue(hasattr(model, "reuse_decoding"))
                if name == "none":
                    self.assertIsInstance(model.norm, torch.nn.LayerNorm)
                    self.assertIsInstance(model.combine_layer, torch.nn.Linear)
                    self.assertFalse(hasattr(model, "decoder_layers"))

    def test_full_rejects_basic_only_ablation(self):
        with self.assertRaisesRegex(ValueError, "only for Pyramid Basic"):
            BiPyramidNestNER(Config(token_emb_dim=8, char_emb_dim=0, hidden_dim=8,
                                    vocab_size=20, tag_vocab_size=20, max_depth=1,
                                    dropout=0, device="cpu", vocab_file=None,
                                    ablation="mean_pool"))

    def test_default_basic_and_full_match_upstream_forward_and_loss(self):
        root = Path(__file__).resolve().parents[2]
        source = subprocess.check_output(
            ["git", "show", "d94ed0e63a6eb2fb79118834a0911628ddda38a3:models/pyramid_nest_ner.py"],
            cwd=root, text=True, encoding="utf-8")
        upstream = {"__name__": "models._upstream_pyramid",
                    "__package__": "models"}
        exec(compile(source, "upstream/models/pyramid_nest_ner.py", "exec"), upstream)
        for class_name, current in (("PyramidNestNER", PyramidNestNER),
                                    ("BiPyramidNestNER", BiPyramidNestNER)):
            with self.subTest(model=class_name):
                def config():
                    return Config(token_emb_dim=8, char_emb_dim=4, hidden_dim=8,
                                  vocab_size=20, tag_vocab_size=20, max_depth=1,
                                  dropout=0, device="cpu", vocab_file=None)

                torch.manual_seed(11)
                original = upstream[class_name](config())
                torch.manual_seed(11)
                patched = current(config())
                self.assertEqual(original.state_dict().keys(), patched.state_dict().keys())
                for key in original.state_dict():
                    torch.testing.assert_close(original.state_dict()[key],
                                               patched.state_dict()[key], rtol=0, atol=0)
                for model in (original, patched):
                    model.token_embedding.token_indexing.update_vocab = False
                    model.token_embedding.char_indexing.update_vocab = False
                def batch():
                    return {"tokens": [["A", "B", "C"], ["D", "E"]],
                            "labels": [[["O", "B-G#protein", "O"], ["O", "O"]],
                                       [["B-G#DNA", "O"], ["O"]]]}

                old_out = original(batch())
                new_out = patched(batch())
                torch.testing.assert_close(old_out["loss"], new_out["loss"], rtol=0, atol=0)
                for old_logits, new_logits in zip(old_out["logits_list"], new_out["logits_list"]):
                    torch.testing.assert_close(old_logits, new_logits, rtol=0, atol=0)
                old_out["loss"].backward()
                new_out["loss"].backward()
                for (old_name, old_parameter), (new_name, new_parameter) in zip(
                        original.named_parameters(), patched.named_parameters()):
                    self.assertEqual(old_name, new_name)
                    if old_parameter.grad is None or new_parameter.grad is None:
                        self.assertIsNone(old_parameter.grad)
                        self.assertIsNone(new_parameter.grad)
                    else:
                        torch.testing.assert_close(old_parameter.grad, new_parameter.grad,
                                                   rtol=0, atol=0)
                old_predictions = original.predict_step({"tokens": batch()["tokens"]})["pred_set"]
                new_predictions = patched.predict_step({"tokens": batch()["tokens"]})["pred_set"]
                self.assertEqual(old_predictions, new_predictions)

    def test_mean_and_max_pool_use_different_pair_reduction(self):
        for name, expected in (("mean_pool", 2.0), ("max_pool", 3.0)):
            with self.subTest(name=name):
                model = PyramidNestNER(Config(token_emb_dim=8, char_emb_dim=0,
                    hidden_dim=8, vocab_size=20, tag_vocab_size=20, max_depth=1,
                    dropout=0, device="cpu", vocab_file=None, ablation=name))
                model.token_embedding.forward = lambda *args, **kwargs: (
                    [torch.tensor([[[1.0] * 8, [3.0] * 8]])],
                    torch.tensor([[True, True]]))
                model.sentence_encoding = torch.nn.Identity()
                model.norm = torch.nn.Identity()
                model.reuse_decoding = torch.nn.Identity()
                model.logits_layer = torch.nn.Identity()
                result = model.forward_step({"tokens": [["a", "b"]]})
                torch.testing.assert_close(result["logits_list"][1],
                                           torch.full((1, 1, 8), expected))

    def test_best_checkpoint_contains_all_author_vocab_files(self):
        model = self.model("none")
        trainer = PyramidNestNERTrainer.__new__(PyramidNestNERTrainer)
        trainer.max_f1 = -1.0
        trainer.evaluate_model = lambda *args, **kwargs: {
            "precision": 0.25, "recall": 0.25, "f1": 0.25,
            "confusion_dict": None}
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "best_valid")
            trainer._evaluate_during_train(model=model, trainer_target=trainer,
                                           args=SimpleNamespace(model_write_ckpt=path))
            for suffix in (".pt", ".json", ".vocab.pkl",
                           ".char_vocab.pkl", ".tag_vocab.pkl"):
                self.assertTrue(Path(path + suffix).is_file())
            loaded = PyramidNestNER.load(path)
            self.assertEqual(loaded.config.ablation, "none")

    def test_valid_only_throughput_protocol(self):
        rows = [{"tokens": ["A", "B"], "entities": [
                    {"span": [0, 1], "entity_type": "G#DNA"}]},
                {"tokens": ["C"], "entities": []}]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            valid = directory / "valid.GENIA.json"
            valid.write_text(json.dumps(rows), encoding="utf-8")
            checksum = hashlib.sha256(valid.read_bytes()).hexdigest()
            config = Config(token_emb_dim=8, char_emb_dim=0, hidden_dim=8,
                            vocab_size=20, tag_vocab_size=20, max_depth=1,
                            dropout=0, device="cpu", vocab_file=None,
                            genia_protocol="cleaned",
                            dataset_hashes={"valid": checksum})
            model = PyramidNestNER(config)
            loader = PyramidNestNERDataLoader(valid, model=model, batch_size=2,
                                               max_depth=1, allow_vocab_update=True)
            loader._collect_fn(rows)
            model.token_embedding.resize_token_embedding_to_vocab()
            model.token_embedding.token_indexing.update_vocab = False
            model.token_embedding.char_indexing.update_vocab = False
            model.pyramid_tag_indexing.tag_indexing.update_vocab = False
            checkpoint = directory / "best_valid"
            model.save(str(checkpoint))
            result = measure(checkpoint, directory, batch_size=2, repeats=1)
            self.assertEqual(result["split"], "VALID")
            self.assertEqual(result["sentences"], 2)
            self.assertGreater(result["sentences_per_second_median"], 0)


class ContextualWiringTests(unittest.TestCase):
    def test_all_six_h_variants_with_synthetic_aligned_vectors(self):
        # Shapes only. This deliberately does not impersonate pretrained vectors.
        tokens = [["A", "B"], ["D", "E"]]
        labels = [[["O", "B-G#DNA"], ["O"]],
                  [["B-G#protein", "O"], ["O"]]]
        with tempfile.TemporaryDirectory() as temporary:
            for run_id, (class_name, components, dimension) in H_VARIANTS.items():
                with self.subTest(run=run_id):
                    path = Path(temporary) / (run_id + ".pkl")
                    with path.open("wb") as stream:
                        pickle.dump({tuple(row): np.zeros((len(row), dimension),
                                                         dtype=np.float16)
                                     for row in tokens}, stream)
                    config = Config(token_emb_dim=200, char_emb_dim=60,
                                    hidden_dim=200, vocab_size=20, tag_vocab_size=20,
                                    max_depth=15, dropout=0, device="cpu",
                                    vocab_file=None, lm_emb_dim=dimension,
                                    lm_emb_path=str(path), freeze_wv=True)
                    model_cls = (BiPyramidNestNER if class_name == "BiPyramidNestNER"
                                 else PyramidNestNER)
                    model = model_cls(config)
                    model.token_embedding.token_indexing.update_vocab = False
                    model.token_embedding.char_indexing.update_vocab = False
                    model.token_embedding.token_embedding.weight.requires_grad_(False)
                    result = model({"tokens": tokens, "labels": labels})
                    self.assertTrue(torch.isfinite(result["loss"]))
                    result["loss"].backward()
                    self.assertTrue(any(p.grad is not None for p in
                                        model.sentence_encoding.parameters()))
                    self.assertEqual(model.config.lm_emb_dim, dimension)

    def test_contextual_validator_checks_every_v1_token_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            output_hashes = {}
            for split, tokens in (("train", ["A", "B"]), ("valid", ["C"])):
                path = directory / f"{split}.GENIA.json"
                path.write_text(json.dumps([{"tokens": tokens}]), encoding="utf-8")
                output_hashes[f"datasets/protocol_clean_v1/{split}.GENIA.json"] = (
                    hashlib.sha256(path.read_bytes()).hexdigest())
            (directory / "build_manifest.json").write_text(json.dumps({
                "protocol": "protocol_clean_v1", "outputs": output_hashes}),
                encoding="utf-8")
            path = directory / "H1.pkl"
            vectors = {("A", "B"): np.zeros((2, 1024), dtype=np.float16),
                       ("C",): np.zeros((1, 1024), dtype=np.float16)}
            with path.open("wb") as stream:
                pickle.dump(vectors, stream)
            evidence = validate_contextual("H1", path, directory, write_sidecar=True)
            self.assertEqual(evidence["unique_sentences"], 2)
            self.assertTrue(path.with_suffix(".pkl.json").is_file())
            vectors.pop(("C",))
            with path.open("wb") as stream:
                pickle.dump(vectors, stream)
            with self.assertRaisesRegex(ValueError, "Token-key mismatch"):
                validate_contextual("H1", path, directory)


if __name__ == "__main__":
    unittest.main()
