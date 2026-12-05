import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from runs.network_debug import NetworkMonitor


class NetworkDebugTests(unittest.TestCase):
    def test_pyramid_step_matches_with_monitor(self):
        from models import Config, PyramidNestNER

        def make():
            torch.manual_seed(7)
            model = PyramidNestNER(Config(token_emb_dim=8, char_emb_dim=4,
                hidden_dim=8, max_depth=1, vocab_size=20, tag_vocab_size=20,
                dropout=0.4, device="cpu", vocab_file=None, optimizer="sgd", lr=0.01))
            model.token_embedding.token_indexing.update_vocab = False
            model.token_embedding.char_indexing.update_vocab = False
            return model

        def batch():
            return {"tokens": [["A", "B", "C"]],
                    "labels": [[["B-G#protein", "O", "O"], ["O", "O"]]]}

        with tempfile.TemporaryDirectory() as directory:
            plain, checked = make(), make()
            checked._network_debug = NetworkMonitor(checked, checked.optimizer,
                                                     Path(directory) / "debug.jsonl", every=1)
            torch.manual_seed(99)
            plain_loss = plain.train_step(batch())["loss"].detach().clone()
            plain_rng = torch.random.get_rng_state().clone()
            torch.manual_seed(99)
            checked_loss = checked.train_step(batch())["loss"].detach().clone()
            checked_rng = torch.random.get_rng_state().clone()
            torch.testing.assert_close(plain_loss, checked_loss, rtol=0, atol=0)
            torch.testing.assert_close(plain_rng, checked_rng, rtol=0, atol=0)
            for key in plain.state_dict():
                torch.testing.assert_close(plain.state_dict()[key], checked.state_dict()[key],
                                           rtol=0, atol=0)
            records = Path(directory, "debug.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)
            debug = json.loads(records[0])
            self.assertEqual(debug["missing_trainable_gradients"], [])
            self.assertEqual(set(debug["expected_inactive_trainable_parameters"]),
                             {"reduce_dim.weight", "reduce_dim.bias"})
            checked._network_debug.close()

    def _step(self, instrumented, path):
        torch.manual_seed(42)
        model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        monitor = NetworkMonitor(model, optimizer, path, every=1) if instrumented else None
        optimizer.zero_grad()
        if monitor:
            monitor.start()
        loss = model(torch.tensor([[1.0, 2.0, 3.0]])).square().sum()
        loss.backward()
        if monitor:
            monitor.capture_preclip()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if monitor:
            monitor.finish(loss, clip_limit=5.0)
            monitor.close()
        return {k: v.detach().clone() for k, v in model.state_dict().items()}, torch.random.get_rng_state()

    def test_monitor_preserves_step_and_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "debug.jsonl"
            plain, plain_rng = self._step(False, path)
            checked, checked_rng = self._step(True, path)
            for key in plain:
                torch.testing.assert_close(plain[key], checked[key], rtol=0, atol=0)
            torch.testing.assert_close(plain_rng, checked_rng, rtol=0, atol=0)
            row = json.loads(path.read_text().splitlines()[0])
            self.assertTrue(row["zeroed_before_backward"])
            self.assertTrue(row["activations"])
            self.assertTrue(row["gradient_norm_by_group"])
            self.assertTrue(row["parameter_samples"])
            self.assertFalse(row["loss_nonfinite"])

    def test_nonfinite_is_logged_without_tensor_dump(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "debug.jsonl"
            model = nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            monitor = NetworkMonitor(model, optimizer, path, every=1)
            optimizer.zero_grad()
            monitor.start()
            loss = model(torch.tensor([[float("nan")]])).sum()
            loss.backward()
            monitor.capture_preclip()
            optimizer.step()
            monitor.finish(loss)
            monitor.close()
            row = json.loads(path.read_text().splitlines()[0])
            self.assertTrue(row["loss_nonfinite"])
            self.assertIsNone(row["loss"])
            self.assertTrue(row["activation_nonfinite"])
            self.assertTrue(row["nonfinite_parameters_or_gradients"])


if __name__ == "__main__":
    unittest.main()
