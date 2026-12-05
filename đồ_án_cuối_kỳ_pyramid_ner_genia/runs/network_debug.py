"""Optional, sampled scalar diagnostics. Set NETWORK_DEBUG=1 to enable.

Writes JSONL beside a run's checkpoints. No tensor or secret is persisted.
The monitor never changes gradients, parameters, optimizer state, or RNG.
"""

import json
import math
import os
from pathlib import Path

import torch
from torch import nn


def enabled():
    return os.getenv("NETWORK_DEBUG", "0") == "1"


def _tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _tensor(item)
            if found is not None:
                return found
    return None


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _stats(value):
    tensor = _tensor(value)
    if tensor is None or not tensor.numel():
        return None
    with torch.no_grad():
        x = tensor.detach().float()
        finite = torch.isfinite(x)
        good = x[finite]
        return {"shape": list(x.shape), "dtype": str(tensor.dtype),
                "device": str(tensor.device), "nonfinite": int((~finite).sum()),
                "mean": float(good.mean()) if good.numel() else None,
                "std": float(good.std(unbiased=False)) if good.numel() else None,
                "min": float(good.min()) if good.numel() else None,
                "max": float(good.max()) if good.numel() else None}


class NetworkMonitor:
    def __init__(self, model, optimizer, path, every=None):
        self.model, self.optimizer = model, optimizer
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every = int(every or os.getenv("NETWORK_DEBUG_EVERY", "100"))
        if self.every < 1:
            raise ValueError("NETWORK_DEBUG_EVERY must be positive")
        self.step = 0
        self.active = False
        self.activations = {}
        self.handles = []
        self.preclip_norm = None
        self.before = {}
        for name, module in model.named_modules():
            if len(self.handles) >= 16:
                break
            if isinstance(module, (nn.Linear, nn.LSTM, nn.LayerNorm)):
                self.handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def capture(_module, _inputs, output):
            if self.active and name not in self.activations:
                self.activations[name] = _stats(output)
        return capture

    def start(self):
        self.step += 1
        self.active = self.step == 1 or self.step % self.every == 0
        if not self.active:
            return
        self.activations = {}
        self.preclip_norm = None
        self.zeroed = all(p.grad is None or not torch.count_nonzero(p.grad)
                          for p in self.model.parameters())
        # At most 2048 values per trainable parameter; no full tensor snapshot.
        self.before = {name: p.detach().flatten()[:2048].clone()
                       for name, p in self.model.named_parameters() if p.requires_grad}

    def capture_preclip(self):
        if self.active:
            self.preclip_norm = self._grad_norm()

    def _grad_norm(self):
        total = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().float().norm()) ** 2
        return math.sqrt(total)

    def finish(self, loss, clip_limit=None):
        if not self.active:
            return
        groups, weights, missing, expected_inactive, frozen, nonfinite = {}, {}, [], [], [], []
        updates = {}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                frozen.append(name)
                continue
            if p.grad is None:
                if (getattr(getattr(self.model, "config", None), "lm_emb_dim", None) == 0
                        and name.startswith("reduce_dim.")):
                    expected_inactive.append(name)
                else:
                    missing.append(name)
                continue
            grad = p.grad.detach()
            if not torch.isfinite(grad).all() or not torch.isfinite(p).all():
                nonfinite.append(name)
            group = name.split(".")[0]
            groups[group] = groups.get(group, 0.0) + float(grad.float().norm()) ** 2
            weights[group] = weights.get(group, 0.0) + float(p.detach().float().norm()) ** 2
            old = self.before[name]
            new = p.detach().flatten()[:len(old)]
            change = float((new - old).float().norm())
            weight = float(new.float().norm())
            updates[name] = {"update_norm_sample": _finite(change),
                             "weight_norm_sample": _finite(weight),
                             "update_to_weight_sample": _finite(change / weight) if weight else None}
        postclip = self._grad_norm()
        row = {"step": self.step, "loss": _finite(loss.detach()),
               "train_mode": bool(self.model.training), "zeroed_before_backward": bool(self.zeroed),
               "global_gradient_norm_preclip": _finite(self.preclip_norm) if self.preclip_norm is not None else None,
               "global_gradient_norm_postclip": _finite(postclip),
               "gradient_norm_by_group": {k: _finite(math.sqrt(v)) for k, v in groups.items()},
               "weight_norm_by_group": {k: _finite(math.sqrt(v)) for k, v in weights.items()},
               "clip_limit": clip_limit,
               "clipped": bool(self.preclip_norm is not None and clip_limit is not None
                               and self.preclip_norm > clip_limit),
               "learning_rates": [g["lr"] for g in self.optimizer.param_groups],
               "gradient_vanishing": bool(math.isfinite(postclip) and postclip < 1e-8),
               "gradient_exploding": bool(math.isfinite(postclip) and postclip > 1e3),
               "activations": self.activations, "parameter_samples": updates,
               "frozen_parameters": frozen, "missing_trainable_gradients": missing,
               "expected_inactive_trainable_parameters": expected_inactive,
               "nonfinite_parameters_or_gradients": nonfinite,
               "loss_nonfinite": not math.isfinite(float(loss.detach())),
               "activation_nonfinite": [k for k, v in self.activations.items()
                                        if v and v["nonfinite"]]}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.active = False
        self.before = {}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
