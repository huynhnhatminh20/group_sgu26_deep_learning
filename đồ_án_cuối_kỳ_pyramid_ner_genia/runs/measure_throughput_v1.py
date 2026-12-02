"""Measure Pyramid inference throughput on locked VALID; never opens TEST."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from data.pyramid_nest_ner_data import PyramidNestNERDataLoader
from models import BiPyramidNestNER, Config, PyramidNestNER


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measure(checkpoint, data_dir, device="cpu", batch_size=64, repeats=3):
    checkpoint = Path(checkpoint)
    data_dir = Path(data_dir)
    config = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if config.get("genia_protocol") != "cleaned":
        raise ValueError("Throughput requires a cleaned GENIA V1 checkpoint")
    valid = data_dir / "valid.GENIA.json"
    if config["dataset_hashes"]["valid"] != sha256(valid):
        raise ValueError("Checkpoint and VALID SHA-256 differ")
    # Read the saved model shape from state_dict rather than infer it from run ID.
    state = torch.load(str(checkpoint) + ".pt", map_location="cpu", weights_only=True)
    model_cls = (BiPyramidNestNER if "split_layer.conv.weight" in state
                 else PyramidNestNER)
    config["device"] = device
    model = model_cls(Config(**config))
    model.load_ckpt(str(checkpoint))
    model.eval()
    loader = PyramidNestNERDataLoader(valid, model=model, batch_size=batch_size,
                                      shuffle=False, num_workers=0,
                                      max_depth=model.config.max_depth)
    def synchronize():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        first = next(iter(loader))
        model.predict_step(first)
        synchronize()
        times = []
        sentence_count = 0
        token_count = 0
        for _ in range(repeats):
            total = 0.0
            sentences = 0
            tokens = 0
            for batch in loader:
                synchronize()
                start = time.perf_counter()
                model.predict_step(batch)
                synchronize()
                total += time.perf_counter() - start
                sentences += len(batch["tokens"])
                tokens += sum(map(len, batch["tokens"]))
            times.append(total)
            sentence_count, token_count = sentences, tokens
    return {"split": "VALID", "protocol": "protocol_clean_v1",
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(str(checkpoint) + ".pt"),
            "valid_sha256": sha256(valid), "model": model_cls.__name__,
            "L": model.config.max_depth + 1, "batch_size": batch_size,
            "device": str(device), "warmup_batches": 1, "repeats": repeats,
            "timing": "model.predict_step only; excludes DataLoader/collation",
            "seconds_per_repeat": times, "sentences": sentence_count,
            "tokens": token_count, "sentences_per_second_median":
            sentence_count / statistics.median(times),
            "tokens_per_second_median": token_count / statistics.median(times)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Pyramid checkpoint prefix without .pt")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/protocol_clean_v1"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = measure(args.checkpoint, args.data_dir, args.device,
                     args.batch_size, args.repeats)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
