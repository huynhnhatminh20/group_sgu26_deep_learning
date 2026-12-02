"""One TRAIN mini-batch CPU check for a locked V1 run; no optimizer step."""

import argparse
import json
from pathlib import Path
import tempfile

import torch

from runs.full_matrix import BIO_SHA256
from runs.validate_contextual_v1 import sha256, validate


def preflight(run, source, bio, contextual=None):
    source, bio = Path(source), Path(bio)
    data_dir = source / run["dataset_dir"]
    manifest = json.loads((data_dir / "build_manifest.json").read_text(encoding="utf-8"))
    assert run["protocol"] == manifest["protocol"] == "protocol_clean_v1"
    for split in ("train", "valid"):
        actual = sha256(data_dir / f"{split}.GENIA.json")
        assert actual == run["dataset_sha256"][split]
        assert actual == manifest["outputs"][f"datasets/protocol_clean_v1/{split}.GENIA.json"]
    assert sha256(bio) == run["biowordvec_sha256"] == BIO_SHA256
    if run["lm_components"]:
        assert contextual is not None
        evidence = validate(run["id"], contextual, data_dir)
        assert evidence["dimension"] == run["lm_emb_dim"]
    else:
        assert contextual is None

    if run["id"] == "B0":
        from baselines.ju2018.data import Vocab, load_biowordvec, load_rows
        from baselines.ju2018.model import ModelConfig
        from baselines.ju2018.train import make_model, save_checkpoint, load_checkpoint

        train_rows = load_rows(data_dir / "train.GENIA.json")
        valid_rows = load_rows(data_dir / "valid.GENIA.json")
        assert train_rows and valid_rows
        vocab = Vocab.fit(train_rows)
        config = ModelConfig(word_dim=200, char_dim=25, dropout=run["dropout"])
        model = make_model(vocab, config)
        load_biowordvec(model, vocab, bio, BIO_SHA256)
        batch = [vocab.encode(row) for row in train_rows[:2]]
        result = model(batch)
        loss = result["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert not model.word_embedding.weight.requires_grad
        assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "preflight.pt"
            save_checkpoint(path, model, vocab, config, run["dataset_sha256"],
                            0, {"precision": 0.0, "recall": 0.0, "f1": 0.0})
            restored, _, _ = load_checkpoint(path, data_dir=data_dir)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    else:
        from data.pyramid_nest_ner_data import PyramidNestNERTrainer
        from models import Config
        from models.pyramid_nest_ner import PyramidNestNER, BiPyramidNestNER

        config = Config(token_emb_dim=200, char_emb_dim=run["char_emb_dim"],
                        hidden_dim=200, max_depth=run["L"] - 1,
                        vocab_size=20000, vocab_file=None, tag_vocab_size=100,
                        tag_form="iob2", cased=True, device="cpu",
                        dropout=run["dropout"], optimizer="sgd", lr=run["lr"],
                        char_encoder="lstm", freeze_wv=True,
                        lm_emb_dim=run["lm_emb_dim"], lm_emb_path=contextual,
                        ablation=run["ablation"], genia_protocol="cleaned",
                        dataset_hashes=run["dataset_sha256"],
                        pretrained_wv_sha256=BIO_SHA256)
        cls = {"PyramidNestNER": PyramidNestNER,
               "BiPyramidNestNER": BiPyramidNestNER}[run["model"]]
        model = cls(config)
        trainer = PyramidNestNERTrainer(
            train_path=str(data_dir / "train.GENIA.json"),
            valid_path=str(data_dir / "valid.GENIA.json"),
            test_path=str(data_dir / "test.GENIA.json"),
            model=model, batch_size=2, shuffle=False, num_workers=0,
            tag_form="iob2", max_depth=run["L"] - 1)
        assert len(trainer.train.dataset) and len(trainer.valid.dataset)
        model.token_embedding.load_biowordvec(bio)
        batch = next(iter(trainer.train))
        loss = model(batch)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert not model.token_embedding.token_embedding.weight.requires_grad
        assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "preflight")
            model.save_ckpt(path)
            before = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model.load_ckpt(path)
            for key, value in before.items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    return {"run": f"{run['id']}_seed{run['seed']}", "device": "cpu",
            "train_valid_loaded": True, "forward_backward": True,
            "word_frozen": True, "checkpoint_roundtrip": True,
            "test_evaluated": False, "optimizer_steps": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bio", type=Path, required=True)
    parser.add_argument("--contextual", type=Path)
    args = parser.parse_args()
    run = json.loads((args.source / "run_manifests" / f"{args.run}.json").read_text(encoding="utf-8"))
    assert args.run == f"{run['id']}_seed{run['seed']}"
    print(json.dumps(preflight(run, args.source, args.bio, args.contextual), indent=2))


if __name__ == "__main__":
    main()
