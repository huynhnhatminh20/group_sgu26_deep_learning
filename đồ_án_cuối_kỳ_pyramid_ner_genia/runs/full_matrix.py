"""Locked GENIA V1 experiment definitions; this module never starts training."""

from pathlib import Path


BIO_SHA256 = "8ccc18c568dd9b754e622af2aaa116b8c200537da38d2119cbc89a15714bf050"
PROTOCOL = "protocol_clean_v1"
SEEDS = (42, 43, 44)
H_VARIANTS = {
    "H1": ("PyramidNestNER", ("biobert",), 1024),
    "H2": ("PyramidNestNER", ("albert",), 4096),
    "H3": ("PyramidNestNER", ("biobert", "flair"), 3324),
    "H4": ("PyramidNestNER", ("albert", "flair"), 6396),
    # The author's gen_albert_bert_emb.py concatenates BERT before ALBERT.
    "H5": ("PyramidNestNER", ("biobert", "albert"), 5120),
    "H6": ("BiPyramidNestNER", ("biobert", "flair"), 3324),
}
CONTEXTUAL_MODEL_IDS = {
    "biobert": "dmis-lab/biobert-large-cased-v1.1",
    "albert": "albert-xxlarge-v2",
    "flair": "pubmed",
}
ABLATIONS = {
    "A1": "no_char",
    "A2": "no_layernorm",
    "A3": "independent_decoder",
    "A4": "mean_pool",
    "A5": "max_pool",
}


def rows():
    """Return the 31 approved runs in the order supplied by the project."""
    specs = (
        ("B0", "JuLayeredBiLSTMCRF", None),
        ("R0", "PyramidNestNER", 16),
        ("R1", "BiPyramidNestNER", 16),
        ("O1", "PyramidNestNER", 4),
        ("O2", "PyramidNestNER", 8),
        ("O3", "PyramidNestNER", 32),
    )
    result = []
    for seed in SEEDS:
        for experiment, model, depth in specs:
            result.append(_row(experiment, seed, model, depth))
    for experiment, (model, components, dim) in H_VARIANTS.items():
        result.append(_row(experiment, 42, model, 16,
                           lm_components=components, lm_emb_dim=dim))
    for experiment, ablation in ABLATIONS.items():
        result.append(_row(experiment, 42, "PyramidNestNER", 16,
                           ablation=ablation))
    for experiment, lr in (("T1", 0.005), ("T2", 0.02)):
        result.append(_row(experiment, 42, "PyramidNestNER", 16, lr=lr))
    assert len(result) == 31
    assert len({(r["id"], r["seed"]) for r in result}) == 31
    return result


def _row(experiment, seed, model, depth, lm_components=(), lm_emb_dim=0,
         ablation="none", lr=None):
    is_b0 = experiment == "B0"
    group = ("RQ1" if experiment in ("B0", "R0", "R1") else
             "RQ2" if experiment.startswith("O") else "SUPPLEMENTARY")
    return {
        "id": experiment, "seed": seed, "model": model, "L": depth,
        "protocol": PROTOCOL, "group": group,
        "source": ("Ju et al. 2018 source-guided PyTorch port" if is_b0 else
                   "Pyramid Table 4 ACE2005 to GENIA" if group == "RQ2" else
                   "Pyramid Table 5 ACE2005 to GENIA" if experiment.startswith("A") else
                   "Project learning-rate sensitivity" if experiment.startswith("T") else
                   "Pyramid Table 3 GENIA"),
        "ablation": ablation, "lm_components": list(lm_components),
        "lm_emb_dim": lm_emb_dim, "word_emb_dim": 200, "word_frozen": True,
        "char_emb_dim": 0 if ablation == "no_char" else 60,
        "optimizer": "Adam" if is_b0 else "SGD",
        "lr": 0.0001 if is_b0 else 0.01 if lr is None else lr,
        "batch_size": 10 if is_b0 else 64,
        "dropout": 0.5 if is_b0 else 0.45 if lm_components else 0.4,
        "max_epochs": 20 if is_b0 else 200,
        "early_stopping": ("Chainer last-five monotone non-increase" if is_b0
                           else {"min_epochs": 30, "patience": 20, "min_delta": 0}),
        "selection": "best VALID entity exact-match micro F1",
        "test_policy": "final-evaluation-only",
        "dataset_dir": f"datasets/{PROTOCOL}",
        "contextual_file": (f"contextual/{'H3' if experiment == 'H6' else experiment}.pkl"
                            if lm_components else None),
        "output_dir": f"runs/results/{experiment}/seed{seed}",
        "status": "COMPLETED" if seed == 42 and experiment in ("B0", "R0") else "PENDING",
    }


def command(row, python, source_root, bio_path, output_root,
            contextual_path=None, device="cpu"):
    """Build one explicit command; no shell interpolation and no TEST scoring."""
    source_root = Path(source_root)
    output = Path(output_root) / row["id"] / f"seed{row['seed']}"
    if row["id"] == "B0":
        return [str(python), "-u", "-m", "baselines.ju2018.train",
                "--data-dir", str(source_root / row["dataset_dir"]),
                "--embeddings", str(bio_path), "--output", str(output),
                "--epochs", "20", "--batch-size", "10",
                "--seed", str(row["seed"]), "--device", device]
    cmd = [str(python), "-u", "train_ner.py",
           "--model_class", row["model"], "--dataset", "GENIA",
           "--genia_protocol", "cleaned", "--pretrained_wv", str(bio_path),
           "--seed", str(row["seed"]), "--device", device,
           "--model_write_ckpt", str(output / "best_valid"),
           "--batch_size", str(row["batch_size"]), "--max_depth", str(row["L"] - 1),
           "--max_epoches", str(row["max_epochs"]),
           "--optimizer", "sgd", "--lr", str(row["lr"]),
           "--dropout", str(row["dropout"]), "--decay_rate", "0.05",
           "--hidden_dim", "200", "--token_emb_dim", "200",
           "--char_emb_dim", str(row["char_emb_dim"]), "--char_encoder", "lstm",
           "--tag_form", "iob2", "--tag_vocab_size", "100",
           "--vocab_size", "20000", "--cased", "1", "--freeze_wv", "1",
           "--num_workers", "0", "--early_stopping_min_epochs", "30",
           "--early_stopping_patience", "20", "--early_stopping_min_delta", "0",
           "--ablation", row["ablation"], "--lm_emb_dim", str(row["lm_emb_dim"])]
    if row["lm_components"]:
        if contextual_path is None:
            raise ValueError(f"{row['id']} requires contextual embeddings")
        cmd += ["--lm_emb_path", str(contextual_path)]
    return cmd


def contextual_command(row, python, source_root, output):
    """Invoke the author's LM generator on locked TRAIN+VALID, unchanged math."""
    run_id = "H3" if row["id"] == "H6" else row["id"]
    script = {
        "H1": "gen_bert_emb.py", "H2": "gen_albert_emb.py",
        "H3": "gen_bert_flair_emb.py", "H4": "gen_albert_flair_emb.py",
        "H5": "gen_albert_bert_emb.py",
    }.get(run_id)
    if script is None:
        raise ValueError("Contextual generator applies only to H1...H6")
    cmd = [str(python), str(Path(source_root) / "runs" / script),
           "--dataset", "GENIA",
           "--data_dir", str(Path(source_root) / "datasets" / PROTOCOL),
           "--splits", "train", "valid",
           "--lm_emb_save_path", str(output)]
    if run_id in ("H1", "H3"):
        cmd += ["--model_name", CONTEXTUAL_MODEL_IDS["biobert"]]
    if run_id in ("H2", "H4"):
        cmd += ["--model_name", CONTEXTUAL_MODEL_IDS["albert"]]
    if run_id in ("H3", "H4"):
        cmd += ["--flair_name", CONTEXTUAL_MODEL_IDS["flair"]]
    if run_id == "H5":
        cmd += ["--bert_name", CONTEXTUAL_MODEL_IDS["biobert"],
                "--albert_name", CONTEXTUAL_MODEL_IDS["albert"]]
    return cmd


def validate_rows():
    rows_ = rows()
    assert [r["seed"] for r in rows_[:18]] == [42] * 6 + [43] * 6 + [44] * 6
    assert sum(r["group"] != "SUPPLEMENTARY" for r in rows_) == 18
    assert sum(bool(r["lm_components"]) for r in rows_) == 6
    assert sum(r["ablation"] != "none" for r in rows_) == 5
    assert sum(r["id"].startswith("T") for r in rows_) == 2
    assert len({r["output_dir"] for r in rows_}) == 31
    return rows_
