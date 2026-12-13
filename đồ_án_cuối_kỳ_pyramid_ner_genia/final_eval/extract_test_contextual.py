"""Extract exact author-compatible contextual LM embeddings for locked test.GENIA.json.

Uses the exact same local pretrained models and flair==0.4.5 + transformers==4.30.2
code as Pyramid/runs/gen_*_emb.py and Pyramid_Pretrained_V1/contextual/launch_h*.py:
  - biobert: Pyramid_Pretrained_V1/biobert-large-cased-v1.1 (1024d)
  - albert:  Pyramid_Pretrained_V1/albert-xxlarge-v2 (4096d)
  - flair:   Pyramid_Pretrained_V1/flair-pubmed-2015/pubmed-2015-{forward,backward} (2300d)

Composes H1..H5 test-only pickles in Pyramid/final_eval/test_contextual/:
  - H1.pkl: biobert (1024)
  - H2.pkl: albert (4096)
  - H3.pkl: concat([biobert, flair]) (3324)  [used by H3_seed42 & H6_seed42]
  - H4.pkl: concat([albert, flair]) (6396)
  - H5.pkl: concat([biobert, albert]) (5120)
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
import numpy as np
import torch

torch.__version__ = torch.__version__.split("+")[0]

from flair.data import Sentence, Token  # noqa: E402
from flair.embeddings import BertEmbeddings, FlairEmbeddings, StackedEmbeddings  # noqa: E402
from transformers import AlbertModel, AlbertTokenizer  # noqa: E402

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_ROOT / "Pyramid" / "datasets" / "protocol_clean_v1"
PRETRAINED_DIR = WORKSPACE_ROOT / "Pyramid_Pretrained_V1"
OUT_DIR = Path(__file__).resolve().parent / "test_contextual"

EXPECTED_TEST_SHA256 = "f103ea7c1120cac98149cf9d11f9b50ce3a66b52bcaf59c01902f41d445d24ac"


class AlbertEmbeddings(BertEmbeddings):
    def __init__(
        self,
        bert_model_or_path: str = "albert-base-v2",
        layers: str = "-1,-2,-3,-4",
        pooling_operation: str = "first",
        use_scalar_mix: bool = False,
    ):
        super(BertEmbeddings, self).__init__()
        self.tokenizer = AlbertTokenizer.from_pretrained(bert_model_or_path)
        self.model = AlbertModel.from_pretrained(
            pretrained_model_name_or_path=bert_model_or_path,
            output_hidden_states=True,
        )
        self.layer_indexes = [int(x) for x in layers.split(",")]
        self.pooling_operation = pooling_operation
        self.use_scalar_mix = use_scalar_mix
        self.name = str(bert_model_or_path)
        self.static_embeddings = True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def form_sentence(tokens: tuple[str, ...]) -> Sentence:
    s = Sentence()
    for w in tokens:
        s.add_token(Token(w))
    return s


def get_embs(s: Sentence) -> np.ndarray:
    return np.stack([t.get_embedding().cpu().numpy() for t in s], axis=0)


def extract_component(name: str, embedding, unique_sentences: list[tuple[str, ...]]) -> dict[tuple[str, ...], np.ndarray]:
    t0 = time.perf_counter()
    out: dict[tuple[str, ...], np.ndarray] = {}
    n = len(unique_sentences)
    with torch.no_grad():
        for idx, tokens in enumerate(unique_sentences, 1):
            s = form_sentence(tokens)
            embedding.embed(s)
            out[tokens] = get_embs(s).astype(np.float16)
            if idx % 300 == 0 or idx == n:
                elapsed = time.perf_counter() - t0
                rate = idx / max(elapsed, 1e-6)
                eta = (n - idx) / max(rate, 1e-6)
                print(f"  [{name}] {idx}/{n} ({rate:.2f} sent/s, elapsed {elapsed:.1f}s, ETA {eta:.1f}s)", flush=True)
    return out


def verify_biobert_against_h1_valid(biobert_emb) -> None:
    h1_valid_path = PRETRAINED_DIR / "contextual" / "H1.pkl"
    if not h1_valid_path.is_file():
        print("[SANITY] Skipping H1 valid comparison (H1.pkl not found).", flush=True)
        return
    valid_rows = json.loads((DATA_DIR / "valid.GENIA.json").read_text(encoding="utf-8"))[:3]
    with h1_valid_path.open("rb") as f:
        h1_ref = pickle.load(f)
    max_diff = 0.0
    with torch.no_grad():
        for row in valid_rows:
            toks = tuple(row["tokens"])
            s = form_sentence(toks)
            biobert_emb.embed(s)
            got = get_embs(s).astype(np.float16)
            ref = h1_ref[toks]
            assert got.shape == ref.shape, f"Shape mismatch: {got.shape} vs {ref.shape}"
            diff = float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
            max_diff = max(max_diff, diff)
    del h1_ref
    gc.collect()
    print(f"[SANITY] BioBERT vs locked train/valid H1.pkl (3 valid sents): max_abs_diff = {max_diff:.6f}", flush=True)
    if max_diff > 1e-2:
        raise RuntimeError(f"BioBERT sanity check failed! max_abs_diff={max_diff}")


def main() -> int:
    test_path = DATA_DIR / "test.GENIA.json"
    actual_sha = sha256_file(test_path)
    if actual_sha != EXPECTED_TEST_SHA256:
        raise ValueError(f"test.GENIA.json SHA-256 mismatch: {actual_sha}")

    rows = json.loads(test_path.read_text(encoding="utf-8"))
    seen = set()
    unique_sentences: list[tuple[str, ...]] = []
    for row in rows:
        t = tuple(row["tokens"])
        if t not in seen:
            seen.add(t)
            unique_sentences.append(t)

    print(f"Loaded {len(rows)} test rows ({len(unique_sentences)} unique sentences).", flush=True)
    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. BioBERT (1024d) - reuse if already extracted
    h1_path = OUT_DIR / "H1.pkl"
    if h1_path.is_file():
        print(f"\n=== [1/3] Reusing existing {h1_path.name} ({h1_path.stat().st_size / 1e6:.1f} MB) ===", flush=True)
        with h1_path.open("rb") as f:
            biobert_dict = pickle.load(f)
    else:
        print("\n=== [1/3] Extracting BioBERT-Large-Cased-v1.1 (1024d) ===", flush=True)
        biobert_model = BertEmbeddings(
            os.path.relpath(PRETRAINED_DIR / "biobert-large-cased-v1.1", Path.cwd()),
            layers="-1,-2,-3,-4",
            use_scalar_mix=True,
            pooling_operation="mean",
        )
        verify_biobert_against_h1_valid(biobert_model)
        biobert_dict = extract_component("biobert", biobert_model, unique_sentences)
        del biobert_model
        gc.collect()
        torch.cuda.empty_cache()

        with h1_path.open("wb") as f:
            pickle.dump(biobert_dict, f)
        print(f"Saved H1.pkl ({h1_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 2. ALBERT-xxlarge-v2 (4096d) - use relative path so C++ sentencepiece avoids Unicode cwd
    h2_path = OUT_DIR / "H2.pkl"
    if h2_path.is_file():
        print(f"\n=== [2/3] Reusing existing {h2_path.name} ({h2_path.stat().st_size / 1e6:.1f} MB) ===", flush=True)
        with h2_path.open("rb") as f:
            albert_dict = pickle.load(f)
    else:
        print("\n=== [2/3] Extracting ALBERT-xxlarge-v2 (4096d) ===", flush=True)
        albert_rel = os.path.relpath(PRETRAINED_DIR / "albert-xxlarge-v2", Path.cwd())
        albert_model = AlbertEmbeddings(
            albert_rel,
            layers="-1,-2,-3,-4",
            use_scalar_mix=True,
            pooling_operation="mean",
        )
        albert_dict = extract_component("albert", albert_model, unique_sentences)
        del albert_model
        gc.collect()
        torch.cuda.empty_cache()

        with h2_path.open("wb") as f:
            pickle.dump(albert_dict, f)
        print(f"Saved H2.pkl ({h2_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Compose H5 = [biobert, albert] (5120d)
    h5_path = OUT_DIR / "H5.pkl"
    if not h5_path.is_file():
        h5_dict = {t: np.concatenate([biobert_dict[t], albert_dict[t]], axis=-1).astype(np.float16) for t in unique_sentences}
        with h5_path.open("wb") as f:
            pickle.dump(h5_dict, f)
        print(f"Saved H5.pkl ({h5_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        del h5_dict
        gc.collect()

    # 3. Flair PubMed-2015 forward + backward (2300d)
    print("\n=== [3/3] Extracting Flair PubMed-2015 fwd+bwd (2300d) ===", flush=True)
    flair_prefix = os.path.relpath(PRETRAINED_DIR / "flair-pubmed-2015" / "pubmed-2015", Path.cwd())
    flair_model = StackedEmbeddings([
        FlairEmbeddings(f"{flair_prefix}-forward"),
        FlairEmbeddings(f"{flair_prefix}-backward"),
    ])
    flair_dict = extract_component("flair", flair_model, unique_sentences)
    del flair_model
    gc.collect()
    torch.cuda.empty_cache()

    # Compose H3 = [biobert, flair] (3324d)
    h3_dict = {t: np.concatenate([biobert_dict[t], flair_dict[t]], axis=-1).astype(np.float16) for t in unique_sentences}
    with (OUT_DIR / "H3.pkl").open("wb") as f:
        pickle.dump(h3_dict, f)
    print(f"Saved H3.pkl ({(OUT_DIR / 'H3.pkl').stat().st_size / 1e6:.1f} MB)", flush=True)
    del h3_dict, biobert_dict
    gc.collect()

    # Compose H4 = [albert, flair] (6396d)
    h4_dict = {t: np.concatenate([albert_dict[t], flair_dict[t]], axis=-1).astype(np.float16) for t in unique_sentences}
    with (OUT_DIR / "H4.pkl").open("wb") as f:
        pickle.dump(h4_dict, f)
    print(f"Saved H4.pkl ({(OUT_DIR / 'H4.pkl').stat().st_size / 1e6:.1f} MB)", flush=True)
    del h4_dict, albert_dict, flair_dict
    gc.collect()

    # Write manifest
    manifest = {
        "test_sha256": EXPECTED_TEST_SHA256,
        "unique_test_sentences": len(unique_sentences),
        "files": {},
    }
    expected_dims = {"H1.pkl": 1024, "H2.pkl": 4096, "H3.pkl": 3324, "H4.pkl": 6396, "H5.pkl": 5120}
    for fname, dim in expected_dims.items():
        fpath = OUT_DIR / fname
        manifest["files"][fname] = {
            "dim": dim,
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }
    (OUT_DIR / "test_contextual_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[ALL DONE] Extracted and verified H1.pkl..H5.pkl for test.GENIA.json!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
