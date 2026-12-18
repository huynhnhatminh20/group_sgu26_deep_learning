"""Streamlit UI — Pyramid Nested NER demo trên GENIA (READ-ONLY).

Chạy:  streamlit run demo_ui/streamlit_app.py

- Inference: nạp checkpoint thật, không huấn luyện lại, không tính lại metric.
- So sánh: đọc số TEST đã nghiệm thu trong Pyramid/final_eval/results/.
- Không ghi vào bất kỳ thư mục nào của Pyramid/.
"""

from __future__ import annotations

import csv
import html
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("WANDB_SILENT", "true")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# Pyramid/utils/cuda.py imports gpustat at module level for GPU-selection helpers.
# Demo chỉ inference nên không cần package đó; stub tối thiểu để import không lỗi
# mà KHÔNG sửa source Pyramid và KHÔNG cài thêm dependency.
try:
    import gpustat  # noqa: F401
except ModuleNotFoundError:
    import types
    _gpustat_stub = types.ModuleType("gpustat")
    _gpustat_stub.new_query = lambda: types.SimpleNamespace(gpus=[])
    sys.modules["gpustat"] = _gpustat_stub

import altair as alt
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent.parent
PYRAMID = ROOT / "Pyramid"
CKPT_ROOT = PYRAMID / "final_eval" / "checkpoints"
DATA_DIR = PYRAMID / "datasets" / "protocol_clean_v1"
RESULTS_CSV = PYRAMID / "final_eval" / "results" / "final_test_results_v1.csv"
RESULTS_MD = PYRAMID / "final_eval" / "results" / "final_test_summary_tables.md"
sys.path.insert(0, str(PYRAMID))

CONTEXTUAL_PKL = {
    "H1": ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h1_v1" / "H1.pkl",
    "H2": ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h2_v1" / "H2.pkl",
    "H3": ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h3_v1" / "H3.pkl",
    "H4": ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h4_v1" / "H4.pkl",
    "H5": ROOT / "Pyramid_Kaggle_Full_V1_Upload" / "contextual_h5_v1" / "H5.pkl",
}
CONTEXTUAL_PKL["H6"] = CONTEXTUAL_PKL["H3"]  # collect_all_checkpoints.py:73

FAMILY_ORDER = [
    "B0_convergence", "R0", "R1", "O1", "O2", "O3",
    "Full_L4", "Full_L8", "Full_L32",
    "H1", "H2", "H3", "H4", "H5", "H6",
    "A1", "A2", "A3", "A4", "A5", "T1", "T2",
]
FULL_FAMILIES = {"R1", "Full_L4", "Full_L8", "Full_L32", "H6"}
GROUP = {
    "B0_convergence": "baseline", "R0": "basic", "R1": "full",
    "O1": "basic", "O2": "basic", "O3": "basic",
    "Full_L4": "full", "Full_L8": "full", "Full_L32": "full",
    **{f"H{i}": "contextual" for i in range(1, 7)},
    **{f"A{i}": "ablation" for i in range(1, 6)},
    "T1": "lr", "T2": "lr",
}
GROUP_LABEL = {
    "baseline": "Baseline · Ju BiLSTM-CRF", "basic": "Pyramid-Basic",
    "full": "Pyramid-Full / Inverse", "contextual": "Contextual embeddings",
    "ablation": "Ablation studies", "lr": "Learning-rate variants",
}
LABEL = {
    "B0_convergence": "Ju BiLSTM-CRF (baseline)", "R0": "Pyramid-Basic L16",
    "R1": "Pyramid-Full L16", "O1": "Pyramid-Basic L4", "O2": "Pyramid-Basic L8",
    "O3": "Pyramid-Basic L32", "Full_L4": "Pyramid-Full L4",
    "Full_L8": "Pyramid-Full L8", "Full_L32": "Pyramid-Full L32",
    "H1": "+BioBERT", "H2": "+ALBERT", "H3": "+BioBERT+Flair",
    "H4": "+ALBERT+Flair", "H5": "+BioBERT+ALBERT", "H6": "Full +BioBERT+Flair",
    "A1": "no_char", "A2": "no_layernorm", "A3": "independent_decoder",
    "A4": "mean_pool", "A5": "max_pool", "T1": "LR 0.005", "T2": "LR 0.02",
}
ENT_COLORS = {
    "G#DNA": "#2563eb",       # xanh dương
    "G#RNA": "#c026d3",       # tím hồng
    "G#protein": "#16a34a",   # xanh lá
    "G#cell_line": "#d97706", # vàng cam
    "G#cell_type": "#e11d48", # đỏ hồng
}


def family_of(run_id: str) -> str:
    for fam in FAMILY_ORDER:
        if run_id == fam or run_id.startswith(fam + "_"):
            return fam
    return run_id.split("_seed")[0]


# ----------------------------------------------------------------- data ----

@st.cache_data(show_spinner=False)
def catalog() -> list[dict]:
    rows = []
    for run_dir in sorted(CKPT_ROOT.iterdir()):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        fam = family_of(run_id)
        group = GROUP.get(fam, "other")
        seed = re.search(r"seed(\d+)$", run_id)
        row = {
            "run_id": run_id, "family": fam, "group": group,
            "group_label": GROUP_LABEL.get(group, group),
            "label": LABEL.get(fam, fam), "seed": int(seed.group(1)) if seed else None,
            "model_class": ("JuLayeredBiLSTMCRF" if group == "baseline"
                            else "BiPyramidNestNER" if fam in FULL_FAMILIES else "PyramidNestNER"),
            "L": None, "lm": 0, "ablation": "none",
        }
        cfg_path = run_dir / "best_valid.json"
        if cfg_path.is_file():
            cfg = __import__("json").loads(cfg_path.read_text(encoding="utf-8"))
            row["L"] = int(cfg["max_depth"]) + 1 if cfg.get("max_depth") is not None else None
            row["lm"] = int(cfg.get("lm_emb_dim", 0))
            row["ablation"] = cfg.get("ablation", "none")
        else:
            manifest = run_dir / "run_manifest.json"
            if manifest.is_file():
                meta = __import__("json").loads(manifest.read_text(encoding="utf-8"))
                row["lm"] = int(meta.get("lm_emb_dim", 0))
                row["ablation"] = meta.get("ablation", "none")
        rows.append(row)
    return sorted(rows, key=lambda r: (FAMILY_ORDER.index(r["family"]) if r["family"] in FAMILY_ORDER else 99,
                                       r["seed"] or 0))


CURATED_SAMPLES = [
    (8, "Nested (cell_type ⊃ cell_type) + protein"),
    (25, "Nested (cell_line ⊃ 2 protein) + DNA + cell_type"),
    (6, "Nhiều protein (câu ngắn)"),
    (33, "Protein + DNA"),
    (35, "DNA + cell_line + protein"),
    (207, "Chỉ RNA"),
    (213, "RNA + cell_type"),
    (10, "Không có thực thể (negative)"),
]


@st.cache_data(show_spinner=False)
def genia_samples() -> list[dict]:
    rows = __import__("json").loads((DATA_DIR / "valid.GENIA.json").read_text(encoding="utf-8"))
    out = []
    for idx, tag in CURATED_SAMPLES:
        r = rows[idx]
        out.append({
            "index": idx,
            "tag": tag,
            "tokens": list(r["tokens"]),
            "text": " ".join(r["tokens"]),
            "n": len(r["entities"]),
        })
    return out


_GROUPED_RE = re.compile(
    r"^\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*\*\*([^*]+)\*\*\s*\|"
)


@st.cache_data(show_spinner=False)
def published_results():
    per_run = []
    with RESULTS_CSV.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["L"]:
                per_run.append({
                    "run_id": row["run_id"], "family": row["family"], "group": row["group"],
                    "model_class": row["model_class"], "L": int(row["L"]),
                    "P%": round(float(row["precision"]) * 100, 2),
                    "R%": round(float(row["recall"]) * 100, 2),
                    "F1%": round(float(row["f1"]) * 100, 2),
                })
    grouped = []
    for line in RESULTS_MD.read_text(encoding="utf-8").splitlines():
        m = _GROUPED_RE.match(line)
        if m:
            fam, grp, n, p, r, f1 = m.groups()
            grouped.append({"Family": fam, "Nhóm": grp.strip(), "N": int(n),
                            "P%": float(p), "R%": float(r), "F1 mean ± std": f1.strip()})
    return pd.DataFrame(per_run), pd.DataFrame(grouped)


# ------------------------------------------------------------- inference ----

@st.cache_resource(show_spinner="Đang nạp checkpoint…")
def load_runtime(run_id: str, device: str):
    import json
    from models import BiPyramidNestNER, Config, PyramidNestNER

    meta = next(r for r in catalog() if r["run_id"] == run_id)
    if meta["group"] == "baseline":
        from baselines.ju2018.train import load_checkpoint
        model, vocab, _ = load_checkpoint(CKPT_ROOT / run_id / "best_valid.pt", verify_test=False)
        model.to(device).eval()
        return ("baseline", model, vocab)

    prefix = CKPT_ROOT / run_id / "best_valid"
    cfg = json.loads(Path(str(prefix) + ".json").read_text(encoding="utf-8"))
    cfg["device"] = device
    if int(cfg.get("lm_emb_dim", 0)) > 0:
        pkl = CONTEXTUAL_PKL.get(meta["family"])
        if pkl is None or not pkl.is_file():
            raise FileNotFoundError(f"Thiếu embedding contextual cho {run_id}")
        cfg["lm_emb_path"] = str(pkl)
    state = torch.load(str(prefix) + ".pt", map_location=device, weights_only=True)
    cls = BiPyramidNestNER if "split_layer.conv.weight" in state else PyramidNestNER
    model = cls(Config(**cfg))
    model.load_ckpt(str(prefix))
    model.to(device).eval()
    return ("pyramid", model, None)


def infer(run_id: str, tokens: list[str], device: str):
    kind, model, vocab = load_runtime(run_id, device)
    if kind == "pyramid":
        lm = getattr(model.token_embedding, "lm_embedding", None)
        if lm is not None and tuple(tokens) not in lm.emb_dict:
            raise ValueError(
                f"Run {run_id} dùng embedding có sẵn theo từng câu; câu này không có trong embedding. "
                "Hãy chọn câu mẫu GENIA VALID."
            )
        with torch.no_grad():
            out = model.predict_step({"tokens": [tokens]})
        spans = sorted((str(t), int(s), int(e)) for t, s, e in out["pred_set"][0])
        n_layers = len(out["logits_list"])
    else:
        batch = [vocab.encode({"tokens": tokens, "entities": []})]
        with torch.no_grad():
            res = model.forward(batch, compute_loss=False)
        spans = sorted((str(t), int(s), int(e)) for s, e, t in res["entities"][0])
        n_layers = int(res["layers_executed"])
    return spans, n_layers


def compute_all_spans_saliency(
    run_id: str, tokens: list[str], device: str, rows: list[dict], method: str = "l2"
) -> list[list[float]]:
    """Tính gradient saliency theo từng token cho toàn bộ span dự đoán (1 lượt forward)."""
    from utils import tag2span

    kind, model, _ = load_runtime(run_id, device)
    if kind != "pyramid":
        raise ValueError("Gradient heatmap chỉ hỗ trợ các mô hình Pyramid.")

    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        emb_list, masks = out
        leaf_list = [t.detach().requires_grad_(True) for t in emb_list]
        captured.extend(leaf_list)
        return (leaf_list, masks)

    handle = model.token_embedding.register_forward_hook(_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.backends.cudnn.flags(enabled=False):
            rets = model.forward_step({"tokens": [tokens]})
            logits_list = rets["logits_list"]
            mask_list = rets["mask_list"]

            # Giải mã sẵn các span tại từng depth để tra nhanh target_score
            span_scores: dict[tuple[str, int, int], torch.Tensor] = {}
            for depth, (logits, mask) in enumerate(zip(logits_list, mask_list)):
                if logits.shape[1] == 0:
                    continue
                preds = (logits.argmax(dim=-1) * mask.long()).cpu().detach().numpy()
                tags = model.pyramid_tag_indexing.inv(preds)[0]
                for (s, e), _type in zip(*tag2span(tags, True)):
                    sc = sum(logits[0, p, int(logits[0, p].argmax().item())] for p in range(s, e))
                    for t_name in _type.split("|"):
                        span_scores.setdefault((t_name, s, e + depth), sc)

            all_scores: list[list[float]] = []
            for idx, row in enumerate(rows):
                key = (row["type"], row["start"], row["end"])
                if key not in span_scores:
                    raise ValueError(f"Không tìm thấy logit cho span {key}.")
                for t in captured:
                    t.grad = None
                span_scores[key].backward(retain_graph=(idx < len(rows) - 1))

                grads = torch.cat([t.grad[0] for t in captured], dim=-1)
                if method == "grad_x_input":
                    inputs = torch.cat([t.detach()[0] for t in captured], dim=-1)
                    scores = (grads * inputs).sum(dim=-1).abs()
                else:
                    scores = grads.norm(dim=-1)

                max_val = float(scores.max().item()) if scores.numel() else 0.0
                if max_val <= 0:
                    all_scores.append([0.0] * len(tokens))
                else:
                    all_scores.append([round(float(v) / max_val, 4) for v in scores.detach().cpu().tolist()])
            return all_scores
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def heatmap_2d_chart(tokens: list[str], rows: list[dict], matrix: list[list[float]]) -> alt.Chart:
    span_labels = [
        f"{r['type']} [{r['start']},{r['end']}) · L{r['level']}" for r in rows
    ]
    tok_labels = [f"{i}: {tok}" for i, tok in enumerate(tokens)]
    records = []
    for r, slabel, scores in zip(rows, span_labels, matrix):
        for i, (tok, tlabel, sc) in enumerate(zip(tokens, tok_labels, scores)):
            records.append({
                "Span": slabel,
                "Token": tlabel,
                "idx": i,
                "word": tok,
                "Gradient": float(sc),
                "Vị trí": "Trong span" if r["start"] <= i < r["end"] else "Ngữ cảnh",
            })
    df = pd.DataFrame(records)
    return (
        alt.Chart(df)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X("Token:N", sort=tok_labels, title=None,
                    axis=alt.Axis(labelAngle=-40, labelLimit=140)),
            y=alt.Y("Span:N", sort=span_labels, title=None,
                    axis=alt.Axis(labelLimit=240)),
            color=alt.Color("Gradient:Q", scale=alt.Scale(scheme="yelloworangered", domain=[0, 1]),
                            legend=alt.Legend(title="Gradient")),
            stroke=alt.condition(alt.datum["Vị trí"] == "Trong span",
                                 alt.value("#2563eb"), alt.value("#e2e8f0")),
            strokeWidth=alt.condition(alt.datum["Vị trí"] == "Trong span",
                                      alt.value(1.8), alt.value(0.5)),
            tooltip=["Span:N", "idx:Q", "word:N", alt.Tooltip("Gradient:Q", format=".4f"), "Vị trí:N"],
        )
        .properties(
            height=max(180, 44 * len(rows) + 70),
            title="Heat Map Gradient (Span × Token)",
        )
        .configure_view(strokeWidth=0)
    )


def span_info(spans, tokens):
    def contains(a, b): return a[1] <= b[1] and b[2] <= a[2] and (a[1] < b[1] or b[2] < a[2])
    def overlap(a, b): return a[1] < b[2] and b[1] < a[2]

    rows = []
    for i, (etype, start, end) in enumerate(spans):
        level = sum(1 for j, other in enumerate(spans) if i != j and contains(other, (etype, start, end)))
        color = next((v for k, v in ENT_COLORS.items() if k in etype), "#94a3b8")
        rows.append({"type": etype, "start": start, "end": end,
                     "text": " ".join(tokens[start:end]), "level": level, "color": color})
    relations = []
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            a, b = spans[i], spans[j]
            if a == b:
                continue
            if contains(a, b):
                relations.append(("NESTED", a, b))
            elif contains(b, a):
                relations.append(("NESTED", b, a))
            elif overlap(a, b):
                relations.append(("CROSS", a, b))
    return rows, relations


def html_table(df: pd.DataFrame) -> str:
    """Render bảng HTML tự quản lý màu (st.dataframe luôn có nền trắng)."""
    if df is None or df.empty:
        return '<div class="muted">Không có dữ liệu.</div>'
    return '<div class="tbl">' + df.to_html(index=False, escape=True, classes="dt", border=0) + '</div>'


def highlight_html(tokens, rows) -> str:
    cover = [[] for _ in tokens]
    for i, row in enumerate(rows):
        for k in range(row["start"], min(row["end"], len(tokens))):
            cover[k].append((i, row))
    parts = []
    for i, token in enumerate(tokens):
        inner = html.escape(token)
        for row_i, row in sorted(cover[i], key=lambda x: x[1]["end"] - x[1]["start"], reverse=True):
            title = html.escape(f"{row['type']} [{row['start']},{row['end']}) · cấp {row['level']}")
            inner = (f'<span class="hl" style="--c:{row["color"]}" title="{title}">{inner}</span>')
        parts.append(f'<span class="tok"><sup>{i}</sup>{inner}</span>')
    return '<div class="hlbox">' + " ".join(parts) + "</div>"


# ------------------------------------------------------------------ UI -----

st.set_page_config(page_title="Pyramid Nested NER · GENIA", page_icon="P", layout="wide")

st.markdown("""
<style>
  .stApp { background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%); color: #0f172a; }
  .hero-title { font-size: 38px; font-weight: 800; letter-spacing: -.03em; margin: 0; color: #0f172a; }
  .hero-title span { background: linear-gradient(90deg, #2563eb, #7c3aed); -webkit-background-clip: text; color: transparent; }
  .eyebrow { color:#2563eb; font-size:11px; letter-spacing:.22em; font-weight:700; }
  .muted { color:#475569; }
  .stat { background:#ffffff; border:1px solid #e2e8f0; border-radius:14px; padding:12px 16px;
          box-shadow: 0 1px 2px rgba(15,23,42,.04); }
  .stat-num { font-size:22px; font-weight:800; color:#0f172a; }
  .stat-label { font-size:11px; color:#64748b; }
  .hlbox { background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; padding:16px;
           line-height:2.6; color:#0f172a; font-family: ui-monospace, monospace; font-size:14px;
           word-break: break-word; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
  .tok { display:inline-block; margin:0 3px; white-space:nowrap; color:#0f172a; }
  .tok sup { font-size:9px; color:#64748b; margin-right:2px; }
  .hl { border-bottom:2px solid var(--c); background:color-mix(in srgb, var(--c) 16%, #ffffff);
        border-radius:5px; padding:3px 3px; color:#0f172a; font-weight:600; cursor:help; }
  .hmtok { display:inline-block; margin:2px 3px; padding:2px 6px; border-radius:6px;
           color:#0f172a; font-weight:500; cursor:help; }
  .hmtok sup { font-size:9px; color:#475569; margin-right:2px; }
  .hmtok small { font-size:10px; color:#334155; font-weight:600; }
  .legend { font-size:12px; color:#475569; margin:8px 0 14px; }
  /* Bảng tự render đồng bộ giao diện sáng. */
  .tbl { overflow-x:auto; border:1px solid #e2e8f0; border-radius:12px; background:#ffffff; }
  table.dt { width:100%; border-collapse:collapse; color:#0f172a; font-size:12px; }
  table.dt th { background:#f1f5f9; color:#334155; padding:9px 12px; text-align:left; white-space:nowrap; }
  table.dt td { padding:8px 12px; border-top:1px solid #e2e8f0; }
  table.dt tr:hover td { background:rgba(37,99,235,.06); }
  .badge { display:inline-block; padding:4px 9px; border-radius:999px; border:1px solid #cbd5e1;
           background:#ffffff; font-size:11px; color:#475569; margin-right:6px; }
  .ok { color:#059669; border-color:rgba(5,150,105,.35); background:#ecfdf5; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="eyebrow">RESEARCH DEMO · NESTED NER · GENIA</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Nhận dạng thực thể <span>lồng nhau</span> với Pyramid</h1>',
            unsafe_allow_html=True)
st.markdown('<span class="muted">ACL 2020 architecture · protocol_clean_v1 · '
            'inference từ checkpoint thật · READ-ONLY</span>', unsafe_allow_html=True)
st.markdown('<div style="margin:8px 0"><span class="badge ok">● READ-ONLY</span>'
            '<span class="badge">Checkpoint thật</span><span class="badge">Không tính lại metric</span></div>',
            unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
for col, num, label in zip(
    [c1, c2, c3, c4],
    ["18.546", "57.096", "4 / 8 / 16 / 32", "Exact-match"],
    ["câu GENIA", "annotation gốc", "độ sâu pyramid L", "micro P / R / F1"],
):
    col.markdown(f'<div class="stat"><div class="stat-num">{num}</div>'
                 f'<div class="stat-label">{label}</div></div>', unsafe_allow_html=True)

runs = catalog()
samples = genia_samples()
per_run_df, grouped_df = published_results()

st.sidebar.title("⚙️ Cấu hình inference")
groups = list(dict.fromkeys(r["group"] for r in runs))
group = st.sidebar.selectbox("Họ kiến trúc", groups, key="group_key",
                             format_func=lambda g: GROUP_LABEL.get(g, g))
group_runs = [r for r in runs if r["group"] == group]
run_id = st.sidebar.selectbox(
    "Checkpoint", [r["run_id"] for r in group_runs], key="run_key",
    format_func=lambda rid: next(r["label"] for r in group_runs if r["run_id"] == rid) + " · " + rid,
)
meta = next(r for r in group_runs if r["run_id"] == run_id)

def _select_chip(variant: str, rid: str):
    st.session_state["group_key"] = variant
    st.session_state["run_key"] = rid


st.sidebar.markdown("**Lọc nhanh**")
for variant, letter in [("basic", "B"), ("full", "F")]:
    cols = st.sidebar.columns(4)
    for col, L in zip(cols, [4, 8, 16, 32]):
        target = next((r for r in runs if r["group"] == variant and r["L"] == L and r["seed"] == 42), None)
        if target:
            col.button(
                f"{letter} L{L}", key=f"chip_{variant}_{L}", width="stretch",
                on_click=_select_chip, args=(variant, target["run_id"]),
            )

st.sidebar.caption(
    f"{meta['model_class']} · " + (f"L={meta['L']} · " if meta["L"] else "") +
    (f"LM dim={meta['lm']} · " if meta["lm"] else "") +
    (f"ablation={meta['ablation']} · " if meta["ablation"] != "none" else "") +
    f"seed={meta['seed']}"
)
device = st.sidebar.selectbox("Device", ["auto", "cpu", "cuda:0"])
sample_by_idx = {s["index"]: s for s in samples}
mode = st.sidebar.radio("Input", ["Câu mẫu GENIA VALID", "Nhập câu"])
if mode == "Câu mẫu GENIA VALID":
    sample = st.sidebar.selectbox(
        "Chọn câu mẫu", [s["index"] for s in samples],
        format_func=lambda i: f"#{i} · {sample_by_idx[i]['tag']} · {sample_by_idx[i]['text'][:48]}…",
    )
    tokens = sample_by_idx[sample]["tokens"]
    st.sidebar.caption(f"{sample_by_idx[sample]['tag']} ({sample_by_idx[sample]['n']} gold spans)")
    st.sidebar.caption(sample_by_idx[sample]["text"])
else:
    text = st.sidebar.text_area("Câu biomedical (token cách nhau bằng dấu cách)",
                                "interleukin-4 inhibits the expression of c-jun and c-fos messenger rna .")
    tokens = text.split()
run_btn = st.sidebar.button("▶ Run NER", type="primary", width="stretch")

tab_run, tab_compare, tab_about = st.tabs(["Run NER", "So sánh Basic / Full", "Giới thiệu & an toàn"])

with tab_run:
    if run_btn:
        if not tokens:
            st.warning("Cần nhập câu hoặc chọn mẫu.")
        else:
            with st.spinner(f"Đang nạp {run_id} và chạy inference…"):
                try:
                    resolved = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
                    spans, n_layers = infer(run_id, tokens, resolved)
                    rows, relations = span_info(spans, tokens)
                    st.session_state["last_run"] = {
                        "run_id": run_id, "meta": meta, "tokens": tokens, "device": resolved,
                        "spans": spans, "n_layers": n_layers, "rows": rows, "relations": relations,
                    }
                except Exception as exc:
                    st.session_state.pop("last_run", None)
                    st.error(f"{type(exc).__name__}: {exc}")

    lr = st.session_state.get("last_run")
    if lr:
        l_meta = lr["meta"]
        l_tokens = lr["tokens"]
        l_spans = lr["spans"]
        l_rows = lr["rows"]
        l_relations = lr["relations"]
        st.info(
            f"**{l_meta['model_class']}** · {l_meta['label']} · seed={l_meta['seed']} · "
            f"{len(l_tokens)} token · {len(l_spans)} span · {lr['n_layers']} tầng decode"
        )
        st.markdown(highlight_html(l_tokens, l_rows), unsafe_allow_html=True)
        st.markdown(
            '<div class="legend">🔵 G#DNA &nbsp; 🟣 G#RNA &nbsp; 🟢 protein &nbsp; '
            '🟡 cell line &nbsp; 🔴 cell type &nbsp; (span lồng được xếp tầng)</div>',
            unsafe_allow_html=True,
        )
        if l_rows:
            span_df = pd.DataFrame(
                [{k: r[k] for k in ("type", "start", "end", "text", "level")} for r in l_rows]
            ).rename(columns={"type": "Entity type", "start": "start", "end": "end",
                              "text": "Text", "level": "Cấp lồng"})
            st.markdown(html_table(span_df), unsafe_allow_html=True)
        else:
            st.write("Mô hình không dự đoán thực thể nào cho câu này.")
        if l_relations:
            st.markdown("**Quan hệ span**")
            for kind, a, b in l_relations:
                text_rel = (f"`{a[0]} [{a[1]},{a[2]})` chứa "
                            f"`{b[0]} [{b[1]},{b[2]})`" if kind == "NESTED"
                            else f"`{a[0]} [{a[1]},{a[2]})` cắt "
                                 f"`{b[0]} [{b[1]},{b[2]})` (không lồng)")
                st.markdown(f"- **{kind}** · {text_rel}")
        else:
            st.caption("Không có cặp span lồng/chéo nhau.")

        if l_rows:
            st.divider()
            st.subheader("Heat Map Gradient (Span × Token)")
            if l_meta["group"] == "baseline":
                st.caption("Heat Map Gradient hiện hỗ trợ các mô hình Pyramid (Basic / Full / Contextual / Ablation / LR).")
            else:
                hm_method = st.selectbox(
                    "Phương pháp tính gradient",
                    ["l2", "grad_x_input"],
                    format_func=lambda m: "Gradient L2 (||∂logit/∂x||₂)" if m == "l2" else "Grad × Input (|∇x · x|)",
                )
                try:
                    ordered_rows = sorted(l_rows, key=lambda r: (r["start"], -(r["end"] - r["start"]), r["type"]))
                    matrix = compute_all_spans_saliency(
                        lr["run_id"], l_tokens, lr["device"], ordered_rows, method=hm_method
                    )
                    st.altair_chart(heatmap_2d_chart(l_tokens, ordered_rows, matrix), width="stretch")
                    st.caption("Mỗi hàng là 1 span (L0 = span ngoài cùng, L1+ = span lồng bên trong) · "
                               "Viền xanh: token thuộc span · Màu vàng → đỏ đậm: mức gradient đóng góp.")
                except Exception as exc:
                    st.error(f"Không tính được gradient: {type(exc).__name__}: {exc}")

        st.caption("Dự đoán inference từ checkpoint có sẵn — KHÔNG phải kết quả đánh giá "
                   "và không thay thế số liệu đã nghiệm thu.")
    else:
        st.info("Chọn model ở thanh bên, nhập câu (hoặc câu mẫu GENIA) rồi bấm **Run NER**.")

with tab_compare:
    st.subheader("Test F1 mean ± std — Basic vs Full theo L")
    chart_rows = []
    for L, fams in {4: ("O1_Basic_L4", "Full_L4"), 8: ("O2_Basic_L8", "Full_L8"),
                    16: ("R0_Basic_L16", "R1_Full_L16"), 32: ("O3_Basic_L32", "Full_L32")}.items():
        row = {"L": L}
        for fam, col in zip(fams, ["Basic", "Full"]):
            hit = grouped_df[grouped_df["Family"] == fam]
            if not hit.empty:
                val = float(re.match(r"([\d.]+)", hit.iloc[0]["F1 mean ± std"]).group(1))
                row[col] = val
        chart_rows.append(row)
    chart_df = pd.DataFrame(chart_rows).set_index("L")
    st.bar_chart(chart_df, height=320, width="stretch")
    st.caption("Nguồn: final_test_summary_tables.md · số TEST đã nghiệm thu, demo không tính lại.")
    st.subheader("Bảng tổng hợp đã công bố (tất cả nhóm)")
    st.markdown(html_table(grouped_df), unsafe_allow_html=True)
    with st.expander("Số liệu từng lượt chạy (per-run)"):
        st.markdown(html_table(per_run_df), unsafe_allow_html=True)

with tab_about:
    st.subheader("Pipeline được minh họa")
    st.markdown("""
    1. **Tokenization** — token GENIA → id (frozen vocab, cased) + char ids.
    2. **Character BiLSTM** — `CharLSTMEncoding` tạo vector cho từng token.
    3. **Sentence BiLSTM** — `LSTMEncoding` mã hóa chuỗi token.
    4. **Pyramid layers** — mỗi depth gộp 2 vector kề nhau; Basic dùng `combine_layer`,
       Full (inverse) thêm `split_layer` (Conv1d) khôi phục độ dài.
    5. **Span decoding** — ở depth `d`, nhãn `B-<type>` tại token `s` cho span gốc
       `[s, s+1+d)`; các depth khác nhau cho phép nhiều span chồng lấp/nested.
    """)
    st.subheader("An toàn dữ liệu")
    st.markdown("""
    - Chỉ **đọc** checkpoint, dữ liệu VALID và file kết quả; không ghi vào `Pyramid/`.
    - Không huấn luyện lại, không chạy lại thí nghiệm, **không tính lại metric**.
    - Không mở `test.GENIA.json`; số TEST chỉ đọc từ file kết quả đã công bố.
    - Dự đoán ở tab **Run NER** là inference để thử model, không phải số liệu nghiên cứu.
    - H1–H6 cần embedding tiền tính theo câu: hãy chọn câu mẫu GENIA VALID.
    """)
    st.caption(f"Catalogue: {len(runs)} runs · {len(set(r['family'] for r in runs))} họ model · "
               f" samples: {len(samples)} câu VALID (đọc thật).")
