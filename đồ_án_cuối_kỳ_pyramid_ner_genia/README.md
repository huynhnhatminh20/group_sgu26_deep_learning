# Pyramid trên GENIA — Nested Named Entity Recognition (`protocol_clean_v1`)

Đồ án áp dụng kiến trúc [Pyramid (Wang et al., ACL 2020)](https://github.com/LorrinWWW/Pyramid) (commit nền `d94ed0e63a6eb2fb79118834a0911628ddda38a3`) cho bài toán Nhận dạng Thực thể Tên Lồng nhau (Nested NER) trên tập dữ liệu y sinh GENIA theo giao thức làm sạch và chống rò rỉ dữ liệu **`protocol_clean_v1`**.

* **RQ1:** So sánh hiệu năng Pyramid (`PyramidNestNER`, `BiPyramidNestNER`) với baseline đối chứng Layered BiLSTM–CRF (`JuLayeredBiLSTMCRF`, Ju et al., 2018) được port sang PyTorch trong `baselines/ju2018/`.
* **RQ2:** Khảo sát ảnh hưởng của kiến trúc Inverse Pyramid (`BiPyramidNestNER`) và độ sâu kim tự tháp $L \in \{4, 8, 16, 32\}$.
* **RQ3 & RQ4 (Mở rộng & Ablation):** Đánh giá kết hợp Contextual Embeddings (BioBERT, ALBERT, Flair PubMed) và phân tích đóng góp thành phần (Ablation Study A1–A5, Learning Rate T1–T2).

---

## 1. Dữ liệu & Checkpoints trên Hugging Face

Do giới hạn dung lượng tệp trên GitHub, bộ dữ liệu và checkpoints mô hình đã được tách riêng thành 2 repository công khai trên Hugging Face Hub:

* **Dataset Repository (Dữ liệu GENIA V1 & Embeddings):** [https://huggingface.co/datasets/NhatMinh20/pyramid-ner-genia](https://huggingface.co/datasets/NhatMinh20/pyramid-ner-genia)
  * `datasets/protocol_clean_v1/` (7 file, ~13.72 MB): `train.GENIA.json`, `valid.GENIA.json`, `test.GENIA.json`, `build_manifest.json`, `moves.json`, `sentence_map.json`, `SHA256SUMS.protocol_v1.txt`.
  * `BioWordVec/` (1 file, ~1.80 GB): `bio_embedding_extrinsic` (PubMed + MeSH extrinsic 200d).
  * `test_contextual/` (6 file, ~1.92 GB): `H1.pkl`–`H5.pkl` và `test_contextual_manifest.json` cho đánh giá TEST các cấu hình LM `H1–H6`.
* **Model Repository (Checkpoints đã huấn luyện):** [https://huggingface.co/NhatMinh20/pyramid-ner-genia](https://huggingface.co/NhatMinh20/pyramid-ner-genia)
  * `checkpoints/` (290 file, ~688.22 MB): Trọng số `best_valid.pt`, bộ từ vựng (`*.vocab.pkl`, `*.char_vocab.pkl`, `*.tag_vocab.pkl`), lịch sử huấn luyện (`best_valid.history.json`) và `run_manifest.json`.

### Hướng dẫn tải Dữ liệu, Embeddings & Checkpoints về máy
Sau khi clone repository và cài đặt thư viện (`pip install -r requirements.txt` hoặc `huggingface_hub`), chạy lệnh sau ngay tại thư mục đồ án:

```bash
# 1. Tải bộ dữ liệu protocol_clean_v1 từ Dataset Repo vào datasets/protocol_clean_v1
huggingface-cli download NhatMinh20/pyramid-ner-genia --repo-type dataset --include "datasets/protocol_clean_v1/*" --local-dir .

# 2. Tải BioWordVec 200d và test_contextual (nếu cần chạy lại toàn bộ đánh giá H1-H6)
huggingface-cli download NhatMinh20/pyramid-ner-genia --repo-type dataset --include "BioWordVec/*" --local-dir ..
huggingface-cli download NhatMinh20/pyramid-ner-genia --repo-type dataset --include "test_contextual/*" --local-dir ./final_eval

# 3. Tải toàn bộ checkpoints từ Model Repo vào final_eval/checkpoints
huggingface-cli download NhatMinh20/pyramid-ner-genia --repo-type model --include "checkpoints/*" --local-dir ./final_eval
```

**Word Embeddings (`BioWordVec`):**
* Nguồn gốc: [NCBI BioWordVec](https://github.com/ncbi-nlp/BioWordVec/blob/master/readme.md) / [Figshare](https://doi.org/10.6084/m9.figshare.6882647) (`bio_embedding_extrinsic`, binary word2vec 200d, SHA-256: `8ccc18c568dd9b754e622af2aaa116b8c200537da38d2119cbc89a15714bf050`).
* Để tải và đánh giá lại trên tập TEST một lần duy nhất (chế độ khóa chống leakage):
  ```bash
  python final_eval/run_final_test_eval.py --confirm-final-test
  ```

---

## 2. Kết quả Thực nghiệm trên Tập TEST (`protocol_clean_v1`)

Kết quả đánh giá chính thức (Exact-Match Micro Precision / Recall / F1) trên tập TEST đã khóa (`test.GENIA.json`, SHA-256: `f103ea7c1120cac98149cf9d11f9b50ce3a66b52bcaf59c01902f41d445d24ac`) được tổng hợp tại [`final_eval/results/final_test_summary_tables.md`](final_eval/results/final_test_summary_tables.md):

| Nhóm | Cấu hình (Family) | Mô hình | Số seeds ($N$) | Test P (%) | Test R (%) | Test F1 Mean ± Std (%) |
|---|---|---|---:|---:|---:|---:|
| **RQ1** | `B0_convergence` | `JuLayeredBiLSTMCRF` | 3 | 76.19 | 69.50 | **72.69 ± 0.21** |
| **RQ1/RQ2** | `R0_Basic_L16` | `PyramidNestNER` ($L=16$) | 3 | 78.11 | 75.08 | **76.56 ± 0.34** |
| **RQ1/RQ2** | `R1_Full_L16` | `BiPyramidNestNER` ($L=16$) | 3 | 78.21 | 74.10 | **76.10 ± 0.65** |
| **RQ2** | `O1_Basic_L4` / `O2_Basic_L8` / `O3_Basic_L32` | `PyramidNestNER` ($L=4, 8, 32$) | 3 | — | — | **76.00 / 76.41 / 76.37** |
| **RQ2** | `Full_L4` / `Full_L8` / `Full_L32` | `BiPyramidNestNER` ($L=4, 8, 32$) | 3 | — | — | **76.30 / 76.22 / 76.44** |
| **RQ3 (LM)** | `H1` (+BioBERT) | `PyramidNestNER` ($L=16$) | 1 | 79.46 | 76.87 | **78.15** |
| **RQ3 (LM)** | `H2` (+ALBERT) | `PyramidNestNER` ($L=16$) | 1 | 79.91 | 75.63 | **77.71** |
| **RQ3 (LM)** | `H3` (+BioBERT + Flair) | `PyramidNestNER` ($L=16$) | 1 | 79.13 | 78.24 | **78.68** |
| **RQ3 (LM)** | `H4` (+ALBERT + Flair) | `PyramidNestNER` ($L=16$) | 1 | 79.24 | 76.94 | **78.08** |
| **RQ3 (LM)** | `H5` (+BioBERT + ALBERT) | `PyramidNestNER` ($L=16$) | 1 | 78.78 | 77.70 | **78.24** |
| **RQ3 (LM)** | `H6` (+BioBERT + Flair) | `BiPyramidNestNER` ($L=16$) | 1 | 80.14 | 76.89 | **78.48** |
| **RQ4** | `A1` (`no_char`) → `A5` (`max_pool`), `T1`–`T2` | `PyramidNestNER` ($L=16$) | 1 | — | — | **75.01 – 76.83** |

---

## 3. Cấu trúc Thư mục Đồ án

```text
đồ_án_cuối_kỳ_pyramid_ner_genia/
├── data/, utils/                  # Bộ nạp dữ liệu GENIA, vocabulary và tách split chống leakage
├── layers/, functions/            # Custom CRF, sequence encodings, inverse routing, losses
├── models/                        # Kiến trúc PyramidNestNER, BiPyramidNestNER, Basic Tagger
├── baselines/ju2018/              # Port PyTorch của baseline Layered BiLSTM–CRF (Ju et al., 2018)
├── train_ner.py, run_train_ner.py # Entrypoint huấn luyện & đánh giá mô hình Pyramid
├── runs/                          # Điều phối ma trận 31 cấu hình, W&B tracking, tests & diagnostics
│   ├── configs/                   # Danh sách ma trận cấu hình
│   ├── diagnostics/               # Kiểm tra overfit trên tập nhỏ
│   └── tests/                     # Unit tests hồi quy (dataloader, leakage guards, configs)
├── notebooks/                     # Nhật ký thực nghiệm Kaggle & chuẩn bị dữ liệu
│   ├── matrix_31_runs/            # 31 notebooks ma trận chính (rq1_main, rq2_depth, contextual_lm, ablations_and_lr)
│   ├── extension_12/              # 12 notebooks mở rộng (B0_convergence, Full L=4/8/32 noLM)
│   ├── rq2_ep200_fix1/            # Notebooks tinh chỉnh 200 epochs cho R0, R1
│   └── benchmark_valid/           # Đo throughput trên GPU T4
├── excel/                         # Workbook tổng hợp thực nghiệm (GENIA_Experiments.xlsx) & logs chẩn đoán
├── final_eval/                    # Script đánh giá cuối cùng trên tập TEST & bảng kết quả (summary.csv)
├── reports/                       # Paper gốc ACL 2020 & tài liệu audit rò rỉ dữ liệu V1
├── Báo cáo/                       # Báo cáo LaTeX/PDF (bao_cao.pdf), Slide thuyết trình (slide.pdf)
├── requirements.txt               # Danh sách thư viện môi trường
└── .gitignore                     # Loại trừ file checkpoint nặng (.pt, .pkl) và cache
```

---

## 4. Giao thức Dữ liệu GENIA V1 (`protocol_clean_v1`) & Chống Rò rỉ

`train_ner.py` bắt buộc tham số `--genia_protocol original` hoặc `cleaned` khi dùng GENIA (`cleaned` trỏ tới `datasets/protocol_clean_v1/`).

| Split | Original câu | Original annotation rows | `protocol_clean_v1` câu | `protocol_clean_v1` annotation rows | V1 unique gold theo câu |
|---|---:|---:|---:|---:|---:|
| TRAIN | 15.022 | 47.027 | 15.028 | 46.995 | 46.974 |
| VALID | 1.669 | 4.469 | 1.649 | 4.450 | 4.442 |
| TEST | 1.855 | 5.600 | 1.869 | 5.651 | 5.647 |
| **Tổng** | **18.546** | **57.096** | **18.546** | **57.096** | **57.063** |

* **Sáu thay đổi split đã khóa (`moves.json`):** Gom bài báo bị xé lẻ (`93136418`, `91291757`) và chuyển các đoạn trùng nội dung xuyên split (`97334204`, `92193465`, `93246027`, `93129206`) để đảm bảo **0 document xuyên split** và **0 cặp CONFIRMED leakage** sau audit ([`reports/leakage_audit_v1.json`](reports/leakage_audit_v1.json)).
* **TEST Isolation & Vocabulary:** Vocabulary được fit hoàn toàn từ tập TRAIN (`word`: 17.388, `char`: 58, `tag`: 12 với $L=16$); `allow_vocab_update=False` cho VALID/TEST; tập TEST chỉ được mở duy nhất 1 lần khi chạy `--final_eval_only` hoặc `final_eval/run_final_test_eval.py --confirm-final-test` sau khi kiểm tra khớp SHA-256 của cả 3 split.
* **Sửa lỗi tương thích & huấn luyện:** Đã vá `layers/crfs.py`, `layers/indexings.py`, `layers/encodings/embeddings.py`, `data/pyramid_nest_ner_data.py`, `models/pyramid_nest_ner.py`, `train_ner.py` để chạy ổn định trên PyTorch hiện đại, đọc JSON UTF-8, hỗ trợ BioWordVec 200d đóng băng và lưu Provenance SHA-256 trong checkpoint.

---

## 5. Kiểm thử hồi quy (Local Regression Tests)

```powershell
$env:PYTHONUTF8 = '1'
python -m runs.tests.test_genia_dataloader
python -m runs.tests.test_leakage_guards
python -m runs.tests.test_full_configs
python -m baselines.ju2018.tests.test_port
```
