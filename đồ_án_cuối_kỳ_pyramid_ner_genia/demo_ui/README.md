# Demo UI (Streamlit) — Pyramid Nested NER trên GENIA

Giao diện **đơn giản** để thử model thật và xem kết quả nghiên cứu. Chỉ 1 file
`streamlit_app.py`; không tự viết server/HTML/CSS/JS. Mọi file nằm trong `demo_ui/`,
**không ghi vào thư mục `Pyramid/`**.

## Chạy

Từ thư mục gốc đồ án:

```powershell
$env:PYTHONUTF8 = '1'
streamlit run demo_ui/streamlit_app.py
```

Mở địa chỉ Streamlit in ra terminal (mặc định `http://localhost:8501`). Dừng bằng `Ctrl+C`.

## Giao diện

- **Dashboard**: giới thiệu Pyramid (ACL 2020), GENIA `protocol_clean_v1`, stats, badge READ-ONLY.
- **Thanh bên**: chọn họ kiến trúc (Basic / Full / contextual / ablation / LR / baseline),
  chọn checkpoint trong **40 run**, chip nhanh Basic/Full theo L ∈ {4,8,16,32}, device,
  nhập câu hoặc lấy câu mẫu từ `valid.GENIA.json`, nút **Run NER**.
- **Tab Run NER**: highlight nested entity trên văn bản (màu riêng DNA, RNA, protein,
  cell line, cell type; span lồng xếp tầng), bảng span (type, `[start,end)`, text, cấp lồng),
  liệt kê quan hệ `NESTED` / `CROSS`.
- **Tab So sánh**: biểu đồ Test F1 mean ± std Basic vs Full theo L + bảng tổng hợp
  và per-run — đọc từ file kết quả đã công bố.
- **Tab Giới thiệu**: pipeline tokenization → char BiLSTM → sentence BiLSTM → pyramid
  layers → span decoding và các cam kết an toàn dữ liệu.

## Câu test nhanh

Xem `demo_ui/test_cases.md` — 8 câu có sẵn trong `valid.GENIA.json`, đủ case:
protein/RNA/DNA/cell line/cell type, nested gold, negative case. Mỗi câu kèm số `#index` để chọn trong UI.

## An toàn dữ liệu

| Đối tượng | Cách demo dùng |
| :--- | :--- |
| 40 checkpoint (`final_eval/checkpoints/`) | **Đọc** state_dict + vocab để inference; cache trong RAM. Không ghi. |
| `final_test_results_v1.csv`, `final_test_summary_tables.md` | **Đọc** số TEST đã nghiệm thu; **không tính lại**. |
| `valid.GENIA.json` | **Đọc** vài câu làm mẫu. Không mở `test.GENIA.json`. |
| Source/cấu hình 40 lượt chạy | Không sửa, không ghi đè. |
| File mới | Chỉ `demo_ui/streamlit_app.py` và README này. |

Baseline SHA-256 trước khi xây (đối chiếu nếu cần):
- `final_test_results_v1.csv` → `1c9f1dc18a36d7a4a832ee8ae877123f5cf27e20d841e96adc5dab965823929f`
- `final_test_results_v1.json` → `cc885c81d51bedcdeebed220eb708062e981aad7576f1f08f656be49faee72b9`
- `final_test_summary_tables.md` → `7031244945bcb2a3ab35543bd5794cedda027573b0b2de469bb2534a6dfdbcdd`
- `train/valid/test.GENIA.json` → `eba3e319…`, `1c3d4bb3…`, `f103ea7c…`

## Phân biệt kết quả

- Dự đoán ở tab **Run NER**: inference thật từ checkpoint, để người xem thử model.
  **Không phải** kết quả đánh giá và không thay số đã công bố.
- Biểu đồ/bảng tab **So sánh**: số TEST đã nghiệm thu, đọc nguyên văn.
- Không có dữ liệu synthetic, không tự suy diễn số liệu.

## Lưu ý

- H1–H6 dùng embedding tiền tính theo từng câu; với câu nhập tuỳ ý UI báo rõ
  "câu này không có trong embedding" — hãy chọn câu mẫu GENIA VALID.
- Cùng checkpoint chạy GPU/CPU có thể sai lệch nhẹ do sai số floating-point.
- `streamlit` và `gradio` đều có sẵn trong môi trường; chọn Streamlit vì hợp dashboard.
- `Pyramid/utils/cuda.py` có `import gpustat` ở top-level (chỉ dùng cho tiện ích chọn GPU).
  Nếu môi trường của bạn thiếu `gpustat`, app đã tự stub module này trong `streamlit_app.py` —
  **không cần cài thêm package và không sửa source Pyramid**. Inference không dùng helper GPU đó.
