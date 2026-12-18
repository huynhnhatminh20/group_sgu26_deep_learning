# Câu test cho demo 5 phút

Tất cả câu đều lấy **trực tiếp từ `Pyramid/datasets/protocol_clean_v1/valid.GENIA.json`** (không câu mới, không synthetic).
Trong UI: chọn **Câu mẫu GENIA VALID** → chọn `#index` tương ứng → bấm **Run NER**.
Gợi ý chạy nhanh: `R0_seed42` (Pyramid-Basic L16); đổi sang `R1_seed42` (Pyramid-Full) để so sánh.

| #index | Trường hợp | Câu (token cách nhau bằng dấu cách) | Gold trong data `(type, start, end)` |
| ---: | :--- | :--- | :--- |
| **6** | Nhiều protein, câu ngắn | `il-4 did not affect the stability of the c-fos and c-jun transcripts .` | G#protein (0,1), (8,9), (10,12) |
| **207** | Chỉ RNA | `c-myc mrna expression in minor salivary glands of patients with sjogren 's syndrome .` | G#RNA (0,2) |
| **33** | Protein + DNA | `oct2 transactivation from a remote enhancer position requires a b-cell-restricted activity .` | G#protein (0,1); G#DNA (4,7) |
| **35** | DNA + cell line + protein | `oct2 expression was unable to stimulate a multimerized octamer enhancer element in hela cells , however .` | G#protein (0,1); G#DNA (7,11); G#cell_line (12,14) |
| **213** | RNA + cell type | `high c-myc mrna expression was detected on acinar epithelial cells .` | G#RNA (1,3); G#cell_type (7,10) |
| **8** | **Nested gold** — cell_type lớn chứa cell_type nhỏ | `these data indicate that il-4 suppresses the induction of transcription factors in human activated monocytes .` | G#protein (4,5), (9,11); G#cell_type **(12,15)** chứa **(14,15)** |
| **25** | Đủ 5 loại + nested + cross | `the expression of c-fos , c-jun and jun b proto-oncogenes was studied in phytohemagglutinin ( pha ) activated peripheral blood lymphocytes ( pbl ) from young and aged humans .` | G#DNA (3,10); G#protein (13,14), (15,16); G#cell_line **(13,21)** chứa 2 protein; G#cell_type (22,23) |
| **10** | **Không có thực thể** (negative case) | `results in two affected infants .` | — (rỗng) |

## Gợi ý trình bày trong 5 phút

1. Chọn `R0_seed42` → câu **#6**: 3 protein, giải thích màu xanh lá.
2. Câu **#35**: đủ DNA (xanh dương) + cell line (vàng) + protein.
3. Câu **#8** hoặc **#25**: chỉ đúng chỗ **span lồng nhau** (dòng `NESTED` trong panel quan hệ, cấp lồng > 0).
4. Câu **#10**: model thường trả ít/không span — nói rõ đây là câu không có gold entity.
5. Đổi sang `R1_seed42` (Full) hoặc chip `F L4/L8/L32` ở câu **#25** để thấy khác biệt kiến trúc.

> Lưu ý: bảng gold ở trên chỉ để bạn đối chiếu; UI không tự chấm điểm câu này.
> Số TEST trong tab **So sánh** được đọc từ file kết quả đã nghiệm thu.
