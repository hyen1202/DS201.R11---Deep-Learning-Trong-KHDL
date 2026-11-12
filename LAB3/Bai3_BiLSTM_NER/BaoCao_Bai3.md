# Báo cáo Bài 3: Encoder BiLSTM 5 lớp cho NER (PhoNER_COVID19)

**Họ tên:** … **MSSV:** … **Môi trường:** …

## 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Dữ liệu | PhoNER_COVID19 syllable: 5.027 train / 2.000 dev / 3.000 test; giữ nguyên words/tags |
| Nhãn | 21 nhãn BIO (10 loại thực thể + O); PAD_TAG = -100 chỉ dùng để đệm |
| Mô hình | Embedding(V, 300) → BiLSTM 5 lớp, hidden 256 mỗi chiều, dropout 0.3, có packing → Linear(512, 21) |
| Loss | CrossEntropyLoss(ignore_index=-100) |
| Huấn luyện | Adam lr=1e-3, batch 32, clip 1.0, seed 42, tối đa 10 epoch |
| Đánh giá | entity micro-F1, seqeval strict IOB2; cắt theo độ dài thật trước khi chấm; chọn checkpoint theo F1 dev |

## 2. Huấn luyện

| Epoch | Train loss | Dev loss | Dev entity-F1 | Giây |
|---|---|---|---|---|
| 1 | … | … | … | … |
| … | … | … | … | … |
| 10 | … | … | … | … |

![](outputs/learning_curve.png)

- Số tham số: …
- Thời gian trung bình: … giây/epoch
- Epoch tốt nhất (dev): … với entity-F1 dev = …

## 3. Kết quả trên test (mức thực thể)

| Precision (micro) | Recall (micro) | F1 (micro) |
|---|---|---|
| … | … | … |

| Loại thực thể | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| AGE | … | … | … | … |
| DATE | … | … | … | … |
| GENDER | … | … | … | … |
| JOB | … | … | … | … |
| LOCATION | … | … | … | … |
| NAME | … | … | … | … |
| ORGANIZATION | … | … | … | … |
| PATIENT_ID | … | … | … | … |
| SYMPTOM_AND_DISEASE | … | … | … | … |
| TRANSPORTATION | … | … | … | … |

Nhận xét: loại nào tốt nhất, loại nào kém nhất, và vì sao (số mẫu, độ dài thực thể, mức mơ hồ)? …

## 4. Phân tích kiểu lỗi trên dev (`outputs/dev_error_types.csv`)

| Kiểu lỗi | Số lượng |
|---|---|
| Sai biên (đúng loại) | … |
| Sai loại (đúng biên) | … |
| Sai cả biên và loại | … |
| Bỏ sót thực thể | … |
| Thừa thực thể | … |

Minh hoạ bằng ví dụ tự tạo (không chép câu PhoNER vào repo công khai):

| Kiểu lỗi | Câu tự tạo | Nhãn đúng | Dự đoán |
|---|---|---|---|
| Sai biên | "Bệnh nhân điều trị tại Bệnh viện Chợ Rẫy" | `Bệnh viện Chợ Rẫy` ORGANIZATION | `Chợ Rẫy` ORGANIZATION |
| Sai loại | "Ca bệnh từng đến Đà Nẵng" | `Đà Nẵng` LOCATION | `Đà Nẵng` ORGANIZATION |
| Bỏ sót | "Anh ấy làm nghề tài xế" | `tài xế` JOB | — |

Giải thích nguyên nhân: …

## 5. Kết luận

…
