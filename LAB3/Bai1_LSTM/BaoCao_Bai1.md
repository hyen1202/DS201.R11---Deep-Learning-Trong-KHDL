# Báo cáo Bài 1: LSTM 5 lớp cho phân loại cảm xúc UIT-VSFC

**Họ tên:** … **MSSV:** … **Môi trường:** … (Colab GPU …, PyTorch …)

## 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Dữ liệu | UIT-VSFC: 11.426 train / 1.583 dev / 3.166 test; đầu vào `sentence`, nhãn `sentiment` (không dùng `topic`) |
| Tiền xử lý | lower + tách theo khoảng trắng; từ điển xây từ train (min_freq=2): … từ; từ lạ → `<unk>` |
| Mô hình | Embedding(V, 300) → LSTM(300, 256, num_layers=5, dropout=0.3) có packing → h_n lớp cuối → Dropout → Linear(256, 3) |
| Huấn luyện | Adam lr=1e-3, batch 32, CrossEntropyLoss (không thêm Softmax), clip_grad_norm_=1.0, seed 42, tối đa 10 epoch |
| Chọn mô hình | checkpoint có macro-F1 dev cao nhất; test chỉ chấm một lần |
| Baseline | TF-IDF (1–2 gram, min_df=2) + Logistic Regression, cùng chia tập |

## 2. Huấn luyện

| Epoch | Train loss | Dev loss | Dev macro-F1 | Giây |
|---|---|---|---|---|
| 1 | … | … | … | … |
| … | … | … | … | … |
| 10 | … | … | … | … |

![](outputs/lstm/learning_curve.png)

- Số tham số: …
- Thời gian trung bình: … giây/epoch
- Epoch tốt nhất (dev): … với macro-F1 dev = …
- Nhận xét hội tụ/overfit: …

## 3. Kết quả trên test

| Mô hình | Accuracy | Precision-macro | Recall-macro | F1-macro |
|---|---|---|---|---|
| TF-IDF + LogReg | … | … | … | … |
| LSTM 5 lớp | … | … | … | … |

F1 từng lớp (LSTM):

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | … | … | … | … |
| neutral | … | … | … | … |
| positive | … | … | … | … |

![](outputs/lstm/confusion_matrix.png)

Nhận xét: lớp neutral (≈4% dữ liệu train) bị nhầm sang lớp nào nhiều nhất? Vì sao accuracy cao mà macro-F1 lại thấp hơn? LSTM so với TF-IDF thế nào? …

## 4. Phân tích lỗi trên dev (ít nhất 3 trường hợp, lấy từ `outputs/lstm/dev_errors.csv`)

| # | Câu | Nhãn thật | Dự đoán | Nguyên nhân |
|---|---|---|---|---|
| 1 | … | … | … | … |
| 2 | … | … | … | … |
| 3 | … | … | … | … |

Gợi ý nhóm nguyên nhân: câu có "nhưng" mang hai vế trái chiều, phủ định ("không hay"), câu neutral nhưng có từ cảm xúc, từ hiếm bị đổi thành `<unk>`, nhãn gán chưa nhất quán.

## 5. Kết luận

…
