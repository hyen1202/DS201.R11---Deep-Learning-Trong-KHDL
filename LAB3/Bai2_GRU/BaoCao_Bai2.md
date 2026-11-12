# Báo cáo Bài 2: GRU 5 lớp và so sánh với LSTM

**Họ tên:** … **MSSV:** … **Môi trường:** …

## 1. Thiết lập

Giữ nguyên cấu hình và quy trình của Bài 1: cùng tệp train/dev/test, từ điển, cách tách token, ánh xạ sentiment, emb=300, hidden=256, layers=5, dropout=0.3, Adam lr=1e-3, batch 32, clip 1.0, seed 42, tối đa 10 epoch, chọn checkpoint theo macro-F1 dev.
Chỉ khác ở chỗ thay LSTM bằng GRU (GRU trả về `h_n` trực tiếp, không có `c_n`). Seed, mô hình và optimizer được khởi tạo lại từ đầu.

## 2. Huấn luyện GRU

| Epoch | Train loss | Dev loss | Dev macro-F1 | Giây |
|---|---|---|---|---|
| 1 | … | … | … | … |
| … | … | … | … | … |
| 10 | … | … | … | … |

![](outputs/gru/learning_curve.png)

## 3. Kết quả GRU trên test

| Accuracy | Precision-macro | Recall-macro | F1-macro |
|---|---|---|---|
| … | … | … | … |

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | … | … | … | … |
| neutral | … | … | … | … |
| positive | … | … | … | … |

![](outputs/gru/confusion_matrix.png)

Phân tích lỗi dev (ít nhất 3 câu, lấy từ `outputs/gru/dev_errors.csv`):

| # | Câu | Nhãn thật | Dự đoán | Nguyên nhân |
|---|---|---|---|---|
| 1 | … | … | … | … |
| 2 | … | … | … | … |
| 3 | … | … | … | … |

## 4. So sánh LSTM, GRU và baseline (`outputs/comparison.csv`)

| Mô hình | Dev F1-macro tốt nhất | Epoch tốt nhất | Test F1-macro | Test accuracy | Số tham số | Giây/epoch |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | … | — | … | … | … | … (fit) |
| LSTM 5 lớp | … | … | … | … | … | … |
| GRU 5 lớp | … | … | … | … | … | … |

![](outputs/comparison_curve.png)

**Chất lượng:** chênh lệch F1-macro giữa hai mô hình là bao nhiêu, nằm chủ yếu ở lớp nào (đặc biệt là neutral)? Có vượt baseline không? …

**Chi phí:** mỗi lớp GRU có 3 cổng, LSTM có 4, nên phần RNN của GRU chỉ khoảng 3/4 số tham số của LSTM (… so với …). Thời gian/epoch … so với … . Mô hình nào hội tụ nhanh hơn? …

**Lưu ý:** không giả định trước mô hình nào phải thắng. Kết quả chỉ từ một seed nên chênh lệch nhỏ chưa đủ để kết luận.

## 5. Kết luận

…
