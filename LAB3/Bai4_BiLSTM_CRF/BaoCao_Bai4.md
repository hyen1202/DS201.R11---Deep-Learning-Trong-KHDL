# Báo cáo Bài 4*: BiLSTM + CRF và đối chiếu với Bài 3 (hướng b)

**Họ tên:** … **MSSV:** … **Môi trường:** …

## 1. Hướng chọn và giả thuyết

Chọn hướng (b): thêm CRF sau BiLSTM.
Ở Bài 3, mô hình phân loại từng token độc lập nên có thể sinh chuỗi nhãn không hợp lệ (ví dụ `O → I-LOCATION`) hoặc cắt sai biên thực thể. CRF học ma trận chuyển nhãn và giải mã cả câu bằng Viterbi. Kỳ vọng: giảm lỗi biên và tăng entity-F1.

## 2. Thiết lập

| Mục | Bài 3 · BiLSTM | Bài 4 · BiLSTM-CRF |
|---|---|---|
| Encoder | Embedding 300 → BiLSTM 5 lớp, 256/chiều → Linear(512, 21) | giống hệt |
| Loss | CE từng token (ignore_index=-100) | −log p(y\|x) của CRF, chia cho số token thật |
| Giải mã | argmax từng token | Viterbi trên cả câu |
| Tham số thêm | — | start 21 + end 21 + transition 21×21 = 483 |
| Dữ liệu, chia tập, seed, optimizer, số epoch, chọn checkpoint, độ đo | — | giữ nguyên như Bài 3 |

## 3. Kết quả (`outputs/comparison.csv`)

| Mô hình | Dev F1 tốt nhất | Epoch tốt nhất | Test P | Test R | Test F1 | Số tham số | Giây/epoch |
|---|---|---|---|---|---|---|---|
| BiLSTM (Bài 3) | … | … | … | … | … | … | … |
| BiLSTM-CRF | … | … | … | … | … | … | … |

![](outputs/comparison_curve.png)

F1 từng loại thực thể trên test:

| Loại | BiLSTM | BiLSTM-CRF |
|---|---|---|
| AGE | … | … |
| DATE | … | … |
| GENDER | … | … |
| JOB | … | … |
| LOCATION | … | … |
| NAME | … | … |
| ORGANIZATION | … | … |
| PATIENT_ID | … | … |
| SYMPTOM_AND_DISEASE | … | … |
| TRANSPORTATION | … | … |

Kiểu lỗi trên dev (`outputs/comparison_errors.csv`):

| Kiểu lỗi | BiLSTM | BiLSTM-CRF | Chênh lệch |
|---|---|---|---|
| Sai biên (đúng loại) | … | … | … |
| Sai loại (đúng biên) | … | … | … |
| Sai cả biên và loại | … | … | … |
| Bỏ sót thực thể | … | … | … |
| Thừa thực thể | … | … | … |

## 4. Phân tích

- **Kiến trúc hay số tham số?** CRF chỉ thêm 483 tham số (≈ …% tổng số). Vì vậy nếu F1 thay đổi thì nguyên nhân nằm ở cách mô hình hoá quan hệ giữa các nhãn liền kề và giải mã cả chuỗi, không phải do mô hình lớn hơn.
- **Lỗi biên:** … (có đúng giả thuyết không?)
- **Precision và recall:** …
- **Chi phí:** thời gian/epoch tăng …% vì forward algorithm và Viterbi phải chạy tuần tự theo độ dài câu.
- **Giới hạn:** chỉ chạy một seed (42), chưa đủ để kết luận tuyệt đối.

## 5. Kết luận

…
