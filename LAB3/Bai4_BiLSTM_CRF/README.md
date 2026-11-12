# Bài 4* · BiLSTM 5 lớp + CRF · NER trên PhoNER_COVID19 (hướng b)

```
Bai4_BiLSTM_CRF/
├── data.py        # giống Bài 3: cùng tệp, từ điển, 21 nhãn BIO, chia tập
├── model.py       # BiLSTMCRF: encoder giống Bài 3 + CRF (forward algorithm, Viterbi)
├── engine.py      # train_one_epoch (NLL của CRF), evaluate (Viterbi + seqeval strict IOB2)
├── train.py       # huấn luyện, giữ checkpoint có entity-F1 dev cao nhất
├── evaluate.py    # P/R/F1 trên test; --split dev: kiểu lỗi; --compare: đối chiếu với Bài 3
└── BaoCao_Bai4.md # báo cáo mẫu
```

Chọn hướng (b) của đề: thêm CRF sau BiLSTM, giữ nguyên dữ liệu, chia tập, cấu hình, cách chọn
checkpoint và độ đo của Bài 3. CRF chỉ thêm 21 + 21 + 21×21 = 483 tham số.

Dữ liệu: dùng đúng thư mục `PhoNER/` của Bài 3 (`train.py` tự tải nếu chưa có).
Để đối chiếu, cần chạy Bài 3 trước (`Bai3_BiLSTM_NER/outputs`, gồm cả `--split dev`).

## Chạy trên Colab (Terminal)

```bash
%cd /content/Bai4_BiLSTM_CRF
!pip install -r requirements.txt

!python model.py   # kiểm tra shape + Viterbi
!python train.py --data_root /content/PhoNER --out_dir outputs/crf
!python evaluate.py --data_root /content/PhoNER --ckpt outputs/crf/best.pt --split dev
!python evaluate.py --data_root /content/PhoNER --ckpt outputs/crf/best.pt
!python evaluate.py --compare /content/Bai3_BiLSTM_NER/outputs outputs/crf
```

Tham số của `train.py`: `--emb 300 --hidden 256 --layers 5 --dropout 0.3 --batch_size 32 --epochs 10 --lr 1e-3 --clip 1.0 --seed 42 --out_dir outputs/crf`.

Kết quả trong `outputs/crf/`: `best.pt`, `history.csv`, `learning_curve.png`, `train_summary.json`, `dev_error_types.csv`, `dev_errors.csv`, `test_metrics.csv`, `classification_report.csv`.

Kết quả đối chiếu trong `outputs/`: `comparison.csv` (F1, số tham số, giây/epoch, epoch tốt nhất), `comparison_errors.csv` (số lỗi từng kiểu của hai mô hình), `comparison_curve.png`.
