# Bài 1 · LSTM 5 lớp · UIT-VSFC (sentiment)

```
Bai1_LSTM/
├── data.py        # tải + kiểm tra SHA-256, đọc JSON, từ điển, DataLoader (packing cần lengths)
├── model.py       # LSTMClassifier: Embedding 300 → LSTM 5 lớp, hidden 256 → Linear(256, 3)
├── engine.py      # train_one_epoch (clip_grad_norm_=1.0), evaluate (macro-F1)
├── train.py       # huấn luyện, giữ checkpoint có macro-F1 dev cao nhất; --baseline: TF-IDF
├── evaluate.py    # đánh giá trên test, lưu confusion matrix; --split dev: câu dự đoán sai
└── BaoCao_Bai1.md # báo cáo mẫu
```

Dữ liệu UIT-VSFC (chỉ dùng `sentence` và `sentiment`, không dùng `topic`). `train.py` tự tải
nếu thư mục chưa có:

```
UIT-VSFC/
├── UIT-VSFC-train.json    (11.426 câu)
├── UIT-VSFC-dev.json      (1.583 câu)
└── UIT-VSFC-test.json     (3.166 câu)
```
Nếu Google Drive chặn tải tự động thì tải tay 3 tệp JSON vào `/content/UIT-VSFC/`:

```
!pip -q install gdown
!mkdir -p /content/UIT-VSFC
!gdown 1eJdEStCQBf3GtbOIQfIR2iS-Wb3nlfJX -O /content/UIT-VSFC/UIT-VSFC-train.json
!gdown 1UWbzHFeUPu4AuofOEy0Fo0SFotVZHzUe -O /content/UIT-VSFC/UIT-VSFC-dev.json
!gdown 1g4imdabNbswIu91K6zKFGalkjDBBqaQq -O /content/UIT-VSFC/UIT-VSFC-test.json
```

## Chạy trên Colab (Terminal)

```bash
%cd /content/Bai1_LSTM
!pip install -r requirements.txt

!python model.py   # kiểm tra shape
!python train.py --data_root /content/UIT-VSFC --baseline --out_dir outputs/tfidf
!python train.py --data_root /content/UIT-VSFC --out_dir outputs/lstm
!python evaluate.py --data_root /content/UIT-VSFC --ckpt outputs/lstm/best.pt --split dev
!python evaluate.py --data_root /content/UIT-VSFC --ckpt outputs/lstm/best.pt
```

Tham số của `train.py`: `--emb 300 --hidden 256 --layers 5 --dropout 0.3 --batch_size 32 --epochs 10 --lr 1e-3 --clip 1.0 --seed 42 --out_dir outputs/lstm --baseline`.

Kết quả trong `outputs/lstm/`: `best.pt`, `history.csv`, `learning_curve.png`, `train_summary.json`, `dev_errors.csv`, `test_metrics.csv`, `classification_report.csv`, `confusion_matrix.png`.

Kết quả trong `outputs/tfidf/`: `test_metrics.csv`, `classification_report.csv`, `train_summary.json`.
