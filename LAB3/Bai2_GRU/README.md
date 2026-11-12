# Bài 2 · GRU 5 lớp · UIT-VSFC (sentiment) · so sánh với LSTM

```
Bai2_GRU/
├── data.py        # giống Bài 1: cùng tệp, từ điển, cách tách token, ánh xạ sentiment
├── model.py       # GRUClassifier: Embedding 300 → GRU 5 lớp, hidden 256 → Linear(256, 3)
├── engine.py      # train_one_epoch (clip_grad_norm_=1.0), evaluate (macro-F1)
├── train.py       # huấn luyện, giữ checkpoint có macro-F1 dev cao nhất
├── evaluate.py    # đánh giá trên test, confusion matrix; --split dev; --compare: bảng LSTM/GRU/TF-IDF
└── BaoCao_Bai2.md # báo cáo mẫu
```

Dữ liệu: dùng đúng thư mục `UIT-VSFC/` của Bài 1 (xem README Bài 1 để tải).
Để lập bảng so sánh, cần chạy Bài 1 trước (`Bai1_LSTM/outputs/lstm` và `Bai1_LSTM/outputs/tfidf`).

## Chạy trên Colab (Terminal)

```bash
%cd /content/Bai2_GRU
!pip install -r requirements.txt

!python model.py   # kiểm tra shape
!python train.py --data_root /content/UIT-VSFC --out_dir outputs/gru
!python evaluate.py --data_root /content/UIT-VSFC --ckpt outputs/gru/best.pt --split dev
!python evaluate.py --data_root /content/UIT-VSFC --ckpt outputs/gru/best.pt
!python evaluate.py --compare /content/Bai1_LSTM/outputs/tfidf /content/Bai1_LSTM/outputs/lstm outputs/gru
```

Tham số của `train.py`: `--emb 300 --hidden 256 --layers 5 --dropout 0.3 --batch_size 32 --epochs 10 --lr 1e-3 --clip 1.0 --seed 42 --out_dir outputs/gru`.

Kết quả trong `outputs/gru/`: `best.pt`, `history.csv`, `learning_curve.png`, `train_summary.json`, `dev_errors.csv`, `test_metrics.csv`, `classification_report.csv`, `confusion_matrix.png`.

Kết quả so sánh trong `outputs/`: `comparison.csv` (F1-macro dev/test, số tham số, giây/epoch, epoch tốt nhất), `comparison_curve.png`.
