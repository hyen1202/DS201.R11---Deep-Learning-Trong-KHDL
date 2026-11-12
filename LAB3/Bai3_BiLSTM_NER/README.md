# Bài 3 · Encoder BiLSTM 5 lớp · NER trên PhoNER_COVID19

```
Bai3_BiLSTM_NER/
├── data.py        # tải + kiểm tra SHA-256, đọc JSON Lines, từ điển, 21 nhãn BIO, PAD_TAG = -100
├── model.py       # BiLSTMTagger: Embedding 300 → BiLSTM 5 lớp (256/chiều) → Linear(512, 21)
├── engine.py      # train_one_epoch (CE ignore_index=-100), evaluate (entity F1, seqeval strict IOB2)
├── train.py       # huấn luyện, giữ checkpoint có entity-F1 dev cao nhất
├── evaluate.py    # P/R/F1 mức thực thể trên test; --split dev: thống kê kiểu lỗi
└── BaoCao_Bai3.md # báo cáo mẫu
```

Dữ liệu PhoNER_COVID19 bản syllable (giữ nguyên words/tags, không tách từ lại). `train.py`
tự tải từ GitHub của VinAI nếu thư mục chưa có:

```
PhoNER/
├── train_syllable.json    (5.027 câu)
├── dev_syllable.json      (2.000 câu)
└── test_syllable.json     (3.000 câu)
```
PhoNER chỉ dùng cho giáo dục/nghiên cứu và không được phân phối lại, nên không nộp kèm dữ liệu.

## Chạy trên Colab (Terminal)

```bash
%cd /content/Bai3_BiLSTM_NER
!pip install -r requirements.txt

!python model.py   # kiểm tra shape
!python train.py --data_root /content/PhoNER --out_dir outputs
!python evaluate.py --data_root /content/PhoNER --ckpt outputs/best.pt --split dev
!python evaluate.py --data_root /content/PhoNER --ckpt outputs/best.pt
```

Tham số của `train.py`: `--emb 300 --hidden 256 --layers 5 --dropout 0.3 --batch_size 32 --epochs 10 --lr 1e-3 --clip 1.0 --seed 42 --out_dir outputs`.

Kết quả trong `outputs/`: `best.pt`, `history.csv`, `learning_curve.png`, `train_summary.json`, `dev_error_types.csv`, `dev_errors.csv`, `test_metrics.csv`, `classification_report.csv`.

`dev_errors.csv` chứa câu gốc của PhoNER, chỉ dùng để tự phân tích. Khi minh hoạ trong repo công khai, dùng ví dụ tự tạo.
