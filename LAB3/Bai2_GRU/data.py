import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
PAD, UNK = 0, 1

DATA_FILES = [
    ("UIT-VSFC-train.json",
     "https://drive.google.com/uc?export=download&id=1eJdEStCQBf3GtbOIQfIR2iS-Wb3nlfJX",
     "e41e65672f2ade65ee8d2d394659a2bfeabbce987f0d2ad9e19998068a78fc1e"),
    ("UIT-VSFC-dev.json",
     "https://drive.google.com/uc?export=download&id=1UWbzHFeUPu4AuofOEy0Fo0SFotVZHzUe",
     "ab781a38209c17e640e077f83d82ecb9ea4f3469e63fc6ec2a232b0da6fbe823"),
    ("UIT-VSFC-test.json",
     "https://drive.google.com/uc?export=download&id=1g4imdabNbswIu91K6zKFGalkjDBBqaQq",
     "14a6c5697907084086551a17c76e908dad88f2dc3b8be720c9880c8fc1212aa6"),
]


def download(data_root):
    """Tải UIT-VSFC (nếu chưa có) và kiểm tra SHA-256."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    for name, url, expected in DATA_FILES:
        path = root / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as resp:
                path.write_bytes(resp.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Checksum không khớp (hoặc tải về HTML): " + name)


def read_split(data_root, split):
    """Mỗi tệp là JSON array {sentence, sentiment, topic}; chỉ dùng sentence + sentiment."""
    path = Path(data_root) / f"UIT-VSFC-{split}.json"
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    assert all(r["sentiment"] in LABELS for r in rows)
    return rows


def tokenize(text):
    return text.lower().split()


def build_vocab(rows, min_freq=2):
    """Từ điển chỉ xây từ train; 0 = <pad>, 1 = <unk>."""
    freq = Counter(t for r in rows for t in tokenize(r["sentence"]))
    tokens = sorted(t for t, n in freq.items() if n >= min_freq)
    return {"<pad>": PAD, "<unk>": UNK, **{t: i + 2 for i, t in enumerate(tokens)}}


def encode(tokens, vocab):
    # từ chưa thấy -> UNK; câu rỗng vẫn cần 1 bước để packing nhận length > 0
    return [vocab.get(t, UNK) for t in tokens] or [UNK]


def collate(batch):
    ids = [torch.tensor(x, dtype=torch.long) for x, _ in batch]
    lengths = torch.tensor([len(x) for x in ids])
    x = pad_sequence(ids, batch_first=True, padding_value=PAD)
    y = torch.tensor([label for _, label in batch])
    return x, lengths, y


def build_loader(rows, vocab, batch_size, shuffle=False, seed=42):
    data = [(encode(tokenize(r["sentence"]), vocab), LABEL_TO_ID[r["sentiment"]])
            for r in rows]
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))
