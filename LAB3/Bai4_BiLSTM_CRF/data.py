import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

PAD, UNK = 0, 1
PAD_TAG = -100          # chỉ dùng để đệm nhãn, không phải lớp dự đoán

URL = "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/main/data/syllable/"
DATA_FILES = [
    ("train_syllable.json", "fb4097f6ac956a03e484319898db0dafc7283c135cd7888f803ad26a5a253419"),
    ("dev_syllable.json", "c74393fb5d1547d51ddda175830892ca62a7efa2d93291b21a35cb21bfee612e"),
    ("test_syllable.json", "4b677028d6db5e1dab74d727d88b719454da60cfeaba681d9ee401fc83b04c77"),
]


def download(data_root):
    """Tải PhoNER syllable (nếu chưa có) và kiểm tra SHA-256."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in DATA_FILES:
        path = root / name
        if not path.exists():
            with urllib.request.urlopen(URL + name, timeout=90) as resp:
                path.write_bytes(resp.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Checksum không khớp: " + name)


def read_split(data_root, split):
    """JSON Lines: mỗi dòng {words, tags}; giữ nguyên, không tách từ lại."""
    path = Path(data_root) / f"{split}_syllable.json"
    rows = [json.loads(line) for line in
            path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    assert all(len(r["words"]) == len(r["tags"]) > 0 for r in rows)
    return rows


def build_vocab(rows, min_freq=2):
    """Từ điển và danh sách nhãn BIO chỉ xây từ train (giữ chữ hoa, dấu câu)."""
    freq = Counter(w for r in rows for w in r["words"])
    tokens = sorted(t for t, n in freq.items() if n >= min_freq)
    vocab = {"<pad>": PAD, "<unk>": UNK, **{t: i + 2 for i, t in enumerate(tokens)}}
    tags = sorted({t for r in rows for t in r["tags"]})
    return vocab, tags


def collate(batch):
    ids = [torch.tensor(x, dtype=torch.long) for x, _ in batch]
    tags = [torch.tensor(y, dtype=torch.long) for _, y in batch]
    lengths = torch.tensor([len(x) for x in ids])
    return (pad_sequence(ids, batch_first=True, padding_value=PAD), lengths,
            pad_sequence(tags, batch_first=True, padding_value=PAD_TAG))


def build_loader(rows, vocab, tags, batch_size, shuffle=False, seed=42):
    tag_to_id = {t: i for i, t in enumerate(tags)}
    data = [([vocab.get(w, UNK) for w in r["words"]], [tag_to_id[t] for t in r["tags"]])
            for r in rows]
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))
