import torch
import torch.nn as nn
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2

from data import PAD_TAG


def train_one_epoch(model, loader, optimizer, device, clip=1.0):
    """Loss = NLL của CRF trung bình theo số token thật."""
    model.train()
    tokens, running = 0, 0.0
    for ids, lengths, yb in loader:
        ids, yb = ids.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = model.loss(ids, lengths, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        n = int((yb != PAD_TAG).sum())
        running += loss.item() * n
        tokens += n
    return running / tokens


@torch.no_grad()
def evaluate(model, loader, tags, device):
    """Giải mã Viterbi rồi chấm entity micro-F1 (seqeval strict IOB2)."""
    model.eval()
    tokens, running = 0, 0.0
    y_true, y_pred = [], []
    for ids, lengths, yb in loader:
        ids, yb = ids.to(device), yb.to(device)
        n = int((yb != PAD_TAG).sum())
        running += model.loss(ids, lengths, yb).item() * n
        tokens += n

        for actual, path, length in zip(yb.cpu(), model.decode(ids, lengths), lengths):
            k = int(length)
            y_true.append([tags[int(i)] for i in actual[:k]])
            y_pred.append([tags[i] for i in path])

    f1 = float(f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0))
    return running / tokens, f1, y_true, y_pred
