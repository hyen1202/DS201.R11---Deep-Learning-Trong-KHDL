import torch
import torch.nn as nn
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2

from data import PAD_TAG


def train_one_epoch(model, loader, criterion, optimizer, device, clip=1.0):
    """Loss trung bình theo số token thật (bỏ nhãn đệm)."""
    model.train()
    tokens, running = 0, 0.0
    for ids, lengths, yb in loader:
        ids, yb = ids.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(ids, lengths)
        loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        n = int((yb != PAD_TAG).sum())
        running += loss.item() * n
        tokens += n
    return running / tokens


@torch.no_grad()
def evaluate(model, loader, criterion, tags, device):
    """Entity micro-F1 (seqeval strict IOB2); cắt theo độ dài thật trước khi đổi id -> nhãn."""
    model.eval()
    tokens, running = 0, 0.0
    y_true, y_pred = [], []
    for ids, lengths, yb in loader:
        ids, yb = ids.to(device), yb.to(device)
        logits = model(ids, lengths)
        n = int((yb != PAD_TAG).sum())
        running += criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)).item() * n
        tokens += n

        pred = logits.argmax(-1).cpu()
        for actual, guess, length in zip(yb.cpu(), pred, lengths):
            k = int(length)
            y_true.append([tags[int(i)] for i in actual[:k]])
            y_pred.append([tags[int(i)] for i in guess[:k]])

    f1 = float(f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0))
    return running / tokens, f1, y_true, y_pred
