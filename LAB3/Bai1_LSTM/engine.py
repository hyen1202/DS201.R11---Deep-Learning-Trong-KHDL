import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def train_one_epoch(model, loader, criterion, optimizer, device, clip=1.0):
    model.train()
    total, running = 0, 0.0
    for ids, lengths, yb in loader:
        ids, yb = ids.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(ids, lengths), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        running += loss.item() * yb.size(0)
        total += yb.size(0)
    return running / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total, running = 0, 0.0
    y_true, y_pred = [], []
    for ids, lengths, yb in loader:
        ids, yb = ids.to(device), yb.to(device)
        logits = model(ids, lengths)
        running += criterion(logits, yb).item() * yb.size(0)
        total += yb.size(0)
        y_true += yb.cpu().tolist()
        y_pred += logits.argmax(1).cpu().tolist()

    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro",
                              zero_division=0))
    return running / total, macro_f1, y_true, y_pred
