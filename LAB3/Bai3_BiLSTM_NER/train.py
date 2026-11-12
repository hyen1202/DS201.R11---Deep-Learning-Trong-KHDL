import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import PAD_TAG, build_loader, build_vocab, download, read_split
from engine import evaluate, train_one_epoch
from model import BiLSTMTagger, n_params


def get_args():
    p = argparse.ArgumentParser(description="Bài 3: Encoder BiLSTM 5 lớp cho NER (PhoNER)")
    p.add_argument("--data_root", type=str, required=True,
                   help="thư mục chứa {train,dev,test}_syllable.json")
    p.add_argument("--emb", type=int, default=300)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="outputs")
    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_learning_curve(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train_loss")
    axes[0].plot(ep, [h["dev_loss"] for h in history], marker="o", label="dev_loss")
    axes[0].set_title("Loss")
    axes[1].plot(ep, [h["dev_f1"] for h in history], marker="o", color="C2",
                 label="dev_entity_f1")
    axes[1].set_title("Dev entity micro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    args = get_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    download(args.data_root)

    train_rows = read_split(args.data_root, "train")
    dev_rows = read_split(args.data_root, "dev")
    vocab, tags = build_vocab(train_rows)
    train_dl = build_loader(train_rows, vocab, tags, args.batch_size, shuffle=True,
                            seed=args.seed)
    dev_dl = build_loader(dev_rows, vocab, tags, args.batch_size)
    print(f"device: {device} | vocab: {len(vocab)} | số nhãn BIO: {len(tags)} | "
          f"train: {len(train_rows)} | dev: {len(dev_rows)}")

    model = BiLSTMTagger(len(vocab), len(tags), args.emb, args.hidden, args.layers,
                         args.dropout).to(device)
    print(f"BiLSTM {args.layers} lớp: {n_params(model):,} tham số")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TAG)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history, best_f1, best_ep = [], -1.0, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss = train_one_epoch(model, train_dl, criterion, optimizer, device, args.clip)
        ep_time = time.perf_counter() - t0

        dv_loss, dv_f1, _, _ = evaluate(model, dev_dl, criterion, tags, device)
        history.append(dict(epoch=ep, train_loss=tr_loss, dev_loss=dv_loss, dev_f1=dv_f1,
                            epoch_time=ep_time))

        mark = ""
        if dv_f1 > best_f1:
            best_f1, best_ep = dv_f1, ep
            torch.save({"model": model.state_dict(), "vocab": vocab, "tags": tags,
                        "epoch": ep, "args": vars(args)}, out_dir / "best.pt")
            mark = " *"

        print(f"epoch {ep:>2} | train loss: {tr_loss:.4f} | dev loss: {dv_loss:.4f}"
              f" | dev entity-F1: {dv_f1:.4f} | {ep_time:.1f}s{mark}")

    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    save_learning_curve(history, out_dir / "learning_curve.png")

    avg_time = sum(h["epoch_time"] for h in history) / len(history)
    summary = {"model": f"BiLSTM {args.layers} lớp", "best_epoch": best_ep,
               "best_dev_f1": best_f1, "params": n_params(model), "sec_per_epoch": avg_time}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2,
                                                           ensure_ascii=False))
    print(f"\nbest dev entity-F1: {best_f1:.4f} (epoch {best_ep}) -> {out_dir / 'best.pt'}")
    print(f"thời gian trung bình: {avg_time:.1f} giây/epoch")


if __name__ == "__main__":
    main()
