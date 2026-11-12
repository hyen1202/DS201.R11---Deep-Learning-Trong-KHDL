import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import LABEL_TO_ID, build_loader, build_vocab, download, read_split
from engine import evaluate, train_one_epoch
from model import LSTMClassifier, n_params


def get_args():
    p = argparse.ArgumentParser(description="Bài 1: LSTM 5 lớp phân loại cảm xúc UIT-VSFC")
    p.add_argument("--data_root", type=str, required=True,
                   help="thư mục chứa UIT-VSFC-{train,dev,test}.json")
    p.add_argument("--emb", type=int, default=300)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="outputs/lstm")
    p.add_argument("--baseline", action="store_true",
                   help="chạy baseline TF-IDF + Logistic Regression thay cho LSTM")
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
                 label="dev_macro_f1")
    axes[1].set_title("Dev macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run_baseline(args, out_dir):
    """TF-IDF chỉ fit trên train; dùng cùng chia tập để có mốc đối chiếu."""
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, classification_report,
                                 precision_recall_fscore_support)
    from sklearn.pipeline import make_pipeline
    from data import LABELS

    data = {s: read_split(args.data_root, s) for s in ["train", "dev", "test"]}
    X = {s: [r["sentence"] for r in d] for s, d in data.items()}
    y = {s: [LABEL_TO_ID[r["sentiment"]] for r in d] for s, d in data.items()}
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b"),
        LogisticRegression(max_iter=1000, random_state=args.seed))
    t0 = time.perf_counter()
    clf.fit(X["train"], y["train"])
    fit_time = time.perf_counter() - t0

    dev_pred, test_pred = clf.predict(X["dev"]), clf.predict(X["test"])
    p, r, f1, _ = precision_recall_fscore_support(y["test"], test_pred, labels=[0, 1, 2],
                                                  average="macro", zero_division=0)
    metrics = pd.DataFrame([{"accuracy": accuracy_score(y["test"], test_pred),
                             "precision": p, "recall": r, "f1_macro": f1}])
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)
    rep = classification_report(y["test"], test_pred, labels=[0, 1, 2], target_names=LABELS,
                                zero_division=0, output_dict=True)
    pd.DataFrame(rep).T.to_csv(out_dir / "classification_report.csv", encoding="utf-8-sig")
    dev_f1 = precision_recall_fscore_support(y["dev"], dev_pred, labels=[0, 1, 2],
                                             average="macro", zero_division=0)[2]
    summary = {"model": "TF-IDF + LogReg", "best_epoch": None, "best_dev_f1": dev_f1,
               "params": int(clf[1].coef_.size + clf[1].intercept_.size),
               "sec_per_epoch": fit_time}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"TF-IDF dev macro-F1: {dev_f1:.4f} | thời gian fit: {fit_time:.1f}s\n")
    print(f" {'-'*10} Kết quả trên test {'-'*10}")
    print(metrics.round(4).to_string(index=False), "\n")
    print(classification_report(y["test"], test_pred, labels=[0, 1, 2], target_names=LABELS, digits=4,
                                zero_division=0))


def main():
    args = get_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    download(args.data_root)

    if args.baseline:
        return run_baseline(args, out_dir)

    train_rows = read_split(args.data_root, "train")
    dev_rows = read_split(args.data_root, "dev")
    vocab = build_vocab(train_rows)
    train_dl = build_loader(train_rows, vocab, args.batch_size, shuffle=True, seed=args.seed)
    dev_dl = build_loader(dev_rows, vocab, args.batch_size)
    print(f"device: {device} | vocab: {len(vocab)} | "
          f"train: {len(train_rows)} | dev: {len(dev_rows)}")

    model = LSTMClassifier(len(vocab), args.emb, args.hidden, args.layers,
                           args.dropout).to(device)
    print(f"LSTM {args.layers} lớp: {n_params(model):,} tham số")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history, best_f1, best_ep = [], -1.0, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss = train_one_epoch(model, train_dl, criterion, optimizer, device, args.clip)
        ep_time = time.perf_counter() - t0

        dv_loss, dv_f1, _, _ = evaluate(model, dev_dl, criterion, device)
        history.append(dict(epoch=ep, train_loss=tr_loss, dev_loss=dv_loss, dev_f1=dv_f1,
                            epoch_time=ep_time))

        mark = ""
        if dv_f1 > best_f1:
            best_f1, best_ep = dv_f1, ep
            torch.save({"model": model.state_dict(), "vocab": vocab, "epoch": ep,
                        "args": vars(args)}, out_dir / "best.pt")
            mark = " *"

        print(f"epoch {ep:>2} | train loss: {tr_loss:.4f} | dev loss: {dv_loss:.4f}"
              f" | dev macro-F1: {dv_f1:.4f} | {ep_time:.1f}s{mark}")

    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    save_learning_curve(history, out_dir / "learning_curve.png")

    avg_time = sum(h["epoch_time"] for h in history) / len(history)
    summary = {"model": f"LSTM {args.layers} lớp", "best_epoch": best_ep,
               "best_dev_f1": best_f1, "params": n_params(model), "sec_per_epoch": avg_time}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2,
                                                           ensure_ascii=False))
    print(f"\nbest dev macro-F1: {best_f1:.4f} (epoch {best_ep}) -> {out_dir / 'best.pt'}")
    print(f"thời gian trung bình: {avg_time:.1f} giây/epoch")


if __name__ == "__main__":
    main()
