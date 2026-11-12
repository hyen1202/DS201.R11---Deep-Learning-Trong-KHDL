import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from data import LABELS, build_loader, read_split
from engine import evaluate
from model import GRUClassifier


def get_args():
    p = argparse.ArgumentParser(description="Đánh giá GRU trên UIT-VSFC")
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--ckpt", type=str, default="outputs/gru/best.pt")
    p.add_argument("--split", type=str, default="test", choices=["test", "dev"],
                   help="test: độ đo + confusion matrix; dev: lưu các câu dự đoán sai")
    p.add_argument("--compare", nargs="+", default=None,
                   help="các thư mục output (TF-IDF, LSTM, GRU) cần lập bảng so sánh")
    return p.parse_args()


def save_confusion_matrix(cm, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues",
                                                            colorbar=False)
    ax.set_xlabel("dự đoán")
    ax.set_ylabel("nhãn thật")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def compare(dirs, out_dir="outputs"):
    """Bảng LSTM/GRU/baseline: F1-macro dev/test, số tham số, thời gian/epoch, epoch tốt nhất."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for d in map(Path, dirs):
        s = json.loads((d / "train_summary.json").read_text(encoding="utf-8"))
        t = pd.read_csv(d / "test_metrics.csv").iloc[0]
        rows.append({"model": s["model"], "best_dev_f1": s["best_dev_f1"],
                     "best_epoch": s["best_epoch"], "test_accuracy": t["accuracy"],
                     "test_f1_macro": t["f1_macro"], "params": s["params"],
                     "sec_per_epoch": s["sec_per_epoch"]})
        if (d / "history.csv").exists():
            h = pd.read_csv(d / "history.csv")
            axes[0].plot(h.epoch, h.train_loss, marker="o", label=f"{s['model']} train")
            axes[1].plot(h.epoch, h.dev_f1, marker="o", label=s["model"])
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "comparison.csv", index=False, encoding="utf-8-sig")

    axes[0].set_title("Train loss")
    axes[1].set_title("Dev macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "comparison_curve.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("đã lưu:", Path(out_dir) / "comparison.csv", "|",
          Path(out_dir) / "comparison_curve.png")


def main():
    args = get_args()
    if args.compare:
        return compare(args.compare)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    a, vocab = ckpt["args"], ckpt["vocab"]
    model = GRUClassifier(len(vocab), a["emb"], a["hidden"], a["layers"],
                           a["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])

    rows = read_split(args.data_root, args.split)
    loader = build_loader(rows, vocab, a["batch_size"])
    loss, f1, y_true, y_pred = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    print(f"checkpoint epoch {ckpt['epoch']} | {args.split} loss {loss:.4f}\n")
    out_dir = Path(args.ckpt).parent

    if args.split == "dev":
        # các câu dev dự đoán sai để phân tích lỗi (>= 3 trường hợp)
        errors = pd.DataFrame([{"sentence": r["sentence"], "gold": LABELS[t],
                                "pred": LABELS[p]}
                               for r, t, p in zip(rows, y_true, y_pred) if t != p])
        errors.to_csv(out_dir / "dev_errors.csv", index=False, encoding="utf-8-sig")
        print(f"số câu dev dự đoán sai: {len(errors)}/{len(rows)} -> "
              f"{out_dir / 'dev_errors.csv'}")
        return

    # các độ đo trên test
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2],
                                                 average="macro", zero_division=0)
    metrics = pd.DataFrame([{"accuracy": accuracy_score(y_true, y_pred),
                             "precision": p, "recall": r, "f1_macro": f1}])
    print(f" {'-'*10} Kết quả trên test {'-'*10}")
    print(metrics.round(4).to_string(index=False), "\n")
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)

    # F1 từng lớp
    print(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=LABELS, digits=4,
                                zero_division=0))
    rep = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=LABELS, zero_division=0,
                                output_dict=True)
    pd.DataFrame(rep).T.to_csv(out_dir / "classification_report.csv", encoding="utf-8-sig")

    cm_path = out_dir / "confusion_matrix.png"
    save_confusion_matrix(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]), LABELS, cm_path)
    print("đã lưu:", out_dir / "test_metrics.csv", "|",
          out_dir / "classification_report.csv", "|", cm_path)


if __name__ == "__main__":
    main()
