import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from seqeval.metrics import classification_report, precision_score, recall_score
from seqeval.metrics.sequence_labeling import get_entities
from seqeval.scheme import IOB2

from data import build_loader, read_split
from engine import evaluate
from model import BiLSTMCRF

ERROR_TYPES = ["sai biên (đúng loại)", "sai loại (đúng biên)", "sai cả biên và loại",
               "bỏ sót thực thể", "thừa thực thể"]


def get_args():
    p = argparse.ArgumentParser(description="Đánh giá BiLSTM-CRF trên PhoNER")
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--ckpt", type=str, default="outputs/best.pt")
    p.add_argument("--split", type=str, default="test", choices=["test", "dev"],
                   help="test: P/R/F1 mức thực thể; dev: phân tích kiểu lỗi")
    p.add_argument("--compare", nargs=2, default=None, metavar=("BAI3_DIR", "BAI4_DIR"),
                   help="so sánh BiLSTM (Bài 3) với BiLSTM-CRF (Bài 4)")
    return p.parse_args()


def classify_errors(gold_seq, pred_seq):
    """So khớp thực thể (loại, đầu, cuối) giữa gold và pred trong một câu."""
    gold, pred = set(get_entities(gold_seq)), set(get_entities(pred_seq))
    exact = gold & pred
    gold, pred = gold - exact, pred - exact
    errors, matched = [], set()
    for p in sorted(pred, key=lambda e: e[1]):
        overlap = [g for g in gold if g[1] <= p[2] and p[1] <= g[2]]
        if not overlap:
            errors.append(("thừa thực thể", None, p))
            continue
        g = overlap[0]
        matched.add(g)
        if (g[1], g[2]) == (p[1], p[2]):
            errors.append(("sai loại (đúng biên)", g, p))
        elif g[0] == p[0]:
            errors.append(("sai biên (đúng loại)", g, p))
        else:
            errors.append(("sai cả biên và loại", g, p))
    errors += [("bỏ sót thực thể", g, None) for g in gold - matched]
    return errors


def compare(dirs, out_dir="outputs"):
    """Đối chiếu Bài 3 và Bài 4: F1, số tham số, thời gian/epoch, kiểu lỗi trên dev."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, errs = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for d in map(Path, dirs):
        s = json.loads((d / "train_summary.json").read_text(encoding="utf-8"))
        t = pd.read_csv(d / "test_metrics.csv").iloc[0]
        rows.append({"model": s["model"], "best_dev_f1": s["best_dev_f1"],
                     "best_epoch": s["best_epoch"], "test_precision": t["precision"],
                     "test_recall": t["recall"], "test_f1": t["f1_micro"],
                     "params": s["params"], "sec_per_epoch": s["sec_per_epoch"]})
        if (d / "dev_error_types.csv").exists():
            errs[s["model"]] = pd.read_csv(d / "dev_error_types.csv").set_index("error")["count"]
        h = pd.read_csv(d / "history.csv")
        axes[0].plot(h.epoch, h.train_loss, marker="o", label=f"{s['model']} train")
        axes[0].plot(h.epoch, h.dev_loss, marker="o", ls="--", label=f"{s['model']} dev")
        axes[1].plot(h.epoch, h.dev_f1, marker="o", label=s["model"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False), "\n")
    df.to_csv(Path(out_dir) / "comparison.csv", index=False, encoding="utf-8-sig")
    if len(errs) == 2:
        err = pd.DataFrame(errs)
        err["delta"] = err.iloc[:, 1] - err.iloc[:, 0]
        print("Kiểu lỗi trên dev:")
        print(err.to_string(), "\n")
        err.to_csv(Path(out_dir) / "comparison_errors.csv", encoding="utf-8-sig")

    axes[0].set_title("Loss")
    axes[1].set_title("Dev entity micro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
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
    a, vocab, tags = ckpt["args"], ckpt["vocab"], ckpt["tags"]
    model = BiLSTMCRF(len(vocab), len(tags), a["emb"], a["hidden"], a["layers"],
                      a["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])

    rows = read_split(args.data_root, args.split)
    loader = build_loader(rows, vocab, tags, a["batch_size"])
    loss, f1, y_true, y_pred = evaluate(model, loader, tags, device)
    print(f"checkpoint epoch {ckpt['epoch']} | {args.split} loss {loss:.4f}\n")
    out_dir = Path(args.ckpt).parent

    if args.split == "dev":
        # phân tích kiểu lỗi trên dev (>= 3 kiểu)
        counts, examples = Counter(), []
        for r, gold, pred in zip(rows, y_true, y_pred):
            span = lambda e: "" if e is None else (                       # noqa: E731
                " ".join(r["words"][e[1]:e[2] + 1]) + f" [{e[0]}]")
            for kind, g, p in classify_errors(gold, pred):
                counts[kind] += 1
                examples.append({"error": kind, "gold": span(g), "pred": span(p),
                                 "sentence": " ".join(r["words"])})
        err = pd.DataFrame([{"error": k, "count": counts[k]} for k in ERROR_TYPES])
        print(err.to_string(index=False))
        err.to_csv(out_dir / "dev_error_types.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(examples).to_csv(out_dir / "dev_errors.csv", index=False,
                                      encoding="utf-8-sig")
        print("\nđã lưu:", out_dir / "dev_error_types.csv", "|", out_dir / "dev_errors.csv")
        return

    # P/R/F1 micro mức thực thể trên test (seqeval strict IOB2)
    kw = dict(mode="strict", scheme=IOB2, zero_division=0)
    metrics = pd.DataFrame([{"precision": precision_score(y_true, y_pred, **kw),
                             "recall": recall_score(y_true, y_pred, **kw),
                             "f1_micro": f1}])
    print(f" {'-'*10} Kết quả trên test (entity-level) {'-'*10}")
    print(metrics.round(4).to_string(index=False), "\n")
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)

    # F1 từng loại thực thể
    print(classification_report(y_true, y_pred, digits=4, **kw))
    rep = classification_report(y_true, y_pred, output_dict=True, **kw)
    pd.DataFrame(rep).T.to_csv(out_dir / "classification_report.csv", encoding="utf-8-sig")
    print("đã lưu:", out_dir / "test_metrics.csv", "|", out_dir / "classification_report.csv")


if __name__ == "__main__":
    main()
