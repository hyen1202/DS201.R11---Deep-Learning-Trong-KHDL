import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from seqeval.metrics import classification_report, precision_score, recall_score
from seqeval.metrics.sequence_labeling import get_entities
from seqeval.scheme import IOB2

from data import PAD_TAG, build_loader, read_split
from engine import evaluate
from model import BiLSTMTagger

ERROR_TYPES = ["sai biên (đúng loại)", "sai loại (đúng biên)", "sai cả biên và loại",
               "bỏ sót thực thể", "thừa thực thể"]


def get_args():
    p = argparse.ArgumentParser(description="Đánh giá BiLSTM NER trên PhoNER")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--ckpt", type=str, default="outputs/best.pt")
    p.add_argument("--split", type=str, default="test", choices=["test", "dev"],
                   help="test: P/R/F1 mức thực thể; dev: phân tích kiểu lỗi")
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


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    a, vocab, tags = ckpt["args"], ckpt["vocab"], ckpt["tags"]
    model = BiLSTMTagger(len(vocab), len(tags), a["emb"], a["hidden"], a["layers"],
                         a["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])

    rows = read_split(args.data_root, args.split)
    loader = build_loader(rows, vocab, tags, a["batch_size"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TAG)
    loss, f1, y_true, y_pred = evaluate(model, loader, criterion, tags, device)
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
