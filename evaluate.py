"""
evaluate.py
Load a trained AASCEN checkpoint, run on the test set, compute all metrics from
the paper, print a results table matching Tables 3-4, and save a confusion matrix
and ROC curve.

Metrics (Section 4.2):
  Aspect Term Extraction : Precision, Recall, F1 (exact span match)
  Aspect Sentiment       : Accuracy, Macro-F1
Plus confusion matrix and one-vs-rest ROC curves for sentiment.

Usage:
    python evaluate.py --dataset semeval --domain restaurant
    python evaluate.py --dataset mdoc --domain healthcare --checkpoint checkpoints/aascen_best.pt
"""

import os
import argparse

import torch
import torch.nn.functional as F

from config import PathConfig, DEVICE, make_dirs
from dataset import build_semeval_loaders, build_mdoc_loaders
from model import AASCEN
from utils import (ate_prf, sentiment_metrics, save_confusion_matrix,
                   save_roc_curve, load_checkpoint)


@torch.no_grad()
def run_eval(model, loader):
    model.eval()
    pred_tags, gold_tags = [], []
    sent_preds, sent_targets, sent_probs = [], [], []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            ate_labels=batch["ate_labels"], aspect_starts=batch["aspect_starts"],
            aspect_ends=batch["aspect_ends"], aspect_sentiments=batch["aspect_sentiments"],
            sent_label=batch["sent_label"],
        )
        decoded = model.predict_aspects(batch["input_ids"], batch["attention_mask"])
        pred_tags.extend(decoded)
        gold_tags.extend(batch["ate_labels"].cpu().tolist())
        if "sent_logits" in out:
            probs = F.softmax(out["sent_logits"], dim=-1)
            sent_preds.extend(out["sent_logits"].argmax(-1).cpu().tolist())
            sent_targets.extend(out["sent_targets"].cpu().tolist())
            sent_probs.extend(probs.cpu().tolist())

    ate = ate_prf(pred_tags, gold_tags)
    sent = sentiment_metrics(sent_preds, sent_targets)
    return ate, sent, sent_targets, sent_preds, sent_probs


def print_results_table(domain, ate, sent):
    print("\n" + "=" * 60)
    print(f"  AASCEN Test Results  ({domain})")
    print("=" * 60)
    print("  Aspect Term Extraction (Table 4 format)")
    print(f"    Precision : {ate['precision']:.2f}")
    print(f"    Recall    : {ate['recall']:.2f}")
    print(f"    F1        : {ate['f1']:.2f}")
    print("  Aspect Sentiment Classification (Table 3 format)")
    print(f"    Accuracy  : {sent['accuracy']:.2f}")
    print(f"    Macro-F1  : {sent['macro_f1']:.2f}")
    print("=" * 60 + "\n")


def evaluate(dataset="semeval", domain="restaurant", checkpoint=PathConfig.BEST_MODEL):
    make_dirs()
    if dataset == "semeval":
        _, _, test_loader, _ = build_semeval_loaders(domain)
    else:
        _, test_loader, _ = build_mdoc_loaders(domain)

    model = AASCEN().to(DEVICE)
    if os.path.exists(checkpoint):
        model, ckpt = load_checkpoint(model, checkpoint, map_location=DEVICE)
        print(f"Loaded checkpoint from {checkpoint} (epoch {ckpt.get('epoch')})")
    else:
        print(f"[warn] checkpoint {checkpoint} not found; evaluating untrained model")

    ate, sent, targets, preds, probs = run_eval(model, test_loader)
    print_results_table(domain, ate, sent)

    # Save confusion matrix + ROC
    if targets:
        cm_path = os.path.join(PathConfig.RESULTS_DIR, f"confusion_matrix_{dataset}_{domain}.png")
        roc_path = os.path.join(PathConfig.RESULTS_DIR, f"roc_curve_{dataset}_{domain}.png")
        save_confusion_matrix(targets, preds, cm_path)
        save_roc_curve(targets, probs, roc_path)
        print(f"Saved confusion matrix -> {cm_path}")
        print(f"Saved ROC curve        -> {roc_path}")

    # Persist metrics
    import json
    with open(os.path.join(PathConfig.RESULTS_DIR, f"metrics_{dataset}_{domain}.json"), "w") as f:
        json.dump({"ate": ate, "sentiment": sent}, f, indent=2)
    return ate, sent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["semeval", "mdoc"], default="semeval")
    ap.add_argument("--domain", default="restaurant")
    ap.add_argument("--checkpoint", default=PathConfig.BEST_MODEL)
    args = ap.parse_args()
    evaluate(args.dataset, args.domain, args.checkpoint)
