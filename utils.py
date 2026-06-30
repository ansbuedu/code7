"""
utils.py
Helper functions: reproducibility, metric computation, BIO span extraction,
visualization (confusion matrix, ROC curve), and the augmentation pipeline entry.

Metrics (Section 4.2):
  - Aspect Term Extraction: Precision, Recall, F1 with exact span matching.
  - Aspect Sentiment Classification: Accuracy, Macro-F1.
"""

import os
import random

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_fscore_support, accuracy_score,
                             f1_score, confusion_matrix, roc_curve, auc)

from config import DataConfig, PathConfig


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# BIO span extraction (exact-match evaluation, Section 4.2)
# ---------------------------------------------------------------------------
def bio_to_spans(tags):
    """Convert a list of BIO tag ids/strings to a set of (start, end) spans."""
    id2label = DataConfig.ATE_ID2LABEL
    spans, start = set(), None
    for i, t in enumerate(tags):
        label = id2label[t] if isinstance(t, int) else t
        if label == "B-ASP":
            if start is not None:
                spans.add((start, i - 1))
            start = i
        elif label == "I-ASP":
            if start is None:
                start = i
        else:  # O
            if start is not None:
                spans.add((start, i - 1))
                start = None
    if start is not None:
        spans.add((start, len(tags) - 1))
    return spans


def ate_prf(pred_tag_seqs, gold_tag_seqs):
    """Exact-span precision/recall/F1 for aspect term extraction."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_tag_seqs, gold_tag_seqs):
        gold = [g for g in gold if g != -100]
        pred = pred[:len(gold)]
        p_spans = bio_to_spans(pred)
        g_spans = bio_to_spans(gold)
        tp += len(p_spans & g_spans)
        fp += len(p_spans - g_spans)
        fn += len(g_spans - p_spans)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision * 100, "recall": recall * 100, "f1": f1 * 100}


# ---------------------------------------------------------------------------
# Sentiment metrics (Section 4.2)
# ---------------------------------------------------------------------------
def sentiment_metrics(preds, targets):
    preds = np.asarray(preds)
    targets = np.asarray(targets)
    if len(preds) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    acc = accuracy_score(targets, preds) * 100
    macro = f1_score(targets, preds, average="macro", zero_division=0) * 100
    return {"accuracy": acc, "macro_f1": macro}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def save_confusion_matrix(targets, preds, path, labels=DataConfig.SENTIMENT_LABELS):
    cm = confusion_matrix(targets, preds, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Sentiment Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(targets, probs, path, labels=DataConfig.SENTIMENT_LABELS):
    """One-vs-rest ROC for multi-class sentiment."""
    targets = np.asarray(targets)
    probs = np.asarray(probs)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    for c, name in enumerate(labels):
        y = (targets == c).astype(int)
        if y.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y, probs[:, c])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Sentiment ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history, path):
    """Plot loss + validation F1 over epochs."""
    fig, ax1 = plt.subplots(figsize=(6, 4), dpi=300)
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="b")
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_f1"], "r-s", label="Val F1")
    ax2.set_ylabel("Val F1", color="r")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def save_checkpoint(model, optimizer, epoch, best_metric, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "epoch": epoch,
        "best_metric": best_metric,
    }, path)


def load_checkpoint(model, path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt
