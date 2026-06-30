"""
inference.py
Load a trained AASCEN model and run aspect-sentiment prediction on a single
input sentence. Extracts aspect spans (BIO -> spans), classifies sentiment for
each aspect, and saves a visualization of the aspect-sentiment pairings.

Usage:
    python inference.py --text "The screen is sharp but the battery drains fast."
    python inference.py --text "Totally overpriced for tiny portions." --checkpoint checkpoints/aascen_best.pt
"""

import os
import argparse

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DataConfig, PathConfig, DEVICE
from dataset import get_tokenizer
from model import AASCEN
from utils import bio_to_spans, load_checkpoint


SENT_COLORS = {"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"}


@torch.no_grad()
def predict(model, tokenizer, text):
    """Return a list of (aspect_text, sentiment_label, confidence)."""
    model.eval()
    enc = tokenizer(text, return_offsets_mapping=True, truncation=True,
                    max_length=DataConfig.MAX_SEQ_LENGTH, padding="max_length",
                    return_tensors="pt")
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    offsets = enc["offset_mapping"][0].tolist()

    # 1) aspect extraction via CRF decode
    decoded = model.predict_aspects(input_ids, attention_mask)[0]
    spans = bio_to_spans(decoded)

    # 2) sentiment classification over each predicted span (Eq. 26-27)
    Ha, Hs, _, _ = model.encode(input_ids, attention_mask)
    results = []
    for (s, e) in sorted(spans):
        span_repr = Hs[0, s:e + 1].mean(dim=0)
        logits = model.sent_head(span_repr)
        probs = F.softmax(logits, dim=-1)
        pred_id = int(probs.argmax().item())
        conf = float(probs.max().item())
        # map token span back to surface text
        char_start = offsets[s][0]
        char_end = offsets[e][1]
        aspect_text = text[char_start:char_end] if char_end > char_start else f"tok[{s}:{e}]"
        results.append((aspect_text, DataConfig.SENT_ID2LABEL[pred_id], conf))
    return results


def visualize(text, results, path):
    fig, ax = plt.subplots(figsize=(8, 2 + 0.5 * max(1, len(results))), dpi=300)
    ax.axis("off")
    ax.text(0.02, 0.92, "Input:", fontsize=11, fontweight="bold", transform=ax.transAxes)
    ax.text(0.12, 0.92, text, fontsize=11, transform=ax.transAxes, wrap=True)
    if not results:
        ax.text(0.02, 0.6, "No aspects detected.", fontsize=10, transform=ax.transAxes)
    else:
        y = 0.7
        for aspect, sent, conf in results:
            color = SENT_COLORS.get(sent, "#333333")
            ax.text(0.04, y, f"{aspect}", fontsize=11, fontweight="bold",
                    transform=ax.transAxes)
            ax.text(0.40, y, f"{sent}", fontsize=11, color=color,
                    fontweight="bold", transform=ax.transAxes)
            ax.text(0.65, y, f"conf={conf:.2f}", fontsize=10, color="#555555",
                    transform=ax.transAxes)
            y -= 0.16
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(text, checkpoint=PathConfig.BEST_MODEL):
    os.makedirs(PathConfig.RESULTS_DIR, exist_ok=True)
    tokenizer = get_tokenizer()
    model = AASCEN().to(DEVICE)
    if os.path.exists(checkpoint):
        model, _ = load_checkpoint(model, checkpoint, map_location=DEVICE)
        print(f"Loaded checkpoint: {checkpoint}")
    else:
        print(f"[warn] checkpoint {checkpoint} not found; using untrained weights")

    results = predict(model, tokenizer, text)
    print(f"\nInput: {text}")
    if not results:
        print("  (no aspects detected)")
    for aspect, sent, conf in results:
        print(f"  aspect='{aspect}'  ->  {sent}  (conf={conf:.2f})")

    out_path = os.path.join(PathConfig.RESULTS_DIR, "inference_result.png")
    visualize(text, results, out_path)
    print(f"\nVisualization saved -> {out_path}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="Input sentence to analyze")
    ap.add_argument("--checkpoint", default=PathConfig.BEST_MODEL)
    args = ap.parse_args()
    run(args.text, args.checkpoint)
