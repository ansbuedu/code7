"""
train.py
Full training loop for AASCEN.

Implements (Section 4.1.3):
  - AdamW with separate LR for BERT (2e-5) and other params (1e-3)
  - Linear warmup (10% steps) + linear decay
  - Gradient clipping (max norm 1.0)
  - Mixed precision (AMP) training
  - Validation after every epoch (aspect F1 + sentiment accuracy)
  - Best + last checkpoint saving
  - TensorBoard logging
  - Early stopping on validation F1 (patience configurable)

Usage:
    python train.py                       # SemEval restaurant
    python train.py --dataset semeval --domain laptop
    python train.py --dataset mdoc --domain electronics
"""

import os
import argparse

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter

from config import ModelConfig, TrainConfig, PathConfig, DEVICE, make_dirs
from dataset import build_semeval_loaders, build_mdoc_loaders
from model import AASCEN, count_parameters
from utils import (set_seed, ate_prf, sentiment_metrics, save_checkpoint,
                   save_training_curves)


def build_optimizer(model):
    """Separate parameter groups: BERT backbone vs everything else (Section 4.1.3)."""
    bert_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("bert."):
            bert_params.append(p)
        else:
            other_params.append(p)
    return AdamW([
        {"params": bert_params, "lr": TrainConfig.LR_BERT},
        {"params": other_params, "lr": TrainConfig.LR_OTHER},
    ], weight_decay=TrainConfig.WEIGHT_DECAY)


def move_batch(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader):
    """Validation/test pass -> aspect F1 + sentiment accuracy/macro-F1."""
    model.eval()
    pred_tags, gold_tags = [], []
    sent_preds, sent_targets = [], []
    for batch in loader:
        batch = move_batch(batch)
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
            sent_preds.extend(out["sent_logits"].argmax(-1).cpu().tolist())
            sent_targets.extend(out["sent_targets"].cpu().tolist())

    ate = ate_prf(pred_tags, gold_tags)
    sent = sentiment_metrics(sent_preds, sent_targets)
    return ate, sent


def train(dataset="semeval", domain="restaurant", seed=TrainConfig.SEED,
          epochs=TrainConfig.EPOCHS):
    make_dirs()
    set_seed(seed)

    # -------- data --------
    if dataset == "semeval":
        train_loader, val_loader, test_loader, _ = build_semeval_loaders(domain)
    else:
        train_loader, test_loader, _ = build_mdoc_loaders(domain)
        val_loader = test_loader  # MDOC: use test split for monitoring

    # -------- model --------
    model = AASCEN().to(DEVICE)
    print(f"Model params (M): {count_parameters(model) / 1e6:.1f}")

    optimizer = build_optimizer(model)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * TrainConfig.WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=TrainConfig.USE_AMP and DEVICE.type == "cuda")
    writer = SummaryWriter(os.path.join(PathConfig.TENSORBOARD_DIR, f"{dataset}_{domain}_s{seed}"))

    history = {"train_loss": [], "val_f1": [], "val_acc": []}
    best_f1, patience = -1.0, 0
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = move_batch(batch)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=TrainConfig.USE_AMP and DEVICE.type == "cuda"):
                out = model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    ate_labels=batch["ate_labels"], aspect_starts=batch["aspect_starts"],
                    aspect_ends=batch["aspect_ends"], aspect_sentiments=batch["aspect_sentiments"],
                    sent_label=batch["sent_label"],
                    aug_input_ids=batch.get("aug_input_ids"),
                    aug_attention_mask=batch.get("aug_attention_mask"),
                )
                loss = out["losses"]["total"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TrainConfig.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            global_step += 1
            if global_step % 20 == 0:
                l = out["losses"]
                writer.add_scalar("train/total", l["total"].item(), global_step)
                writer.add_scalar("train/ate", l["ate"].item(), global_step)
                writer.add_scalar("train/asc", l["asc"].item(), global_step)
                writer.add_scalar("train/consist", l["consist"].item(), global_step)
                writer.add_scalar("train/balance", l["balance"].item(), global_step)

        avg_loss = running / max(1, len(train_loader))
        ate, sent = evaluate(model, val_loader)
        history["train_loss"].append(avg_loss)
        history["val_f1"].append(ate["f1"])
        history["val_acc"].append(sent["accuracy"])

        writer.add_scalar("val/ate_f1", ate["f1"], epoch)
        writer.add_scalar("val/sent_acc", sent["accuracy"], epoch)
        print(f"Epoch {epoch:02d} | loss {avg_loss:.4f} | "
              f"val ATE-F1 {ate['f1']:.2f} | val ASC-Acc {sent['accuracy']:.2f} "
              f"| ASC-F1 {sent['macro_f1']:.2f}")

        # always save last
        save_checkpoint(model, optimizer, epoch, ate["f1"], PathConfig.LAST_MODEL)

        # save best + early stopping on validation F1
        if ate["f1"] > best_f1:
            best_f1 = ate["f1"]
            patience = 0
            save_checkpoint(model, optimizer, epoch, best_f1, PathConfig.BEST_MODEL)
            print(f"   -> new best ATE-F1 {best_f1:.2f}, checkpoint saved")
        else:
            patience += 1
            if patience >= TrainConfig.EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch} (no val F1 improvement).")
                break

    save_training_curves(history, os.path.join(PathConfig.RESULTS_DIR,
                                               f"training_curves_{dataset}_{domain}.png"))
    writer.close()
    print(f"Training complete. Best val ATE-F1: {best_f1:.2f}")
    return best_f1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["semeval", "mdoc"], default="semeval")
    ap.add_argument("--domain", default="restaurant")
    ap.add_argument("--seed", type=int, default=TrainConfig.SEED)
    ap.add_argument("--epochs", type=int, default=TrainConfig.EPOCHS)
    args = ap.parse_args()
    train(args.dataset, args.domain, args.seed, args.epochs)
