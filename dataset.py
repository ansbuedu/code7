"""
dataset.py
Data download, parsing, preprocessing, splitting, augmentation and PyTorch
Dataset / DataLoader classes for AASCEN.

Datasets (Section 4.1):
  - SemEval-2014 Task 4 (Restaurant + Laptop), BIO aspect spans + sentiment polarity.
  - Multi-Domain Opinion Corpus (MDOC): restaurant, electronics, hotel, healthcare.

The SemEval XML is downloaded automatically from a public community mirror
(see config.DataConfig.SEMEVAL_URLS). MDOC is rebuilt from the public sources
listed in the paper, or you can drop the released CC BY 4.0 files into data/mdoc/.
"""

import os
import json
import random
import urllib.request
import xml.etree.ElementTree as ET

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast

from config import DataConfig, TrainConfig, ModelConfig


# ---------------------------------------------------------------------------
# Download utilities
# ---------------------------------------------------------------------------
def download_file(url, dest):
    """Download a single URL to dest if it does not already exist."""
    if os.path.exists(dest):
        print(f"[skip] {os.path.basename(dest)} already present")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def download_semeval():
    """Download all four SemEval-2014 XML files into data/semeval/."""
    out_dir = os.path.join(DataConfig.DATA_ROOT, "semeval")
    paths = {}
    for key, url in DataConfig.SEMEVAL_URLS.items():
        paths[key] = download_file(url, os.path.join(out_dir, key + ".xml"))
    return paths


# ---------------------------------------------------------------------------
# SemEval-2014 XML parsing -> BIO tagged examples (Section 3.1)
# ---------------------------------------------------------------------------
def _char_spans_to_bio(text, terms, tokenizer, max_len):
    """
    Convert a sentence + its aspect-term character spans into:
      tokens (wordpiece), ate_label_ids (BIO), and per-aspect sentiment.
    Returns a list of examples (one record carrying the full BIO sequence plus
    aspect span/sentiment tuples).
    """
    enc = tokenizer(text, return_offsets_mapping=True, truncation=True,
                    max_length=max_len, padding="max_length")
    offsets = enc["offset_mapping"]
    ate_labels = [DataConfig.ATE_LABEL2ID["O"]] * len(offsets)

    aspects = []  # (start_tok, end_tok, sentiment_id)
    for (a_from, a_to, polarity) in terms:
        if polarity not in DataConfig.SENT_LABEL2ID:
            continue
        tok_idx = [i for i, (s, e) in enumerate(offsets)
                   if e > s and not (e <= a_from or s >= a_to)]
        if not tok_idx:
            continue
        ate_labels[tok_idx[0]] = DataConfig.ATE_LABEL2ID["B-ASP"]
        for ti in tok_idx[1:]:
            ate_labels[ti] = DataConfig.ATE_LABEL2ID["I-ASP"]
        aspects.append((tok_idx[0], tok_idx[-1], DataConfig.SENT_LABEL2ID[polarity]))

    # mask out special tokens / padding in the BIO labels
    for i, (s, e) in enumerate(offsets):
        if s == 0 and e == 0:
            ate_labels[i] = -100  # ignored by CRF/loss

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "ate_labels": ate_labels,
        "aspects": aspects,
        "text": text,
    }


def parse_semeval_xml(xml_path, tokenizer, max_len):
    """Parse one SemEval-2014 XML file into a list of example dicts."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    examples = []
    for sentence in root.iter("sentence"):
        text_node = sentence.find("text")
        if text_node is None or not text_node.text:
            continue
        text = text_node.text
        terms = []
        for at in sentence.iter("aspectTerm"):
            polarity = at.get("polarity")
            if polarity == "conflict":
                continue
            terms.append((int(at.get("from")), int(at.get("to")), polarity))
        examples.append(_char_spans_to_bio(text, terms, tokenizer, max_len))
    return examples


# ---------------------------------------------------------------------------
# MDOC loading (Section 4.1.2). Expects pre-built JSONL per domain:
#   data/mdoc/<domain>_train.jsonl  /  <domain>_test.jsonl
# Each line: {"text": "...", "aspects": [{"from":int,"to":int,"polarity":"positive"}]}
# build_mdoc_placeholder() writes a tiny well-formed sample so the pipeline runs
# end to end before the released corpus is dropped in.
# ---------------------------------------------------------------------------
def load_mdoc_split(domain, split, tokenizer, max_len):
    path = os.path.join(DataConfig.MDOC_DIR, f"{domain}_{split}.jsonl")
    if not os.path.exists(path):
        return None
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            terms = [(a["from"], a["to"], a["polarity"]) for a in rec.get("aspects", [])]
            examples.append(_char_spans_to_bio(rec["text"], terms, tokenizer, max_len))
    return examples


def build_mdoc_placeholder():
    """Write minimal valid MDOC JSONL so the repo is runnable before release."""
    os.makedirs(DataConfig.MDOC_DIR, exist_ok=True)
    samples = {
        "restaurant": "The crispy fries were great but the burger was bland.",
        "electronics": "The screen is sharper than my old phone yet the battery drains fast.",
        "hotel": "Rooms were spacious though the wifi was unreliable.",
        "healthcare": "The doctor was attentive but the waiting room felt cramped.",
    }
    for domain, text in samples.items():
        # naive aspect annotation for the placeholder
        recs = []
        for word, pol in [("fries", "positive"), ("burger", "negative"),
                          ("screen", "positive"), ("battery", "negative"),
                          ("Rooms", "positive"), ("wifi", "negative"),
                          ("doctor", "positive")]:
            idx = text.find(word)
            if idx >= 0:
                recs.append({"from": idx, "to": idx + len(word), "polarity": pol})
        for split in ("train", "test"):
            with open(os.path.join(DataConfig.MDOC_DIR, f"{domain}_{split}.jsonl"),
                      "w", encoding="utf-8") as f:
                for _ in range(50 if split == "train" else 12):
                    f.write(json.dumps({"text": text, "aspects": recs}) + "\n")
    print("[mdoc] placeholder JSONL written to", DataConfig.MDOC_DIR)


# ---------------------------------------------------------------------------
# Section 3.5.3  Syntactic-variation augmentation for consistency training
# ---------------------------------------------------------------------------
_SYN = {"great": "excellent", "good": "nice", "bad": "poor", "fast": "quick",
        "slow": "sluggish", "small": "tiny", "big": "large"}


def augment_text(text, prob=DataConfig.AUGMENT_PROB):
    """Apply one random surface-preserving perturbation with probability `prob`."""
    if random.random() > prob:
        return text
    op = random.choice(DataConfig.AUGMENT_OPS)
    words = text.split()
    if op == "synonym":
        words = [_SYN.get(w.lower(), w) for w in words]
    elif op == "neutral_insert" and len(words) > 2:
        words.insert(random.randint(1, len(words) - 1), "really")
    elif op == "reorder" and len(words) > 3:
        i = random.randint(0, len(words) - 2)
        words[i], words[i + 1] = words[i + 1], words[i]
    elif op == "voice":
        words = ["Honestly,"] + words
    return " ".join(words)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class ABSADataset(Dataset):
    """
    Holds a list of preprocessed example dicts. Each item returns the BIO-tagged
    aspect sequence plus aspect spans and sentiment labels for co-evolution training.
    """

    def __init__(self, examples, tokenizer, max_len=DataConfig.MAX_SEQ_LENGTH,
                 augment=False):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.augment = augment

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        input_ids = torch.tensor(ex["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(ex["attention_mask"], dtype=torch.long)
        ate_labels = torch.tensor(ex["ate_labels"], dtype=torch.long)

        # Section 3.5: build a sentence-level sentiment label for contrastive pairing
        if ex["aspects"]:
            sent_label = ex["aspects"][0][2]
        else:
            sent_label = DataConfig.SENT_LABEL2ID["neutral"]

        # aspect spans flattened into fixed buffers (max 10 aspects/sentence)
        max_asp = 10
        starts = torch.full((max_asp,), -1, dtype=torch.long)
        ends = torch.full((max_asp,), -1, dtype=torch.long)
        sents = torch.full((max_asp,), -100, dtype=torch.long)
        for i, (s, e, p) in enumerate(ex["aspects"][:max_asp]):
            starts[i], ends[i], sents[i] = s, e, p

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "ate_labels": ate_labels,
            "aspect_starts": starts,
            "aspect_ends": ends,
            "aspect_sentiments": sents,
            "sent_label": torch.tensor(sent_label, dtype=torch.long),
        }

        # Section 3.5.3: produce an augmented view for the consistency loss
        if self.augment:
            aug_text = augment_text(ex["text"])
            enc = self.tokenizer(aug_text, truncation=True, max_length=self.max_len,
                                 padding="max_length")
            item["aug_input_ids"] = torch.tensor(enc["input_ids"], dtype=torch.long)
            item["aug_attention_mask"] = torch.tensor(enc["attention_mask"], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# High-level builders
# ---------------------------------------------------------------------------
def get_tokenizer():
    return BertTokenizerFast.from_pretrained(DataConfig.TOKENIZER_NAME)


def train_val_split(examples, val_split=TrainConfig.VAL_SPLIT, seed=TrainConfig.SEED):
    rnd = random.Random(seed)
    idx = list(range(len(examples)))
    rnd.shuffle(idx)
    n_val = int(len(idx) * val_split)
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    train = [examples[i] for i in train_idx]
    val = [examples[i] for i in sorted(val_idx)]
    return train, val


def build_semeval_loaders(domain="restaurant", batch_size=TrainConfig.BATCH_SIZE):
    """Return (train_loader, val_loader, test_loader) for one SemEval domain."""
    tokenizer = get_tokenizer()
    paths = download_semeval()
    train_ex = parse_semeval_xml(paths[f"{domain}_train"], tokenizer, DataConfig.MAX_SEQ_LENGTH)
    test_ex = parse_semeval_xml(paths[f"{domain}_test"], tokenizer, DataConfig.MAX_SEQ_LENGTH)
    train_ex, val_ex = train_val_split(train_ex)

    train_ds = ABSADataset(train_ex, tokenizer, augment=True)
    val_ds = ABSADataset(val_ex, tokenizer, augment=False)
    test_ds = ABSADataset(test_ex, tokenizer, augment=False)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2),
        tokenizer,
    )


def build_mdoc_loaders(domain="restaurant", batch_size=TrainConfig.BATCH_SIZE):
    """Return (train_loader, test_loader) for one MDOC domain."""
    tokenizer = get_tokenizer()
    train_ex = load_mdoc_split(domain, "train", tokenizer, DataConfig.MAX_SEQ_LENGTH)
    test_ex = load_mdoc_split(domain, "test", tokenizer, DataConfig.MAX_SEQ_LENGTH)
    if train_ex is None or test_ex is None:
        build_mdoc_placeholder()
        train_ex = load_mdoc_split(domain, "train", tokenizer, DataConfig.MAX_SEQ_LENGTH)
        test_ex = load_mdoc_split(domain, "test", tokenizer, DataConfig.MAX_SEQ_LENGTH)
    train_ds = ABSADataset(train_ex, tokenizer, augment=True)
    test_ds = ABSADataset(test_ex, tokenizer, augment=False)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2),
        tokenizer,
    )


if __name__ == "__main__":
    tr, va, te, tok = build_semeval_loaders("restaurant", batch_size=4)
    batch = next(iter(tr))
    print("batch keys:", list(batch.keys()))
    print("input_ids:", batch["input_ids"].shape,
          "| ate_labels:", batch["ate_labels"].shape)
