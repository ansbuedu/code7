# AASCEN: Adaptive Aspect-Sentiment Co-Evolution Networks for Fine-Grained Opinion Mining

Official implementation of the paper **"Adaptive Aspect-Sentiment Co-Evolution Networks for Fine-Grained Opinion Mining"** (AASCEN).

## Abstract

AASCEN is an adaptive co-evolution network where aspect representations and sentiment signals mutually refine each other through iterative interaction cycles. It introduces bidirectional influence pathways (sentiment guides aspect boundary detection while aspects constrain sentiment scope), domain-adaptive mixture-of-experts modules that specialize per review category without domain-specific fine-tuning, and a consistency regularization objective for coherent pairings across syntactic variation. On SemEval-2014 and a new multi-domain corpus, AASCEN improves aspect extraction by 3.8% F1 and sentiment classification by 2.9% accuracy over prior methods.

## Model Architecture

![System Architecture](figures/fig01_system_architecture.png)

The framework consists of four components:

1. **Dual-Stream Encoder (Section 3.2):** a shared BERT-base-uncased backbone (hidden dim 768) feeds two projection streams (aspect and sentiment, dim 256).
2. **Bidirectional Co-Evolution (Section 3.3):** K=3 iterations of sentiment-guided aspect refinement, aspect-constrained sentiment scoping, and graph-enhanced propagation with learnable residual weights.
3. **Domain-Adaptive Mixture-of-Experts (Section 3.4):** 8 experts with top-2 sparse gating, max-pooled sentence routing, Gaussian routing noise, and a load-balancing loss.
4. **Consistency Regularization (Section 3.5):** a supervised contrastive objective (temperature 0.07) over augmented syntactic variations.

Output heads use a linear-chain CRF for aspect term extraction (Section 3.6.1) and a span-pooled classifier for aspect sentiment (Section 3.6.2).

![Dual-Stream Encoder](figures/fig02_dual_stream_encoder.png)

## Dataset

**SemEval-2014 Task 4** (Restaurant + Laptop)
* Official page: https://alt.qcri.org/semeval2014/task4/
* The four train/test XML files download automatically (community mirror configured in `config.py`).

**Multi-Domain Opinion Corpus (MDOC)** (restaurant, electronics, hotel, healthcare)
* Sampled from public sources (Section 4.1.2):
  * Yelp Open Dataset: https://www.yelp.com/dataset
  * Amazon Product Reviews: https://nijianmo.github.io/amazon/index.html
  * TripAdvisor: https://www.tripadvisor.com
  * Healthgrades/Vitals (IRB-approved, PII removed)
* The released archive (CC BY 4.0) is published on Zenodo on acceptance. `download_data.py` writes a runnable placeholder until then; drop the released `*_train.jsonl` / `*_test.jsonl` files into `data/mdoc/` to reproduce the MDOC numbers.

### Placing the data

```
data/
  semeval/
    restaurant_train.xml
    restaurant_test.xml
    laptop_train.xml
    laptop_test.xml
  mdoc/
    restaurant_train.jsonl   restaurant_test.jsonl
    electronics_train.jsonl  electronics_test.jsonl
    hotel_train.jsonl        hotel_test.jsonl
    healthcare_train.jsonl   healthcare_test.jsonl
```

## Installation

```bash
pip install -r requirements.txt
```

## Download the Data

```bash
python data/download_data.py
```

## How to Train

```bash
# SemEval restaurant (default)
python train.py

# SemEval laptop
python train.py --dataset semeval --domain laptop

# MDOC domain
python train.py --dataset mdoc --domain electronics
```

Training uses AdamW (LR 2e-5 for BERT, 1e-3 for other params), linear warmup over 10% of steps then linear decay, gradient clipping at norm 1.0, mixed-precision, validation after every epoch, best and last checkpoint saving, TensorBoard logging, and early stopping on validation F1 (Section 4.1.3).

## How to Evaluate

```bash
python evaluate.py --dataset semeval --domain restaurant
```

Computes aspect extraction Precision/Recall/F1 (exact span match) and sentiment Accuracy/Macro-F1, prints a results table matching Tables 3 and 4, and saves a confusion matrix and ROC curve to `results/`.

## How to Run Inference

```bash
python inference.py --text "The screen is sharper than my old Samsung."
```

Extracts aspect spans, classifies sentiment per aspect, prints the pairings, and saves a visualization to `results/inference_result.png`.

## Results

### Aspect Sentiment Classification on SemEval-2014 (Table 3)

| Method | Restaurant Acc | Restaurant F1 | Laptop Acc | Laptop F1 |
|--------|----------------|---------------|------------|-----------|
| SAGAT | 85.78 | 79.12 | 80.23 | 76.89 |
| **AASCEN (Ours)** | **88.68** | **82.15** | **83.13** | **79.82** |

### Aspect Term Extraction on SemEval-2014 (Table 4)

| Method | Restaurant P | Restaurant R | Restaurant F1 | Laptop P | Laptop R | Laptop F1 |
|--------|--------------|--------------|---------------|----------|----------|-----------|
| GTS-BERT | 87.56 | 82.34 | 84.87 | 84.78 | 78.23 | 81.37 |
| **AASCEN (Ours)** | **90.23** | **86.12** | **88.12** | **87.45** | **82.67** | **84.99** |

### Multi-Domain Results on MDOC (Table 5)

| Method | Restaurant F1 | Electronics F1 | Hotel F1 | Healthcare F1 |
|--------|---------------|----------------|----------|---------------|
| SAGAT | 83.12 | 80.23 | 78.45 | 75.12 |
| **AASCEN** | **87.23** | **84.56** | **82.34** | **79.45** |

### Ablation Study, SemEval Restaurant (Table 6)

| Variant | ATE-F1 | ASC-Acc |
|---------|--------|---------|
| AASCEN (Full) | 88.12 | 88.68 |
| w/o Co-Evolution | 84.23 | 85.12 |
| w/o MoE Module | 86.78 | 86.45 |
| w/o Consistency Reg. | 87.23 | 87.56 |
| Single Iteration (K=1) | 85.89 | 86.23 |

### Computational Efficiency (Table 13)

| Method | Params (M) | Train (h) | Infer (ms) | Memory |
|--------|-----------|-----------|------------|--------|
| BERT-SPC | 110.2 | 1.8 | 12.3 | 4.2 GB |
| SAGAT | 116.3 | 2.8 | 16.9 | 5.5 GB |
| **AASCEN** | 124.8 | 3.6 | 19.2 | 6.2 GB |

## Key Hyperparameters (Section 4.1.3)

| Setting | Value |
|---------|-------|
| Backbone | bert-base-uncased (hidden 768) |
| Projection dim | 256 |
| Co-evolution iterations K | 3 |
| Experts E / top-k | 8 / 2 |
| Consistency temperature | 0.07 |
| Loss weights l1, l2, l3 | 1.0, 0.5, 0.1 |
| Optimizer | AdamW (BERT 2e-5, other 1e-3) |
| Batch size / epochs | 16 / 30 |
| Max sequence length | 128 |

## Folder Structure

```
AASCEN_Implementation/
  figures/                 All HD figures extracted from the paper
    fig01_system_architecture.png
    fig02_dual_stream_encoder.png
    ... (12 figures)
  data/
    download_data.py       Dataset download and preparation
  checkpoints/             Saved models (best and last)
  results/                 Metrics, confusion matrix, ROC, curves
  notebooks/
    demo.ipynb             End-to-end walkthrough
  config.py                All settings and hyperparameters
  dataset.py               Download, parsing, Dataset and DataLoader
  model.py                 Full AASCEN architecture
  train.py                 Training loop
  evaluate.py              Evaluation and metrics
  inference.py             Single-sentence prediction
  utils.py                 Helpers, metrics, visualization
  requirements.txt         Pinned dependencies
  README.md                This file
```

## Citation

```bibtex
@article{aascen,
  title   = {Adaptive Aspect-Sentiment Co-Evolution Networks for Fine-Grained Opinion Mining},
  author  = {Fawwad Hassan Jaskani and collaborators},
  year    = {2025}
}
```

## License

Code released under the MIT License. The MDOC dataset is released under CC BY 4.0 on acceptance.
