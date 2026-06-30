"""
config.py
Central configuration for AASCEN (Adaptive Aspect-Sentiment Co-Evolution Network).

All values are taken directly from the paper:
"Adaptive Aspect-Sentiment Co-Evolution Networks for Fine-Grained Opinion Mining".

Reference sections are noted inline. Edit paths here only; every other script imports
from this file so paths stay consistent across the whole repository.
"""

import os
import torch


# ---------------------------------------------------------------------------
# Section 4.1.1 / 4.1.2  Datasets and download locations
# ---------------------------------------------------------------------------
class DataConfig:
    # Root data directory (everything downloads/extracts here)
    DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    # SemEval-2014 Task 4 (Restaurant + Laptop). Official task page:
    SEMEVAL_PAGE = "https://alt.qcri.org/semeval2014/task4/"
    # Public mirror of the SemEval-2014 Task 4 train/test XML (used by download_data.py).
    # These GitHub-hosted copies are the standard community redistribution of the data.
    SEMEVAL_URLS = {
        "restaurant_train": "https://raw.githubusercontent.com/howardhsu/BERT-for-RRC-ABSA/master/ae/official_data/Restaurants_Train_v2.xml",
        "restaurant_test":  "https://raw.githubusercontent.com/howardhsu/BERT-for-RRC-ABSA/master/ae/official_data/Restaurants_Test_Gold.xml",
        "laptop_train":     "https://raw.githubusercontent.com/howardhsu/BERT-for-RRC-ABSA/master/ae/official_data/Laptop_Train_v2.xml",
        "laptop_test":      "https://raw.githubusercontent.com/howardhsu/BERT-for-RRC-ABSA/master/ae/official_data/Laptops_Test_Gold.xml",
    }

    # Multi-Domain Opinion Corpus (MDOC). Section 4.1.2 lists the public sources
    # the corpus was sampled from. The released MDOC archive (CC BY 4.0) is published
    # on Zenodo on acceptance; until then download_data.py can rebuild a working
    # subset from these public sources, or you can drop the released files in data/mdoc/.
    MDOC_SOURCES = {
        "yelp_restaurants":   "https://www.yelp.com/dataset",
        "amazon_electronics": "https://nijianmo.github.io/amazon/index.html",
        "tripadvisor_hotels": "https://www.tripadvisor.com",
        "healthcare":         "https://www.healthgrades.com",  # IRB-approved, PII removed
    }
    MDOC_DIR = os.path.join(DATA_ROOT, "mdoc")
    MDOC_DOMAINS = ["restaurant", "electronics", "hotel", "healthcare"]

    # Section 4.1.3  preprocessing
    MAX_SEQ_LENGTH = 128          # WordPiece tokens
    TOKENIZER_NAME = "bert-base-uncased"

    # Label schemes
    # Aspect term extraction uses BIO (Section 3.1)
    ATE_LABELS = ["O", "B-ASP", "I-ASP"]
    ATE_LABEL2ID = {l: i for i, l in enumerate(ATE_LABELS)}
    ATE_ID2LABEL = {i: l for l, i in ATE_LABEL2ID.items()}
    # Sentiment polarity (Section 3.1)
    SENTIMENT_LABELS = ["negative", "neutral", "positive"]
    SENT_LABEL2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
    SENT_ID2LABEL = {i: l for l, i in SENT_LABEL2ID.items()}

    # Section 3.5.3  augmentation probability for consistency training
    AUGMENT_PROB = 0.3
    AUGMENT_OPS = ["synonym", "neutral_insert", "reorder", "voice"]


# ---------------------------------------------------------------------------
# Section 3 / 4.1.3  Model architecture settings
# ---------------------------------------------------------------------------
class ModelConfig:
    BACKBONE = "bert-base-uncased"   # Section 3.2
    HIDDEN_DIM = 768                 # d_h, BERT-base hidden size (Section 3.2)
    PROJ_DIM = 256                   # d, projection dimension (Section 4.1.3)

    # Section 3.3  bidirectional co-evolution
    COEVOLVE_ITERS = 3               # K = 3 (Section 3.3.4 / 4.10)
    ATTN_HEAD_DIM = 64               # scaling factor sqrt(64) used in cross-attention
    ALPHA_INIT = 0.5                 # learnable residual weight alpha (Eq. 12/13)
    BETA_INIT = 0.5                  # learnable residual weight beta  (Eq. 12/13)

    # Section 3.4  domain-adaptive mixture-of-experts
    NUM_EXPERTS = 8                  # E = 8 (Section 4.1.3)
    TOP_K = 2                        # top-k activation k = 2 (Section 4.1.3)
    EXPERT_FF_MULT = 4               # intermediate dim d_f = 4d (Section 3.4.1)
    GATE_HIDDEN = 256               # gating network hidden size W1: 768x256 (Section 3.4.2)
    GATE_NOISE_STD = 0.1             # Gaussian noise N(0, 0.1) for load balancing (Section 3.4.2)

    # Section 3.5.2  consistency regularization
    CONSISTENCY_TEMP = 0.07          # temperature tau (Section 4.1 / 4.1.3)

    DROPOUT = 0.1                    # tuned in {0.1, 0.3, 0.5} (Section 4.1.3)

    NUM_SENTIMENT_CLASSES = 3
    NUM_ATE_LABELS = 3


# ---------------------------------------------------------------------------
# Section 3.7 / 4.1.3  Training hyperparameters
# ---------------------------------------------------------------------------
class TrainConfig:
    # Section 3.7  loss weights L = L_ATE + l1*L_ASC + l2*L_consist + l3*L_balance
    LAMBDA_ASC = 1.0                 # lambda_1
    LAMBDA_CONSIST = 0.5             # lambda_2
    LAMBDA_BALANCE = 0.1             # lambda_3

    # Section 4.1.3  optimizer / schedule
    LR_BERT = 2e-5                   # learning rate for BERT params
    LR_OTHER = 1e-3                  # learning rate for all other params
    WEIGHT_DECAY = 0.01
    WARMUP_RATIO = 0.10              # linear warmup over first 10% of steps
    MAX_GRAD_NORM = 1.0              # gradient clipping
    EPOCHS = 30
    BATCH_SIZE = 16
    EARLY_STOP_PATIENCE = 5          # early stopping on validation F1
    USE_AMP = True                   # mixed precision (A100, Section 4.1.3)

    SEEDS = [42, 123, 456, 789, 1024]  # 5 seeds (Section 4.1.3)
    SEED = 42                          # default single-run seed

    VAL_SPLIT = 0.1                  # held-out validation fraction from train


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
class PathConfig:
    ROOT = os.path.dirname(os.path.abspath(__file__))
    CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
    RESULTS_DIR = os.path.join(ROOT, "results")
    FIGURES_DIR = os.path.join(ROOT, "figures")
    TENSORBOARD_DIR = os.path.join(ROOT, "results", "tensorboard")

    BEST_MODEL = os.path.join(CHECKPOINT_DIR, "aascen_best.pt")
    LAST_MODEL = os.path.join(CHECKPOINT_DIR, "aascen_last.pt")


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dirs():
    """Create all output directories if missing."""
    for d in [DataConfig.DATA_ROOT, DataConfig.MDOC_DIR, PathConfig.CHECKPOINT_DIR,
              PathConfig.RESULTS_DIR, PathConfig.FIGURES_DIR, PathConfig.TENSORBOARD_DIR]:
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    make_dirs()
    print("Device:", DEVICE)
    print("Backbone:", ModelConfig.BACKBONE)
    print("K (co-evolution):", ModelConfig.COEVOLVE_ITERS,
          "| Experts:", ModelConfig.NUM_EXPERTS, "| top-k:", ModelConfig.TOP_K)
    print("Loss weights l1/l2/l3:", TrainConfig.LAMBDA_ASC,
          TrainConfig.LAMBDA_CONSIST, TrainConfig.LAMBDA_BALANCE)
