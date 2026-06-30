"""
download_data.py
Download and prepare all datasets used in the AASCEN paper.

  1. SemEval-2014 Task 4 (Restaurant + Laptop) XML  -> data/semeval/
  2. Multi-Domain Opinion Corpus (MDOC)             -> data/mdoc/

SemEval-2014 official task page:
    https://alt.qcri.org/semeval2014/task4/
The four XML files are fetched from a public community mirror (see config.py).

MDOC is sampled from the public sources listed in the paper (Section 4.1.2):
    Yelp Open Dataset      https://www.yelp.com/dataset
    Amazon Product Reviews https://nijianmo.github.io/amazon/index.html
    TripAdvisor            https://www.tripadvisor.com
    Healthgrades/Vitals    (IRB-approved, PII removed)
The released MDOC archive (CC BY 4.0) is published on Zenodo on acceptance.
Until then this script writes a runnable placeholder so the pipeline executes
end to end; drop the released *_train.jsonl / *_test.jsonl files into data/mdoc/
to reproduce the reported MDOC numbers.

Run from the repo root:
    python data/download_data.py
"""

import os
import sys

# allow running from data/ directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import make_dirs
from dataset import download_semeval, build_mdoc_placeholder


def main():
    make_dirs()
    print("== Downloading SemEval-2014 Task 4 ==")
    try:
        paths = download_semeval()
        for k, v in paths.items():
            print(f"  {k}: {v}")
    except Exception as exc:
        print(f"[error] SemEval download failed: {exc}")
        print("  You can download manually from https://alt.qcri.org/semeval2014/task4/")

    print("\n== Preparing MDOC ==")
    build_mdoc_placeholder()
    print("  MDOC placeholder ready. Replace with released CC BY 4.0 files to")
    print("  reproduce Table 5 / 7 / 9 numbers.")

    print("\nDone.")


if __name__ == "__main__":
    main()
