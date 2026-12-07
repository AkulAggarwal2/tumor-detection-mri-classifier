"""Zero-shot MedGemma 2 E4B on a subset of the test set: a generative medical VLM, no Kaggle labels.

Two questions per scan, each answered by *constrained scoring* rather than free generation (in a check
run the model ignored "answer only yes or no" and wrote prose). The answer turn is pre-filled with
"Answer:" and we read the probability of each allowed first token:
  1. "Is there a tumor?"  -> P(Yes) vs. P(No)                      (gives an AUROC)
  2. "Which type?"        -> P(Glioma), P(Meningioma), P(Pituitary), P(No tumor)
"mass" columns record how much of the full next-token distribution falls on the allowed tokens; if it
is low, the model wasn't following the format and that row should not be trusted.

Subset (606 scans): every unfamiliar-source (non-512) tumor, every no-tumor scan, and 200 random
512x512 tumors. Rows are appended to results/medgemma_zero_shot.csv, so an interrupted run resumes.

Usage:
  python scripts/medgemma_zero_shot.py --check   # 3 scans, print raw outputs
  python scripts/medgemma_zero_shot.py           # full run
"""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from PIL import Image

load_dotenv(REPO.parents[2] / ".env" if (REPO.parents[2] / ".env").exists() else REPO / ".env")
from transformers import AutoModelForMultimodalLM, AutoProcessor  # noqa: E402

import brainmri as bm  # noqa: E402

MODEL_ID = "google/medgemma-2-E4B-it"
OUT = REPO / "results" / "medgemma_zero_shot.csv"
Q_TUMOR = "Is there a brain tumor visible in this MRI slice? Answer with only yes or no."
Q_TYPE = ("Which of these does this brain MRI slice show: Glioma, Meningioma, Pituitary tumor, or No tumor? "
          "Answer with only the option.")
PREFILL = "Answer:"
TUMOR_OPTIONS = {"yes": ["Yes", " Yes", "yes", " yes"], "no": ["No", " No", "no", " no"]}
TYPE_OPTIONS = {"glioma": ["Glioma", " Glioma", " glioma"], "meningioma": ["Meningioma", " Meningioma", " meningioma"],
                "pituitary": ["Pituitary", " Pituitary", " pituitary"], "notumor": ["No", " No", " no"]}


def rel(path):
    """Repo-relative path when possible, so the committed CSV doesn't carry a local home directory."""
    return str(Path(path).relative_to(REPO)) if Path(path).is_relative_to(REPO) else str(path)


def subset(test_df, seed=bm.SEED):
    is_512 = (test_df["width"] == 512) & (test_df["height"] == 512)
    tumor = test_df["label"] != "notumor"
    rng = np.random.default_rng(seed)
    big = np.nonzero((tumor & is_512).values)[0]
    keep = np.zeros(len(test_df), dtype=bool)
    keep[(tumor & ~is_512).values | ~tumor.values] = True
    keep[rng.choice(big, 200, replace=False)] = True
    return test_df[keep].assign(is_512=is_512[keep]).reset_index(drop=True)


class Asker:
    def __init__(self, device):
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        tok = self.processor.tokenizer
        # First token of each spelling; e.g. " Meningioma" starts with " Mening".
        self.first_ids = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})

    @torch.no_grad()
    def score(self, img, question, options):
        """Probabilities of each option's first token after 'Answer:', normalised over the options."""
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                  enable_thinking=False) + PREFILL
        inputs = self.processor(text=text, images=[img], return_tensors="pt").to(self.device)
        probs = self.model(**inputs).logits[0, -1].float().softmax(-1)
        raw = {name: float(probs[self.first_ids(words)].sum()) for name, words in options.items()}
        mass = sum(raw.values())
        return {name: v / mass for name, v in raw.items()}, mass


def main(check=False):
    df, thumbs = bm.list_images()
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(bm.similarity_matrix(thumbs), min_corr=0.99))
    _, _, test_df = bm.make_splits(clean)
    sub = subset(test_df)
    if check:
        sub = sub.groupby("label").head(1).head(3)
    done = set(pd.read_csv(OUT)["path"]) if OUT.exists() and not check else set()
    print(f"{len(sub)} scans, {len(done)} already done", flush=True)

    asker = Asker(bm.get_device())
    t0, n = time.time(), 0
    for _, r in sub.iterrows():
        if rel(r["path"]) in done:
            continue
        img = Image.open(r["path"]).convert("L").convert("RGB")
        p_tumor, tumor_mass = asker.score(img, Q_TUMOR, TUMOR_OPTIONS)
        p_type, type_mass = asker.score(img, Q_TYPE, TYPE_OPTIONS)
        row = dict(path=rel(r["path"]), label=r["label"], is_512=bool(r["is_512"]),
                   p_yes=p_tumor["yes"], tumor_mass=tumor_mass,
                   **{f"p_{c}": p_type[c] for c in bm.CLASSES}, type_mass=type_mass,
                   type_pred=max(p_type, key=p_type.get))
        if check:
            print(row)
            continue
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        n += 1
        if n % 20 == 0:
            print(f"{n + len(done)}/{len(sub)}  {(time.time() - t0) / n:.1f}s per scan", flush=True)


if __name__ == "__main__":
    main(check="--check" in sys.argv)
