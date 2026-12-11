"""Source-matched control for the patient-level split.

patient_split.py compares the patient split with a random subset that matches class counts
only. That control still contains far more non-512 images per class than the patient split
(which loses almost all of them), so the non-512 columns aren't comparable. Here the random
subset matches the patient split's count in every class x source cell (source = 512x512 or
not), so what's left to differ is which patients the images come from.

Writes results/patient_split_source_matched.csv, same columns as patient_split_runs.csv.

Usage:  python scripts/patient_split_source_matched.py   (needs results/figshare_matches.csv)
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

import brainmri as bm

SEEDS = [0, 1, 2]
OUT = REPO / "results" / "patient_split_source_matched.csv"
NOTUMOR = bm.CLASSES.index("notumor")
DEVICE = bm.get_device()


def is512(d):
    return ((d["width"] == 512) & (d["height"] == 512)).values


def match_cells(src, ref, rng):
    """Random subset of src with ref's count in every (class, 512-or-not) cell."""
    src = src.assign(_s=is512(src))
    ref = ref.assign(_s=is512(ref))
    parts = []
    for (y, s), n in ref.groupby(["y", "_s"]).size().items():
        pool = src[(src["y"] == y) & (src["_s"] == s)]
        parts.append(pool.sample(n=min(n, len(pool)), random_state=int(rng.integers(1 << 30))))
    return pd.concat(parts).drop(columns="_s").reset_index(drop=True)


def main():
    df, thumbs = bm.list_images()
    sim = bm.similarity_matrix(thumbs)
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(sim, min_corr=0.99))
    row_of = {p: i for i, p in enumerate(df["path"])}
    idx = [row_of[p] for p in clean["path"]]
    ids = bm.patient_ids(clean, pd.read_csv(REPO / "results" / "figshare_matches.csv"), sim[np.ix_(idx, idx)])

    _, _, test_df = bm.make_splits(clean)
    ds = bm.MRIDataset(test_df)
    x_test = torch.stack([ds[i][0] for i in range(len(ds))])
    y_test = test_df["y"].values
    test_512 = is512(test_df)
    is_tumor = y_test != NOTUMOR

    for seed in SEEDS:
        p_train, p_val, _, _ = bm.patient_split(clean, ids, seed=seed)
        s_train, s_val, _ = bm.make_splits(clean, seed=seed)
        rng = np.random.default_rng(seed)
        tr, va = match_cells(s_train, p_train, rng), match_cells(s_val, p_val, rng)
        model, best_val = bm.train_model(tr, va, seed=seed, device=DEVICE, log=lambda m: print(m, flush=True))
        pred = bm.predict(model, x_test).argmax(1).numpy()
        acc = lambda m: float((pred[m] == y_test[m]).mean())
        row = dict(split="source_matched_random", seed=seed, n_train=len(tr), val_acc=best_val,
                   test_acc=acc(np.ones_like(is_tumor)), test_balanced=balanced_accuracy_score(y_test, pred),
                   acc_tumor_512=acc(is_tumor & test_512),
                   acc_glioma_non512=acc((y_test == 0) & ~test_512),
                   acc_meningioma_non512=acc((y_test == 1) & ~test_512),
                   n_missed=int((is_tumor & (pred == NOTUMOR)).sum()))
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
