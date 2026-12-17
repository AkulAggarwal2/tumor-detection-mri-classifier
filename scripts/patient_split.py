"""Patient-level split (Figshare patient IDs) and a size-matched control.

Test set = the same deduplicated Kaggle Testing images as every other result. Training
loses every image whose patient also appears in Testing (bm.patient_split), which leaves
few images. To separate "no same-patient leakage" from "much less data", each seed also
trains a control on a random subset of the standard training split with the same class counts.

Writes results/patient_split.csv (the split) and results/patient_split_runs.csv (metrics).

Usage:  python scripts/patient_split.py   (needs results/figshare_matches.csv)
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
RUNS = REPO / "results" / "patient_split_runs.csv"
NOTUMOR = bm.CLASSES.index("notumor")
DEVICE = bm.get_device()


def main():
    df, thumbs = bm.list_images()
    sim = bm.similarity_matrix(thumbs)
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(sim, min_corr=0.99))
    row_of = {p: i for i, p in enumerate(df["path"])}
    idx = [row_of[p] for p in clean["path"]]
    ids = bm.patient_ids(clean, pd.read_csv(REPO / "results" / "figshare_matches.csv"), sim[np.ix_(idx, idx)])
    pid_of = dict(zip(clean["path"], ids))

    _, _, test_df = bm.make_splits(clean)
    ds = bm.MRIDataset(test_df)
    x_test = torch.stack([ds[i][0] for i in range(len(ds))])
    y_test = test_df["y"].values
    is_512 = ((test_df["width"] == 512) & (test_df["height"] == 512)).values
    is_tumor = y_test != NOTUMOR

    first = True
    for seed in SEEDS:
        p_train, p_val, p_test, n_dropped = bm.patient_split(clean, ids, seed=seed)
        assert (p_test["path"].values == test_df["path"].values).all()
        assert not set(map(pid_of.get, p_train["path"])) & set(map(pid_of.get, p_test["path"]))
        assert not set(map(pid_of.get, p_train["path"])) & set(map(pid_of.get, p_val["path"]))
        if first:
            pd.concat([p_train.assign(part="train"), p_val.assign(part="val"), p_test.assign(part="test")])[
                ["path", "label", "part"]].assign(patient=lambda d: d["path"].map(pid_of)).to_csv(
                REPO / "results" / "patient_split.csv", index=False)
            first = False

        s_train, s_val, _ = bm.make_splits(clean, seed=seed)
        rng = np.random.default_rng(seed)

        def match(src, ref):
            parts = [src[src["y"] == y].sample(n=min(int((ref["y"] == y).sum()), int((src["y"] == y).sum())),
                                                random_state=int(rng.integers(1 << 30)))
                     for y in range(len(bm.CLASSES))]
            return pd.concat(parts).reset_index(drop=True)
        control = (match(s_train, p_train), match(s_val, p_val))

        for name, (tr, va) in [("patient", (p_train, p_val)), ("size_matched_random", control)]:
            model, best_val = bm.train_model(tr, va, seed=seed, device=DEVICE, log=lambda m: print(m, flush=True))
            pred = bm.predict(model, x_test).argmax(1).numpy()
            acc = lambda m: float((pred[m] == y_test[m]).mean())
            row = dict(split=name, seed=seed, n_train=len(tr), n_dropped_from_train=n_dropped, val_acc=best_val,
                       test_acc=acc(np.ones_like(is_tumor)), test_balanced=balanced_accuracy_score(y_test, pred),
                       acc_tumor_512=acc(is_tumor & is_512),
                       acc_glioma_non512=acc((y_test == 0) & ~is_512), acc_meningioma_non512=acc((y_test == 1) & ~is_512),
                       n_missed=int((is_tumor & (pred == NOTUMOR)).sum()))
            pd.DataFrame([row]).to_csv(RUNS, mode="a", header=not RUNS.exists(), index=False)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
