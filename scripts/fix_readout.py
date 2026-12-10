"""Can the decision line be fixed with the data we have?

Per seed, retrains ResNet-18 (as scripts/robustness.py does) and compares, on the
non-512 test scans (the unfamiliar sources):

  global      argmax / tumor score >= 0.5, as shipped
  threshold   one tumor-score threshold fit on the other CV folds of the non-512 test scans
  readout     logistic regression on layer4 features, same folds
  rebalanced  a second ResNet trained with source x tumor/no-tumor cells weighted equally

The "threshold" and "readout" rows use test labels from other folds (GroupKFold, groups =
corr >= 0.95 as a same-patient proxy), so they show what a readout calibrated on a little
labelled data from the new source could do. They are not a deployable fix, because the
labelled data would have to come from outside the test set.

Usage:  python scripts/fix_readout.py
"""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

import brainmri as bm

SEEDS = [0, 1, 2]
OUT = REPO / "results" / "fix_readout.csv"
NOTUMOR = bm.CLASSES.index("notumor")
DEVICE = bm.get_device()


def is_512(df):
    return ((df["width"] == 512) & (df["height"] == 512)).values


def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return thr[np.argmax(tpr - fpr)]


def cv_binary(y, groups, fit_predict):
    """Held-out tumor/no-tumor calls for the non-512 scans, 5-fold GroupKFold."""
    called = np.zeros(len(y), dtype=bool)
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups):
        called[te] = fit_predict(tr, te)
    return called


def recall_false_alarm(is_tumor, called_tumor):
    return float(called_tumor[is_tumor].mean()), float(called_tumor[~is_tumor].mean())


def main():
    OUT.parent.mkdir(exist_ok=True)
    df, thumbs = bm.list_images()
    sim = bm.similarity_matrix(thumbs)
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(sim, min_corr=0.99))
    _, _, test_df = bm.make_splits(clean)
    ds = bm.MRIDataset(test_df)
    x_test = torch.stack([ds[i][0] for i in range(len(ds))])
    y_test = test_df["y"].values
    sub = ~is_512(test_df)
    is_tumor = y_test != NOTUMOR
    row_of = {p: i for i, p in enumerate(df["path"])}
    sub_idx = [row_of[p] for p in test_df["path"].values[sub]]
    groups = bm.near_duplicate_groups(bm.similarity_matrix(thumbs[sub_idx]), min_corr=0.95)
    y_sub = is_tumor[sub]
    print(f"non-512 test scans: {sub.sum()} ({y_sub.sum()} tumors)", flush=True)

    rows = []

    def summarize(name, seed, called_sub, pred_full=None, extra=None):
        recall, fa = recall_false_alarm(y_sub, called_sub)
        row = dict(method=name, seed=seed, tumor_recall_non512=recall, false_alarm_non512=fa)
        if pred_full is not None:
            row["acc_glioma_non512"] = float((pred_full[sub & (y_test == 0)] == 0).mean())
            row["acc_meningioma_non512"] = float((pred_full[sub & (y_test == 1)] == 1).mean())
            row["acc_tumor_512"] = float((pred_full[~sub & is_tumor] == y_test[~sub & is_tumor]).mean())
            row["test_acc"] = float((pred_full == y_test).mean())
        row.update(extra or {})
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT, index=False)  # rewritten each time so columns stay aligned
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    for seed in SEEDS:
        t0 = time.time()
        train_df, val_df, _ = bm.make_splits(clean, seed=seed)

        # Source x (tumor / no tumor) cells get equal total weight. Glioma has no non-512
        # training images, so that cell is empty and cannot be rebalanced.
        src = is_512(train_df)
        tum = train_df["y"].values != NOTUMOR
        cell = src * 2 + tum
        counts = np.bincount(cell, minlength=4)
        weights = 1.0 / counts[cell]
        print(f"seed {seed} train cells (non512/no, non512/tumor, 512/no, 512/tumor): {counts.tolist()}", flush=True)

        model, _ = bm.train_model(train_df, val_df, seed=seed, device=DEVICE, log=lambda m: print(m, flush=True))
        probs = bm.predict(model, x_test)
        pred = probs.argmax(1).numpy()
        score = (1 - probs[:, NOTUMOR]).numpy()
        feats, _ = bm.extract_features(model, DataLoader(ds, batch_size=64), DEVICE, layers=["layer4"])
        X = feats["layer4"][sub]

        summarize("global", seed, (pred != NOTUMOR)[sub], pred)

        def thr_fit(tr, te):
            return score[sub][te] >= youden_threshold(y_sub[tr], score[sub][tr])
        summarize("threshold", seed, cv_binary(y_sub, groups, thr_fit))

        def readout_fit(tr, te):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced"))
            return clf.fit(X[tr], y_sub[tr]).predict(X[te]).astype(bool)
        summarize("readout", seed, cv_binary(y_sub, groups, readout_fit))

        model_rb, _ = bm.train_model(train_df, val_df, seed=seed, device=DEVICE, sample_weights=weights,
                                     log=lambda m: print(m, flush=True))
        pred_rb = bm.predict(model_rb, x_test).argmax(1).numpy()
        summarize("rebalanced", seed, (pred_rb != NOTUMOR)[sub], pred_rb,
                  extra=dict(minutes=(time.time() - t0) / 60))


if __name__ == "__main__":
    main()
