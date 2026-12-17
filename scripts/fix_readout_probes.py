"""scripts/fix_readout.py's readout fixes, for the frozen SigLIP / MedSigLIP probes.

Per model and seed (same train/val resplits as notebook 04): fit the 4-class logistic probe on
the biased Kaggle labels, then on the non-512 test scans compare tumor recall and false alarm for
  global      the probe's own argmax (tumor = not "no tumor")
  threshold   a threshold on 1 - p(no tumor) fit on the other CV folds (GroupKFold, corr >= 0.95 groups)
  readout     a logistic regression on the embeddings fit on the other folds
As in fix_readout.py, the last two use labelled non-512 test scans from other folds, so they show
what a little labelled data from the new source buys, not a deployable fix.

Needs features/siglip.npz and features/medsiglip.npz (scripts/embed_siglip.py).
Writes results/fix_readout_probes.csv.   Usage:  python scripts/fix_readout_probes.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import brainmri as bm

MODELS = ["siglip", "medsiglip"]
SEEDS = [0, 1, 2]
NOTUMOR = bm.CLASSES.index("notumor")


def make_probe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def main():
    df, thumbs = bm.list_images()
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(bm.similarity_matrix(thumbs), min_corr=0.99))
    _, _, test_df = bm.make_splits(clean)
    sub = ~((test_df["width"] == 512) & (test_df["height"] == 512)).values
    is_tumor = test_df["y"].values != NOTUMOR
    y_sub = is_tumor[sub]
    row_of = {p: i for i, p in enumerate(df["path"])}
    groups = bm.near_duplicate_groups(bm.similarity_matrix(thumbs[[row_of[p] for p in test_df["path"].values[sub]]]), min_corr=0.95)

    def cv_called(fit_predict):
        called = np.zeros(sub.sum(), dtype=bool)
        for tr, te in GroupKFold(n_splits=5).split(np.zeros(sub.sum()), y_sub, groups):
            called[te] = fit_predict(tr, te)
        return called

    rows = []
    for name in MODELS:
        f = np.load(REPO / "features" / f"{name}.npz", allow_pickle=True)
        assert (f["test_path"] == test_df["path"].values).all()
        X_all = np.concatenate([f["train_embeds"], f["val_embeds"]])
        row_in_all = {p: i for i, p in enumerate(np.concatenate([f["train_path"], f["val_path"]]))}
        X_test = f["test_embeds"]
        for seed in SEEDS:
            tr, va, _ = bm.make_splits(clean, seed=seed)
            itr, iva = [row_in_all[p] for p in tr["path"]], [row_in_all[p] for p in va["path"]]
            best = max((make_probe(C).fit(X_all[itr], tr["y"]) for C in [0.001, 0.01, 0.1, 1.0]),
                       key=lambda clf: (clf.predict(X_all[iva]) == va["y"].values).mean())
            probs = best.predict_proba(X_test)
            score = (1 - probs[:, NOTUMOR])[sub]

            def thr(tr_, te_):
                fpr, tpr, t = roc_curve(y_sub[tr_], score[tr_])
                return score[te_] >= t[np.argmax(tpr - fpr)]

            def readout(tr_, te_):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced"))
                return clf.fit(X_test[sub][tr_], y_sub[tr_]).predict(X_test[sub][te_]).astype(bool)

            for method, called in [("global", probs.argmax(1)[sub] != NOTUMOR),
                                   ("threshold", cv_called(thr)), ("readout", cv_called(readout))]:
                rows.append(dict(model=name, method=method, seed=seed,
                                 tumor_recall_non512=float(called[y_sub].mean()), false_alarm_non512=float(called[~y_sub].mean())))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPO / "results" / "fix_readout_probes.csv", index=False)


if __name__ == "__main__":
    main()
