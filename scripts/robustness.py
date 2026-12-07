"""Re-run the main results over several training seeds and a stricter (patient-proxy) split.

Each run retrains ResNet-18 from ImageNet weights and recomputes the headline numbers
from notebooks 02-03. Rows are appended to results/robustness.csv as each run finishes.

Usage:  python scripts/robustness.py
"""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

import brainmri as bm

RUNS = [("standard", 0), ("standard", 1), ("standard", 2), ("strict", 0)]
OUT = REPO / "results" / "robustness.csv"
NOTUMOR = bm.CLASSES.index("notumor")
DEVICE = bm.get_device()


def main():
    OUT.parent.mkdir(exist_ok=True)
    df, thumbs = bm.list_images()
    sim = bm.similarity_matrix(thumbs)
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(sim, min_corr=0.99))
    strict, n_dropped = bm.drop_test_neighbours(clean, df, sim, min_corr=0.95)
    print(f"strict split drops {n_dropped} more Training images")

    # Test set and within-source CV folds are the same for every run.
    _, _, test_df = bm.make_splits(clean)
    ds = bm.MRIDataset(test_df)
    x_test = torch.stack([ds[i][0] for i in range(len(ds))])
    y_test = test_df["y"].values
    is_512 = ((test_df["width"] == 512) & (test_df["height"] == 512)).values
    is_tumor = y_test != NOTUMOR
    sub = ~is_512
    row_of = {p: i for i, p in enumerate(df["path"])}
    sub_idx = [row_of[p] for p in test_df["path"].values[sub]]
    groups = bm.near_duplicate_groups(bm.similarity_matrix(thumbs[sub_idx]), min_corr=0.95)
    cv = GroupKFold(n_splits=5)

    def cv_auroc(clf, X):
        p = cross_val_predict(clf, X, is_tumor[sub].astype(int), cv=cv, groups=groups, method="predict_proba")[:, 1]
        return roc_auc_score(is_tumor[sub], p)

    meta_X = pd.DataFrame({"w": test_df["width"], "h": test_df["height"], "kb": test_df["file_kb"],
                           "L": (test_df["mode"] == "L").astype(int)})[sub]
    meta_auroc = cv_auroc(RandomForestClassifier(n_estimators=300, random_state=bm.SEED), meta_X)

    for split_name, seed in RUNS:
        t0 = time.time()
        base = strict if split_name == "strict" else clean
        train_df, val_df, test_check = bm.make_splits(base, seed=seed)
        assert (test_check["path"].values == test_df["path"].values).all()
        print(f"run {split_name} seed {seed}: {len(train_df)} train / {len(val_df)} val", flush=True)
        model, best_val = bm.train_model(train_df, val_df, seed=seed, device=DEVICE,
                                         log=lambda m: print(m, flush=True))

        probs = bm.predict(model, x_test)
        pred = probs.argmax(1).numpy()
        missed = is_tumor & (pred == NOTUMOR)
        correct_tumor = is_tumor & (pred == y_test)
        acc = lambda m: float((pred[m] == y_test[m]).mean())

        # Steering at layer3, alpha = 1, direction from this run's training features.
        feats, ytr = bm.extract_features(model, DataLoader(bm.MRIDataset(train_df), batch_size=64), DEVICE,
                                         layers=["layer3"])
        X3 = feats["layer3"]
        direction = torch.tensor(X3[ytr != NOTUMOR].mean(0) - X3[ytr == NOTUMOR].mean(0))
        rng = np.random.default_rng(seed)
        shuffled = []
        for _ in range(5):
            perm = rng.permutation(ytr != NOTUMOR)
            v = torch.tensor(X3[perm].mean(0) - X3[~perm].mean(0))
            shuffled.append(v / v.norm() * direction.norm())

        def flipped(x, v, to_tumor):
            with bm.Steer(model, "layer3", v, 1.0):
                p = bm.predict(model, x).argmax(1).numpy()
            return float((p != NOTUMOR).mean() if to_tumor else (p == NOTUMOR).mean())

        test_feats, _ = bm.extract_features(model, DataLoader(ds, batch_size=64), DEVICE, layers=["layer3"])
        row = dict(
            split=split_name, seed=seed, n_train=len(train_df), val_acc=best_val,
            test_acc=acc(np.ones_like(is_tumor)), test_balanced=balanced_accuracy_score(y_test, pred),
            acc_tumor_512=acc(is_tumor & is_512),
            acc_glioma_non512=acc((y_test == 0) & ~is_512), acc_meningioma_non512=acc((y_test == 1) & ~is_512),
            n_missed=int(missed.sum()), missed_non512=int((missed & ~is_512).sum()),
            steer_A_tumor=flipped(x_test[~is_tumor], direction, True),
            steer_A_shuffled=np.mean([flipped(x_test[~is_tumor], v, True) for v in shuffled]),
            steer_B_tumor=flipped(x_test[missed], direction, True),
            steer_B_shuffled=np.mean([flipped(x_test[missed], v, True) for v in shuffled]),
            steer_C_tumor=flipped(x_test[correct_tumor], -direction, False),
            steer_C_shuffled=np.mean([flipped(x_test[correct_tumor], -v, False) for v in shuffled]),
            within_probe_layer3=cv_auroc(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1)),
                                         test_feats["layer3"][sub]),
            within_model_prob=roc_auc_score(is_tumor[sub], 1 - probs[sub, NOTUMOR].numpy()),
            within_metadata=meta_auroc,
            minutes=(time.time() - t0) / 60,
        )
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
