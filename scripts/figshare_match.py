"""Gate for the Figshare step: which Kaggle scans are slices of the Figshare set (Cheng et al.)?

Reads all 3,064 Figshare .mat slices (data/figshare/x_*/N.mat), thumbnails them the way
bm.list_images does, and finds each Kaggle image's best-correlated Figshare slice over a
few orientations (Kaggle may have flipped/rotated them). Writes results/figshare_matches.csv
with the Figshare patient ID, label and slice file for each match >= MIN_CORR.

Usage:  python scripts/figshare_match.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import h5py
import numpy as np
import pandas as pd
from PIL import Image

import brainmri as bm

FIG = REPO / "data" / "figshare"
OUT = REPO / "results" / "figshare_matches.csv"
MIN_CORR = 0.99  # same threshold as the dedup rule
ORIENTATIONS = {
    "id": lambda a: a, "flipud": np.flipud, "fliplr": np.fliplr, "rot180": lambda a: np.rot90(a, 2),
    "T": lambda a: a.T, "rot90": lambda a: np.rot90(a, 1), "rot270": lambda a: np.rot90(a, 3),
    "antiT": lambda a: np.rot90(a.T, 2),
}


def load_figshare():
    rows, thumbs = [], {k: [] for k in ORIENTATIONS}
    for path in sorted(FIG.glob("x_*/*.mat"), key=lambda p: int(p.stem)):
        with h5py.File(path) as f:
            c = f["cjdata"]
            im = np.array(c["image"], dtype=np.float64)
            mask = np.array(c["tumorMask"])
            rows.append(dict(file=f"{path.parent.name}/{path.name}", n=int(path.stem), label=int(c["label"][()].item()),
                             pid="".join(chr(int(v)) for v in np.array(c["PID"]).ravel()), size=im.shape[0],
                             mask_frac=float(mask.mean())))
        im = (255 * (im - im.min()) / max(im.max() - im.min(), 1e-6)).astype(np.uint8)
        for k, fn in ORIENTATIONS.items():
            thumbs[k].append(bm._thumbnail_vector(Image.fromarray(np.ascontiguousarray(fn(im)))))
    return pd.DataFrame(rows), {k: np.stack(v) for k, v in thumbs.items()}


def main():
    fig, fig_thumbs = load_figshare()
    print(f"figshare: {len(fig)} slices, {fig['pid'].nunique()} patients", flush=True)
    df, kaggle = bm.list_images()
    best = np.full(len(df), -1.0)
    arg = np.zeros(len(df), dtype=int)
    ori = np.array(["id"] * len(df), dtype=object)
    for k, t in fig_thumbs.items():
        sim = kaggle @ t.T
        m, a = sim.max(1), sim.argmax(1)
        better = m > best
        best[better], arg[better], ori[better] = m[better], a[better], k
    out = df[["path", "split", "label", "width", "height"]].copy()
    out["corr"], out["orientation"] = best, ori
    out["fig_file"] = fig["file"].values[arg]
    out["fig_pid"] = fig["pid"].values[arg]
    out["fig_label"] = fig["label"].values[arg]
    out["fig_mask_frac"] = fig["mask_frac"].values[arg]
    out["matched"] = best >= MIN_CORR
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.groupby(["label", out["width"].eq(512) & out["height"].eq(512)])["matched"].agg(["sum", "size"]))
    print("orientations among matches:", out[out.matched]["orientation"].value_counts().to_dict())


if __name__ == "__main__":
    main()
