"""Blur-the-tumor test: does the classifier need the tumor itself?

For test tumors that match a Figshare slice (so have a tumor mask) and that the notebook
checkpoint classifies correctly, replace the mask region (dilated by 2 px) with a heavily
blurred copy of the image (Gaussian, sigma 10 px at 224) or with the mean of a ring of
tissue around it, and measure how far the true-class probability falls and how many
predictions flip. Controls apply the same edit to a region of the same shape elsewhere:
  mirror  the left-right mirrored mask (same area; scans where it overlaps the tumor > 20% are dropped)
  other   a mask from another scan of the same class with area within +-25% (overlap < 20%)
Any drop beyond the controls comes from removing the tumor, not from damaging the image.

Writes results/blur_tumor.csv. Usage:  python scripts/blur_tumor.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from torchvision.transforms.functional import gaussian_blur

import brainmri as bm
from gradcam_tumor import load_mask

DEVICE = bm.get_device()
NOTUMOR = bm.CLASSES.index("notumor")
rng = np.random.default_rng(0)


def dilate(m, px=2):
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return (torch.nn.functional.max_pool2d(t, 2 * px + 1, stride=1, padding=px)[0, 0] > 0).numpy()


def edit(x, region, how):
    """x: (3, H, W) preprocessed image; region: bool (H, W)."""
    out = x.clone()
    r = torch.from_numpy(region)
    if how == "blur":
        out[:, r] = gaussian_blur(x[None], kernel_size=41, sigma=10.0)[0][:, r]
    else:  # ring mean: tissue just around the region, excluding the region itself
        ring = dilate(region, 8) & ~region
        out[:, r] = x[:, torch.from_numpy(ring)].mean(dim=1, keepdim=True)
    return out


def main():
    df, thumbs = bm.list_images()
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(bm.similarity_matrix(thumbs), min_corr=0.99))
    _, _, test_df = bm.make_splits(clean)
    m = pd.read_csv(REPO / "results" / "figshare_matches.csv").set_index("path")
    ok = test_df["path"].map(m["matched"]).fillna(False).astype(bool).values
    sel = test_df[ok].reset_index(drop=True)
    masks = np.stack([load_mask(m.loc[p, "fig_file"], m.loc[p, "orientation"]) for p in sel["path"]])
    keep = masks.any(axis=(1, 2))
    sel, masks = sel[keep].reset_index(drop=True), masks[keep]
    ds = bm.MRIDataset(sel)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = sel["y"].values

    model = bm.build_model(pretrained=False)
    model.load_state_dict(torch.load(REPO / "checkpoints" / "resnet18_best.pt", map_location="cpu"))
    model = model.to(DEVICE)
    base = bm.predict(model, x)
    correct = (base.argmax(1).numpy() == y)
    area = masks.mean(axis=(1, 2))
    dil = np.stack([dilate(k) for k in masks])
    print(f"{len(sel)} masked test tumors, {correct.sum()} classified correctly", flush=True)

    def overlap(a, b):
        return (a & b).sum() / max(a.sum(), 1)

    def control_region(i, kind):
        if kind == "mirror":
            c = masks[i][:, ::-1]
            return dilate(np.ascontiguousarray(c)) if overlap(c, masks[i]) < 0.2 else None
        pool = [j for j in np.nonzero(correct & (y == y[i]) & (np.arange(len(y)) != i)
                                      & (np.abs(area - area[i]) <= 0.25 * area[i]))[0]
                if overlap(masks[j], masks[i]) < 0.2]
        return dilate(masks[rng.choice(pool)]) if pool else None

    rows = []
    for how in ["blur", "ring_mean"]:
        for kind in ["tumor", "mirror", "other"]:
            idx, edited = [], []
            for i in np.nonzero(correct)[0]:
                region = dil[i] if kind == "tumor" else control_region(i, kind)
                if region is None:
                    continue
                idx.append(i)
                edited.append(edit(x[i], region, how))
            idx = np.array(idx)
            p = bm.predict(model, torch.stack(edited))
            true_p0, true_p1 = base[idx, y[idx]].numpy(), p[torch.arange(len(idx)), y[idx]].numpy()
            pred = p.argmax(1).numpy()
            for k, i in enumerate(idx):
                rows.append(dict(edit=how, region=kind, path=sel["path"][i], label=sel["label"][i],
                                 area=area[i], p_true_before=true_p0[k], p_true_after=true_p1[k],
                                 flipped=bool(pred[k] != y[i]), to_no_tumor=bool(pred[k] == NOTUMOR)))
            r = pd.DataFrame(rows[-len(idx):])
            print(f"{how:9s} {kind:6s} n={len(idx):4d}  drop in p(true) {np.mean(true_p0 - true_p1):.3f}  "
                  f"flipped {r.flipped.mean():.3f}  to no tumor {r.to_no_tumor.mean():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(REPO / "results" / "blur_tumor.csv", index=False)


if __name__ == "__main__":
    main()
