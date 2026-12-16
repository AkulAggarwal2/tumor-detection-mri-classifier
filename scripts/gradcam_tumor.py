"""Does Grad-CAM land on the tumor? Scores layer4 Grad-CAM against Figshare tumor masks.

Only test scans that match a Figshare slice (results/figshare_matches.csv) have a mask, so this
covers correctly or wrongly typed 512x512 tumors and never the missed non-512 ones (0 of 104
match). Per scan, with the true-class CAM:
  mass_in       share of CAM mass inside the tumor mask
  area          mask's share of the image (what a uniform CAM would score)
  enrichment    mass_in / area (1 = no better than uniform)
  mirror_in     CAM mass inside the left-right mirrored mask, a same-size same-shape control
  other_in      mean CAM mass inside masks borrowed from 20 other scans of the same class: what
                the CAM's head-centred bias alone scores, since tumors are not centred
  point_hit     whether the CAM maximum is inside the mask
Layers: layer4 (7x7 grid) and layer3 (14x14, finer). Models: the notebook checkpoint, and a seed-0 model trained on the patient-level split.

Writes results/gradcam_tumor.csv and figures/gradcam_tumor_overlap.png.
Usage:  python scripts/gradcam_tumor.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import brainmri as bm  # noqa: E402
from figshare_match import ORIENTATIONS  # noqa: E402

DEVICE = bm.get_device()
NOTUMOR = bm.CLASSES.index("notumor")


def load_mask(fig_file, orientation, size=bm.IMG_SIZE):
    with h5py.File(REPO / "data" / "figshare" / fig_file) as f:
        mask = np.array(f["cjdata"]["tumorMask"], dtype=np.float32)
    mask = np.ascontiguousarray(ORIENTATIONS[orientation](mask))
    small = torch.nn.functional.interpolate(torch.from_numpy(mask)[None, None], size=(size, size), mode="bilinear")[0, 0]
    return (small > 0.5).numpy()


def score(model, x, y, masks, labels, layer, seed=0):
    rng = np.random.default_rng(seed)
    cams = np.concatenate([bm.grad_cam(model, x[i:i + 32].to(DEVICE), torch.as_tensor(y[i:i + 32], device=DEVICE), layer=layer)
                           for i in range(0, len(x), 32)])
    pred = bm.predict(model, x).argmax(1).numpy()
    rows = []
    for k, (cam, m, p, t) in enumerate(zip(cams, masks, pred, y)):
        total = cam.sum() + 1e-8
        same = np.nonzero((labels == labels[k]) & (np.arange(len(y)) != k))[0]
        other = np.mean([cam[masks[j]].sum() / total for j in rng.choice(same, 20, replace=False)])
        mass_in, area = cam[m].sum() / total, m.mean()
        rows.append(dict(mass_in=mass_in, area=area, enrichment=mass_in / area,
                         mirror_in=cam[m[:, ::-1]].sum() / total, other_in=other,
                         point_hit=bool(m[np.unravel_index(cam.argmax(), cam.shape)]),
                         correct_type=bool(p == t), pred_no_tumor=bool(p == NOTUMOR)))
    return pd.DataFrame(rows), cams


def main():
    df, thumbs = bm.list_images()
    sim = bm.similarity_matrix(thumbs)
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(sim, min_corr=0.99))
    train_df, val_df, test_df = bm.make_splits(clean)
    m = pd.read_csv(REPO / "results" / "figshare_matches.csv").set_index("path")
    ok = test_df["path"].map(m["matched"]).fillna(False).astype(bool).values
    sel = test_df[ok].reset_index(drop=True)
    masks = np.stack([load_mask(m.loc[p, "fig_file"], m.loc[p, "orientation"]) for p in sel["path"]])
    keep = masks.any(axis=(1, 2))
    sel, masks = sel[keep].reset_index(drop=True), masks[keep]
    print(f"{len(sel)} test tumors with a mask; per class {sel['label'].value_counts().to_dict()}", flush=True)
    ds = bm.MRIDataset(sel)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = sel["y"].values

    models = {}
    ck = bm.build_model(pretrained=False)
    ck.load_state_dict(torch.load(REPO / "checkpoints" / "resnet18_best.pt", map_location="cpu"))
    models["notebook checkpoint"] = ck.to(DEVICE)
    row_of = {p: i for i, p in enumerate(df["path"])}
    idx = [row_of[p] for p in clean["path"]]
    ids = bm.patient_ids(clean, m.reset_index(), sim[np.ix_(idx, idx)])
    p_train, p_val, _, _ = bm.patient_split(clean, ids, seed=0)
    models["patient-split seed 0"], _ = bm.train_model(p_train, p_val, seed=0, device=DEVICE, log=lambda s: None)

    out, cams_by_model = [], {}
    for name, model in models.items():
        for layer in ["layer4", "layer3"]:
            res, cams = score(model, x, y, masks, sel["label"].values, layer)
            res.insert(0, "layer", layer)
            res.insert(0, "model", name)
            res.insert(2, "path", sel["path"].values)
            res.insert(3, "label", sel["label"].values)
            out.append(res)
            if layer == "layer4":
                cams_by_model[name] = cams
            g = res[res["correct_type"]]
            print(f"{name} {layer}: n={len(g)} correct-type  mass_in {g.mass_in.mean():.3f}  other-scan mask {g.other_in.mean():.3f}  "
                  f"mirror {g.mirror_in.mean():.3f}  uniform {g.area.mean():.3f}  point_hit {g.point_hit.mean():.3f}", flush=True)
    pd.concat(out).to_csv(REPO / "results" / "gradcam_tumor.csv", index=False)

    # Spot check that masks line up with the Kaggle images, with the notebook checkpoint's CAM.
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    rng = np.random.default_rng(0)
    for k, i in enumerate(rng.choice(len(sel), 6, replace=False)):
        img = x[i, 0].numpy() * 0.226 + 0.449
        axes[0, k].imshow(img, cmap="gray"); axes[0, k].contour(masks[i], colors="lime", linewidths=1)
        axes[0, k].set_title(sel["label"][i], fontsize=9)
        axes[1, k].imshow(img, cmap="gray"); axes[1, k].imshow(cams_by_model["notebook checkpoint"][i], cmap="jet", alpha=0.4)
        axes[1, k].contour(masks[i], colors="lime", linewidths=1)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("Top row shows the tumor mask in green over the Kaggle scan. Bottom row shows the true-class Grad-CAM of the notebook checkpoint.")
    (REPO / "figures").mkdir(exist_ok=True)
    fig.savefig(REPO / "figures" / "gradcam_tumor_overlap.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
