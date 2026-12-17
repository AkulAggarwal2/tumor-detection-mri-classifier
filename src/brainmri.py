"""Data loading, duplicate audit, model and feature extraction for the brain-tumor MRI project.

Kept in one module so every notebook uses the same splits and preprocessing.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset
from torchvision import models
from torchvision.transforms import v2

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("BRAIN_MRI_DIR", REPO / "data" / "archive"))
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 224
SEED = 0

# ImageNet statistics, because the backbone was pretrained with them.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- inventory

def _thumbnail_vector(img, size=32):
    """32x32 grayscale thumbnail, mean-centred and unit-length.

    The dot product of two of these is their pixel correlation. Unlike md5 it
    catches the same slice re-saved at another resolution or format. (A
    coarser 16x16 binary hash was tried first and was useless here: brain
    slices all look alike at that size, so it matched unrelated scans.)
    """
    a = np.asarray(img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def list_images(data_dir=DATA_DIR):
    """One row per image with the metadata needed for the shortcut audit."""
    rows, vectors = [], []
    for split in ["Training", "Testing"]:
        for label in CLASSES:
            for path in sorted((data_dir / split / label).glob("*")):
                raw = path.read_bytes()
                with Image.open(path) as img:
                    rows.append(dict(
                        path=str(path), split=split, label=label,
                        width=img.width, height=img.height, mode=img.mode,
                        file_kb=len(raw) / 1024, md5=hashlib.md5(raw).hexdigest(),
                    ))
                    vectors.append(_thumbnail_vector(img))
    df = pd.DataFrame(rows)
    df["y"] = df["label"].map(CLASSES.index)
    return df, np.stack(vectors)


# ---------------------------------------------------------------- duplicates

def similarity_matrix(vectors):
    """Pixel correlation between every pair of thumbnails (diagonal set to -1)."""
    v = torch.from_numpy(vectors)
    sim = (v @ v.T).numpy()
    np.fill_diagonal(sim, -1)
    return sim


def near_duplicate_groups(sim, min_corr=0.99):
    """Group images whose thumbnails correlate >= min_corr.

    Checked by eye: >= 0.999 is the identical file, 0.99-0.999 the same slice
    re-encoded or resized, and 0.95-0.99 mostly *neighbouring* slices of the
    same patient (different images, so not removed here; see the notebook).
    Returns an integer group id per image (singletons get their own id).
    """
    close = sim >= min_corr
    parent = np.arange(len(sim))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Union-find so that chains A~B~C land in one group.
    for i, j in zip(*np.nonzero(np.triu(close, k=1))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    return np.array([find(i) for i in range(len(sim))])


def deduplicate(df, groups):
    """Drop duplicates so no image (or near-copy) appears twice.

    - Groups whose members disagree on the label are dropped entirely: we
      can't tell which label is right.
    - If a group touches Testing, its Training members are dropped (that is
      the leakage that inflates test accuracy) and one Testing copy is kept.
    - Otherwise one copy is kept.
    Returns the cleaned frame and a per-reason count for reporting.
    """
    df = df.assign(group=groups)
    keep = np.zeros(len(df), dtype=bool)
    report = dict(label_conflict=0, train_copy_of_test=0, within_split_copy=0)
    for _, g in df.groupby("group"):
        if len(g) == 1:
            keep[g.index[0]] = True
            continue
        if g["label"].nunique() > 1:
            report["label_conflict"] += len(g)
            continue
        test = g[g["split"] == "Testing"]
        if len(test):
            keep[test.index[0]] = True
            report["train_copy_of_test"] += int((g["split"] == "Training").sum())
            report["within_split_copy"] += len(test) - 1
        else:
            keep[g.index[0]] = True
            report["within_split_copy"] += len(g) - 1
    return df[keep].reset_index(drop=True), report


def make_splits(clean, val_frac=0.15, seed=SEED):
    """Stratified train/val from the deduplicated Training folder; Testing stays the test set."""
    train_all = clean[clean["split"] == "Training"]
    train, val = train_test_split(train_all, test_size=val_frac, stratify=train_all["y"], random_state=seed)
    test = clean[clean["split"] == "Testing"]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)



def drop_test_neighbours(clean, df, sim, min_corr=0.95):
    """Stricter split: also drop Training images that have *any* Testing image at corr >= min_corr.

    At 0.95-0.99 those are mostly adjacent slices of the same patient (checked
    by eye), so this approximates a patient-level split without patient IDs.
    clean must come from deduplicate(df, ...), which keeps df's paths.
    """
    row = {p: i for i, p in enumerate(df["path"])}
    test_rows = [row[p] for p in clean.loc[clean["split"] == "Testing", "path"]]
    near_test = sim[:, test_rows].max(axis=1) >= min_corr
    is_train = (clean["split"] == "Training").values
    drop = is_train & near_test[[row[p] for p in clean["path"]]]
    return clean[~drop].reset_index(drop=True), int(drop.sum())

def patient_ids(clean, matches, sim_clean, min_corr=0.95):
    """Patient id per image of `clean`.

    Tumor scans that match a Figshare slice (results/figshare_matches.csv, written by
    scripts/figshare_match.py) get that slice's real patient id. Everything else (all
    no-tumor scans and the non-Figshare tumors) has no id, so it gets a proxy group:
    images at corr >= min_corr to each other are treated as one patient.
    sim_clean is the similarity matrix of `clean`'s rows.
    """
    m = matches.set_index("path")
    matched = clean["path"].map(m["matched"]).fillna(False).astype(bool).values
    ids = np.where(matched, "fig:" + clean["path"].map(m["fig_pid"]).astype(str), "")
    rest = np.nonzero(~matched)[0]
    groups = near_duplicate_groups(sim_clean[np.ix_(rest, rest)], min_corr=min_corr)
    ids[rest] = ["px:" + str(g) for g in groups]
    return ids


def patient_split(clean, ids, val_frac=0.15, seed=SEED):
    """Patient-level split: Testing stays the test set; Training loses every image whose
    patient also has an image in Testing; train/val are then split by patient.

    Returns (train, val, test, n_dropped).
    """
    from sklearn.model_selection import GroupShuffleSplit
    ids = pd.Series(ids, index=clean.index)
    is_train = (clean["split"] == "Training").values
    test = clean[~is_train]
    shared = is_train & ids.isin(set(ids[~is_train])).values
    keep = clean[is_train & ~shared]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr, va = next(gss.split(keep, groups=ids[keep.index]))
    return (keep.iloc[tr].reset_index(drop=True), keep.iloc[va].reset_index(drop=True),
            test.reset_index(drop=True), int(shared.sum()))


# ---------------------------------------------------------------- dataset

def make_transform(train):
    # Every image goes to grayscale and a fixed size first, so the original
    # mode (L vs RGB) and resolution can't reach the model as a shortcut.
    # Grayscale is copied to 3 channels to match the ImageNet backbone.
    steps = [v2.Grayscale(num_output_channels=3), v2.ToImage(),
             v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True)]
    if train:
        steps += [v2.RandomHorizontalFlip(), v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(steps)


class MRIDataset(Dataset):
    def __init__(self, frame, train=False):
        self.paths = frame["path"].tolist()
        self.ys = frame["y"].tolist()
        self.tf = make_transform(train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.tf(img.convert("RGB")), self.ys[i]


# ---------------------------------------------------------------- model

def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def run_epoch(model, loader, device, optimizer=None):
    """One pass over loader. Trains if an optimizer is given. Returns (loss, acc, preds, labels)."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return total_loss / len(labels), (preds == labels).mean(), preds, labels


# ---------------------------------------------------------------- features (for probing/steering)

FEATURE_LAYERS = ["layer1", "layer2", "layer3", "layer4"]


@torch.no_grad()
def extract_features(model, loader, device, layers=FEATURE_LAYERS):
    """Spatially averaged activations after each ResNet stage, via forward hooks.

    Returns {layer: float32 array (n_images, channels)} plus labels. These are
    the image-model analogue of per-layer residual activations for probing.
    """
    model.eval()
    store = {name: [] for name in layers}
    hooks = [getattr(model, name).register_forward_hook(
                 lambda _m, _i, out, name=name: store[name].append(out.mean(dim=(2, 3)).cpu()))
             for name in layers]
    labels = []
    try:
        for x, y in loader:
            model(x.to(device))
            labels.append(y)
    finally:
        for h in hooks:
            h.remove()
    feats = {name: torch.cat(v).float().numpy() for name, v in store.items()}
    return feats, torch.cat(labels).numpy()


# ---------------------------------------------------------------- Grad-CAM

def grad_cam(model, x, target, layer="layer4"):
    """Grad-CAM heatmaps (Selvaraju et al., 2017) for a batch.

    Weights each channel of `layer`'s output by the average gradient of the
    target-class logit with respect to it, sums over channels, keeps the
    positive part, and upsamples to the input size. Bright = regions whose
    activation pushed the target logit up.
    x: (n, 3, H, W) on the model's device; target: (n,) class indices.
    Returns (n, H, W) numpy array scaled to [0, 1] per image.
    """
    model.eval()
    saved = {}
    hook = getattr(model, layer).register_forward_hook(lambda _m, _i, out: saved.update(act=out))
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        act = saved["act"]
        score = logits.gather(1, target.view(-1, 1)).sum()
        grads, = torch.autograd.grad(score, act)
    finally:
        hook.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy()


# ---------------------------------------------------------------- steering

class Steer:
    """Context manager that adds alpha * direction to every spatial position of a layer's output.

    direction: (channels,) tensor, e.g. mean(tumor features) - mean(no-tumor
    features) from extract_features. Because the features were spatially
    averaged, adding the vector at every position shifts that average by
    exactly alpha * direction.
    """

    def __init__(self, model, layer, direction, alpha):
        self.module = getattr(model, layer)
        self.delta = (alpha * direction).view(1, -1, 1, 1)

    def __enter__(self):
        self.hook = self.module.register_forward_hook(lambda _m, _i, out: out + self.delta.to(out.device))
        return self

    def __exit__(self, *exc):
        self.hook.remove()


@torch.no_grad()
def predict(model, x, batch_size=64):
    """Class probabilities for a stacked tensor of preprocessed images."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(x[i:i + batch_size].to(device)).softmax(1).cpu()
                      for i in range(0, len(x), batch_size)])



def train_model(train_df, val_df, seed=SEED, epochs=8, ckpt=None, device=None, log=print, sample_weights=None):
    """Fine-tune ResNet-18 as in notebook 01; returns the best-on-validation model.

    sample_weights (one per train row) switches to weighted sampling with replacement,
    used to rebalance source x label cells; the default path is unchanged.
    """
    device = device or get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    if sample_weights is None:
        sampler, shuffle = None, True
    else:
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double), num_samples=len(train_df), generator=gen)
        shuffle = False
    train_loader = torch.utils.data.DataLoader(MRIDataset(train_df, train=True), batch_size=32, shuffle=shuffle,
                                               sampler=sampler, generator=gen)
    val_loader = torch.utils.data.DataLoader(MRIDataset(val_df), batch_size=64)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val, best_state = -1.0, None
    for epoch in range(epochs):
        run_epoch(model, train_loader, device, optimizer)
        _, va_acc, *_ = run_epoch(model, val_loader, device)
        scheduler.step()
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"  seed {seed} epoch {epoch + 1}: val {va_acc:.3f}")
    model.load_state_dict(best_state)
    if ckpt is not None:
        torch.save(best_state, ckpt)
    return model, best_val
