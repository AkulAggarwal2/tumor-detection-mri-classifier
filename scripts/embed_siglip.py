"""Embed every (deduplicated) scan with a frozen SigLIP-style encoder, plus zero-shot class prompts.

Saves features/<name>.npz with image embeddings for train/val/test (same splits as the
notebooks) and the text embeddings for the zero-shot prompts.

Usage:
  python scripts/embed_siglip.py google/medsiglip-448 medsiglip
  python scripts/embed_siglip.py google/siglip-so400m-patch14-384 siglip
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image

load_dotenv(REPO.parents[2] / ".env" if (REPO.parents[2] / ".env").exists() else REPO / ".env")  # worktree or main checkout
from transformers import AutoModel, AutoProcessor  # noqa: E402  (HF_TOKEN must be set before import)

import brainmri as bm  # noqa: E402

# Several phrasings per class, averaged, so the zero-shot result doesn't hinge on one wording.
TEMPLATES = ["a brain MRI showing {}", "an MRI scan of the brain with {}", "axial brain MRI, {}"]
CLASS_TEXT = {"glioma": "a glioma", "meningioma": "a meningioma",
              "notumor": "no tumor, a normal healthy brain", "pituitary": "a pituitary tumor"}


@torch.no_grad()
def main(model_id, name, batch_size=32):
    device = bm.get_device()
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)

    df, thumbs = bm.list_images()
    clean, _ = bm.deduplicate(df, bm.near_duplicate_groups(bm.similarity_matrix(thumbs), min_corr=0.99))
    splits = dict(zip(["train", "val", "test"], bm.make_splits(clean)))

    out = {}
    for split, d in splits.items():
        embeds = []
        for i in range(0, len(d), batch_size):
            # Same grayscale step as the ResNet pipeline, so mode can't leak here either.
            imgs = [Image.open(p).convert("L").convert("RGB") for p in d["path"].values[i:i + batch_size]]
            px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            embeds.append(model.get_image_features(pixel_values=px, return_dict=True).pooler_output.float().cpu())
            print(f"{split} {i + len(imgs)}/{len(d)}", end="\r", flush=True)
        out[f"{split}_embeds"] = torch.cat(embeds).numpy()
        out[f"{split}_y"] = d["y"].values
        out[f"{split}_path"] = d["path"].values
        print()

    text_embeds = []
    for cls in bm.CLASSES:
        texts = [t.format(CLASS_TEXT[cls]) for t in TEMPLATES]
        tok = processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(device)
        e = model.get_text_features(**tok, return_dict=True).pooler_output.float()
        e = e / e.norm(dim=-1, keepdim=True)
        text_embeds.append(e.mean(0).cpu())
    out["text_embeds"] = torch.stack(text_embeds).numpy()
    out["logit_scale"] = model.logit_scale.exp().item()
    out["logit_bias"] = model.logit_bias.item()
    np.savez(REPO / "features" / f"{name}.npz", **out)
    print("saved", name, {k: v.shape for k, v in out.items() if hasattr(v, "shape")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
