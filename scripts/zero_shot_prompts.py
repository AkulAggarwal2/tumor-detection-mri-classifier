"""Text embeddings for several zero-shot prompt sets, to test how much the zero-shot results depend on wording.

Image embeddings already exist (scripts/embed_siglip.py); only the text side is recomputed.
Saves features/<name>_prompts.npz with one (4 classes x dim) text-embedding matrix per prompt set.

Usage:
  python scripts/zero_shot_prompts.py google/medsiglip-448 medsiglip
  python scripts/zero_shot_prompts.py google/siglip-so400m-patch14-384 siglip
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from dotenv import load_dotenv

load_dotenv(REPO.parents[2] / ".env" if (REPO.parents[2] / ".env").exists() else REPO / ".env")
from transformers import AutoModel, AutoProcessor  # noqa: E402  (HF_TOKEN must be set before import)

import brainmri as bm  # noqa: E402

# Each set: a template plus a wording for every class. Set "original" is what notebook 04 used
# (its three templates are averaged), the others vary the sentence frame and the class names.
PLAIN = {"glioma": "a glioma", "meningioma": "a meningioma", "notumor": "no tumor", "pituitary": "a pituitary tumor"}
ORIGINAL = {**PLAIN, "notumor": "no tumor, a normal healthy brain"}
CLINICAL = {"glioma": "an intra-axial glioma", "meningioma": "an extra-axial meningioma",
            "notumor": "a normal brain without any mass", "pituitary": "a pituitary adenoma"}
PROMPT_SETS = {
    "original (3 templates averaged)": (["a brain MRI showing {}", "an MRI scan of the brain with {}",
                                         "axial brain MRI, {}"], ORIGINAL),
    "bare class name": (["{}"], PLAIN),
    "photo of": (["a photo of a brain MRI with {}"], PLAIN),
    "report style": (["MRI brain: findings consistent with {}"], PLAIN),
    "sentence": (["This is an MRI of the brain showing {}."], PLAIN),
    "clinical terms": (["a brain MRI showing {}"], CLINICAL),
}


@torch.no_grad()
def main(model_id, name):
    device = bm.get_device()
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    out = {}
    for set_name, (templates, words) in PROMPT_SETS.items():
        per_class = []
        for cls in bm.CLASSES:
            tok = processor(text=[t.format(words[cls]) for t in templates], padding="max_length",
                            max_length=64, return_tensors="pt").to(device)
            e = model.get_text_features(**tok, return_dict=True).pooler_output.float()
            per_class.append((e / e.norm(dim=-1, keepdim=True)).mean(0).cpu())
        out[set_name] = torch.stack(per_class).numpy()
    np.savez(REPO / "features" / f"{name}_prompts.npz", **out)
    print("saved", name, list(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
