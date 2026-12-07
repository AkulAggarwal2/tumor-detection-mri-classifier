# What is a brain-tumor MRI classifier looking at, and can we steer it?

DS 4440 final project. A ResNet-18 is fine-tuned on the Kaggle Brain Tumor MRI dataset (glioma / meningioma / pituitary / no tumor). The project asks:

- whether the dataset lets a model cheat (source artefacts, duplicates),
- where class information becomes linearly readable inside the network,
- whether adding class directions to its activations steers its predictions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the Kaggle dataset at `data/archive/` (with `Training/` and `Testing/` folders inside), or set `BRAIN_MRI_DIR`. The first run downloads the ImageNet ResNet-18 weights (~45 MB).

## Layout

| path | what |
|---|---|
| `src/brainmri.py` | data inventory, duplicate audit, splits, transforms, model, feature hooks |
| `notebooks/01_data_audit_and_training.ipynb` | shortcut + duplicate audit, dedup, fine-tuning, test evaluation, saves features |
| `notebooks/02_source_shift.ipynb` | loads the checkpoint; test errors by class and image source, metadata baseline, misclassified scans |
| `notebooks/03_probing_gradcam_steering.ipynb` | per-stage linear probes, Grad-CAM on missed tumors, steering with class-mean directions vs. random controls |
| `notebooks/04_foundation_models.ipynb` | fine-tuned vs. frozen-probe vs. zero-shot (ResNet-18, SigLIP, MedSigLIP, MedGemma) on unfamiliar-source tumors; probe seeds, prompt sensitivity |
| `scripts/embed_siglip.py` | embeds all scans with a frozen SigLIP/MedSigLIP encoder plus zero-shot prompts (MedSigLIP is gated: accept the terms on Hugging Face and set `HF_TOKEN` in `.env`) |
| `scripts/zero_shot_prompts.py` | text embeddings for 6 zero-shot prompt sets (prompt-sensitivity check in notebook 04) |
| `scripts/medgemma_zero_shot.py` | zero-shot MedGemma 2 E4B (gated) on 606 test scans by constrained answer scoring → `results/medgemma_zero_shot.csv` (~2 h on an M2 Max, resumable) |
| `scripts/robustness.py` | retrains 3 seeds + a strict (same-patient proxy) split and recomputes the headline numbers into `results/robustness.csv` |
| `scripts/summary_table.py` | headline table (mean ± sd over seeds) → `results/summary.md` and `figures/results_summary.png` |
| `results/` | small result tables (robustness runs, by-eye review of missed tumors) |
| `figures/` | plots for the write-up |
| `features/`, `checkpoints/` | generated, gitignored |
| `data/` | dataset, gitignored, never committed |
