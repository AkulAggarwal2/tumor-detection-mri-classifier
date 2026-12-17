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

For the Figshare-based steps (patient split, Grad-CAM on tumor masks, blur test), download the four `brainTumorDataPublic_*.zip` files from the Figshare "brain tumor dataset" (article 1512427, Cheng et al.) and unzip each into `data/figshare/x_<zip name>/`. The `.mat` files are MATLAB v7.3 (read with `h5py`). MedSigLIP and MedGemma are gated: accept their terms on Hugging Face and set `HF_TOKEN` in `.env`.

## Reproduce the results

```bash
python scripts/run_all.py --list      # stages, what each needs and produces, done or todo
python scripts/run_all.py --dry-run   # what would run
python scripts/run_all.py             # run every stage whose outputs are missing, in order
python scripts/run_all.py --force     # redo everything from scratch
python scripts/run_all.py --with medgemma   # also the ~2 h MedGemma zero-shot (off by default)
```

It executes notebooks 01–04 (copies go to `results/notebook_runs/`, so the committed notebooks stay untouched) and the scripts below in dependency order, checks inputs before starting, and resumes after a failure. Roughly 2–3 hours on an M2 Max without MedGemma, plus the model downloads.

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
| `scripts/summary_table.py` | headline table (mean ± sd over seeds) plus tables for the later experiments → `results/summary.md`, `figures/results_summary.png`, `figures/results_summary_patient.png` |
| `scripts/run_all.py` | runs everything above and below in order (see "Reproduce the results") |
| `scripts/figshare_match.py` | matches Kaggle scans to Figshare slices: patient IDs and tumor masks → `results/figshare_matches.csv` |
| `scripts/patient_split.py` | patient-level split plus a size-matched control → `results/patient_split_runs.csv` |
| `scripts/gradcam_tumor.py`, `scripts/blur_tumor.py` | Grad-CAM scored against tumor masks; blur-the-tumor test |
| `scripts/fix_readout.py`, `scripts/fix_readout_probes.py` | recalibrating the readout (threshold, logistic readout, source rebalancing) on the ResNet and on the SigLIP / MedSigLIP probes |
| `results/` | small result tables (robustness runs, patient split, readout fix, Grad-CAM and blur results) |
| `figures/` | plots for the write-up |
| `features/`, `checkpoints/` | generated, gitignored |
| `data/` | dataset, gitignored, never committed |
