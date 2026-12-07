# Project context for Claude

DS 4440 (Modern Neural Networks, Northeastern, Fall 2026) final project. Student: Akul Aggarwal. Instructor: Professor Wallace; TA: Sam. **Presentation: Wednesday 2026-12-09.**

## Topic change (2026-12-06)

The project switched from MedRedFlag LLM premise probing to brain-tumor MRI. The old project is still on `main` and in git history. Prof. Wallace approved the new topic (2026-12-06). CTE was ruled out: there are no MRI-based labels (diagnosis is post-mortem only) and no public dataset.

## Research question

What is a brain-tumor MRI classifier actually looking at, and can we steer it?

1. **Audit + baseline (notebook 01).** Shortcut audit (image size/mode by class, metadata-only baseline), duplicate removal, ResNet-18 fine-tune, per-stage features saved.
2. **Probing (notebook 02).** Per-stage linear probe (tumor vs. no tumor, and 4-way), plus difference-in-means directions. Compare with the metadata baseline.
3. **Is it looking at the tumor?** Saliency (Grad-CAM) and masking: does "tumor" survive when the tumor region is blurred out, and does the model use borders or other source artefacts?
4. **Steering.** Add the class direction to a clean scan's `layerN` activations and measure prediction flips versus steering strength. A random-direction control is required.

## Data

- Kaggle Brain Tumor MRI dataset: `data/archive/{Training,Testing}/{glioma,meningioma,notumor,pituitary}/*.jpg`, 1400/400 per class. In the worktree, `data/archive` is a symlink to the main checkout's `data/archive`. `BRAIN_MRI_DIR` overrides it. **Never commit data.**
- Known issues (found 2026-12-06):
  - `notumor` comes from different sources than the tumor classes: mostly RGB and odd sizes, while glioma is all 512×512.
  - Many duplicates. Dedup (notebook 01) removed 808 Training copies of Testing images, 573 within-split copies, and 10 images in label-conflict groups: 7,200 → 5,809 images. `notumor` training dropped to 411.
  - Some "tumor" images look like CT, not MRI (e.g. a few small non-512 gliomas). This is unverified; worth a note in the limitations.
- Dedup rule (`bm.deduplicate`):
  - 32×32 thumbnail correlation ≥ 0.99 counts as the same image (thresholds checked by eye, see `figures/duplicate_pairs.png`).
  - Label-conflict groups are dropped.
  - A Training copy of a Testing image is dropped.
- No patient IDs, so adjacent slices of one patient (corr 0.95–0.99, ~1,900 Training images with a Testing neighbour) still cross splits. State this as a limitation. A stricter split is a possible follow-up.

## Results so far (single MPS run, 2026-12-06)

- ResNet-18, 8 epochs: val 0.982, deduplicated test 0.911 (balanced 0.918). Metadata-only RF on the same splits: 0.555 (balanced 0.594).
- **Headline (notebook 02):** tumor scans from sources the model didn't see for that class get called "no tumor".
  - Non-512 test gliomas: 3% accuracy, 89% called `notumor`. Every training glioma is 512×512.
  - Non-512 meningiomas: 48% accuracy, 47% called `notumor`.
  - 512×512 tumors: ≥ 98% accuracy.
  - Of the 104 tumors called `notumor`, 102 are non-512. Checked by eye: the tumors are clearly visible (`figures/missed_tumors.png`).
- Size is a proxy for the source, not the cause: inputs are resized to 224 and converted to grayscale.
- `notumor` is over-predicted despite having the fewest training images, which is the opposite of what class imbalance would do.
- The val/test gap (0.98 vs. 0.91) reflects source shift: val shares Training's source mix.
- Report test accuracy as an upper bound (same-patient slices can still cross splits).

**Notebook 03 (probing, Grad-CAM, steering):**

- **Probes trained on the training split.** Tumor vs. no tumor: test AUROC 0.965 / 0.982 / 0.990 / 0.994 for layer1–4. On the 104 missed tumors they call only 14–36% "tumor". That shows a readout trained on biased data fails; on its own it doesn't show the information is missing.
- **Probes trained within the unfamiliar sources** (section 6). Only the 403 non-512 test scans, 5-fold GroupKFold, with groups = corr ≥ 0.95 as a same-patient proxy:
  - layer3 0.980, layer4 0.994 AUROC.
  - Metadata RF on the same folds: 0.934, so sub-sources still confound. The probes beat it, but modestly.
  - The model's own tumor probability already ranks these scans at 0.951 AUROC.
  - So the network does represent these tumors. The failure is mostly the decision threshold/readout under source shift, not a blind spot. This echoes the "recognises but doesn't act" question from the old LLM project.
- **Grad-CAM on missed tumors** (a sample of 6, `figures/gradcam_missed.png`):
  - The "no tumor" map often covers broad brain tissue; in one scan it sits on the tumor itself.
  - The true-class map lands on the tumor in some scans.
  - One "meningioma" shown is clearly a CT scan.
  - Treat all of this as illustrative, not a finding.
- **Steering at layer3** (`bm.Steer`, alpha × (mean tumor − mean no-tumor), added at every spatial position). This is the main result.
  - At alpha = 1: 17% of no-tumor scans flip to tumor; 83% of missed tumors are rescued; subtracting the direction flips 50% of correct tumors to no tumor.
  - It's sign-specific: + never makes tumor scans "no tumor", and − never makes no-tumor scans "tumor".
  - Controls rescaled to the same norm:
    - Gaussian random: ≤ 1% / ≤ 20%.
    - Label-shuffled diff-in-means, mean of 5 seeds: 3% / 31%.
    - glioma − meningioma: 2.5% / 25%.
  - The shuffled directions overlap the real one by chance (cosine −0.51 to 0.79, because only 411 no-tumor training images), so average over seeds and never take the max.
  - Steering restores "tumor" but not the type. At alpha = 1, gliomas split 24 glioma / 20 meningioma, and meningiomas went 27 to meningioma / 8 to glioma. The "correct type" rate (~0.5–0.6) is about the base rate.
- **Layer4 steering is close to trivial** (avgpool + fc are linear, so the shift goes straight to the logits). Use it only as a sanity check.

## Conventions

- PyTorch + torchvision (`ResNet18_Weights.IMAGENET1K_V1`), on MPS (M2 Max). Use the main checkout's `.venv`.
- Shared code goes in `src/brainmri.py`. Notebooks are in `notebooks/`, numbered in order.
- Preprocessing: grayscale to 3 channels, resize 224, ImageNet normalisation, so that mode and size don't leak through directly.
- `features/` and `checkpoints/` are gitignored. Figures for the write-up go in `figures/`.
- Course requirement: ideally one script or notebook that reproduces the main results. Akul must understand all code and own the results, so explain non-obvious code rather than just writing it.

## Deliverables

- Final write-up (PDF): abstract, intro/motivation, experimental setup, results/discussion, conclusions/future work.
- Code as a single zipped repo.
- Short in-class presentation on the last day of class (Wednesday).
