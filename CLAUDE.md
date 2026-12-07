# Project context for Claude

DS 4440 (Modern Neural Networks, Northeastern, Fall 2026) final project. Student: Akul Aggarwal. Instructor: Professor Wallace; TA: Sam. **Presentation: Wednesday 2026-12-09.**

## Topic change (2026-12-06)

The project switched from MedRedFlag LLM premise probing to brain-tumor MRI. The old project is still on `main` and in git history. Akul says Prof. Wallace knows about the switch, but written confirmation of the new topic was still pending on 2026-12-06. CTE was ruled out: there are no MRI-based labels (diagnosis is post-mortem only) and no public dataset.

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
