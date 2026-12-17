# Project context for Claude

DS 4440 (Modern Neural Networks, Northeastern, Fall 2026) final project. Student: Akul Aggarwal. Instructor: Professor Wallace; TA: Sam. **Presentation: Wednesday 2026-12-09.**

## Topic change (2026-12-06)

The project switched from MedRedFlag LLM premise probing to brain-tumor MRI. The old project is still on `main` and in git history. Prof. Wallace approved the new topic (2026-12-06). CTE was ruled out: there are no MRI-based labels (diagnosis is post-mortem only) and no public dataset.

## Research question

What is a brain-tumor MRI classifier actually looking at, where does its failure come from, and can we steer it?

| step | where | status |
|---|---|---|
| Shortcut + duplicate audit, dedup, ResNet-18 fine-tune | notebook 01 | done |
| Errors by class × source (512×512 vs. other) | notebook 02 | done |
| Per-layer probes, Grad-CAM, steering with controls, label-free test | notebook 03 | done |
| 3 seeds + strict split | `scripts/robustness.py` → `results/robustness.csv`, `scripts/summary_table.py` → `results/summary.md`, `figures/results_summary.png` | done |
| Fine-tuned vs. frozen probe vs. zero-shot (ResNet-18, SigLIP, MedSigLIP) | notebook 04, `scripts/embed_siglip.py` | done |
| Figshare gate: match Kaggle to Figshare slices (patient IDs + tumor masks) | `scripts/figshare_match.py` → `results/figshare_matches.csv` | done (0 of 104 missed tumors match) |
| Patient-level split + size- and source-matched controls | `scripts/patient_split.py` → `results/patient_split_runs.csv`, `scripts/patient_split_source_matched.py` → `results/patient_split_source_matched.csv` | done |
| Grad-CAM scored against tumor masks | `scripts/gradcam_tumor.py` → `results/gradcam_tumor.csv` | done |
| Blur-the-tumor test | `scripts/blur_tumor.py` → `results/blur_tumor.csv` | done |
| Fix the decision line (threshold, readout, rebalancing) | `scripts/fix_readout.py` → `results/fix_readout.csv` | done, including the SigLIP/MedSigLIP probes (`scripts/fix_readout_probes.py`) |
| BraTS external test | not started | optional, see the plan |

Findings from these steps are under "Added 2026-12-10" below.

Plan with remaining deliverables: `/Users/akulaggarwal/.claude/plans/first-outline-for-me-resilient-cosmos.md`.

## Data

- Kaggle Brain Tumor MRI dataset (Masoud Nickparvar, CC BY 4.0, the 7,200-image version; confirmed on the Kaggle page 2026-12-14): `data/archive/{Training,Testing}/{glioma,meningioma,notumor,pituitary}/*.jpg`, 1400/400 per class. In the worktree, `data/archive` is a symlink to the main checkout's `data/archive`. `BRAIN_MRI_DIR` overrides it. **Never commit data.**
- Known issues (found 2026-12-06):
  - `notumor` comes from different sources than the tumor classes: mostly RGB and odd sizes, while glioma is all 512×512.
  - Many duplicates. Dedup (notebook 01) removed 808 Training copies of Testing images, 573 within-split copies, and 10 images in label-conflict groups: 7,200 → 5,809 images. `notumor` training dropped to 411.
  - Some "tumor" images are CT, not MRI. At least one missed "meningioma" is clearly CT. There is no systematic review: Akul isn't a clinician and the by-eye review file was dropped on 2026-12-14, so the labels are taken as given and this is only stated as a limit.
- Dedup rule (`bm.deduplicate`):
  - 32×32 thumbnail correlation ≥ 0.99 counts as the same image (thresholds checked by eye, see `figures/duplicate_pairs.png`).
  - Label-conflict groups are dropped.
  - A Training copy of a Testing image is dropped.
- No patient IDs, so adjacent slices of one patient (corr 0.95–0.99, ~1,900 Training images with a Testing neighbour) still cross splits. `bm.drop_test_neighbours` (strict split) drops them as well (970 more Training images). With one seed, test accuracy didn't drop (0.933), but that proxy was too weak: real Figshare patient IDs show far more leakage (see "Added 2026-12-10").
- Figshare (Cheng et al.), downloaded 2026-12-10 to `data/figshare/` (gitignored, MD5s checked): 3,064 512×512 slices, 233 patients, glioma/meningioma/pituitary only, with tumor masks. `.mat` files are v7.3 (need `h5py`).

## Results so far (2026-12-06)

Notebooks 01–03 use one checkpoint, which turned out to be the weakest run. `scripts/robustness.py` retrains 3 seeds plus the strict split, writing `results/robustness.csv`. **Quote the robustness numbers (mean ± sd) on Wednesday**, and use the notebooks for figures and examples.

| metric | notebook checkpoint | 3 seeds, mean ± sd | strict split |
|---|---|---|---|
| test accuracy | 0.911 | 0.928 ± 0.005 | 0.933 |
| balanced accuracy | 0.918 | 0.934 ± 0.004 | 0.938 |
| 512×512 tumors | ≥ 0.98 | 0.988 ± 0.003 | 0.985 |
| non-512 gliomas | 0.03 | 0.09 ± 0.01 | 0.15 |
| non-512 meningiomas | 0.48 | 0.68 ± 0.05 | 0.78 |
| tumors called no tumor (non-512 of them) | 104 (102) | 69 ± 5 (all but 1 non-512) | 59 (58) |
| within-source probe, layer3 AUROC | 0.980 | 0.980 ± 0.001 | 0.976 |
| model's own prob., within-source AUROC | 0.951 | 0.965 ± 0.008 | 0.956 |
| steer layer3 α=1: no tumor → tumor (shuffled) | 0.17 (0.03) | 0.19 ± 0.04 (0.02) | 0.13 (0.01) |
| steer: missed → tumor (shuffled) | 0.83 (0.31) | 0.85 ± 0.01 (0.22) | 0.76 (0.14) |
| steer −: correct tumor → no tumor (shuffled) | 0.50* (n/a) | 0.18 ± 0.04 (0.01) | 0.19 (0.01) |

\* The notebook used a random 300-tumor subset; the script uses all correct tumors, so the C numbers aren't comparable.

What's robust: non-512 gliomas fail in every run (≤ 15%), steering is specific in every run, and the within-source probe beats metadata (0.98 vs. 0.934) in every run. Meningioma numbers vary a lot.

### Single-checkpoint details (notebooks 01–03)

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
- **Where Grad-CAM points, over all test scans** (section 7). Share of CAM mass outside the head: missed tumors 0.17, correct tumors 0.21, correct no-tumor 0.25.
  - The misses are *not* driven by background or border artefacts. The source cue is inside the head (contrast or texture).
  - There are no tumor masks, so overlap with the tumor itself can't be measured.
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
- **Per-type directions** (section 8), mean(type) − mean(no tumor), same norm, layer3, α = 1. These use each scan's true type.
  - True type restored: missed meningiomas 81%, missed gliomas 51%.
  - Wrong-type directions also pull 28–47% of missed tumors to that type.
  - So the directions carry type information, and the model follows them.
- **Steering is evidence, not a fix** (section 9). Sections 3–8 choose which scans to steer using their labels. Pushing *every* scan gives the same trade-off as lowering the "no tumor" threshold:
  - steering α = 0.5: tumor recall 0.962, false alarm 0.034;
  - threshold 0.99: recall 0.971, false alarm 0.051 (`figures/steer_vs_threshold.png`).
  - Present steering as what the network represents, not as a way to catch missed tumors.
- **Layer2 steering** is weaker (no tumor → tumor 6% at α = 1).
- **Layer4 steering is close to trivial** (avgpool + fc are linear, so the shift goes straight to the logits). Use it only as a sanity check.

### Foundation-model comparison (notebook 04, 2026-12-06)

- Embeddings come from `scripts/embed_siglip.py`: `google/medsiglip-448` (gated, HAI-DEF terms; Akul has access) and `google/siglip-so400m-patch14-384` as the general-pretraining control. Same deduplicated splits and grayscale step.
- MedGemma 2 26B was **not** used (doesn't fit on the laptop; its vision encoder is the general Gemma 4 one, and its card recommends MedSigLIP for classification). The E4B model was run zero-shot (see below).
- Results on the same test set:

| model | non-512 tumors called "no tumor" | no-tumor scans called "no tumor" | non-512 glioma type acc. | tumor vs. no-tumor AUROC, non-512 |
|---|---|---|---|---|
| ResNet-18 fine-tuned (checkpoint) | 0.60 | 1.00 | 0.03 | 0.951 |
| ResNet-18 ImageNet frozen + probe | 0.51 | 0.95 | 0.16 | 0.865 |
| SigLIP frozen + probe | 0.26 | 1.00 | 0.13 | 0.995 |
| MedSigLIP frozen + probe | 0.37 | 1.00 | 0.03 | 0.988 |
| SigLIP zero-shot | **0.00** | 0.87 | 0.73 | 0.988 |
| MedSigLIP zero-shot | **0.00** | 0.73 | 0.23 | 0.984 |

- **Finding:** every model whose readout is trained on the biased Kaggle labels misses unfamiliar-source tumors, whatever its pretraining (ImageNet, web, medical). Zero-shot models never see those labels and never call them "no tumor". So the shortcut comes from the training labels, not the encoder.
  - **But the zero-shot 0% is partly over-calling:** zero-shot also calls 13–27% of healthy scans "tumor" (MedGemma ~46%), and "bare class name" prompts never say "no tumor" at all. On ranking (AUROC, threshold-free) zero-shot (0.984–0.988) is no better than the label-trained probes (0.99). The difference is the operating point: the biased labels set the probes' threshold in the wrong place. Always show the miss rate next to the false-alarm rate or AUROC.
- The frozen foundation encoders separate tumor from no tumor almost perfectly on these scans (AUROC ≥ 0.98). The information is there; the label-trained readout throws it away.
- **Zero-shot can't do tumor type:**
  - SigLIP calls most tumors glioma, and MedSigLIP calls most meningioma.
  - Overall zero-shot accuracy is 0.56–0.59.
  - Zero-shot also gives more false alarms on no-tumor scans (13–27%).
- Medical pretraining (MedSigLIP) was *not* better than general SigLIP as a probe, but its zero-shot result is more robust to prompt wording (below).
- Caveats: the Kaggle data is public and may be in the pretraining data.

**Added 2026-12-07 (notebook 04, last three sections):**

- **Probes over 3 seeds** (same train/val resplits as `robustness.py`), non-512 tumors called "no tumor": fine-tuned ResNet 0.41 ± 0.03, ResNet frozen probe 0.47 ± 0.04, MedSigLIP probe 0.30 ± 0.08, SigLIP probe 0.23 ± 0.03. Probe AUROC on non-512: MedSigLIP 0.991, SigLIP 0.995, ResNet frozen 0.864. The label-trained-readout finding holds across seeds.
- **Prompt sensitivity** (`scripts/zero_shot_prompts.py`, 6 prompt sets):
  - MedSigLIP misses ≤ 0.6% of non-512 tumors under every wording; SigLIP misses up to 27.6% ("sentence"; "photo of" 20.6%). So "zero-shot doesn't miss them" is robust for MedSigLIP, wording-dependent for SigLIP: one point for medical pretraining.
  - "Bare class name" is degenerate (never predicts no tumor). Type accuracy swings wildly with wording (non-512 glioma 0–0.84).
- **MedGemma 2 E4B zero-shot** (`scripts/medgemma_zero_shot.py` → `results/medgemma_zero_shot.csv`; 606 scans = all non-512 tumors, all no-tumor scans, 200 random 512 tumors; constrained first-token scoring after "Answer:", format mass ≥ 0.97):
  - Non-512 tumors called "no": 12%. But 512×512 tumors called "tumor": only 48%, and 46% of healthy scans called "tumor". AUROC 0.86 (non-512 tumors vs. no tumor), 0.70 over all scored scans.
  - Its errors run *opposite* to the shortcut (better on unfamiliar sources), consistent with "the shortcut comes from the labels", but it's a weak classifier: misses most pituitary tumors, answers "glioma" for most scans including healthy ones (type acc. 0.37).
  - Caveats: one prompt per question, overconfident (probabilities near 0/1), ~11 s per scan on MPS.

### Added 2026-12-10 (Figshare, readout fix)

- **Figshare gate:** 0 of the 104 missed tumors match a Figshare slice, so masks can't explain the misses. 4,833 Kaggle images (pre-dedup) match 3,038 Figshare slices from all 233 patients; labels agree 99.7%. Matches use thumbnail corr ≥ 0.99 over 8 orientations.
- **Patient leakage is large.** 209 of 233 patients have slices in both Training and Testing. A patient-level split (`bm.patient_ids`, `bm.patient_split`; same test set, Training loses every image of a test patient) leaves 490 train + 85 val images. 3 seeds, mean ± sd:

| | patient split | size-matched random | full standard |
|---|---|---|---|
| test acc | 0.623 ± 0.019 | 0.754 ± 0.010 | 0.928 ± 0.005 |
| 512×512 tumor acc | 0.593 ± 0.022 | 0.811 ± 0.015 | 0.988 ± 0.003 |

  A second control (`scripts/patient_split_source_matched.py` → `results/patient_split_source_matched.csv`) matches the patient split's count in every class × source cell, not only per class: test acc 0.663 ± 0.012, 512×512 tumors 0.630 ± 0.012, non-512 meningioma 0.577 ± 0.067. So the 0.754 control was flattered by its source mix. Of the ~30-point drop from the full split, about 26 points come from having ~490 images with this source mix, and **only ~4 points (0.663 → 0.623; 512×512 tumors ~4) from removing shared patients**. The earlier "~13 points" for leakage is withdrawn; the leakage effect is real but small and rests on 3 seeds that share most of their training images, so the sd understates the uncertainty. The old claim that leakage barely matters is still withdrawn: 209 of 233 patients cross splits.
- **Grad-CAM vs. tumor masks** (901 masked test tumors, true-class CAM, notebook checkpoint): CAM mass inside the tumor is 0.036 at layer4 against 0.031 for masks borrowed from other scans (head-centred bias alone), so layer4 isn't tumor-specific. Layer3 (14×14) gets 0.056 vs. 0.023, mostly meningioma (+0.116); glioma +0.024, pituitary 0. The patient-split model shows no localisation. Covers 512×512 tumors only.
- **Blur-the-tumor** (889 correct masked tumors): replacing the tumor with a ring-mean fill drops the true-class probability by 0.124 and flips 12.4% of predictions (controls: mirrored/other-scan mask ≈ 0.007, ≤ 0.6%). Meningioma flips 60%; glioma 0.6%; pituitary 0%. Removal almost never gives "no tumor" (≤ 0.1%), so the tumor-vs-healthy call rests on other cues, while the type depends on the tumor.
- **Fixing the readout** (403 non-512 test scans, 3 seeds, 5-fold GroupKFold with corr ≥ 0.95 groups): non-512 tumor recall / false alarm is 0.594 / 0.001 with the global threshold, **0.912 / 0.064** with a threshold fit on the other folds, **0.939 / 0.033** with a logistic readout on layer4 features. Source-balanced retraining gives 0.602 / 0.001, with non-512 glioma still ≤ 0.15 because Training has no non-512 glioma. The fit uses labelled non-512 test scans from other folds, so it's not a deployable fix: the fix has to be data.
- **Same fix on the frozen encoders** (`scripts/fix_readout_probes.py` → `results/fix_readout_probes.csv`, same folds, 3 seeds): non-512 tumor recall / false alarm is 77.5% / 0.6% (SigLIP) and 69.6% / 0.1% (MedSigLIP) with the probe's own call, 95.9% / 3.1% and 96.7% / 6.6% with a cross-validated threshold, 98.2% / 4.7% and 100% / 3.4% with a logistic readout on the embeddings. The global rows match notebook 04's seeded probes. Medical pretraining makes no difference. The readout and threshold rows don't depend much on the training seed, so their sd understates the uncertainty. Same caveat: the fit uses labelled non-512 test scans from other folds.
- Kaggle counts before dedup (512×512 / other), Training: glioma 1400/0, meningioma 1267/133, pituitary 1328/72, notumor 17/1383. Source and label are almost perfectly confounded.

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
