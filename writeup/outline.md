# Write-up outline (due Fri 2026-12-18)

Working title: **What is a brain-tumor MRI classifier looking at, and why does it miss tumors from unfamiliar sources?**

Central claim: the classifier's headline accuracy mostly reflects a source/label confound in the data. The network represents the missed tumors, but the label-trained decision line puts them on the wrong side. Fixing it takes data from the new source, not a better encoder.

Numbers to quote come from `results/summary.md` (mean ± sd over 3 seeds), not from the single notebook checkpoint.

## Abstract (about 150 words)
- Task, dataset, and the surprise: 512×512 tumors ≥ 98% correct, non-512 gliomas ≤ 15%.
- Three findings: the information is present (probes, steering), the readout fails (threshold, foundation models), and patient leakage inflates accuracy.
- One-line limit: public data, one reviewer, no external test.

## 1. Introduction and motivation
- Why medical-imaging shortcuts matter; the research question.
- Preview of the contributions (the three findings above).
- Note the topic change only if the instructor wants it. It isn't needed in the paper.

## 2. Data and setup
- Kaggle Brain Tumor MRI; source/label confound table (512×512 vs. other, per class, Training vs. Testing). **Table 1.**
- Audit: duplicates and dedup rule (7,200 → 5,809), CT-like images (6 of 104 by eye, pending the user's review). `figures/duplicate_pairs.png`.
- Models: ResNet-18 fine-tuned (8 epochs, grayscale/224 preprocessing), frozen SigLIP and MedSigLIP probes, zero-shot SigLIP/MedSigLIP/MedGemma E4B.
- Evaluation: 3 seeds, strict split, Figshare patient IDs and masks.
- Reproduction: `scripts/run_all.py`.

## 3. Results and discussion
Each subsection is one claim, one figure or table, and one caveat.

1. **Headline error (the confound bites).** Errors by class × source: 512×512 tumors 0.988, non-512 gliomas 0.09, non-512 meningiomas 0.68; 69 ± 5 tumors called "no tumor". `figures/confusion_matrix.png`, `figures/missed_tumors.png`, `figures/results_summary.png`.
2. **The information is there.** Within-source probes per layer (AUROC 0.980 at layer3, beating metadata 0.934); model's own probability ranks them at 0.965. `figures/probes_by_layer.png`.
3. **Steering as evidence, not a fix.** Layer3 direction rescues 85% of missed tumors vs. 22% for shuffled controls; sign-specific; restores "tumor" but not the type. Same trade-off as lowering the threshold. `figures/steering_curves.png`, `figures/steer_vs_threshold.png`.
4. **Foundation models.** Every label-trained readout misses unfamiliar-source tumors, whatever the pretraining. Zero-shot does not miss them but over-calls healthy scans; AUROC is about equal. Medical pretraining is not better as a probe. `figures/foundation_model_comparison.png` (relabel the grey bars first).
5. **Fixing the decision line.** Global 0.594 recall → threshold 0.912 (6.4% false alarm) → logistic readout 0.939 (3.3%); same for SigLIP/MedSigLIP; source-balanced retraining doesn't help (no non-512 gliomas in Training). The fit uses labelled non-512 test scans, so it is not deployable: the fix has to be data. `figures/results_summary_patient.png`.
6. **Patient leakage.** 209 of 233 Figshare patients span Training and Testing; patient split gives test accuracy 0.623 vs. 0.754 (class-matched control), 0.663 (class+source-matched control) and 0.928 (full split), so leakage itself costs about 4 points. Withdraws the earlier "leakage is small" claim.
7. **Where does it look?** Grad-CAM vs. tumor masks: layer4 is no better than borrowed masks, layer3 only for meningioma. Blur test: removing the tumor changes the type (meningioma 60% flip), almost never the tumor/no-tumor call. `figures/gradcam_tumor_overlap.png`.

Discussion points: what would count as a deployable fix; why zero-shot's 0% misses is partly over-calling; why the tumor-vs-healthy call and the type call rest on different cues.

## 4. Limitations
- Source and label almost perfectly confounded, so "source" can't be separated from "scanner/site/protocol".
- Patient IDs only via Figshare matching (4,833 of the Kaggle images); the rest use a correlation proxy.
- CT-like images, by one reviewer, from thumbnails.
- Readout-fix numbers fit on labelled test-source scans; seeds share most of their training data, so sd understates uncertainty.
- Public data may be in the pretraining of SigLIP/MedSigLIP/MedGemma.
- Grad-CAM and blur cover 512×512 tumors only (Figshare masks).

## 5. Conclusions and future work
- Takeaways: audit sources and patients before trusting accuracy; the readout, not the representation, is what fails; calibrate on a little labelled new-source data.
- Future work: BraTS or other external sites, healthy controls from a second scanner (e.g., IXI), source-matched control for the patient-split comparison.

## Appendix and checklist
- Code zip and README (`scripts/run_all.py`).
- PDF figures: re-render at print size; check every figure is cited in the text.
- Before submitting: finish the CT review, re-run `scripts/fix_readout.py`, check all numbers against `results/summary.md`.

## Rough schedule
| day | work |
|---|---|
| 12/11–12/12 | react to this outline; draft sections 2–3 |
| 12/13–12/15 | finish figures, draft 1, 4, 5 |
| 12/16 | full read-through, check numbers |
| 12/17 | polish, build PDF and code zip |
| 12/18 | submit |
