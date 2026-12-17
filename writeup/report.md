---
title: "What Is a Brain-Tumor MRI Classifier Looking At, and Why Does It Miss Tumors from Unfamiliar Sources?"
author: "Akul Aggarwal, DS 4440 Modern Neural Networks, Fall 2026"
date: "December 2026"
---

## Abstract

A ResNet-18 fine-tuned on the public Kaggle Brain Tumor MRI dataset reaches 92.8% ± 0.5% test accuracy, and 98.8% on tumors from the dominant 512×512 source. On tumors from other sources it fails. Unfamiliar-source gliomas are right 9% of the time, and 69 ± 5 tumors per run are called "no tumor". The cause is a near-perfect confound between image source and label in the training data. Four findings follow. First, the network does represent the missed tumors, with within-source probes reaching AUROC 0.98 and a steering direction rescuing 85% of them, against 22% for a label-shuffled direction. Second, the failure is in the decision line, not the encoder. Frozen SigLIP and MedSigLIP probes miss them too, and refitting the threshold or readout on a little labelled data from the new source lifts tumor recall from 59% to 91–94%. Third, source-balanced retraining cannot help, because the training set has no unfamiliar-source gliomas. Fourth, real patient IDs show that 209 of 233 Figshare patients have slices in both Training and Testing, but a patient-level split costs only about 4 accuracy points once training size and source mix are matched. Grad-CAM is barely more tumor-specific than a head-centred prior. Accuracy on this benchmark mostly measures source recognition, and the repair has to come from data.

## 1. Introduction

Brain-tumor MRI classifiers report very high accuracies on public benchmarks, among them the Kaggle Brain Tumor MRI dataset, which has four classes, namely glioma, meningioma, pituitary tumor and no tumor. A high accuracy only matters if the model is looking at the tumor. Medical-imaging models are known to pick up shortcuts such as scanner, site or acquisition protocol, as DeGrave et al. found for chest radiographs in 2021, and a test set drawn from the same collection as the training set cannot reveal them.

I ask three questions. **What is the classifier looking at?** I check this with the dataset's own metadata, probes, Grad-CAM against real tumor masks, and a blur-the-tumor test. **Where does its failure come from?** I compare a fine-tuned CNN with frozen general and medical foundation encoders. **Can the failure be steered or fixed?** I steer activations along a learned direction, and I test cheaper repairs of the decision line.

The contribution is not a better classifier but an accounting of one dataset's failure mode, with a control at each step, namely shuffled-label steering directions, borrowed masks for Grad-CAM, a source-matched control for the patient split, and three seeds throughout.

## 2. Experimental setup

**Data.** The Kaggle dataset has 7,200 images in Training and Testing folders, about 1,400 and 400 per class. Image size is a strong proxy for source. Table 1 gives the counts before deduplication. Every training glioma is 512×512, and almost every training "no tumor" image is a different size. Source and label are therefore almost perfectly confounded, and a model can score well by recognising the source.

| 512×512 / other | glioma | meningioma | pituitary | no tumor |
|---|---|---|---|---|
| Training | 1400 / 0 | 1267 / 133 | 1328 / 72 | 17 / 1383 |
| Testing | 324 / 76 | 283 / 117 | 392 / 8 | 3 / 397 |

*Table 1. Image counts by class and source, 512×512 or other, before deduplication.*

**Audit.** The dataset has many duplicates. Using 32×32 thumbnail correlation ≥ 0.99 as "same image", checked by eye, I removed 808 Training copies of Testing images, 573 within-split copies and 10 images in label-conflict groups, which takes the dataset from 7,200 to 5,809 images, with "no tumor" in Training falling to 411. A strict variant also drops Training images with correlation ≥ 0.95 to a Testing image, which removes 970 more. A few "tumor" images look like CT rather than MRI. I did not review them systematically, as Section 4 notes.

**Models.** The main model is an ImageNet-pretrained ResNet-18 fine-tuned for 8 epochs. Every image is converted to grayscale, replicated to 3 channels, resized to 224 and normalised, so colour mode and size do not leak the source directly. I also use frozen SigLIP and MedSigLIP encoders, specifically `siglip-so400m-patch14-384` and `medsiglip-448`, with a logistic-regression probe, the same two used zero-shot with text prompts, and MedGemma 2 E4B zero-shot on a 606-scan subset. All trained results are means over three seeds that vary the train/validation split and the initialisation, plus one run on the strict split.

**Patient IDs and masks.** The Figshare brain-tumor dataset from Cheng et al. has 3,064 slices from 233 patients with tumor masks, covering glioma, meningioma and pituitary tumors only. I matched Kaggle images to Figshare slices by thumbnail correlation ≥ 0.99 over the 8 flips and rotations of a square image. 4,833 Kaggle images match 3,038 Figshare slices from all 233 patients, and labels agree 99.7% of the time. None of the 104 missed tumors match, because they come from a different source, so masks explain nothing about the misses. Masks are used for the 512×512 tumors only.

All code runs from `scripts/run_all.py`.

## 3. Results and discussion

### 3.1 The headline error follows the source

Table 2 summarises the main model. Tumors from the dominant 512×512 source are almost all correct, while tumors from other sources are not.

| | 3 seeds, mean ± sd | strict split |
|---|---|---|
| Test accuracy | 92.8% ± 0.5% | 93.3% |
| Balanced accuracy | 93.4% ± 0.4% | 93.8% |
| 512×512 tumors | 98.8% ± 0.3% | 98.5% |
| Unfamiliar-source gliomas | 9.1% ± 0.9% | 14.5% |
| Unfamiliar-source meningiomas | 68.3% ± 4.7% | 78.0% |
| Tumors called "no tumor" | 69 ± 5 | 59 |

*Table 2. ResNet-18 results from `results/summary.md`.*

Gliomas fail in every run, at 15% or less, because Training has no glioma from another source. The model is not simply biased towards "no tumor" by class imbalance, since that class has the fewest training images. The cue is inside the head, not in the background, as the share of Grad-CAM mass outside the head is 0.17 for missed tumors and 0.21 for correct ones. A metadata-only random forest reaches 0.555 accuracy, so source alone carries label information.

![](../figures/missed_tumors.png){width=62%}

*Figure 1. Missed tumors, called "no tumor". The tumors are clearly visible.*

### 3.2 The network represents the missed tumors

**Probes.** Probes trained on the training split call only 14–36% of the missed tumors "tumor", so a readout trained on biased data fails. That alone does not show the information is missing, so I trained probes only on the unfamiliar-source test scans with 5-fold group cross-validation, where groups are scans with correlation ≥ 0.95 as a same-patient proxy. Layer 3 reaches AUROC 0.980 ± 0.001 and layer 4 0.994. A metadata baseline on the same folds reaches 0.934, so sub-sources still confound, but the probes beat it. The model's own tumor probability already ranks these scans at 0.965 ± 0.008.

**Steering.** I add α × (mean tumor activation − mean no-tumor activation) at layer 3, at every spatial position. At α = 1, 84.6% ± 1.3% of the missed tumors become "tumor", against 21.9% ± 9.5% for a label-shuffled direction rescaled to the same norm. Healthy scans flip to "tumor" 18.5% ± 4.3% of the time against 1.7% for the shuffled direction. The effect is sign-specific, because subtracting the direction turns correct tumors into "no tumor" and never the reverse. It restores "tumor" but not the type, since correct-type rates after steering are about the base rate. Directions built from a specific type do restore it, at 81% of missed meningiomas and 51% of missed gliomas, though wrong-type directions also pull 28–47% of scans to that type.

Steering is evidence, not a fix. The scans to steer are chosen with their labels, and pushing every scan gives the same trade-off as lowering the "no tumor" threshold. At α = 0.5 it reaches 0.962 recall at 0.034 false alarm, and a threshold of 0.99 reaches 0.971 at 0.051.

### 3.3 The failure is in the decision line, not the encoder

Table 3 compares encoders on the same test scans. Every model whose readout is trained on the biased Kaggle labels misses unfamiliar-source tumors, whatever its pretraining, be it ImageNet, web images or medical images. Zero-shot models, which never see those labels, almost never call them "no tumor". That 0% is partly over-calling, because zero-shot calls 13–27% of healthy scans "tumor", and MedGemma about 46%. On ranking, which is threshold-free, zero-shot reaches AUROC 0.984 to 0.988, no better than the label-trained probes at 0.988 to 0.995. The difference is where the threshold sits.

| model | tumors missed | healthy correct | glioma type acc. | AUROC |
|----------------------|------|------|------|------|
| ResNet-18 fine-tuned | 0.60 | 1.00 | 0.03 | 0.951 |
| ResNet-18 ImageNet, frozen + probe | 0.51 | 0.95 | 0.16 | 0.865 |
| SigLIP, frozen + probe | 0.26 | 1.00 | 0.13 | 0.995 |
| MedSigLIP, frozen + probe | 0.37 | 1.00 | 0.03 | 0.988 |
| SigLIP, zero-shot | 0.00 | 0.87 | 0.73 | 0.988 |
| MedSigLIP, zero-shot | 0.00 | 0.73 | 0.23 | 0.984 |

*Table 3. Encoders on the unfamiliar-source scans, those that are not 512×512, from a single checkpoint. Tumors missed is the fraction called "no tumor". Healthy correct is the fraction of no-tumor scans called "no tumor". Glioma type acc. is the accuracy on non-512 gliomas.*

![](../figures/foundation_model_comparison.png){width=92%}

*Figure 2. The left panel shows misses and correct healthy calls, and the right panel shows tumor-type accuracy.*

Over three seeds the fraction of non-512 tumors called "no tumor" is 0.41 ± 0.03 for the fine-tuned ResNet, 0.47 ± 0.04 for the frozen ResNet, 0.30 ± 0.08 for the MedSigLIP probe and 0.23 ± 0.03 for the SigLIP probe, so the pattern holds across seeds. Medical pretraining does not help as a probe, but it makes zero-shot more robust to wording, since across six prompt sets MedSigLIP misses at most 0.6% of non-512 tumors and SigLIP up to 27.6%. Zero-shot cannot do tumor type, and MedGemma 2 E4B zero-shot, run on 606 scans with one prompt, is a weak classifier with AUROC 0.86 and type accuracy 0.37, and its errors run opposite to the shortcut.

### 3.4 Fixing the decision line takes data from the new source

I tested three repairs on the 403 unfamiliar-source test scans, 5-fold group cross-validation, three seeds. All three fit on labelled unfamiliar-source scans from the other folds, so none is deployable. They measure what a small amount of labelled new-source data buys.

| unfamiliar-source tumors | tumor recall | false alarm |
|-------------------------------|-----------|-----------|
| Global threshold as shipped | 59.4 ± 2.7% | 0.1 ± 0.2% |
| Per-source threshold, cross-validated | 91.2 ± 1.6% | 6.4 ± 2.4% |
| Logistic readout on layer 4, cross-validated | 93.9 ± 1.2% | 3.3 ± 0.7% |
| Source-rebalanced retraining | 60.2 ± 4.2% | 0.1 ± 0.2% |
| SigLIP probe, global / threshold / readout | 77.5 / 95.9 / 98.2% | 0.6 / 3.1 / 4.7% |
| MedSigLIP probe, global / threshold / readout | 69.6 / 96.7 / 100% | 0.1 / 6.6 / 3.4% |

*Table 4. Readout fixes. The sd of the probe rows understates the uncertainty, because the readout fit hardly depends on the training seed.*

A per-source threshold or a refitted readout lifts recall to 91–100% at 3–7% false alarms, so the information is there and the shipped threshold is wrong for this source. Source-rebalanced retraining does not help, and non-512 glioma accuracy stays at 15% or less, because Training has no unfamiliar-source gliomas to learn from. The cheap repair works only where the data already contains the class. The fix therefore has to be data from the new source.

### 3.5 Patient leakage

209 of the 233 Figshare patients have slices in both Training and Testing. A patient-level split keeps the same test set and removes from Training every image of a test patient. It leaves 490 training and 85 validation images. Table 5 compares it with two random subsets of the standard Training split of the same size.

| | patient split | class-matched random | class + source-matched random | full standard split |
|---|---|---|---|---|
| Test accuracy | 62.3 ± 1.9% | 75.4 ± 1.0% | 66.3 ± 1.2% | 92.8 ± 0.5% |
| 512×512 tumors | 59.3 ± 2.2% | 81.1 ± 1.5% | 63.0 ± 1.2% | 98.8 ± 0.3% |

*Table 5. Patient split and two same-size controls, three seeds.*

The class-matched control makes leakage look like a 13-point cost, but it is misleading, because the patient split loses almost all unfamiliar-source images, so a control with the same class counts has a different source mix. Matching class and source counts leaves a 4-point gap, at 66.3% against 62.3% overall and 63.0% against 59.3% on 512×512 tumors. Most of the 30-point drop from the full split comes from training on 490 images with this source mix. Leakage inflates accuracy, but by a few points, in line with Li and Oluwadare, who report image-level balanced accuracy 3.2 to 4.6 points above patient-disjoint evaluation on the same Figshare dataset. The seeds share most of their training images, so I would not quote the 4 points more precisely than "a few". This corrects an earlier version of my analysis that used a thumbnail-correlation proxy and concluded leakage did not matter.

### 3.6 Where does the model look?

I scored the true-class Grad-CAM mass inside the Figshare tumor mask for 901 masked test tumors, all of them 512×512, and compared it with the mass inside masks borrowed from 20 other scans of the same class, which captures the head-centred bias of any CAM.

| model, layer | on tumor | on another scan's mask | uniform CAM |
|---|---|---|---|
| fine-tuned, layer 4, 7×7 | 3.6% | 3.1% | 1.5% |
| fine-tuned, layer 3, 14×14 | 5.6% | 2.3% | 1.5% |

*Table 6. Grad-CAM mass inside the tumor mask, fine-tuned model.*

Layer 4 is not tumor-specific, as it scores 3.6% against 3.1% for another scan's mask, which is the head-centred prior alone. Layer 3 is more specific, at 5.6% against 2.3%, and almost all of that comes from meningioma, at +11.6 points against +2.4 for glioma and 0 for pituitary. The patient-split model does not localise at all, with 3.8% against 3.5% at layer 4 and 2.8% against 2.3% at layer 3.

![](../figures/gradcam_tumor_overlap.png){width=72%}

*Figure 3. Six test tumors with the Figshare mask in green on the top row and the true-class Grad-CAM of the notebook checkpoint on the bottom row.*

I then removed the tumor. For 889 correctly classified masked tumors I replaced the dilated mask with the mean of a surrounding ring, or with a Gaussian blur, using the same borrowed and mirrored masks as controls. Ring-mean fill drops the true-class probability by 12.4 points and flips 12.4% of predictions, while the controls move it by about 0.7 points and flip 0.6%. The flips are concentrated in meningioma at 60%, against 0.6% for glioma and 0% for pituitary, and they almost never produce "no tumor", at 0.1%. So the type call depends on the tumor, at least for meningioma, while the tumor-vs-healthy call rests on other cues, which fits the source shortcut. Both tests cover 512×512 tumors only.

## 4. Limitations

- **Source and label are confounded.** "Source" stands for scanner, site and protocol together, and image size is only a proxy.
- **Patient IDs are partial.** Only the 4,833 Kaggle images matched to Figshare have real IDs, and the rest use a correlation proxy, which Section 3.5 shows is weaker.
- **Some images may not be MRI.** At least one missed "meningioma" looks like CT. I did not review the data, and I am not a clinician, so labels are taken as given.
- **The readout fixes use labelled test-source scans.** They show what data would help, not what is deployable.
- **Seeds are not independent.** They share most training images, so the standard deviations are lower bounds.
- **Public data may be in the foundation models' pretraining**, and the MedGemma experiment was small, with one prompt and 606 scans.
- **Masks cover only 512×512 tumors**, so Grad-CAM and blur results say nothing about the unfamiliar-source scans the model misses.

## 5. Conclusions and future work

On this benchmark, accuracy mostly measures how well a model recognises the source. The ResNet-18 represents the tumors it misses, with probe AUROC 0.98 and steering rescuing 85%, but a decision line learned from confounded labels puts them on the wrong side, and frozen general and medical foundation encoders trained on the same labels do the same. A cross-validated threshold or readout fixes most misses, so a little labelled data from the new source would help, while rebalancing the existing data cannot. Patient leakage is real but small next to the source effect, and last-layer Grad-CAM is barely tumor-specific.

My practical advice is to audit sources and patients before trusting a benchmark, report accuracy by source, and calibrate the readout on data from each new site.

**Future work.** First, an external test on BraTS, a fourth source with gliomas from other hospitals, which needs registration and a data-use agreement. Second, healthy controls from a second scanner, such as IXI, to break the confound from the "no tumor" side. Third, patient-level cross-validation with independent seeds, to put proper error bars on the leakage estimate.

## References

- Cheng, J. et al. Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition. PLoS ONE 10(10), e0140381, 2015. Dataset DOI doi:10.6084/m9.figshare.1512427.
- DeGrave, A. J., Janizek, J. D., Lee, S.-I. AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence 3, 610–619, 2021. doi:10.1038/s42256-021-00338-7.
- He, K. et al. Deep Residual Learning for Image Recognition. CVPR 2016.
- Nickparvar, M. Brain Tumor MRI Dataset, 7,200-image version. Kaggle, CC BY 4.0, https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset, accessed December 2026.
- Li, X., Oluwadare, S. Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification: A Multi-Model Evaluation. arXiv:2611.28161, November 2026.
- Selvaraju, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV 2017.
- Sellergren, A. et al. MedGemma Technical Report. arXiv:2507.05201, 2025. The MedSigLIP model card is `google/medsiglip-448`.
- Zhai, X. et al. Sigmoid Loss for Language Image Pre-Training. ICCV 2023.
