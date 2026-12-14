---
title: "What Is a Brain-Tumor MRI Classifier Looking At, and Why Does It Miss Tumors from Unfamiliar Sources?"
author: "Akul Aggarwal — DS 4440 Modern Neural Networks, Fall 2026"
date: "December 2026"
---

## Abstract

A ResNet-18 fine-tuned on the public Kaggle Brain Tumor MRI dataset reaches 92.8% ± 0.5% test accuracy, and 98.8% on tumors from the dominant 512×512 source. On tumors from other sources it fails: unfamiliar-source gliomas are classified correctly 9% of the time, and 69 ± 5 tumors per run are called "no tumor". I trace this to a near-perfect confound between image source and label in the training data. Four findings follow. (1) The network does represent the missed tumors: within-source probes reach AUROC 0.98, and a steering direction rescues 85% of them where a label-shuffled direction rescues 22%. (2) The failure sits in the decision line, not the encoder. Frozen SigLIP and MedSigLIP probes miss unfamiliar-source tumors too, and moving the threshold or refitting the readout on a little labelled data from the new source lifts tumor recall from 59% to 91–94%. (3) Source-balanced retraining cannot fix it, because the training set contains no unfamiliar-source gliomas at all. (4) Patient IDs from the Figshare brain-tumor dataset show that 209 of 233 patients have slices in both Training and Testing; a patient-level split costs about 4 accuracy points once the training set size and source mix are matched. Grad-CAM is barely more tumor-specific than a head-centred prior. I conclude that accuracy on this benchmark mostly measures source recognition, and that the repair has to come from data.

## 1. Introduction

Brain-tumor MRI classifiers report very high accuracies on public benchmarks, among them the Kaggle Brain Tumor MRI dataset (four classes: glioma, meningioma, pituitary tumor, no tumor). A high accuracy only matters if the model is looking at the tumor. Medical-imaging models are known to pick up shortcuts such as scanner, site or acquisition protocol [e.g., DeGrave et al., 2021 for chest radiographs], and a test set drawn from the same collection as the training set cannot reveal them.

I ask three questions. **What is the classifier looking at?** I check this with the dataset's own metadata, probes, Grad-CAM against real tumor masks, and a blur-the-tumor test. **Where does its failure come from?** I compare a fine-tuned CNN with frozen general and medical foundation encoders. **Can the failure be steered or fixed?** I steer activations along a learned direction, and I test cheaper repairs of the decision line.

The main contribution is not a better classifier. It is a careful accounting of one dataset's failure mode, with controls at each step: shuffled-label steering directions, borrowed masks for Grad-CAM, a source-matched control for the patient split, and three seeds throughout.

**Relation to the proposal.** My proposal was about premise probing in a language model (MedRedFlag). With Prof. Wallace's approval on December 6, I changed the topic to a brain-tumor MRI classifier. The central question carries over: does a network represent something it does not act on? Here, the missed tumors are represented but called "no tumor".

## 2. Experimental setup

**Data.** The Kaggle dataset has 7,200 images in Training and Testing folders, about 1,400 and 400 per class. Image size is a strong proxy for source. Table 1 gives the counts before deduplication: every training glioma is 512×512, and almost every training "no tumor" image is a different size. Source and label are therefore almost perfectly confounded, and a model can score well by recognising the source.

| 512×512 / other | glioma | meningioma | pituitary | no tumor |
|---|---|---|---|---|
| Training | 1400 / 0 | 1267 / 133 | 1328 / 72 | 17 / 1383 |
| Testing | 324 / 76 | 283 / 117 | 392 / 8 | 3 / 397 |

*Table 1. Image counts by class and source (512×512 or other), before deduplication.*

**Audit.** The dataset has many duplicates. Using 32×32 thumbnail correlation ≥ 0.99 as "same image" (checked by eye, Figure 1), I removed 808 Training copies of Testing images, 573 within-split copies and 10 images in label-conflict groups: 7,200 → 5,809 images, with "no tumor" in Training falling to 411. A strict variant also drops Training images with correlation ≥ 0.95 to any Testing image (970 more). A few "tumor" images look like CT rather than MRI; I did not review them systematically (Limitations).

![Duplicate pairs found by thumbnail correlation.](../figures/duplicate_pairs.png){width=70%}

**Models.** The main model is an ImageNet-pretrained ResNet-18 fine-tuned for 8 epochs. Every image is converted to grayscale, replicated to 3 channels, resized to 224 and normalised, so colour mode and size do not leak the source directly. I also use frozen SigLIP (`siglip-so400m-patch14-384`) and MedSigLIP (`medsiglip-448`) encoders with a logistic-regression probe, the same two used zero-shot with text prompts, and MedGemma 2 E4B zero-shot on a 606-scan subset. All trained results are means over three seeds that vary the train/validation split and the initialisation, plus one run on the strict split.

**Patient IDs and masks.** The Figshare brain-tumor dataset (Cheng et al., 2015) has 3,064 slices from 233 patients with tumor masks, covering glioma, meningioma and pituitary tumors only. I matched Kaggle images to Figshare slices by thumbnail correlation ≥ 0.99 over the 8 flips and rotations of a square image. 4,833 Kaggle images match 3,038 Figshare slices from all 233 patients, and labels agree 99.7% of the time. None of the 104 missed tumors match, because they come from a different source, so masks explain nothing about the misses; masks are used for the 512×512 tumors only.

**Reproduction.** `scripts/run_all.py` runs every stage in dependency order from the notebooks and scripts in the repository.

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

*Table 2. ResNet-18 results (`results/summary.md`).*

Gliomas fail in every run (≤ 15%), because Training has no glioma from another source. The model is not simply biased towards "no tumor" by class imbalance: that class has the fewest training images. The cue is inside the head, not in the background: the share of Grad-CAM mass outside the head is 0.17 for missed tumors and 0.21 for correct ones. A metadata-only random forest reaches 0.555 accuracy on the same splits, well below the CNN but far above chance, which confirms that source carries label information.

![Missed tumors (called "no tumor"). The tumors are clearly visible.](../figures/missed_tumors.png){width=85%}

### 3.2 The network represents the missed tumors

**Probes.** Probes trained on the training split call only 14–36% of the missed tumors "tumor", so a readout trained on biased data fails. That alone does not show the information is missing. I trained probes only on the unfamiliar-source test scans (5-fold group cross-validation, groups = correlation ≥ 0.95 as a same-patient proxy). Layer 3 reaches AUROC 0.980 ± 0.001 and layer 4 0.994. A metadata baseline on the same folds reaches 0.934, so sub-sources still confound, but the probes beat it. The model's own tumor probability already ranks these scans at 0.965 ± 0.008.

![Probes trained on the training split, by ResNet stage: AUROC over all test scans (blue) and the share of the missed tumors they call "tumor" (orange).](../figures/probes_by_layer.png){width=70%}

**Steering.** I add α × (mean tumor activation − mean no-tumor activation) at layer 3, at every spatial position. At α = 1, 84.6% ± 1.3% of the missed tumors become "tumor", against 21.9% ± 9.5% for a label-shuffled direction rescaled to the same norm. Healthy scans flip to "tumor" 18.5% ± 4.3% of the time (shuffled: 1.7%). The effect is sign-specific: subtracting the direction turns correct tumors into "no tumor" and never the reverse. It restores "tumor" but not the type: after steering, correct-type rates are about the base rate. A direction built from the true type does restore type information (81% of missed meningiomas, 51% of missed gliomas), and wrong-type directions also pull 28–47% of scans to that type, so the directions carry type and the model follows them.

Steering is evidence, not a fix. The scans to steer are chosen with their labels, and pushing every scan gives the same trade-off as lowering the "no tumor" threshold: α = 0.5 reaches 0.962 recall at 0.034 false alarm, and a threshold of 0.99 reaches 0.971 at 0.051.

![Steering at layers 2–4 (rows). Columns: no tumor → tumor, missed tumor → tumor, correct tumor → no tumor with the direction subtracted. Grey: random-direction control; orange: correct type restored.](../figures/steering_curves.png){width=80%}

### 3.3 The failure is in the decision line, not the encoder

Table 3 compares encoders on the same test scans. Every model whose readout is trained on the biased Kaggle labels misses unfamiliar-source tumors, whatever its pretraining (ImageNet, web images, medical images). Zero-shot models, which never see those labels, almost never call them "no tumor". That 0% is partly over-calling: zero-shot calls 13–27% of healthy scans "tumor", and MedGemma about 46%. On ranking, which is threshold-free, zero-shot (AUROC 0.984–0.988) is no better than the label-trained probes (0.988–0.995). The difference is where the threshold sits.

| model | non-512 tumors called "no tumor" | healthy called "no tumor" | non-512 glioma type acc. | AUROC, non-512 |
|----------------------|---------|---------|---------|---------|
| ResNet-18 fine-tuned | 0.60 | 1.00 | 0.03 | 0.951 |
| ResNet-18 ImageNet, frozen + probe | 0.51 | 0.95 | 0.16 | 0.865 |
| SigLIP, frozen + probe | 0.26 | 1.00 | 0.13 | 0.995 |
| MedSigLIP, frozen + probe | 0.37 | 1.00 | 0.03 | 0.988 |
| SigLIP, zero-shot | 0.00 | 0.87 | 0.73 | 0.988 |
| MedSigLIP, zero-shot | 0.00 | 0.73 | 0.23 | 0.984 |

*Table 3. Encoders on the unfamiliar-source scans, single checkpoint.*

![Misses and correct healthy calls (left), tumor-type accuracy (right).](../figures/foundation_model_comparison.png){width=100%}

Over three seeds, the fraction of non-512 tumors called "no tumor" is 0.41 ± 0.03 (fine-tuned ResNet), 0.47 ± 0.04 (frozen ResNet), 0.30 ± 0.08 (MedSigLIP probe) and 0.23 ± 0.03 (SigLIP probe), so the pattern holds across seeds. Medical pretraining is not better than general SigLIP as a probe. It does give a more prompt-robust zero-shot: across six prompt wordings MedSigLIP misses at most 0.6% of non-512 tumors, while SigLIP misses up to 27.6%. Zero-shot cannot do tumor type: SigLIP calls most tumors glioma and MedSigLIP most meningioma, and type accuracy swings with the prompt. MedGemma 2 E4B zero-shot errs in the opposite direction from the shortcut (12% of non-512 tumors called "no"), but it is a weak classifier (AUROC 0.86, type accuracy 0.37), and I read it only as consistent with the shortcut coming from the labels.

### 3.4 Fixing the decision line takes data from the new source

I tested three repairs on the 403 unfamiliar-source test scans, 5-fold group cross-validation, three seeds. All three fit on labelled unfamiliar-source scans from the other folds, so none is deployable; they measure what a small amount of labelled new-source data buys.

| (unfamiliar-source tumors) | tumor recall | false alarm |
|-------------------------------|-----------|-----------|
| Global threshold (as shipped) | 59.4 ± 2.7% | 0.1 ± 0.2% |
| Per-source threshold (cross-validated) | 91.2 ± 1.6% | 6.4 ± 2.4% |
| Logistic readout on layer 4 (cross-validated) | 93.9 ± 1.2% | 3.3 ± 0.7% |
| Source-rebalanced retraining | 60.2 ± 4.2% | 0.1 ± 0.2% |
| SigLIP probe: global / threshold / readout | 77.5 / 95.9 / 98.2% | 0.6 / 3.1 / 4.7% |
| MedSigLIP probe: global / threshold / readout | 69.6 / 96.7 / 100% | 0.1 / 6.6 / 3.4% |

*Table 4. Readout fixes. The sd of the probe rows understates the uncertainty, because the readout fit hardly depends on the training seed.*

A per-source threshold or a refitted readout lifts recall to 91–100% at 3–7% false alarms, so the information is there and the shipped threshold is wrong for this source. Source-rebalanced retraining does not help, and non-512 glioma accuracy stays ≤ 15%: Training has no unfamiliar-source gliomas to learn from. The cheap repair works only where the data already contains the class. The fix therefore has to be data from the new source.

### 3.5 Patient leakage

Of the 233 Figshare patients, 209 have slices in both Training and Testing, so a random-slice split leaks patients. A patient-level split (the same test set; Training loses every image of a test patient) leaves 490 training and 85 validation images. Table 5 compares it with two random subsets of the standard Training split that have the same size.

| | patient split | class-matched random | class + source-matched random | full standard split |
|---|---|---|---|---|
| Test accuracy | 62.3 ± 1.9% | 75.4 ± 1.0% | 66.3 ± 1.2% | 92.8 ± 0.5% |
| 512×512 tumors | 59.3 ± 2.2% | 81.1 ± 1.5% | 63.0 ± 1.2% | 98.8 ± 0.3% |
| Unfamiliar-source gliomas | 2.2 ± 2.5% | 3.2 ± 0.0% | 3.8 ± 0.9% | 9.1 ± 0.9% |
| Unfamiliar-source meningiomas | 39.7 ± 5.8% | 4.7 ± 2.1% | 57.7 ± 6.7% | 68.3 ± 4.7% |

*Table 5. Patient split and two same-size controls, three seeds.*

The first control matches only class counts, and it looks as if leakage costs 13 points. It is misleading: the patient split loses almost all unfamiliar-source images, so a control with the same class counts keeps a different source mix. Matching class and source counts leaves a 4-point gap (66.3% vs. 62.3% overall, 63.0% vs. 59.3% on 512×512 tumors). Most of the 30-point drop from the full split comes from training on 490 images with this source mix. Leakage inflates accuracy, but by a few points, in line with Li and Oluwadare (2026), who report image-level balanced accuracy 3.2 to 4.6 points above patient-disjoint evaluation on the same Figshare dataset. The seeds share most of their training images, so the sd understates the uncertainty, and I would not quote the 4 points to better than a few points. This also corrects an earlier version of my analysis, which used the thumbnail-correlation proxy alone and concluded that leakage did not matter.

### 3.6 Where does the model look?

I scored the true-class Grad-CAM mass inside the Figshare tumor mask for 901 masked test tumors (512×512 only), and compared it with the mass inside masks borrowed from 20 other scans of the same class, which captures the head-centred bias of any CAM.

| model, layer | on tumor | on another scan's mask | uniform CAM |
|---|---|---|---|
| fine-tuned, layer 4 (7×7) | 3.6% | 3.1% | 1.5% |
| fine-tuned, layer 3 (14×14) | 5.6% | 2.3% | 1.5% |
| patient-split model, layer 4 | 3.8% | 3.5% | 1.7% |
| patient-split model, layer 3 | 2.8% | 2.3% | 1.7% |

*Table 6. Grad-CAM mass inside the tumor mask.*

Layer 4 is not tumor-specific: it scores 3.6% against 3.1% for another scan's mask, which is the head-centred prior alone. Layer 3 is more specific (5.6% vs. 2.3%), and almost all of that comes from meningioma (+11.6 points; glioma +2.4, pituitary 0). The patient-split model does not localise at all.

![Six test tumors with the Figshare mask in green (top) and the true-class Grad-CAM of the notebook checkpoint (bottom).](../figures/gradcam_tumor_overlap.png){width=90%}

I then removed the tumor. For 889 correctly classified masked tumors, I replaced the dilated mask with the mean of a surrounding ring (and, separately, with a Gaussian blur), and used the same borrowed and mirrored masks as controls. Ring-mean fill drops the true-class probability by 12.4 points and flips 12.4% of predictions; controls give about 0.7 points and 0.6%. The flips are concentrated: 60% of meningiomas, 0.6% of gliomas and 0% of pituitary tumors. Removing the tumor almost never produces "no tumor" (0.1%). So the type call depends on the tumor, for meningioma at least, while the tumor-vs-healthy call rests on other cues. This agrees with the source shortcut. Both tests cover 512×512 tumors only, since the misses have no masks.

## 4. Limitations

- **Source and label are confounded.** I cannot separate scanner, site and protocol; "source" stands for all of them, and size is only a proxy.
- **Patient IDs are partial.** Only the 4,833 Kaggle images matched to Figshare have real IDs. Other images get a proxy group from thumbnail correlation, which is weaker than the real IDs, as Section 3.5 shows.
- **Some images may not be MRI.** At least one "meningioma" the model misses looks like a CT scan. I did not review the data for this, and neither I nor the reviewer of this report is a clinician, so the labels are taken as given.
- **The readout fixes use labelled test-source scans.** They are cross-validated, but they tell us what data would help, not what is deployable.
- **The seeds are not independent.** They share most of their training images, especially in the patient-split experiments, so the standard deviations are lower bounds.
- **Public data may be in the foundation models' pretraining.** The Kaggle images are public, and SigLIP, MedSigLIP and MedGemma may have seen them.
- **Masks cover only 512×512 tumors.** Grad-CAM and blur results say nothing about the unfamiliar-source scans, which are the ones the model misses.
- **MedGemma was a small zero-shot experiment** with one prompt per question and 606 scans.

## 5. Conclusions and future work

On the Kaggle brain-tumor benchmark, accuracy mostly measures how well a model recognises the source. The ResNet-18 represents the tumors it misses (probe AUROC 0.98, steering rescues 85%), but a decision line learned from confounded labels puts them on the wrong side, and frozen general and medical foundation encoders trained on the same labels do the same. A cross-validated threshold or readout fixes most misses, which means a small amount of labelled data from the new source would, while rebalancing the existing data cannot. Real patient IDs show that slices from the same patient cross splits, but the accuracy it inflates is small compared with the source effect. Grad-CAM at the last layer is barely tumor-specific.

Practical advice: audit sources and patients before trusting a benchmark; report accuracy by source; calibrate the readout on data from each new site.

**Future work.** (1) An external test on BraTS, a fourth source with gliomas from other hospitals (it needs registration and a data-use agreement). (2) Healthy controls from a second scanner, for example IXI, to break the confound from the "no tumor" side. (3) Patient-level cross-validation with independent seeds, to put proper error bars on the leakage estimate.

## References

- Cheng, J., Huang, W., Cao, S., Yang, R., Yang, W., Yun, Z., Wang, Z., Feng, Q. Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition. PLoS ONE 10(10): e0140381, 2015. Dataset: Cheng, J., brain tumor dataset, Figshare, doi:10.6084/m9.figshare.1512427 (3,064 T1-weighted contrast-enhanced slices from 233 patients, with tumor masks and patient IDs).
- DeGrave, A. J., Janizek, J. D., Lee, S.-I. AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence 3, 610–619, 2021. doi:10.1038/s42256-021-00338-7.
- He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image Recognition. CVPR 2016.
- Nickparvar, M. Brain Tumor MRI Dataset. Kaggle, https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset (CC BY 4.0). The version used here has 7,200 images in four classes (1,400 per class in Training, 400 in Testing); the page was last updated in early 2026 and was accessed in December 2026.
- Li, X., Oluwadare, S. Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification: A Multi-Model Evaluation. arXiv:2611.28161, November 2026.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV 2017.
- Sellergren, A. et al. MedGemma Technical Report. arXiv:2507.05201, 2025. MedSigLIP is documented in the same report and in the `google/medsiglip-448` model card (Health AI Developer Foundations terms).
- Zhai, X., Mustafa, B., Kolesnikov, A., Beyer, L. Sigmoid Loss for Language Image Pre-Training. ICCV 2023.
