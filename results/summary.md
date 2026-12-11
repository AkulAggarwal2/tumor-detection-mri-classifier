|   | 3 seeds (mean ± sd) | strict split (1 seed) |
|---|---|---|
| Test accuracy | 92.8% ± 0.5% | 93.3% |
| Balanced accuracy | 93.4% ± 0.4% | 93.8% |
| Accuracy, 512×512 tumors | 98.8% ± 0.3% | 98.5% |
| Accuracy, unfamiliar-source gliomas | 9.1% ± 0.9% | 14.5% |
| Accuracy, unfamiliar-source meningiomas | 68.3% ± 4.7% | 78.0% |
| Within-source probe AUROC (layer3) | 0.980 ± 0.001 | 0.976 |
|   metadata-only baseline AUROC | 0.934 ± 0.000 | 0.934 |
| Steering: missed tumors rescued (layer3, α=1) | 84.6% ± 1.3% | 76.3% |
|   shuffled-label control | 21.9% ± 9.5% | 13.9% |
| Steering: healthy scans flipped to tumor | 18.5% ± 4.3% | 13.1% |
|   shuffled-label control | 1.7% ± 2.4% | 1.3% |

**Patient-level split (3 seeds, ~490 training images)**

|  | patient split | class-matched random | class+source-matched random | full standard split |
|---|---|---|---|---|
| Test accuracy | 62.3 ± 1.9% | 75.4 ± 1.0% | 66.3 ± 1.2% | 92.8 ± 0.5% |
| Accuracy, 512×512 tumors | 59.3 ± 2.2% | 81.1 ± 1.5% | 63.0 ± 1.2% | 98.8 ± 0.3% |
| Accuracy, unfamiliar-source gliomas | 2.2 ± 2.5% | 3.2 ± 0.0% | 3.8 ± 0.9% | 9.1 ± 0.9% |
| Accuracy, unfamiliar-source meningiomas | 39.7 ± 5.8% | 4.7 ± 2.1% | 57.7 ± 6.7% | 68.3 ± 4.7% |

**Fixing the readout (unfamiliar-source tumors, 3 seeds)**

|  | tumor recall | false alarm |
|---|---|---|
| Global threshold (as shipped) | 59.4 ± 2.7% | 0.1 ± 0.2% |
| Per-source threshold (cross-validated) | 91.2 ± 1.6% | 6.4 ± 2.4% |
| Logistic readout on layer4 (cross-validated) | 93.9 ± 1.2% | 3.3 ± 0.7% |
| Source-rebalanced retraining | 60.2 ± 4.2% | 0.1 ± 0.2% |

**Fixing the readout, frozen SigLIP / MedSigLIP probes (unfamiliar-source tumors, 3 seeds)**

|  | tumor recall | false alarm |
|---|---|---|
| siglip probe, global | 77.5 ± 3.0% | 0.6 ± 0.2% |
| siglip probe, per-source threshold | 95.9 ± 0.0% | 3.1 ± 1.4% |
| siglip probe, logistic readout | 98.2 ± 0.0% | 4.7 ± 0.0% |
| medsiglip probe, global | 69.6 ± 8.2% | 0.1 ± 0.2% |
| medsiglip probe, per-source threshold | 96.7 ± 0.7% | 6.6 ± 2.6% |
| medsiglip probe, logistic readout | 100.0 ± 0.0% | 3.4 ± 0.0% |

**Grad-CAM mass inside the tumor mask (correctly typed 512×512 tumors)**

|  | on tumor | on another scan's mask | uniform CAM |
|---|---|---|---|
| notebook checkpoint, layer4 | 3.6% | 3.1% | 1.5% |
| notebook checkpoint, layer3 | 5.6% | 2.3% | 1.5% |
| patient-split seed 0, layer4 | 3.8% | 3.5% | 1.7% |
| patient-split seed 0, layer3 | 2.8% | 2.3% | 1.7% |

**Blur-the-tumor (correctly classified 512×512 tumors)**

|  | drop in p(true class) | prediction flipped | flipped to no tumor |
|---|---|---|---|
| Blur: the tumor | 4.2 pts | 3.7% | 0.0% |
| Blur: mirrored region (control) | 0.9 pts | 1.1% | 0.0% |
| Blur: another scan's region (control) | 0.7 pts | 0.3% | 0.0% |
| Ring-mean fill: the tumor | 12.4 pts | 12.4% | 0.1% |
| Ring-mean fill: mirrored region (control) | 0.8 pts | 0.6% | 0.0% |
| Ring-mean fill: another scan's region (control) | 0.7 pts | 0.6% | 0.0% |
