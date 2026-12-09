# Speaker notes — 4-minute talk, 10 slides

Written from `presentation/speaker_notes_brief.md`. Say the script and keep "If asked" for questions.

### Slide 1 — Title   (target: 20s, ~45 words)
Quick note: the schedule still shows my old project; I switched topics with Professor Wallace's okay. A brain-tumor MRI classifier can score ninety-three percent while quietly using a shortcut, and in medicine that means missed tumors. So what is it looking at, where does the failure live, and can we steer it?

If asked: the old project was about LLM premise probing. The first MRI idea, CTE, had no MRI-based labels (it's diagnosed only after death).

### Slide 2 — The dataset leaks its source   (target: 25s, ~55 words)
I started by auditing the public Kaggle dataset: three tumor types plus no tumor. Removing near-duplicates cut it from seventy-two hundred to about fifty-eight hundred images. More importantly, the classes come from different sources. Every training glioma is 512 by 512; the healthy scans aren't. Image metadata alone gets fifty-five percent, against twenty-five for chance.

If asked: duplicates were found by thumbnail correlation, and 808 were training copies of test images. Inputs are grayscaled and resized to 224, so image size never reaches the model; it's only a marker of the source.

### Slide 3 — Tumors from unfamiliar sources get missed   (target: 30s, ~65 words)
Then I fine-tuned a ResNet-18. Over three seeds it gets about ninety-three percent overall, and ninety-nine on tumors from the familiar source. But gliomas from other sources? About nine percent, and most get called no tumor. These aren't subtle: here are twelve the model called healthy, and the tumor is obvious in every one. High accuracy is hiding a systematic failure.

If asked: about 69 tumors per run are called no tumor, all but one from unfamiliar sources. A stricter split that drops likely same-patient neighbours gives 93.3%, so patient leakage isn't inflating it much. A few scans are CT, not MRI (6 of 104 misses, by eye, one reviewer).

### Slide 4 — Inside, the network still sees them   (target: 30s, ~65 words)
So is the network blind to these tumors? I trained a linear probe on a middle layer, using only the unfamiliar-source scans. It separates tumor from no tumor at point nine eight AUROC, above a metadata-only baseline at point nine three. The information is in the representation. What fails is the readout: its threshold is in the wrong place for these sources.

If asked: the margin over metadata is real but modest. Probes trained on the biased training split catch only 14–36% of the misses. Grad-CAM shows the misses aren't driven by background, but without tumor masks it can't show the heat lands on the tumor.

### Slide 5 — A tumor direction steers the decision   (target: 30s, ~65 words)
If the tumor signal is in there, can we use it? I took the difference between the mean tumor and mean no-tumor activations and added it back in. That flips eighty-five percent of the missed tumors to tumor, against twenty-two percent for a direction built from shuffled labels. And it's one-directional: subtracting it never makes a healthy scan look like a tumor.

If asked: controls are norm-matched (random, shuffled labels averaged over 5 seeds, glioma minus meningioma). It restores "tumor", not the tumor type. The last layer is trivial to steer (it's linear to the output), and an earlier layer is weaker.

### Slide 6 — Steering matches a lower threshold   (target: 15s, ~30 words)
One caveat: I picked which scans to steer using their labels. Steering every scan blindly matches just lowering the threshold. So it's evidence of what the network knows, not a fix.

If asked: steering at half strength catches 96.2% of tumors with 3.4% false alarms; a 0.99 threshold catches 97.1% with 5.1%.

### Slide 7 — The shortcut comes from the labels   (target: 30s, ~65 words)
Next: does the shortcut come from the encoder or from the labels? I kept the labels and swapped the encoder: ImageNet, general web, and medical foundation models, each frozen with a probe. Every one trained on the biased labels still misses these tumors. Used zero-shot, so they never see the labels, the same models miss far fewer, often none. The shortcut comes from the labels.

If asked: medical pretraining didn't make the probe better. Frozen SigLIP and MedSigLIP features separate tumor from no tumor at about 0.99 AUROC. Miss rates for the label-trained rows are means of 3 seeds.

### Slide 8 — Zero-shot avoids misses partly by over-calling tumors   (target: 15s, ~35 words)
To be fair: zero-shot gets there partly by calling more scans tumor, up to forty-six percent of the healthy ones. Its ranking is no better than the probes'. Same story again: the information is there, and the threshold moves.

If asked: MedSigLIP's zero-shot result holds across six prompt wordings (at most 0.6% missed); SigLIP's doesn't (up to 27.6%). MedGemma uses one prompt, is overconfident, and the public data may be in its training set.

### Slide 9 — Takeaways   (target: 25s, ~55 words)
Three takeaways. The dataset leaks its source, and the model uses it. The network still represents the tumors it misses, and a tumor direction steers it: the failure is in the readout, not the features. And the readout's bias comes from the labels. The model can see the tumor; the labels taught it where to draw the line.

If asked: this is what makes it actionable. The fix is the labels or the calibration, not a bigger encoder.

### Slide 10 — What this can't show yet   (target: 15s, ~35 words)
The biggest limits: no patient IDs, and no tumor masks, so I can't yet check whether Grad-CAM lands on the tumor. The Figshare brain-tumor set has both, so that's next. Thanks, and happy to take questions.

If asked: Figshare is probably the 512×512 source, so its masks may mostly cover tumors the model already gets right. The first step is counting how many misses match a Figshare image. BraTS gliomas would be a truly external test.

---

## Likely questions

**Isn't 93% inflated by the same patient appearing in train and test?**
There are no patient IDs, so I removed likely same-patient neighbouring slices as a stricter split. Accuracy stayed at 93.3%, so leakage doesn't seem to inflate it much; I still report it as an upper bound.

**Isn't the model just reading image size?**
No: every image is grayscaled and resized to 224 before the model sees it. Size is only a marker of the source, and the source shows up in contrast and texture inside the head.

**Why not just lower the threshold?**
That's exactly what steering ends up matching: a 0.99 threshold catches 97.1% of tumors with 5.1% false alarms. A real fix needs training labels from every source, or calibration per source.

**Did medical pretraining help?**
Not for the probe: MedSigLIP's probe missed more of these tumors than general SigLIP's (30% vs. 23%). It helped zero-shot, where MedSigLIP stayed under 1% missed across six prompt wordings and SigLIP went up to 27.6%.

**Is the steering result just a big push in any direction?**
No. Every control is rescaled to the same size, and a shuffled-label direction rescues 22% of the misses against 85% for the real one. Subtracting the direction never turns a healthy scan into "tumor".

**Are all the scans really MRI?**
No: a few labelled tumor scans look like CT. In a by-eye review of the 104 misses, 6 looked like CT. That's one reviewer looking at thumbnails, so it's listed as a limit.
