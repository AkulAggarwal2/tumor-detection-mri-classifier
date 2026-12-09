# Brief: write speaker notes for a 10-slide, 4-minute class talk

You're writing speaker notes for Akul Aggarwal's final-project talk in DS 4440 (Modern Neural Networks, Northeastern, Fall 2026; instructor Prof. Byron Wallace). The talk is **Wednesday 2026-12-09, slot 3:13–3:17: 4 minutes in total.** The deck is final at 10 slides (Akul chose to keep all 10, so don't propose cuts). Your job is the words he says, slide by slide.

Everything you need is in this file. **Use only the numbers given here.** Don't invent statistics, citations, or results. If a note seems to need a fact that isn't here, leave a `[check: …]` placeholder.

Deck (for reference, if you can open it): https://claude.ai/artifact/BKL7XGgNej5AwnmJfbqVhm

---

## 1. What you're graded against

The course gives no slide template. These are the instructor's words on what the talk should do (from the class forum):

> Roughly the talk should emphasize motivation: What you are working on and why you think it's interesting, and then the experiments you've run or are running or will be running to address these, and then any results you have … A critical thing in talks to keep things concise, please do be mindful of time limits and avoid going into too much nitty gritty; save that for the write-up.

Grading context (course guide): the in-class presentation is 20% of the project grade. Project ambition/creativity is another 20%, and the talk is where most of the class sees it. The course is centred on interpretability, with explicit interest in "actionable interpretability".

What the notes must therefore do:

| rubric point | how the notes meet it |
|---|---|
| Motivation: what and why it's interesting | Slide 1 sets the question in plain words. Slide 2 says why it matters: a model that scores 93% is quietly using a shortcut, and in medical imaging that means missed tumors. |
| Experiments run | Each of slides 2–8 opens by saying *what was done* in one sentence (audit, fine-tune, probe, steer, compare foundation models) before giving the result. |
| Results | At most **one or two numbers spoken per slide**. The slides show more; the speaker shouldn't read them all. |
| Concise; respect the time limit | Hard word budget below (about 500 words in total). |
| No nitty-gritty | Leave method details (GroupKFold, correlation thresholds, the seeds, layer names beyond "a middle layer") out of the spoken notes. Put them under "If asked" instead. |
| Future work (expected, since results are "mostly pending" for others) | Slide 10 names concrete next steps. |
| Ambition | Make the scope audible without bragging: a dataset audit, a fine-tuned model, probes, steering with controls, and three foundation models including a generative medical model, done solo. |

---

## 2. Audience

Classmates, all doing interpretability projects on their own topics: probing and steering LLMs on medical QA, bias, résumé screening, chess, NBA game state, AI-text detectors, and a defect detector ("is it looking at the defect?"). They know what a linear probe and a steering vector are. **They don't know MRI or tumor types.** Explain domain terms in a few words at most, and don't explain probes or steering from scratch.

Note: the class schedule still lists Akul's old topic ("Does MedGemma Know the Premise Is False?…"). The project switched to brain-tumor MRI, with Prof. Wallace's approval. **Open slide 1 with one short sentence acknowledging the switch** so nobody is confused, then move on. No backstory.

---

## 3. Output format

For each slide:

```
### Slide N — <title>   (target: Xs, ~Y words)
<spoken script: first person, plain conversational sentences, no bullet points, no stage directions beyond [click] if needed>

If asked: <1–3 short Q&A-ready facts, not to be read aloud>
```

Rules:
- The spoken script must stay within the word budget (about 130 words per minute). The total across all 10 slides must be **≤ 520 words**.
- Each script must be under 4,000 characters so it can be pasted into the deck's speaker-notes field. In practice it will be far shorter.
- Plain text only (no markdown inside the script), so it pastes cleanly.
- Say numbers the way you'd speak them ("about nine percent", "point nine eight").
- End with a short **"Likely questions"** section (5–6 questions, two-sentence answers), using only facts from this brief.

---

## 4. Time and word budget

| # | slide | seconds | ~words |
|---|---|---|---|
| 1 | Title | 20 | 45 |
| 2 | The dataset leaks its source | 25 | 55 |
| 3 | Tumors from unfamiliar sources get missed | 30 | 65 |
| 4 | Inside, the network still sees them | 30 | 65 |
| 5 | A tumor direction steers the decision | 30 | 65 |
| 6 | Steering matches a lower threshold | 15 | 30 |
| 7 | The shortcut comes from the labels | 30 | 65 |
| 8 | Zero-shot avoids misses partly by over-calling tumors | 15 | 35 |
| 9 | What the classifier is looking at (takeaways) | 25 | 55 |
| 10 | What this can't show yet | 15 | 35 |
| | **total** | **235 s (≈ 3:55)** | **≈ 515** |

Slides 3, 4, 5 and 7 carry the story; slides 6 and 8 are one-breath caveats.

---

## 5. Slide by slide: what's on screen, the one point, what to say

### Slide 1 — Title
On screen: "Probing and steering a brain-MRI classifier to see the tumor". Subtitle: "Why does a brain-MRI classifier call unfamiliar scans healthy?" Then "Akul Aggarwal" and "DS 4440 final project · December 9, 2026".
**The one point:** the question. A brain-tumor classifier gets about 93% on a public MRI dataset. What is it actually using, why does it fail where it fails, and can we steer it from the inside?
Must include: one sentence on the topic switch (see §2). Why it's interesting: a medical model can score well while relying on a shortcut, and interpretability tools can find where the failure lives.

### Slide 2 — The dataset leaks its source
On screen: 1,391 near-duplicates removed (7,200 → 5,809 images, including 808 training copies of test images). 100% of training gliomas are 512×512, while healthy scans come from other sources and sizes. Metadata alone (image size, colour mode) gives 55.5% test accuracy against 25% chance. Figure: top row, 512×512 glioma scans; bottom row, healthy scans of varied sizes and contrast.
**The one point:** before training anything, the audit shows the classes come from different sources. A model can tell them apart without looking at anatomy.
Experiment to name: "I audited the public Kaggle brain-tumor MRI dataset: four classes, glioma, meningioma, pituitary tumor, no tumor."
Don't say: that image size reaches the model. Inputs are grayscaled and resized to 224, so size is only a *proxy* for the source.
If asked: duplicates were detected by thumbnail correlation; a random forest on metadata only gets 55.5%.

### Slide 3 — Tumors from unfamiliar sources get missed
On screen: ResNet-18 fine-tuned, 3 seeds. 92.8% test accuracy (± 0.5%), 98.8% on 512×512 tumors, **9.1% on non-512 gliomas**. A grid of 12 tumor scans the model called "no tumor", each with a clearly visible tumor. Caption: 12 of the 93 that a by-eye review marked as MRI with a visible tumor; 6 of the 104 misses look like CT.
**The one point:** high overall accuracy hides a systematic failure. Tumors from sources the model never saw for that class get called "no tumor", even when the tumor is obvious.
Say "non-512" as "from other sources" or "unfamiliar sources"; the size is just how the source shows up.
If asked: over 3 seeds, 69 ± 5 tumors get called "no tumor", all but one from unfamiliar sources. A stricter split that also removes likely same-patient neighbours gives 93.3%, so patient leakage isn't inflating accuracy much. Non-512 meningiomas reach 68%. The CT/MRI review was by eye, one reviewer.

### Slide 4 — Inside, the network still sees them
On screen: **0.980** AUROC for a linear probe on a middle layer, trained only on unfamiliar-source scans. 0.934 for a metadata-only baseline on the same folds. 0.965: the model's own tumor probability already ranks these scans this well. Card: probes trained on the biased training split catch only 14–36% of the missed tumors. Card: Grad-CAM shows the misses aren't driven by background (17% of the heat lies outside the head for missed tumors, 21% for correct ones). Note: "the information is there; what fails is the readout's threshold under source shift."
**The one point:** this is the interpretability payoff. The tumor information is in the representation, so the failure is in the readout, not a blind spot.
Keep it to one number (0.98) plus the baseline in a few words. Don't explain GroupKFold.
Honesty: the margin over metadata is real but modest (0.98 vs. 0.93). Grad-CAM is supporting evidence only: there are no tumor masks, so it can't say whether the heat lands *on the tumor*.

### Slide 5 — A tumor direction steers the decision
On screen: difference-in-means steering at layer3 (a middle layer), α = 1, 3 seeds. Method line: add α × (mean tumor activation − mean no-tumor activation) at every position, and compare with a direction built from shuffled labels. **84.6%** of missed tumors flip to "tumor" (shuffled-label control: 21.9%). 18.5% of healthy scans flip to "tumor" (control: 1.7%). Note: sign-specific; it restores "tumor", not the tumor type.
**The one point:** a single direction in activation space controls the tumor/no-tumor decision, far beyond a matched control. So the model's own internal tumor signal can drive its output.
Say the control number. That's what makes it a result rather than an artefact.
If asked: controls are norm-matched (random Gaussian, shuffled labels averaged over 5 seeds, glioma minus meningioma). Steering the last layer is trivial (it's linear up to the logits); the earlier layer is weaker.

### Slide 6 — Steering matches a lower threshold
On screen: a curve of tumors caught vs. healthy scans flagged. Steering every scan traces nearly the same curve as lowering the "no tumor" threshold. Small table: steer α = 0.5 gives 96.2% caught and 3.4% false alarms; threshold 0.99 gives 97.1% and 5.1%. Note: "Steering shows what the network represents. It is not a way to catch missed tumors."
**The one point:** the honest caveat. The previous slide picked which scans to steer using their labels. Applied blindly to every scan, steering is no better than moving a threshold. Present it as evidence, not a fix. This also supports slide 4: the boundary is in the wrong place.
One breath; no numbers needed aloud.

### Slide 7 — The shortcut comes from the labels
On screen: a table of 7 models with three columns: share of unfamiliar-source tumors called "no tumor", share of healthy scans called "tumor", and AUROC.
- Readouts trained on the Kaggle labels: fine-tuned ResNet-18 40.6%; frozen ImageNet ResNet-18 + probe 46.5%; frozen SigLIP + probe 22.5%; frozen MedSigLIP (medical) + probe 30.4%. All with 0–5% false alarms.
- Zero-shot (text prompts, never sees the labels): SigLIP 0% missed / 13% false alarms; MedSigLIP 0% / 27%; MedGemma 2 E4B (a generative medical vision-language model, asked yes/no) 12.4% / 46%.
- AUROC: 0.86–0.995 across the board.
**The one point:** to find whether the shortcut comes from the encoder or the labels, swap the encoder and keep the labels. Every readout trained on the biased labels misses these tumors, whatever the pretraining (ImageNet, web, medical). Models that never see the labels don't. So the shortcut comes from the labels.
Experiment to name: "I compared the fine-tuned model with frozen foundation models plus a probe, and with zero-shot use of the same models."
Don't read the table. Point at the column of misses for the label-trained rows, then the zero-shot rows.
If asked: medical pretraining didn't make the probe better. Frozen SigLIP/MedSigLIP features separate tumor from no tumor almost perfectly (AUROC 0.99), so the information is there again. Miss rates for label-trained rows are means of 3 seeds.

### Slide 8 — Zero-shot avoids misses partly by over-calling tumors
On screen: three cards.
- Same ranking: zero-shot AUROC (0.98–0.99) is no better than the label-trained probes; what differs is where the threshold sits.
- Wording: across 6 prompt sets, MedSigLIP misses at most 0.6% of these tumors, while SigLIP misses up to 27.6%. A point for medical pretraining.
- MedGemma 2 E4B misses 12% of non-512 tumors but 52% of 512×512 ones (the opposite of the shortcut) and flags 46% of healthy scans.

Note: a label-free readout doesn't inherit the shortcut, but it pays in false alarms and can't tell tumor types apart (56–59% accuracy).
**The one point:** pre-empt the obvious objection. Zero-shot's 0% comes partly from calling more things "tumor"; it isn't a better model. It confirms the slide-4 story: same ranking, different threshold.
One breath.
If asked: MedGemma wouldn't answer in one word, so answers are read from the probability of the first answer word. It uses one prompt, its probabilities are overconfident, and the public dataset may be in its training data.

### Slide 9 — Takeaways: what the classifier is looking at
On screen, three numbered points:
1. The dataset leaks its source and the fine-tuned model uses it: unfamiliar-source gliomas reach 9% accuracy.
2. The network still represents those tumors (probe AUROC 0.98), and a tumor direction steers it. The failure is in the readout, not the features.
3. The shortcut comes from the biased labels: every label-trained readout inherits it, whatever the pretraining.

**The one point:** restate the arc. Close with a memorable line, e.g. "the model can see the tumor; the biased labels taught it where to draw the line". Tie it to actionable interpretability: knowing the failure is in the readout tells you what to fix (labels or calibration, not a bigger encoder).

### Slide 10 — What this can't show yet
On screen, the limits: no patient IDs (the stricter proxy split gives 93.3%, but it's a proxy); image size stands in for the source; no tumor masks, so Grad-CAM can't be scored on the tumor; a few "tumor" scans are CT, not MRI; the public dataset may be in the foundation models' training data.
Next steps: the Figshare brain-tumor set (Cheng et al.) with patient IDs and tumor masks, for a patient-level split and Grad-CAM scored on the tumor; BraTS gliomas as a truly external test set; fixing the readout with per-source calibration or source-balanced training data.
**The one point:** name the two biggest limits (no masks, no patient IDs) and the one next step that fixes both (Figshare). Then "thank you" and take questions.
If asked: Figshare is probably the 512×512 source, so its masks may mostly cover tumors the model gets right. The first step is to count how many missed tumors match a Figshare image.

---

## 6. Claims to avoid (they'd be wrong or overclaimed)

- Don't call steering a fix or a way to catch missed tumors (slide 6).
- Don't say zero-shot models are "better" or "solve" it (slide 8).
- Don't say Grad-CAM shows the model looks at the tumor. Without masks we can't measure that.
- Don't say image size causes the failure. It's a proxy for the source.
- Don't say medical pretraining helped in general. It helped only for zero-shot robustness to prompt wording, not for the probe.
- Present 92.8% test accuracy as an upper bound (same-patient slices may still cross splits). Don't call it clinical performance.
- Don't call the CT/MRI review definitive. It was one reviewer looking by eye.

## 7. Glossary (only if a term needs a few words on stage)

- **Glioma / meningioma / pituitary tumor:** three common brain-tumor types; the fourth class is "no tumor".
- **Unfamiliar source / non-512:** scans from sources the model never saw for that class. In this dataset they show up as images that aren't 512×512 pixels.
- **AUROC:** how well a score ranks tumors above healthy scans, regardless of threshold. 0.5 is chance, 1.0 is perfect.
- **Zero-shot:** the model classifies by comparing the image with text descriptions ("a brain MRI showing a glioma") and never trains on the dataset's labels.
- **Frozen encoder + probe:** a pretrained image model left unchanged, with a linear classifier trained on its features.
