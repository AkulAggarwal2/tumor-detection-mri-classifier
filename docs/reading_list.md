# Reading list: models, datasets and papers

Condensed from a resource guide received 2026-11-19. Claims we haven't checked are marked, and the caveats at the end
correct the parts that conflict with CLAUDE.md. The model choice is **still open** (see CLAUDE.md, Open questions).

## Models

All MedGemma models are gated: accept Google's Health AI Developer Foundations terms on each model page.
**None of them are hosted on NDIF** (checked 2026-11-17), so any MedGemma run means our own GPU (`REMOTE = False`).

| Model | Size | Role for us |
|---|---|---|
| `google/medgemma-4b-it` | 4.3B, text + image | Option B in notebook 01. About 9 GB in bf16. Multimodal wrapper: hook `model.language_model.layers`, not the vision tower. |
| `google/medgemma-1.5-4b-it` | 4.3B | Reported as a Jan 2026 update with better clinical reasoning (unverified). Same size, so it would be a cheap second model. |
| `google/medgemma-27b-text-it` | 27B, text only | Stretch replication. About 54 GB in bf16. 4-bit loading fits ~16 GB but changes the activations, so don't treat it as the same model. |
| `google/medgemma-27b-it` | 27B, text + image | No advantage over the text-only 27B for our text questions. |
| `google/medgemma-4b-pt` | 4.3B, base | Control: if the false-premise direction is already in the base model, instruction tuning didn't create it. |
| `google/gemma-3-4b-it` | 4B | Non-medical baseline for MedGemma-4B: what did medical tuning change? Listed on NDIF as COLD. |

## Datasets and controls

| Dataset | Size | Use |
|---|---|---|
| MedRedFlag (GitHub) | 1,103 + 100-question test set | Main data (already in `data/`). |
| `tasksource/CREPE` | ~8.5K | Non-medical false presuppositions from Reddit ELI5. Train on one dataset, test on the other: is the direction medical-specific? |
| `mbakshi1094/false-presuppositions` | ~3K | True and false presupposition prompts with an `is_false` flag. Matched pairs for a difference-in-means direction. |
| `meg-tong/sycophancy-eval` | <1K, MIT | Build a sycophancy direction and measure its overlap with ours. The Hub viewer fails on it, so load the files directly. |
| `walledai/AdvBench` | 500, gated | Sanity check: reproduce the refusal direction to test the hooks and the layer sweep. |
| `bagga005/medredqa` | 51K | Unofficial MedRedQA mirror. Fine for a quick look; report only results from the official CSIRO copy. |
| UPHILL | n/a | Medical presupposition set (paper 11). Not on the Hub; check the paper's GitHub. |

Sizes and licenses are as the guide reports them; check them before citing.

## Papers

**Method: directions, probes, steering**
1. Zhao, Huang, Wu, Bau, Shi (NeurIPS 2025). *LLMs Encode Harmfulness and Refusal Separately.* The framing we borrow (premise ~ harmfulness, redirect ~ refusal), including their steering test.
2. Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* Difference-in-means recipe, directional ablation, layer and position sweep.
3. Joad et al. (2026). *There Is More to Refusal than a Single Direction.* Separate directions for 11 kinds of non-compliance; related work if ours is one of several.
4. Li et al. (2023). *Inference-Time Intervention.* Probe first, then steer only where the probe is accurate (template for step 5).
5. Rimsky et al. (2023). *Steering Llama 2 via Contrastive Activation Addition.* Simple steering-vector code; includes a sycophancy vector.
6. Zou et al. (2023). *Representation Engineering.* Standard vocabulary for reading vectors and contrast pairs.
7. Marks & Tegmark (2023). *The Geometry of Truth.* Control: show our direction isn't just the generic true/false direction.
8. Baez, Karny, Pataranutaporn (2026). *Dissociating the Internal Representations of Sycophancy.* Transfer between subtypes; the same design works for medical vs. general false premises.

**False premises and medical accommodation**

9. Sambara et al. (Findings of ACL 2026). *MedRedFlag.* Our dataset.
10. *Whispers that Shake Foundations* (2024). Traces false-premise hallucinations to attention heads; the closest mechanistic prior work.
11. Kaur, Choudhury, Pruthi (2023). *Evaluating LLMs for Health-related Queries with Presuppositions* (UPHILL). Agreement rises with presupposition strength; idea for a graded "premise strength" experiment.
12. Chen et al. (2024). *Wait, but Tylenol is Acetaminophen.* Models comply with illogical drug requests they know are illogical: a behavioral version of our claim.

Also cite: the MedGemma Technical Report and MedGemma 1.5 Technical Report (if we use those models), and
Fiotto-Kaufman et al., *NNsight and NDIF* (ICLR 2025).

## Caveats

- **Data terms.** The guide says the ethics-approval condition is on a "Duke data page". Our copy came from CSIRO.
  Check which terms apply. Either way it's the open question for Prof. Wallace in CLAUDE.md.
- **"Behavior labels for free" is wrong.** The 100-question test set has physician-written criteria for "accommodating",
  not labels of *our* model's answers. Step 2 still needs generation plus a judge (the criteria make the judge easier).
- **Unverified numbers.** The guide says MedGemma-27b-it addressed the false assumption in 71% of the 100 test
  questions but still accommodated it in 74%. Check against the MedRedFlag paper before citing. Same for the medgemma-1.5
  release date and the dataset sizes and licenses above.
- **Compute.** "Fits one student GPU" is about own-GPU runs (option B). It doesn't change Prof. Wallace's advice to use NDIF.
