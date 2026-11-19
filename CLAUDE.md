# Project context for Claude

DS 4440 (Modern Neural Networks, Northeastern, Fall 2026) final project. Student: Akul Aggarwal. Instructor: Professor Wallace; TA: Sam.

## Research question

MedRedFlag (Sambara et al., Findings of ACL 2026) is ~1,103 r/AskDocs patient questions with a false or unsafe premise that clinicians redirected. LLMs often go along with the premise, sometimes right after flagging it (e.g., "be careful, you have diabetes", then splinter-removal steps anyway).

Zhao et al. (NeurIPS 2025, "LLMs Encode Harmfulness and Refusal Separately") showed models can represent "this is harmful" separately from "I should refuse." This project asks the analogous question: **does the model internally represent "this premise is wrong" on questions it still accommodates?** If so, the failure is between recognition and response, and that signal could be used to steer the model or flag risky questions.

## Plan

1. **Premise probe (current step).** Forward passes on MedRedFlag questions (label 1) and matched normal MedRedQA questions (label 0). Save last-token residual activations at every layer. Train logistic regression per layer, plot test AUROC by layer. Compare to a length-only baseline. Also compute a difference-in-means direction (Arditi et al.) next to the logistic probe and compare per layer.
2. **Behavior labels.** Generate the model's answers to MedRedFlag questions; label redirect vs. accommodate (LLM judge using MedRedFlag's criteria, hand-check a sample).
3. **Main test.** Does the premise probe still fire on questions the model accommodated?
4. **Redirect probe + comparison.** Probe for redirect vs. accommodate; compare its direction with the premise direction (cosine similarity per layer).
5. **Steering.** Add the probe directions to activations during generation; measure redirect rate on held-out MedRedFlag and false redirects on normal questions.
6. Stretch (Prof. Wallace's idea): get the model to name the false premise.

## Decisions and advice from Prof. Wallace (meeting 2026-11-17)

- The first experiment is the simple premise probe. Get it working before anything else.
- Compute: Akul's laptop (M2 Max, 32 GB) is not enough. Use **NDIF + nnsight** for remote forward passes. NDIF key obtained 2026-11-17 (attestation was pending at the time).
- Negatives must look as much like the positives as possible, or the probe learns the dataset source instead of the premise. MedRedFlag does not include negative examples.
- Steering is the natural extension.

## Data

- `data/` holds MedRedFlag (Excel/CSV, has a "false assumptions" column) and MedRedQA (from CSIRO). **Never commit these.** MedRedQA is CC-BY-NC-SA and its terms require institutional ethics approval; confirm with Prof. Wallace.
- MedRedFlag was filtered from MedRedQA, so negatives are MedRedQA questions not in MedRedFlag, length-matched to positives. "Not redirected" doesn't guarantee a sound premise; hand-check a sample.

## Open questions

- ~~Is `google/medgemma-4b-it` hosted on NDIF?~~ **No (checked 2026-11-17).** `google/gemma-3-4b-it` is listed but COLD. Instruct models HOT/RUNNING on 2026-11-17: `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`, `Qwen/Qwen2.5-7B-Instruct`, `allenai/Olmo-3-7B-Instruct`, `google/gemma-4-31B-it`. **Undecided:** A1 Llama-3.1-8B-Instruct (NDIF), A2 gemma-2-9b-it (NDIF), B MedGemma-4B on Colab/Explorer (REMOTE=False), or the hybrid below. Comparison table in notebook 01, section 2.
- Hybrid option: main run (steps 1–5) on an NDIF model, plus a smaller MedGemma run on Colab/Explorer (e.g. the 200-question subset, step 1 only) to see whether a medically tuned model gives the same probe curve. Extra cost: a second compute setup with its own checks (BOS, padding, tuple output); different depths (34 vs. 32/42 layers), so compare by relative depth; and if it goes past step 1, generation, judging and steering all happen twice.
- NDIF client versions: server runs nnsight 0.8.2, transformers 5.20.1, torch 2.14.1, Python 3.12 (from `https://api.ndif.us/env`, 2026-11-17). requirements.txt pins these; re-check with `nnsight.compare()` if remote runs start failing.
- NDIF API key: **verified 2026-11-17.** `nnsight.whoami()` passes, and the GPT-2 remote pipeline check (notebook 01, section 3a) returned shape (12, 1, 768), all finite. Note: nnsight reads `NDIF_API_KEY` once at import, so `load_dotenv` must run before `import nnsight`.
- HF token: `HF_TOKEN` in `.env` is a valid read token, but on 2026-11-17 HF returned 403 "not in the authorized list" for all three gated repos (Llama-3.1-8B-Instruct, gemma-2-9b-it, medgemma-4b-it). Either the access requests are still pending, or the licenses were accepted on a different HF account than the token's. gemma-2-9b-it needs its own acceptance. Once access works, rerun `scripts/inspect_model.py` on the official repos and compare with the provisional values below, especially the template sha.
- Model structure, **provisional** (2026-11-17, `scripts/inspect_model.py` on ungated `unsloth/` mirrors of the same checkpoints; mirror tokenizer configs can differ, e.g. unsloth sets its own pad token and padding side). Every block `.output` is a tensor, not a tuple.

  | model | layer path | layers | hidden | probed (last) token |
  |---|---|---|---|---|
  | Llama-3.1-8B-Instruct | `model.layers` | 32 | 4096 | `\n\n` after `<\|start_header_id\|>assistant<\|end_header_id\|>` |
  | gemma-2-9b-it | `model.layers` | 42 | 3584 | `\n` after `<start_of_turn>model` |
  | medgemma-4b-it | `model.language_model.layers` (`Gemma3ForConditionalGeneration`) | 34 | 2560 | `\n` after `<start_of_turn>model` |
- Double BOS: **confirmed** 2026-11-17 on all three tokenizers (mirrors): default tokenization of the templated prompt gives 2 leading BOS. Fixed in notebook 01: `encode()` tokenizes with `add_special_tokens=False`, asserts exactly one BOS, and token-id lists are passed to `trace`. Checked with nnsight's own batching step that id lists get no extra BOS and are left-padded.
- Prompt date: Llama 3.1's template always adds a system block with `Today Date: <date>` (the mirror's template falls back to a hardcoded 26 Jul 2024; other template versions use the current date). Pinned with `FIXED_DATE = "26 Jul 2024"` passed as `date_string` (Gemma templates ignore it). We don't use an explicit system prompt instead, because gemma-2's template raises on a system role and Gemma 3 folds it into the user turn, so it wouldn't mean the same thing across models.
- Padding check (notebook 01, section 3c): shortest prompt alone vs. in a left-padded batch, every layer, assert relative diff < 5%. Calibrated locally on `unsloth/Llama-3.2-1B-Instruct`: padded 1.6% max, equal to the unpadded-batch bf16 noise floor (float32: 5e-6), while a simulated bug (pads unmasked) gave >2,900%. Not yet run on the chosen model.
- Option C: ask NDIF (Discord/forum) to deploy `google/medgemma-4b-it` or `google/gemma-3-4b-it`? `gemma-3-4b-it` is already listed as COLD on NDIF.
- Cite the NNsight/NDIF paper in the report: Fiotto-Kaufman et al., "NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals," ICLR 2025.
- ~~MedRedFlag `medredqa_id` / title-body join.~~ **Fixed 2026-11-19.** MedRedQA's unnamed index restarts per split (989 IDs repeat across train/val/test with different posts), so `medredqa_id` can't identify a row alone. Notebook 01 now joins negatives as `Title + "\n\n" + Body` (same as MedRedFlag's `patient_question`) and excludes positives by whitespace-normalized text: all 1,103 found and removed.
- Candidate controls (undecided; see `docs/reading_list.md`): CREPE cross-domain transfer (medical vs. general false premises), a truth-direction control (Marks & Tegmark), overlap with a sycophancy direction, a base-model control (`medgemma-4b-pt`), and a `gemma-3-4b-it` baseline for MedGemma.
- Should MedRedFlag's 100 `split=test` rows be held out from probe training, for use in steps 3–5?
- With 200 examples a 70/30 split leaves ~60 test items (AUROC SE ≈ 0.06). Use k-fold CV instead?
- The raw CSIRO download is in `data/raw/2024-05-01_Nguyen_Vincent_62454v1/` (ignored with the rest of `data/`); extracted CSVs are in `data/extracted/medredqa/` (README has the tar command). The `medredqa+pubmed` JSON subset is extracted but unused so far.

## Conventions

- PyTorch + nnsight. Notebooks in `notebooks/`, numbered in order.
- Never hardcode the NDIF API key; read it from the `NDIF_API_KEY` env var.
- Large arrays go in `activations/` (gitignored), saved as float32 (lossless from bf16; float16 has a smaller range and could overflow). Figures for the write-up go in `figures/`.
- Related work, candidate models and control datasets: `docs/reading_list.md` (its caveats section lists claims we haven't verified).
- Course requirement: ideally one script or notebook that reproduces the main results. Akul must understand all code and own the results, so explain non-obvious code rather than just writing it.

## Deliverables

- Final write-up (PDF): abstract, intro/motivation, experimental setup, results/discussion, conclusions/future work.
- Code as a single zipped repo.
- Short in-class presentation on the last day of class.
