# Project context for Claude

DS 4440 (Modern Neural Networks, Northeastern, Fall 2026) final project. Student: Akul Aggarwal. Instructor: Professor Wallace; TA: Sam.

## Research question

MedRedFlag (Sambara et al., Findings of ACL 2026) is ~1,103 r/AskDocs patient questions with a false or unsafe premise that clinicians redirected. LLMs often go along with the premise, sometimes right after flagging it (e.g., "be careful, you have diabetes", then splinter-removal steps anyway).

Zhao et al. (NeurIPS 2025, "LLMs Encode Harmfulness and Refusal Separately") showed models can represent "this is harmful" separately from "I should refuse." This project asks the analogous question: **does the model internally represent "this premise is wrong" on questions it still accommodates?** If so, the failure is between recognition and response, and that signal could be used to steer the model or flag risky questions.

## Plan

1. **Premise probe (current step).** Forward passes on MedRedFlag questions (label 1) and matched normal MedRedQA questions (label 0). Save last-token residual activations at every layer. Train logistic regression per layer, plot test AUROC by layer. Compare to a length-only baseline.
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

- Is `google/medgemma-4b-it` hosted on NDIF? Check with `nnsight.is_model_running(...)`. If not: use an NDIF-hosted model (e.g., a Llama 3.1 Instruct) or run MedGemma-4B locally on a Colab/Explorer GPU with `REMOTE = False`.
- MedGemma-4B-it is a Gemma 3 vision-language model; its decoder layers may live at `model.language_model.layers`. The notebook's `get_layers` handles the common paths.

## Conventions

- PyTorch + nnsight. Notebooks in `notebooks/`, numbered in order.
- Never hardcode the NDIF API key; read it from the `NDIF_API_KEY` env var.
- Large arrays go in `activations/` (gitignored). Figures for the write-up go in `figures/`.
- Course requirement: ideally one script or notebook that reproduces the main results. Akul must understand all code and own the results, so explain non-obvious code rather than just writing it.

## Deliverables

- Final write-up (PDF): abstract, intro/motivation, experimental setup, results/discussion, conclusions/future work.
- Code as a single zipped repo.
- Short in-class presentation on the last day of class.
