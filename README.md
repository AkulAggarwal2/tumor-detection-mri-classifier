# Do medical LLMs know the premise is wrong?

DS 4440 final project. Probing whether a medical LLM internally represents a false premise in patient questions (MedRedFlag) even when its answer goes along with it.

## Setup

```bash
pip install -r requirements.txt
export NDIF_API_KEY=...   # from login.ndif.us
```

Put the datasets in `data/` (not tracked by git):
- `data/medredflag.csv` (or `.xlsx`) from the MedRedFlag release
- `data/medredqa.csv` from CSIRO

## Notebooks

1. `notebooks/01_setup_and_first_probe.ipynb`: connect to NDIF, extract activations, train a per-layer probe for false premises
