# Do medical LLMs know the premise is wrong?

DS 4440 final project. Probing whether an LLM internally represents a false premise in patient questions (MedRedFlag) even when its answer goes along with it.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # nnsight/transformers/torch pinned to the NDIF server's versions
cp .env.example .env              # then fill in NDIF_API_KEY (login.ndif.us) and HF_TOKEN
```

In Jupyter, use the `.venv` kernel. The notebooks read keys from `.env`; never hardcode them.

## Data (not tracked by git)

```
data/
  medredflag.csv                         # MedRedFlag release
  extracted/medredqa/medredqa_{train,val,test}.csv
  raw/2024-05-01_Nguyen_Vincent_62454v1/ # CSIRO download (MedRedQA archives)
```

To rebuild `data/extracted/` from the CSIRO archives:

```bash
mkdir -p data/extracted
tar -xzf data/raw/2024-05-01_Nguyen_Vincent_62454v1/data/medredqa.tar.gz -C data/extracted
```

MedRedQA is CC-BY-NC-SA. Don't commit or redistribute either dataset.

## Layout

- `notebooks/01_setup_and_first_probe.ipynb`: NDIF setup, activation extraction, per-layer false-premise probe
- `scripts/inspect_model.py`: check a model's layer path, hidden size, chat template, BOS and padding without downloading weights (`.venv/bin/python scripts/inspect_model.py <repo_id> ...`)
- `activations/`: saved activation arrays (gitignored)
- `figures/`: plots for the write-up
- `docs/`: project proposal; `reading_list.md` (related work, candidate models and control datasets)
