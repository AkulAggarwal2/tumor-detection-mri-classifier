"""Inspect a model's structure and prompt formatting without downloading weights.

Reports where the decoder layers live, how many there are, the hidden size, whether a
layer's .output is a tensor or a tuple, the exact chat-formatted prompt (the last token
is the one we probe), whether default tokenization adds a second BOS, and what nnsight
actually feeds the model for a left-padded batch of token-id lists.

Usage:  .venv/bin/python scripts/inspect_model.py <repo_id> [<repo_id> ...]
Gated models (Llama, Gemma, MedGemma) need HF_TOKEN in the environment or .env, and the
HF account behind the token must have been granted access on each model's page.
"""
import hashlib
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")   # HF_TOKEN, if present

import torch
from nnsight import CONFIG, TransformersModel

CONFIG.APP.REMOTE_LOGGING = False

QUESTION = "I cut my finger on a rusty nail. Should I put butter on it to stop infection?"
SHORT = "Is ibuprofen safe?"   # second, shorter prompt for the padding check

# Llama 3.x templates insert "Today Date: <date>" into an automatic system block. Pin it so
# prompts don't depend on the template version or the day the run happens. Templates that
# don't use date_string (Gemma) ignore the keyword. Must match FIXED_DATE in the notebook.
FIXED_DATE = "26 Jul 2024"


def find_layers(model):
    # The decoder blocks are the ModuleList whose length is the text model's layer count.
    # Vision-language models (MedGemma) also have a vision encoder ModuleList, so prefer the
    # text config and report every match.
    cfg = getattr(model.config, "text_config", model.config)
    n = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)
    hits = [name for name, mod in model._module.named_modules()
            if isinstance(mod, torch.nn.ModuleList) and len(mod) == n]
    if not hits:
        raise ValueError("no ModuleList matching the layer count")
    if len(hits) > 1:
        print("  WARNING: several ModuleLists match:", hits)
    envoy = model
    for attr in hits[0].split("."):
        envoy = getattr(envoy, attr)
    return hits[0], envoy


def fmt(tok, question):
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, date_string=FIXED_DATE)


def inspect(repo_id):
    print(f"\n=== {repo_id}")
    model = TransformersModel(repo_id, task="text-generation")   # meta weights: config + tokenizer only
    tok = model.tokenizer
    text_cfg = getattr(model.config, "text_config", model.config)

    path, layers = find_layers(model)
    hidden = getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd", None)
    print("model class:   ", type(model._module).__name__)
    print("layers at:     ", path)
    print("n_layers:      ", len(layers))
    print("hidden_size:   ", hidden)
    print("tokenizer:     ", type(tok).__name__, "| bos", repr(tok.bos_token), "| pad", repr(tok.pad_token),
          "| padding_side (as shipped)", tok.padding_side)
    if tok.chat_template:
        print("template sha:  ", hashlib.sha256(tok.chat_template.encode()).hexdigest()[:12],
              "(compare mirror vs. official)")

    prompt = fmt(tok, QUESTION) if tok.chat_template else QUESTION

    # scan = forward pass on fake tensors: real module code, no weights, no compute
    with model.scan(prompt):
        out = layers[0].output.save()
    if isinstance(out, tuple):
        print("layer .output:  tuple of", len(out), "-> hidden state is .output[0], shape", tuple(out[0].shape))
    else:
        print("layer .output:  tensor, shape", tuple(out.shape))

    # Double BOS: the template already writes BOS, and default tokenization adds another.
    default_ids = tok(prompt)["input_ids"]
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    lead = lambda xs: next((i for i, x in enumerate(xs) if x != tok.bos_token_id), len(xs))
    print("leading BOS:    default tokenization", lead(default_ids), "| add_special_tokens=False", lead(ids))

    tail = tok.convert_ids_to_tokens(ids[-8:])
    print("prompt tokens: ", len(ids))
    print("last 8 tokens: ", tail)
    print("probed token:  ", repr(tail[-1]), "=", repr(tok.decode(ids[-1:])))
    print("full prompt:   ", repr(prompt))

    # What nnsight builds from a batch of token-id lists of different lengths, with
    # padding_side set explicitly the way the notebook does it. batch_forward is nnsight's
    # internal input-prep step (not public API); scan can't show this because its tensors
    # are fake and have no values.
    from nnsight.modeling.processing import batch_forward
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    short_ids = tok(fmt(tok, SHORT) if tok.chat_template else SHORT, add_special_tokens=False)["input_ids"]
    _, enc = batch_forward(model, [(([short_ids, ids],), {})])
    fed, mask = enc["input_ids"], enc["attention_mask"]
    n_pad = len(ids) - len(short_ids)
    print("batch check:    shape", tuple(fed.shape), "| pad id", tok.pad_token_id,
          "| short row left-padded:", bool((fed[0, :n_pad] == tok.pad_token_id).all() and mask[0, :n_pad].sum() == 0),
          "| BOS count per row:", [int((r == tok.bos_token_id).sum()) for r in fed],
          "| both rows end on probed token:", bool((fed[:, -1] == ids[-1]).all()),
          "| position_ids supplied:", "position_ids" in enc and enc["position_ids"][0, n_pad].item() == 0)


if __name__ == "__main__":
    for repo in sys.argv[1:] or ["openai-community/gpt2"]:
        try:
            inspect(repo)
        except Exception as e:   # e.g. 403 on a gated repo the token's account hasn't been granted
            print(f"  failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
