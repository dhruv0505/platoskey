"""Matched-pairs ladder: for each donor -> recipient model pair, fit an SVD map from every donor layer
to its parameter-matched recipient layer, stitch, and score cross-entropy on the whole test split.

Run with: python experiments/run_matched.py pythia-70m:pythia-160m pythia-70m:pythia-410m ...

Models under 1B parameters load in float32 and larger ones in float16 (bfloat16 badly hurts the
small Pythia models). Maps are fit and applied in float32. Stitched runs skip the recipient's
earlier blocks. Writes results/matched_<donor>_<recipient>.json per model pair and skips pairs
whose file already exists. FIT_DOCS, SCORE_DOCS, BATCH and FIT_GB (memory for fit states) can be
set with environment variables of the same name.
"""

import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, median

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from layer_matching import layer_params, match_layer
from suite import SVDTransfer, cross_entropy, get_hidden_states

ROOT = Path(__file__).parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SMALL = {"pythia-70m", "pythia-160m", "pythia-410m"}  # run in float32
FIT_DOCS = int(os.environ.get("FIT_DOCS", 500))
SCORE_DOCS = int(os.environ.get("SCORE_DOCS", 1000))
BATCH = int(os.environ.get("BATCH", 8))
FIT_GB = float(os.environ.get("FIT_GB", 24))


LENGTH = 512  # tokens per document


def load_tokens(split, tokenizer, count, keep_short=False):
    """Split name -> (token ids [documents, LENGTH], lengths [documents]) for the first `count` documents.

    Documents are cut to LENGTH tokens. Shorter ones are skipped, or with keep_short they are
    right-padded to LENGTH. The models are causal, so padding never changes the real positions,
    and scoring only counts positions inside each document's length.
    """
    rows, lengths = [], []
    with open(ROOT / "data" / "pile10k" / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            ids = tokenizer(json.loads(line)["text"], truncation=True, max_length=LENGTH)["input_ids"]
            if len(ids) == LENGTH or (keep_short and len(ids) >= 2):
                lengths.append(len(ids))
                rows.append(ids + [tokenizer.eos_token_id] * (LENGTH - len(ids)))
            if len(rows) == count:
                break
    return torch.tensor(rows), torch.tensor(lengths)


def masked_mean(values, lengths):
    """values [documents, positions], lengths [documents] -> list with each document's mean over its first `length` positions."""
    mask = (torch.arange(values.shape[1], device=values.device)[None, :] < lengths[:, None]).to(values.dtype)
    return ((values * mask).sum(dim=1) / mask.sum(dim=1)).tolist()


def document_loss(logits, ids, lengths):
    """logits [documents, positions, vocab] and their token ids -> list with each document's mean loss on the true next token."""
    return masked_mean(cross_entropy(logits[:, :-1], ids[:, 1:]), lengths - 1)


def summarize(name, values):
    """One value per document -> its mean, its median, and the values."""
    return {name: mean(values), f"median_{name}": median(values), f"document_{name}": [round(v, 4) for v in values]}


def load_model(name):
    """Pythia name (e.g. pythia-70m) -> frozen model on DEVICE: float32 if small, else float16."""
    dtype = torch.float32 if name in SMALL or DEVICE == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(f"EleutherAI/{name}", dtype=dtype)
    return model.to(DEVICE).eval().requires_grad_(False)


def tail_logits(model, layer, states):
    """states [documents, positions, width] fed into block `layer` -> float32 logits.
    Only blocks layer.. run: the block list is cut for the call and the states go in as embeddings."""
    blocks = model.gpt_neox.layers
    model.gpt_neox.layers = blocks[layer:]
    try:
        return model(inputs_embeds=states.to(model.dtype), use_cache=False).logits.float()
    finally:
        model.gpt_neox.layers = blocks


def matched(donor, recipient):
    """Models -> list of (donor_layer, recipient_layer), one per donor layer that has a matched recipient layer."""
    d_params, r_params = layer_params(donor), layer_params(recipient)
    pairs = [(d, match_layer(d_params, r_params, d)) for d in range(len(d_params))]
    return [(d, r) for d, r in pairs if r is not None]


def layer_states(model, tokens, layers):
    """tokens -> {layer: float32 states on the CPU} for the given layers."""
    out = {layer: [] for layer in layers}
    for ids in tokens.split(BATCH):
        states = get_hidden_states(model, ids.to(DEVICE))
        for layer in layers:
            out[layer].append(states[layer].float().cpu())
    return {layer: torch.cat(parts) for layer, parts in out.items()}


def fit_maps(donor, recipient, tokens, pairs):
    """Fit one SVDTransfer per pair, a few layers at a time so the fit states fit in FIT_GB."""
    width = donor.config.hidden_size + recipient.config.hidden_size
    group = max(1, int(FIT_GB * 1e9 // (len(tokens) * tokens.shape[1] * width * 4)))
    maps = {}
    for i in range(0, len(pairs), group):
        chunk = pairs[i:i + group]
        d_states = layer_states(donor, tokens, sorted({d for d, r in chunk}))
        r_states = layer_states(recipient, tokens, sorted({r for d, r in chunk}))
        for d, r in chunk:
            maps[d, r] = SVDTransfer(d_states[d].to(DEVICE), r_states[r].to(DEVICE))
        del d_states, r_states
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return maps


@torch.no_grad()
def native_loss(model, tokens, lengths):
    """Model run on its own -> one mean loss per test document."""
    losses = []
    for ids, n in zip(tokens.split(BATCH), lengths.split(BATCH)):
        ids, n = ids.to(DEVICE), n.to(DEVICE)
        losses += document_loss(model(ids, use_cache=False).logits.float(), ids, n)
    return losses


@torch.no_grad()
def score_maps(donor, recipient, tokens, lengths, maps):
    """Fitted maps -> {pair: one stitched loss per test document}."""
    loss = {pair: [] for pair in maps}
    batches = list(zip(tokens.split(BATCH), lengths.split(BATCH)))
    start = time.time()
    for step, (ids, n) in enumerate(batches):
        ids, n = ids.to(DEVICE), n.to(DEVICE)
        states = get_hidden_states(donor, ids)
        for (d, r), transfer in maps.items():
            loss[d, r] += document_loss(tail_logits(recipient, r, transfer.map(states[d].float())), ids, n)
        if step % 10 == 0 or step == len(batches) - 1:
            print(f"  scored batch {step + 1}/{len(batches)} ({time.time() - start:.0f}s)", flush=True)
    return loss


if __name__ == "__main__":
    jobs = [arg.split(":") for arg in sys.argv[1:]]
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    fit_tokens, _ = load_tokens("train", tokenizer, FIT_DOCS)
    score_tokens, score_lengths = load_tokens("test", tokenizer, SCORE_DOCS, keep_short=True)
    models, natives = {}, {}

    for job, (donor_name, recipient_name) in enumerate(jobs):
        out = ROOT / "results" / f"matched_{donor_name}_{recipient_name}.json"
        if out.exists():
            print("exists, skipping", out, flush=True)
            continue
        # Keep only the two models this pair needs; later pairs usually share the recipient.
        for name in list(models):
            if name not in (donor_name, recipient_name):
                del models[name]
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        for name in (donor_name, recipient_name):
            if name not in models:
                models[name] = load_model(name)
            if name not in natives:
                natives[name] = native_loss(models[name], score_tokens, score_lengths)
        donor, recipient = models[donor_name], models[recipient_name]

        start = time.time()
        pairs = matched(donor, recipient)
        print(f"[{job + 1}/{len(jobs)}] {donor_name} -> {recipient_name}: {len(pairs)} pairs", flush=True)
        maps = fit_maps(donor, recipient, fit_tokens, pairs)
        print(f"  fitted in {time.time() - start:.0f}s", flush=True)
        loss = score_maps(donor, recipient, score_tokens, score_lengths, maps)

        rows = [{"donor_layer": d, "recipient_layer": r, **summarize("loss", loss[d, r])} for d, r in pairs]
        settings = {"donor": donor_name, "recipient": recipient_name, "length": score_tokens.shape[1],
                    "fit_docs": len(fit_tokens), "score_docs": len(score_tokens), "donor_dtype": str(donor.dtype), "recipient_dtype": str(recipient.dtype),
                    "donor_block_params": layer_params(donor)[0], "recipient_block_params": layer_params(recipient)[0],
                    "donor_layers": len(layer_params(donor)), "recipient_layers": len(layer_params(recipient)),
                    "document_length": score_lengths.tolist(), "device": DEVICE, "seconds": round(time.time() - start)}
        native = {**summarize("donor_loss", natives[donor_name]), **summarize("recipient_loss", natives[recipient_name])}
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({**settings, **native, "pairs": rows}) + "\n")
        print("  saved", out, f"({time.time() - start:.0f}s)", flush=True)
