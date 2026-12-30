"""SVD branch: fit a donor -> recipient rotation for each layer pair, stitch, and score every position.

Run with: uv run experiments/run_svd.py EleutherAI/pythia-70m EleutherAI/pythia-160m

Both models must share a tokenizer. Fits on the train split, scores on the test split,
and writes results/svd_<donor>_<recipient>.json.
"""

import json
import sys
from pathlib import Path
from statistics import mean, median

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from layer_matching import layer_params
from suite import SVDTransfer, cross_entropy, even_pairs, get_hidden_states, kl_divergence, run_from_layer

ROOT = Path(__file__).parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
LENGTH = 512       # tokens per document
FIT_DOCS = 500     # train documents used to fit R
SCORE_DOCS = 200   # test documents used to score it
BATCH = 4


def load_model(name):
    """Hugging Face name -> frozen model in float32."""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    return model.to(DEVICE).eval().requires_grad_(False)


def load_tokens(split, tokenizer, count):
    """Split name -> token ids [count, LENGTH]: the first LENGTH tokens of the first `count` long enough documents."""
    rows = []
    with open(ROOT / "data" / "pile10k" / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            ids = tokenizer(json.loads(line)["text"], truncation=True, max_length=LENGTH)["input_ids"]
            if len(ids) == LENGTH:
                rows.append(ids)
            if len(rows) == count:
                break
    return torch.tensor(rows)


def layer_states(model, tokens, layers):
    """tokens [documents, positions] -> {layer: states [documents, positions, width]} for the given layers."""
    batches = {layer: [] for layer in layers}
    for ids in tokens.split(BATCH):
        states = get_hidden_states(model, ids.to(DEVICE))
        for layer in layers:
            batches[layer].append(states[layer])
    return {layer: torch.cat(batches[layer]) for layer in layers}


def fit_maps(donor, recipient, tokens, pairs):
    """Frozen models, fit tokens and layer pairs -> {(donor_layer, recipient_layer): fitted SVDTransfer}."""
    donor_states = layer_states(donor, tokens, sorted({d for d, r in pairs}))
    maps = {}
    # One recipient layer at a time, so its states never all sit in memory together.
    for layer in sorted({r for d, r in pairs}):
        recipient_states = layer_states(recipient, tokens, [layer])[layer]
        for d, r in pairs:
            if r == layer:
                maps[d, r] = SVDTransfer(donor_states[d], recipient_states)
    return maps


def document_kl(logits, native_logits):
    """stitched and native logits [documents, positions, vocab] -> list with the mean KL of each document."""
    return kl_divergence(logits, native_logits).mean(dim=1).tolist()


def document_loss(logits, ids):
    """logits [documents, positions, vocab] and their token ids -> list with each document's mean loss on the true next token."""
    return cross_entropy(logits[:, :-1], ids[:, 1:]).mean(dim=1).tolist()


def summarize(name, values):
    """One value per document -> its mean, its median, and the values. A few extreme documents can dominate the mean."""
    return {name: mean(values), f"median_{name}": median(values), f"document_{name}": [round(v, 4) for v in values]}


@torch.no_grad()
def score_maps(donor, recipient, tokens, maps):
    """Frozen models, score tokens and fitted maps -> (native losses, one result per layer pair).

    "no_donor_kl" is the floor to compare against: the recipient gets only its own average state,
    with nothing from the donor.
    """
    donor_loss, recipient_loss = [], []
    kl = {pair: [] for pair in maps}
    loss = {pair: [] for pair in maps}
    no_donor = {r: [] for d, r in maps}
    first_map = {r: transfer for (d, r), transfer in maps.items()}

    for ids in tokens.split(BATCH):
        ids = ids.to(DEVICE)
        donor_states = get_hidden_states(donor, ids)
        native_logits = recipient(ids).logits
        donor_loss += document_loss(donor(ids).logits, ids)
        recipient_loss += document_loss(native_logits, ids)

        for (d, r), transfer in maps.items():
            logits = run_from_layer(recipient, r, transfer.map(donor_states[d]))
            kl[d, r] += document_kl(logits, native_logits)
            loss[d, r] += document_loss(logits, ids)

        for r, transfer in first_map.items():
            average = transfer.recipient.unnormalize(torch.zeros(*ids.shape, len(transfer.recipient.mean), device=DEVICE))
            no_donor[r] += document_kl(run_from_layer(recipient, r, average), native_logits)

    native = {**summarize("donor_loss", donor_loss), **summarize("recipient_loss", recipient_loss)}
    rows = []
    for d, r in maps:
        scores = {**summarize("kl", kl[d, r]), **summarize("loss", loss[d, r]), **summarize("no_donor_kl", no_donor[r])}
        rows.append({"donor_layer": d, "recipient_layer": r, **scores})
    return native, rows


if __name__ == "__main__":
    donor_name, recipient_name = sys.argv[1:]
    tokenizer = AutoTokenizer.from_pretrained(recipient_name)
    donor, recipient = load_model(donor_name), load_model(recipient_name)

    pairs = even_pairs(layer_params(donor), layer_params(recipient))
    maps = fit_maps(donor, recipient, load_tokens("train", tokenizer, FIT_DOCS), pairs)
    native, rows = score_maps(donor, recipient, load_tokens("test", tokenizer, SCORE_DOCS), maps)

    out = ROOT / "results" / f"svd_{donor_name.split('/')[-1]}_{recipient_name.split('/')[-1]}.json"
    out.parent.mkdir(exist_ok=True)
    settings = {"donor": donor_name, "recipient": recipient_name, "length": LENGTH, "fit_docs": FIT_DOCS, "score_docs": SCORE_DOCS}
    out.write_text(json.dumps({**settings, **native, "pairs": rows}) + "\n")
    print("saved", out)
