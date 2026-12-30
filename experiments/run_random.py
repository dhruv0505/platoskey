"""Random-rotation control for the matched-pairs ladder: same model pairs, layer matches, fit and test
documents as run_matched.py, but each SVD rotation is swapped for a random orthogonal matrix. The
SVD fit's normalization and global scale are kept, so only the rotation changes.

Run with: SEEDS=0 python experiments/run_random.py pythia-70m:pythia-160m pythia-70m:pythia-410m ...

SEEDS is a comma-separated list of seeds (default 0). Each seed writes
results/random_<donor>_<recipient>_seed<k>.json, and seeds whose file already exists are skipped,
so more seeds can be added later. A seed's rotation for a layer pair depends only on the seed, the
model names and the two layers, so a rerun gives the same matrix. All seeds of one model pair share
one donor pass over the test documents.
"""

import json
import os
import sys
import time
import zlib
from pathlib import Path

import torch

import run_matched as rm
from layer_matching import layer_params
from transformers import AutoTokenizer

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]


@torch.no_grad()
def score_maps(donor, recipient, tokens, lengths, maps):
    """Maps keyed by (seed, donor_layer, recipient_layer) -> {key: one stitched loss per test document}.
    Same as run_matched.score_maps, with the seed in the key."""
    loss = {key: [] for key in maps}
    batches = list(zip(tokens.split(rm.BATCH), lengths.split(rm.BATCH)))
    start = time.time()
    for step, (ids, n) in enumerate(batches):
        ids, n = ids.to(rm.DEVICE), n.to(rm.DEVICE)
        states = rm.get_hidden_states(donor, ids)
        for (s, d, r), transfer in maps.items():
            loss[s, d, r] += rm.document_loss(rm.tail_logits(recipient, r, transfer.map(states[d].float())), ids, n)
        if step % 10 == 0 or step == len(batches) - 1:
            print(f"  scored batch {step + 1}/{len(batches)} ({time.time() - start:.0f}s)", flush=True)
    return loss


def random_rotation(rows, columns, seed, key):
    """Shape and a seed plus a text key -> float32 [rows, columns] matrix with orthonormal rows or columns,
    drawn uniformly (Haar), the same shape as SVDTransfer.R."""
    generator = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(key.encode()))
    tall = max(rows, columns), min(rows, columns)
    q, r = torch.linalg.qr(torch.randn(*tall, generator=generator, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))[None, :]  # sign fix so the draw is uniform
    return (q if rows >= columns else q.T).float()


if __name__ == "__main__":
    jobs = [arg.split(":") for arg in sys.argv[1:]]
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    fit_tokens, _ = rm.load_tokens("train", tokenizer, rm.FIT_DOCS)
    score_tokens, score_lengths = rm.load_tokens("test", tokenizer, rm.SCORE_DOCS, keep_short=True)
    models = {}

    for job, (donor_name, recipient_name) in enumerate(jobs):
        outs = {s: rm.ROOT / "results" / f"random_{donor_name}_{recipient_name}_seed{s}.json" for s in SEEDS}
        seeds = [s for s in SEEDS if not outs[s].exists()]
        if not seeds:
            print("all seeds exist, skipping", donor_name, recipient_name, flush=True)
            continue
        for name in list(models):
            if name not in (donor_name, recipient_name):
                del models[name]
        if rm.DEVICE == "cuda":
            torch.cuda.empty_cache()
        for name in (donor_name, recipient_name):
            if name not in models:
                models[name] = rm.load_model(name)
        donor, recipient = models[donor_name], models[recipient_name]

        start = time.time()
        pairs = rm.matched(donor, recipient)
        print(f"[{job + 1}/{len(jobs)}] {donor_name} -> {recipient_name}: {len(pairs)} pairs, seeds {seeds}", flush=True)
        fitted = rm.fit_maps(donor, recipient, fit_tokens, pairs)
        maps, scales = {}, {}
        for (d, r), transfer in fitted.items():
            scales[d, r] = transfer.scale.item()
            for s in seeds:
                control = rm.SVDTransfer.__new__(rm.SVDTransfer)
                control.donor, control.recipient, control.scale = transfer.donor, transfer.recipient, transfer.scale
                control.R = random_rotation(*transfer.R.shape, s, f"{donor_name}:{recipient_name}:{d}:{r}").to(transfer.R.device)
                maps[s, d, r] = control
        print(f"  fitted in {time.time() - start:.0f}s", flush=True)
        loss = score_maps(donor, recipient, score_tokens, score_lengths, maps)

        for s in seeds:
            rows = [{"donor_layer": d, "recipient_layer": r, "svd_scale": scales[d, r], **rm.summarize("loss", loss[s, d, r])} for d, r in pairs]
            settings = {"donor": donor_name, "recipient": recipient_name, "seed": s, "control": "random rotation, SVD normalization and scale",
                        "length": score_tokens.shape[1], "fit_docs": len(fit_tokens), "score_docs": len(score_tokens),
                        "donor_dtype": str(donor.dtype), "recipient_dtype": str(recipient.dtype),
                        "donor_layers": len(layer_params(donor)), "recipient_layers": len(layer_params(recipient)),
                        "device": rm.DEVICE, "seconds": round(time.time() - start)}
            outs[s].parent.mkdir(exist_ok=True)
            outs[s].write_text(json.dumps({**settings, "pairs": rows}) + "\n")
            print("  saved", outs[s], flush=True)
