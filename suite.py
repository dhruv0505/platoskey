"""Function suite for the Plato's Key layer-transfer experiment.

Conventions:
- Hidden states are [documents, positions, width].
- Logits are [documents, positions, vocab].
- R is [recipient_width, donor_width].
- Layer L means the hidden state that goes INTO block L (layer 0 is the
  embedding output). get_hidden_states, run_from_layer and even_layers all
  use this same numbering.
- "positions" and "targets" for scoring are lists with one 1D tensor per
  document, because each document has its own scored positions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- Normalized states ----------

class Normalize(nn.Module):
    """One model's average norm at each position and its mean: measured from states, or trained if no states are given."""

    def __init__(self, states=None, positions=None, width=None):
        """Raw states [documents, positions, width] -> measured, fixed norms and mean.
        No states -> norms [positions] and mean [width] are trainable parameters, starting at ones and zeros."""
        super().__init__()
        if states is not None:
            norms = states.norm(dim=-1).mean(dim=0)
            mean = (states / norms[:, None]).reshape(-1, states.shape[-1]).mean(dim=0)
            self.register_buffer("norms", norms)
            self.register_buffer("mean", mean)
        else:
            self.norms = nn.Parameter(torch.ones(positions))
            self.mean = nn.Parameter(torch.zeros(width))

    def normalize(self, states):
        """Raw states [documents, positions, width] -> divided by the norm at their position, then the mean subtracted."""
        return states / self.norms[:, None] - self.mean

    def unnormalize(self, states):
        """Normalized states [documents, positions, width] -> the mean added back, then multiplied by the norm at their position."""
        return (states + self.mean) * self.norms[:, None]


# ---------- SVD fit ----------

class SVDTransfer:
    """Fits a donor -> recipient map with an SVD, then maps new donor states with transfer.map(donor_states)."""

    def __init__(self, donor_states, recipient_states):
        """Raw paired donor [documents, positions, donor_width] and recipient [documents, positions, recipient_width] states."""
        self.donor = Normalize(donor_states)
        self.recipient = Normalize(recipient_states)
        self.svd_fit(self.donor.normalize(donor_states), self.recipient.normalize(recipient_states))

    def svd_fit(self, donor_states, recipient_states):
        """Paired, normalized (so already centered) donor and recipient states -> sets self.R and self.scale."""
        x = donor_states.reshape(-1, donor_states.shape[-1])
        y = recipient_states.reshape(-1, recipient_states.shape[-1])

        # Cross-covariance [recipient_width, donor_width] and its SVD.
        U, S, Vh = torch.linalg.svd(y.T @ x, full_matrices=False)
        self.R = U @ Vh

        # One global scale by least squares: minimize |y - scale * x R^T|^2.
        rotated = x @ self.R.T
        self.scale = (y * rotated).sum() / (rotated * rotated).sum()

    def apply_map(self, donor_states):
        """Normalized donor_states [documents, positions, donor_width] -> normalized [documents, positions, recipient_width]."""
        return self.scale * donor_states @ self.R.T

    def map(self, donor_states):
        """Raw donor_states [documents, positions, donor_width] -> [documents, positions, recipient_width] at the recipient's scale."""
        mapped = self.apply_map(self.donor.normalize(donor_states))
        return self.recipient.unnormalize(mapped)


# ---------- Trained rotation ----------

class TrainedTransfer(nn.Module):
    """A trainable donor -> recipient map. The donor Normalize is measured once and fixed; R and the recipient Normalize are trained."""

    def __init__(self, donor_states, recipient_dim):
        """Raw donor_states [documents, positions, donor_width] to measure the donor norms and mean once; recipient_dim is the recipient width."""
        super().__init__()
        positions = donor_states.shape[1]
        donor_dim = donor_states.shape[2]

        # Fixed (measured once on the donor, not trained).
        self.donor = Normalize(donor_states)

        # Trained: the rotation, and the recipient norms and mean (no recipient states given).
        self.W = nn.Parameter(torch.randn(recipient_dim, donor_dim))
        self.recipient = Normalize(positions=positions, width=recipient_dim)

    def rotation(self):
        """-> R [recipient_dim, donor_dim]: the SVD of W with the singular values dropped."""
        U, S, Vh = torch.linalg.svd(self.W, full_matrices=False)
        return U @ Vh

    def forward(self, donor_states):
        """Raw donor_states [documents, positions, donor_width] -> [documents, positions, recipient_width] at the recipient's scale."""
        x = self.donor.normalize(donor_states)    # divide by the donor norm at each position, subtract the donor mean
        y = x @ self.rotation().T                 # rotate into the recipient's space
        return self.recipient.unnormalize(y)      # add the recipient mean, multiply by the recipient norm at each position


# ---------- Running the recipient ----------

def get_blocks(model):
    """Hugging Face causal LM -> its list of transformer blocks."""
    if hasattr(model, "gpt_neox"):   # Pythia
        return model.gpt_neox.layers
    if hasattr(model, "transformer"):  # GPT-2 style
        return model.transformer.h
    return model.model.layers          # Llama, Qwen, Mistral, OLMo, ...


def run_from_layer(model, layer, states):
    """states [documents, positions, width] fed into block `layer` -> logits [documents, positions, vocab]."""
    # Swap whatever arrives at block `layer` for our states, then let the model finish.
    # (The earlier blocks still run on dummy tokens; their output is thrown away.)
    def replace_input(module, args):
        return (states,) + args[1:]

    hook = get_blocks(model)[layer].register_forward_pre_hook(replace_input)
    dummy_ids = torch.zeros(states.shape[0], states.shape[1], dtype=torch.long, device=states.device)
    logits = model(dummy_ids).logits
    hook.remove()
    return logits


# ---------- Teacher-forced divergence ----------

def kl_divergence(stitched_logits, native_logits):
    """stitched and native logits [documents, positions, vocab] -> [documents, positions], KL(native || stitched)."""
    native_log_probs = F.log_softmax(native_logits, dim=-1)
    stitched_log_probs = F.log_softmax(stitched_logits, dim=-1)
    return (native_log_probs.exp() * (native_log_probs - stitched_log_probs)).sum(dim=-1)


def cross_entropy(logits, targets):
    """logits [documents, positions, vocab], targets [documents, positions] (the true next tokens) -> [documents, positions]."""
    vocab = logits.shape[-1]
    losses = F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1), reduction="none")
    return losses.reshape(targets.shape)


# ---------- Every-position scoring ----------

def score_every_position(stitched_logits, native_logits):
    """stitched and native logits [documents, positions, vocab] -> one number, the mean KL over all positions."""
    return kl_divergence(stitched_logits, native_logits).mean().item()


# ---------- Word-end scoring ----------

def word_end_positions(token_ids, tokenizer):
    """token_ids [positions] for one document -> 1D tensor of positions where a word has just finished."""
    tokens = tokenizer.convert_ids_to_tokens(token_ids.tolist())
    ends = []
    for i in range(len(tokens) - 1):
        # "Ġ" (GPT-2 / Pythia style) and "▁" (SentencePiece style) mean a leading space.
        if tokens[i + 1].startswith(("Ġ", "▁", " ")):
            ends.append(i)
    return torch.tensor(ends, dtype=torch.long)


def next_word_targets(recipient_ids, recipient_word_ends):
    """recipient_ids [positions], recipient_word_ends [n] -> [n], the recipient's first token of the next word."""
    return recipient_ids[recipient_word_ends + 1]


def pick_positions(logits, positions):
    """logits [documents, positions, vocab], positions (list of 1D tensors, one per document) -> [total picked, vocab]."""
    picked = []
    for doc in range(len(positions)):
        picked.append(logits[doc, positions[doc]])
    return torch.cat(picked)


def mean_target_log_prob(logits, positions, targets):
    """logits [documents, positions, vocab], positions and targets (lists, one 1D tensor per document) -> one number."""
    log_probs = F.log_softmax(pick_positions(logits, positions), dim=-1)
    all_targets = torch.cat(targets)
    return log_probs[torch.arange(len(all_targets)), all_targets].mean().item()


def score_word_end(stitched_logits, native_logits, stitched_positions, native_positions, targets):
    """Logits [documents, positions, vocab] -> (stitched mean log prob of target, native recipient mean log prob of target)."""
    # Stitched logits sit at donor token positions, native logits at recipient token positions,
    # so each gets its own word-end positions. The k-th entry of each is the same word.
    stitched = mean_target_log_prob(stitched_logits, stitched_positions, targets)
    native = mean_target_log_prob(native_logits, native_positions, targets)
    return stitched, native


# ---------- Layer pairs ----------

def even_layers(params_per_layer, count=10):
    """params_per_layer (list of parameter counts, one per block, no embedding) -> list of `count` layer indices."""
    num_layers = len(params_per_layer)
    if num_layers <= count:
        return list(range(num_layers))

    params = torch.tensor(params_per_layer, dtype=torch.float)
    # Parameters already passed through before entering each layer (layer 0 -> 0).
    params_before = torch.cumsum(params, dim=0) - params
    total = params.sum()

    chosen = []
    for k in range(count):
        target = total * k / count
        chosen.append(int((params_before - target).abs().argmin()))
    return chosen


def even_pairs(donor_params, recipient_params):
    """Per-block parameter counts for donor and recipient -> list of (donor_layer, recipient_layer), the even pairs."""
    pairs = []
    for d in even_layers(donor_params):
        for r in even_layers(recipient_params):
            pairs.append((d, r))
    return pairs


def full_grid(donor_layers, recipient_layers):
    """Number of donor layers and recipient layers -> every (donor_layer, recipient_layer) pair."""
    pairs = []
    for d in range(donor_layers):
        for r in range(recipient_layers):
            pairs.append((d, r))
    return pairs


# ---------- Tokens-seen matching ----------

def match_checkpoints(tokens_a, tokens_b):
    """Two dicts {checkpoint name: tokens seen} -> list of (name_a, name_b) with name_b closest in tokens seen."""
    matches = []
    for name_a in tokens_a:
        best_name = None
        best_gap = None
        for name_b in tokens_b:
            gap = abs(tokens_b[name_b] - tokens_a[name_a])
            if best_gap is None or gap < best_gap:
                best_name = name_b
                best_gap = gap
        matches.append((name_a, best_name))
    return matches


# ---------- Stored states ----------

def get_hidden_states(model, token_ids):
    """token_ids [documents, positions] -> list with one [documents, positions, width] tensor per layer (the input to each block)."""
    with torch.no_grad():
        outputs = model(token_ids, output_hidden_states=True)
    # Hugging Face gives num_layers + 1 states; the last one is the final output
    # (often after the final norm), which is not the input to any block, so drop it.
    return list(outputs.hidden_states[:-1])
