"""Pick donor layers and match each one to a recipient layer by non-embedding parameters.

Layer L means the hidden state that goes INTO block L, as in suite.py,
so "parameters before layer L" is the sum over blocks 0 .. L-1 (layer 0 -> 0).
"""

from suite import get_blocks, even_layers


def layer_params(model):
    """Hugging Face causal LM -> list with the number of parameters in each block (no embedding, no final norm or head)."""
    counts = []
    for block in get_blocks(model):
        counts.append(sum(p.numel() for p in block.parameters()))
    return counts


def params_before(params_per_layer):
    """Parameters in each block -> list where entry L is the total parameters in blocks before layer L."""
    before = []
    total = 0
    for count in params_per_layer:
        before.append(total)
        total += count
    return before


def match_layer(donor_params, recipient_params, donor_layer):
    """Per-block parameter counts and a donor layer -> the lowest recipient layer with at least as many
    parameters before it as the donor layer has. None if no recipient layer has that many."""
    donor_count = params_before(donor_params)[donor_layer]
    recipient_before = params_before(recipient_params)
    for layer in range(len(recipient_before)):
        if recipient_before[layer] >= donor_count:
            return layer
    return None


def matched_pairs(donor_params, recipient_params, count=100):
    """Per-block parameter counts -> list of (donor_layer, recipient_layer) for min(count, donor layers)
    evenly spaced donor layers. Donor layers with no matching recipient layer are left out."""
    pairs = []
    for donor_layer in even_layers(donor_params, count):
        recipient_layer = match_layer(donor_params, recipient_params, donor_layer)
        if recipient_layer is not None:
            pairs.append((donor_layer, recipient_layer))
    return pairs
