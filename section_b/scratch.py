"""Masked scaled dot-product attention, written from scratch in plain PyTorch."""
import math

import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """softmax(q @ k^T / sqrt(head_dim) + mask) @ v

    q: (batch, heads, seq_q, head_dim); k, v: (batch, heads, seq_k, head_dim)
    causal: query i may only look at keys 0..i (seq_q == seq_k assumed).
    key_padding_mask: bool (batch, seq_k), True marks a padding key to ignore.
    Returns (batch, heads, seq_q, head_dim). A query row whose keys are all
    masked returns zeros instead of NaN.
    """
    seq_q, seq_k = q.size(-2), k.size(-2)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))

    # blocked[b, h, i, j] is True when query i must not attend to key j
    blocked = torch.zeros(seq_q, seq_k, dtype=torch.bool, device=q.device)
    if causal:
        blocked = torch.ones_like(blocked).triu(diagonal=1)
    blocked = blocked[None, None]  # broadcast over batch and heads
    if key_padding_mask is not None:
        pad = key_padding_mask.to(device=q.device, dtype=torch.bool)
        blocked = blocked | pad[:, None, None, :]

    # A finite fill value (not -inf) keeps softmax NaN-free even when a whole
    # row is blocked; such rows are zeroed out explicitly below.
    scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    weights = weights.masked_fill(blocked.all(dim=-1, keepdim=True), 0.0)
    return torch.matmul(weights, v)
