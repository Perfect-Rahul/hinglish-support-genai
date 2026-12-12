"""Tests for scratch.sdpa against torch's reference implementation.

Run from section_b/:  python -m pytest tests/test_scratch.py -q
"""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scratch import sdpa  # noqa: E402

GEN = torch.Generator().manual_seed(6173)


def rand(*shape, dtype=torch.float64):
    return torch.randn(*shape, generator=GEN, dtype=dtype)


def reference(q, k, v, causal=False, key_padding_mask=None):
    """torch SDPA with our mask convention (True = ignore) translated to its
    convention (True = may attend)."""
    seq_q, seq_k = q.size(-2), k.size(-2)
    allowed = torch.ones(seq_q, seq_k, dtype=torch.bool)
    if causal:
        allowed = torch.tril(allowed)
    allowed = allowed[None, None]
    if key_padding_mask is not None:
        allowed = allowed & ~key_padding_mask[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


def random_padding(batch, seq_k, keep_first=True):
    """Random right/left padding; keeps key 0 unpadded so causal rows are never empty."""
    mask = torch.rand(batch, seq_k, generator=GEN) < 0.4
    if keep_first:
        mask[:, 0] = False
    return mask


SHAPES = [(1, 1, 1, 4), (2, 3, 5, 8), (3, 4, 7, 16), (2, 2, 13, 32), (1, 8, 9, 64), (4, 2, 3, 128)]


@pytest.mark.parametrize("shape", SHAPES)
def test_plain_matches_reference(shape):
    q, k, v = rand(*shape), rand(*shape), rand(*shape)
    torch.testing.assert_close(sdpa(q, k, v), reference(q, k, v))


@pytest.mark.parametrize("shape", SHAPES)
def test_causal_matches_reference(shape):
    q, k, v = rand(*shape), rand(*shape), rand(*shape)
    torch.testing.assert_close(sdpa(q, k, v, causal=True), reference(q, k, v, causal=True))


@pytest.mark.parametrize("shape", SHAPES)
def test_padding_matches_reference(shape):
    b, h, s, d = shape
    q, k, v = rand(*shape), rand(*shape), rand(*shape)
    mask = random_padding(b, s)
    torch.testing.assert_close(sdpa(q, k, v, key_padding_mask=mask),
                               reference(q, k, v, key_padding_mask=mask))


@pytest.mark.parametrize("shape", SHAPES)
def test_causal_plus_padding_matches_reference(shape):
    b, h, s, d = shape
    q, k, v = rand(*shape), rand(*shape), rand(*shape)
    mask = random_padding(b, s)
    out = sdpa(q, k, v, causal=True, key_padding_mask=mask)
    torch.testing.assert_close(out, reference(q, k, v, causal=True, key_padding_mask=mask))


@pytest.mark.parametrize("seq_q,seq_k", [(1, 9), (4, 11), (10, 3), (6, 6)])
def test_cross_attention_different_lengths(seq_q, seq_k):
    q = rand(2, 3, seq_q, 16)
    k, v = rand(2, 3, seq_k, 16), rand(2, 3, seq_k, 16)
    mask = random_padding(2, seq_k)
    torch.testing.assert_close(sdpa(q, k, v, key_padding_mask=mask),
                               reference(q, k, v, key_padding_mask=mask))
    assert sdpa(q, k, v).shape == (2, 3, seq_q, 16)


def test_value_dim_can_differ_from_query_dim():
    q, k, v = rand(2, 2, 5, 8), rand(2, 2, 5, 8), rand(2, 2, 5, 3)
    torch.testing.assert_close(sdpa(q, k, v, causal=True), reference(q, k, v, causal=True))


def test_against_manual_formula():
    q, k, v = rand(1, 1, 3, 4), rand(1, 1, 3, 4), rand(1, 1, 3, 4)
    w = torch.softmax(q[0, 0] @ k[0, 0].T / math.sqrt(4), dim=-1)
    torch.testing.assert_close(sdpa(q, k, v)[0, 0], w @ v[0, 0])


def test_causal_first_query_copies_first_value():
    q, k, v = rand(2, 2, 6, 8), rand(2, 2, 6, 8), rand(2, 2, 6, 8)
    out = sdpa(q, k, v, causal=True)
    torch.testing.assert_close(out[:, :, 0], v[:, :, 0])


def test_causal_ignores_future_keys():
    q, k, v = rand(1, 2, 6, 8), rand(1, 2, 6, 8), rand(1, 2, 6, 8)
    out1 = sdpa(q, k, v, causal=True)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 4:] += 100.0
    v2[:, :, 4:] -= 50.0
    out2 = sdpa(q, k2, v2, causal=True)
    torch.testing.assert_close(out1[:, :, :4], out2[:, :, :4])


def test_padded_keys_have_no_effect():
    q, k, v = rand(2, 2, 4, 8), rand(2, 2, 6, 8), rand(2, 2, 6, 8)
    mask = torch.tensor([[False, False, False, True, True, True],
                         [False, False, False, False, False, True]])
    out = sdpa(q, k, v, key_padding_mask=mask)
    k2, v2 = k.clone(), v.clone()
    k2[0, :, 3:] = 1e4
    v2[0, :, 3:] = -1e4
    k2[1, :, 5:] = rand(2, 1, 8)
    torch.testing.assert_close(out, sdpa(q, k2, v2, key_padding_mask=mask))
    # Same as just dropping the padded keys
    torch.testing.assert_close(out[0:1], sdpa(q[0:1], k[0:1, :, :3], v[0:1, :, :3]))


def test_fully_masked_rows_are_zero_not_nan():
    q, k, v = rand(2, 2, 4, 8), rand(2, 2, 4, 8), rand(2, 2, 4, 8)
    mask = torch.tensor([[True, True, True, True], [True, False, False, False]])
    out = sdpa(q, k, v, key_padding_mask=mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    # batch 1 + causal: query 0 only sees key 0, which is padding -> zero row
    out_c = sdpa(q, k, v, causal=True, key_padding_mask=mask)
    assert torch.isfinite(out_c).all()
    assert torch.equal(out_c[1, :, 0], torch.zeros_like(out_c[1, :, 0]))
    torch.testing.assert_close(out_c[1, :, 1:], reference(q, k, v, True, mask)[1, :, 1:])


def test_fully_masked_rows_have_finite_gradients():
    q, k, v = (rand(1, 2, 3, 4).requires_grad_() for _ in range(3))
    mask = torch.tensor([[True, True, True]])
    sdpa(q, k, v, key_padding_mask=mask).sum().backward()
    for t in (q, k, v):
        assert torch.isfinite(t.grad).all()


def test_gradients_match_reference():
    shape = (2, 3, 5, 8)
    mask = random_padding(2, 5)
    leaves = [rand(*shape).requires_grad_() for _ in range(3)]
    ref_leaves = [t.detach().clone().requires_grad_() for t in leaves]
    upstream = rand(*shape)
    (sdpa(*leaves, causal=True, key_padding_mask=mask) * upstream).sum().backward()
    (reference(*ref_leaves, causal=True, key_padding_mask=mask) * upstream).sum().backward()
    for mine, ref in zip(leaves, ref_leaves):
        assert mine.grad is not None and mine.grad.abs().sum() > 0
        torch.testing.assert_close(mine.grad, ref.grad)


def test_gradcheck():
    q, k, v = (rand(1, 2, 4, 3).requires_grad_() for _ in range(3))
    mask = torch.tensor([[False, False, True, False]])
    assert torch.autograd.gradcheck(lambda a, b, c: sdpa(a, b, c, True, mask), (q, k, v))


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-3), (torch.bfloat16, 2e-2)])
def test_lower_precision(dtype, tol):
    shape = (2, 2, 6, 16)
    q, k, v = (rand(*shape, dtype=torch.float32) for _ in range(3))
    mask = random_padding(2, 6)
    ours = sdpa(q.to(dtype), k.to(dtype), v.to(dtype), causal=True, key_padding_mask=mask)
    assert ours.dtype == dtype and torch.isfinite(ours).all()
    ref = reference(q, k, v, causal=True, key_padding_mask=mask)
    torch.testing.assert_close(ours.float(), ref, atol=tol * 10, rtol=tol * 10)


def test_int_mask_is_accepted_as_bool():
    q, k, v = rand(1, 1, 3, 4), rand(1, 1, 3, 4), rand(1, 1, 3, 4)
    bool_mask = torch.tensor([[False, True, False]])
    torch.testing.assert_close(sdpa(q, k, v, key_padding_mask=bool_mask.long()),
                               sdpa(q, k, v, key_padding_mask=bool_mask))


def test_scratch_file_is_at_most_50_lines():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scratch.py")
    with open(path, encoding="utf-8") as fh:
        assert len(fh.read().splitlines()) <= 50
