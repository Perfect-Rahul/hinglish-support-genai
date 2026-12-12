# Section B - answers

Model in the questions: hidden size 2048, 28 layers, 16 query heads, 8 KV heads, head size 128,
MLP (intermediate) size 6,144, LoRA r = 16, alpha = 32 on q, k, v, o, gate, up, down, no biases.
(This is exactly the shape of Qwen3-1.7B, the model fine-tuned in this section.)

## Q1. Trainable LoRA parameters per layer and in total

LoRA replaces a frozen linear map `W` (shape `d_out x d_in`) with `W + (alpha/r) * B A`, where
`A` is `r x d_in` and `B` is `d_out x r`. Without biases the adapter adds

    params = r * d_in + d_out * r = r * (d_in + d_out)

Shapes per projection (query width = 16 heads x 128 = 2048, KV width = 8 heads x 128 = 1024):

| projection | d_in | d_out | r * (d_in + d_out) |
|---|---|---|---|
| q_proj | 2048 | 2048 | 16 x 4096 = **65,536** |
| k_proj | 2048 | 1024 | 16 x 3072 = **49,152** |
| v_proj | 2048 | 1024 | 16 x 3072 = **49,152** |
| o_proj | 2048 | 2048 | 16 x 4096 = **65,536** |
| gate_proj | 2048 | 6144 | 16 x 8192 = **131,072** |
| up_proj | 2048 | 6144 | 16 x 8192 = **131,072** |
| down_proj | 6144 | 2048 | 16 x 8192 = **131,072** |

Per layer:

    attention: 65,536 + 49,152 + 49,152 + 65,536 = 229,376
    MLP:       3 x 131,072                        = 393,216
    total:     229,376 + 393,216                  = 622,592

All 28 layers:

    622,592 x 28 = 17,432,576 trainable parameters (about 17.4 M)

That is roughly 1% of a 1.7 B-parameter model, and about 70 MB if the adapter is stored in fp32
(17.4 M x 4 bytes).

Cross-check: `tests/test_lora_param_count.py` builds this architecture on the `meta` device (no
weights), wraps it with the same `LoraConfig` as `train_lora.py`, and peft counts exactly
17,432,576 trainable parameters. `train_lora.py` prints the same count at the start of training.

## Q2. LoRA scaling: alpha / r, and rsLoRA alpha / sqrt(r)

The update is multiplied by a scaling factor before it is added to the frozen weight:
`h = W x + s * B A x`.

- Standard LoRA: `s = alpha / r = 32 / 16 = 2.0`
- rsLoRA (rank-stabilised): `s = alpha / sqrt(r) = 32 / sqrt(16) = 32 / 4 = 8.0`

Why the two differ: with `alpha / r`, the factor shrinks as 1/r, so at large ranks the update
becomes tiny and the extra rank learns slowly. rsLoRA argues that `1/sqrt(r)` keeps the size of
the adapter's output (and its gradients) roughly constant as r changes. At r = 16 the rsLoRA factor
is 4x larger than standard LoRA (8 vs 2), so switching to rsLoRA with the same alpha behaves like a
higher adapter learning rate; you would usually lower alpha or the learning rate to compensate.
This project uses standard LoRA (`use_rslora=False`), so the effective factor is 2.0.

## Q3. Why divide by sqrt(d_k); std of q . k at head size 128

Take `q . k = sum_{i=1..d_k} q_i k_i` with all entries independent, mean 0, variance 1.

- Each term: `E[q_i k_i] = E[q_i] E[k_i] = 0` and
  `Var(q_i k_i) = E[q_i^2] E[k_i^2] - 0 = 1 * 1 = 1`.
- The sum of `d_k` independent terms: `Var(q . k) = d_k`, so `std(q . k) = sqrt(d_k)`.
- For `d_k = 128`: `std = sqrt(128) = 8 * sqrt(2) ~= 11.31`.

Why that matters: softmax depends on the differences between logits. With logits of std ~11.3,
a typical gap of one standard deviation between two keys already gives a weight ratio of
`e^11.3 ~= 80,000 : 1`. The attention becomes almost one-hot, and the softmax gradient
(`p_i (1 - p_i)` terms) is close to zero for every key except the winner, so training stalls and
becomes unstable. Dividing by `sqrt(d_k)` brings the logits back to variance 1
(`Var(q . k / sqrt(d_k)) = d_k / d_k = 1`), so a one-std gap becomes `e^1 ~= 2.7 : 1`. The
attention stays soft at initialisation and gradients flow to all keys. `scratch.py` applies the
same `1/sqrt(head_dim)` scale.

## Q4. Why LoRA's B starts at zero; what merge_and_unload() does

**B = 0 at the start.** peft initialises `A` randomly (Kaiming-uniform) and `B` with zeros, so
`Delta W = B A = 0` at step 0:

- The wrapped model starts out computing exactly the same function as the pretrained model. The
  starting loss is the base model's loss, and no random noise is injected into a carefully trained
  network.
- Training can still start because only one of the two matrices is zero. For `h = W x + s B A x`:
  `dL/dB = s * (dL/dh) (A x)^T`, which is non-zero because `A` is random. `dL/dA = s * B^T (dL/dh) x^T`
  is zero at the first step, but becomes non-zero as soon as `B` moves. If both matrices started at
  zero, both gradients would be zero forever. If both were random, the model would start from a
  randomly perturbed version of the base model.

**merge_and_unload().** For every LoRA-wrapped linear layer it:

1. computes the merged weight `W' = W + (alpha / r) * B A` (dropout is a training-time thing and
   is not part of the merge) and writes it into the base layer's weight;
2. removes the LoRA modules (`lora_A`, `lora_B`, dropout) and puts the plain `nn.Linear` back where
   the wrapper was;
3. returns the underlying transformers model (not a `PeftModel`).

The result gives the same outputs as base + adapter (up to floating-point rounding). Inference has
no extra matmuls or latency, and the model can be saved or served as a normal full checkpoint. You
lose the ability to switch the adapter off, swap adapters or unmerge (`merge_adapter()` without
unload keeps the modules for that). Merging into a 4-bit quantised base is lossy, which is one
reason this project trains plain fp16 LoRA rather than QLoRA. `predict.py` loads base + adapter and
calls `merge_and_unload()` before generating.
