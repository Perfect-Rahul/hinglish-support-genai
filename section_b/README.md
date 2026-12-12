# Section B - Hinglish order-complaint extraction

A customer message (30-120 words, English or Roman-script Hinglish) goes in, and JSON comes out:

```json
{"intent": "wrong_item", "sentiment": "negative", "order_id": "SM-48213",
 "product_name": "Kanda Poha 1kg", "city": "Nagpur", "amount_inr": 1249}
```

Base model: `Qwen/Qwen3-1.7B`, fine-tuned with LoRA (fp16, free Colab T4). Everything here runs on
Python 3.11.

| Path | What it is |
|---|---|
| `data/train.jsonl`, `val.jsonl`, `test.jsonl` | 1,620 / 210 / 210 rows, `{"id", "input", "output"}` |
| `data/hand_check_sample.csv` | 100 sampled rows with review verdicts and notes |
| `data/meta/*.meta.jsonl` | generator metadata per row (language, template id, held-out flags); not used for training |
| `scripts/generate_dataset.py`, `scripts/phrase_banks.py` | procedural data generator and its hand-written phrase banks |
| `scripts/validate_dataset.py` | schema, label, length, Hinglish share, null-rate and duplicate checks |
| `scripts/sample_hand_check.py` | draws the 100-row review sample |
| `common.py` | one system prompt, chat formatting, JSON parsing/repair, normalisation, field matching |
| `predict.py` | required CLI: base model, full model or LoRA adapter, local folder or Hub repo |
| `evaluate.py` | valid-JSON share, field micro-F1, per-field accuracy, exact match, error dump |
| `train_lora.py` | LoRA fine-tuning with plain `transformers.Trainer` + `peft` |
| `push_to_hub.py`, `results_table.py` | Hub upload with model card; README table printer |
| `finetune_colab.ipynb` | runs base eval, training, eval, upload and eval-from-Hub on a T4 |
| `scratch.py`, `tests/test_scratch.py` | from-scratch masked scaled dot-product attention + tests |
| `answers.md` | the four questions, with working |

## Install and test

```bash
cd section_b
python3.11 -m venv ~/venvs/section_b && source ~/venvs/section_b/bin/activate   # keep the venv outside the repo
pip install -r requirements.txt
# CPU-only machine: pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu  (then the rest)

python -m pytest tests -q                      # 76 tests: attention, parsing/metrics, LoRA param count
python scripts/generate_dataset.py             # rebuilds data/*.jsonl byte-for-byte (seeded)
python scripts/validate_dataset.py             # prints the stats below, exits non-zero on any problem
```

Copy `.env.example` to `.env` (or export the variables) if you want to push to the Hub:
`HF_TOKEN` (write token) and `HF_REPO_ID` (e.g. `your-name/qwen3-1.7b-hinglish-complaints-lora`).

## How the data was made

No LLM was used. There was none available offline, and a generator gives labels that are correct
by construction. `scripts/generate_dataset.py` builds each message from hand-written phrase banks
(`scripts/phrase_banks.py`, 248 core complaint templates across 8 intents x 2 languages, plus
carriers, asks, fillers, tone lines and distractors):

1. Pick an intent (fixed quota per split), a language (exactly 40% Hinglish), and a sentiment from
   an intent-specific prior. Pick one of 22 invented shops (grocery, food, pharmacy, fashion,
   electronics, home; for example "JhatPat Basket", "DawaDost", "Kurta Kothi", "TechTokri"; no real
   brands), a product from that shop's category (130 generic Indian products, from
   "Kanda Poha 1kg" to "5L aluminium pressure cooker"), and a city (65 tier-1/2/3 cities).
2. Decide which fields are present (per-intent probabilities). Then pick a core template that can
   carry them, and add carrier sentences for the rest ("ord no 55120", "Hum Nagpur mein rehte hain",
   "Refund amount: Rs. 1249"). Order ids follow each shop's own format (`#JB-48213`, `ORD7731902`,
   `GLY-23-0941`, `OD128844771`, `DWD/2611/4471`, `1029-4471-8830`, `#A7K9Q2`, bare `55120`).
   Amounts are written as `₹1,249`, `Rs. 1249`, `1249 rupees`, `INR 899.50`, `899/-`, `₹1,05,990`
   and so on.
3. Add distractors on purpose: pincodes, complaint/ticket numbers, UPI/UTR references, delivery
   fees, coupons and cashback, and the received product in wrong-item messages.
4. Pad to a sampled target length with fillers that never contradict each other (one per
   group). Hindi verb endings follow a per-message writer gender (raha/rahi, karunga/karungi), so
   they agree with the sign-off name.
5. Noise pass, applied only outside the labelled spans: clean (40%), light (37%) or WhatsApp style
   (23%: lowercase, dropped punctuation, `pls`/`u`/`nhi`/`h`, letter swaps, `!!!`, emojis matching
   the sentiment).

Splits use seeds derived from the master seed 70951 (`70951 + i * 7919` for train/val/test).
Generalisation checks built into the test split: about 15% of core templates, 2 products per
category and 6 cities appear **only** in test (86, 65 and 36 test rows respectively). Duplicates
are rejected on normalised text, and so are near duplicates (word 3-gram Jaccard >= 0.8 against
every earlier row in any split). The highest cross-split Jaccard in the final data is 0.40.

This is synthetic, template-based data. It covers a lot of surface variation, but real customers
will phrase things in ways no template anticipated. The scores below say how well the model learned
this distribution, not how it will do on real traffic.

### Label rules

| Field | Rule |
|---|---|
| `intent` | `late_delivery`: the order has not arrived yet. `missing_item`: the order arrived but an item was not in it. `damaged_item`: the right product arrived broken, leaking, spoilt or expired. `wrong_item`: a different product, size or colour arrived. `refund_status`: asking about a refund for a return or cancellation. `payment_issue`: failed payment with money debited, double charge, overcharge, cash asked again on a prepaid order, EMI problems; this still applies when the customer asks for the money back. `cancel_order`: an explicit cancel request, even if the reason is a delay. `other`: address/slot change, invoice, coupon or login problems, size exchange, rude agent, praise. |
| `sentiment` | `negative`: frustration or disappointment is expressed. `neutral`: a matter-of-fact request (a closing "thanks" does not make it positive). `positive`: appreciation clearly dominates and there is no frustration. Positive rows always carry at least two appreciative signals. |
| `order_id` | The customer's order id exactly as written, minus a leading `#` (`#JB-48213` -> `JB-48213`, `ord no 55120` -> `55120`). Ticket numbers, UTRs and pincodes are never order ids. |
| `product_name` | The product phrase exactly as it appears in the message, including its casing (a lowercased WhatsApp message gives a lowercase label). For `wrong_item`, it is the product the customer **ordered**, not the one received. |
| `city` | The customer's/delivery city in standard title case (`nagpur` in the text -> `Nagpur`). Old/new names are kept as written (`Baroda`, `Bangalore`). Localities ("Dharampeth") are not the city. |
| `amount_inr` | The order-level amount the complaint is about: order value, amount charged, or refund expected. A number: int when whole (`Rs.1999.00` -> `1999`), float otherwise (`INR 899.50` -> `899.5`). When a second amount appears, it is always a delivery fee, handling charge, coupon or cashback, and those are never the label. For a double charge, the label is the per-charge amount as written. |
| any | `null` when the message does not state it. |

Deliberately left out because the labels would be ambiguous: "marked delivered but never
received" (late or missing?), partial-quantity complaints ("ordered 2kg, got 1kg"), and messages
whose only city is a courier hub.

### Stats (`python scripts/validate_dataset.py`)

| | train | val | test |
|---|---|---|---|
| rows | 1,620 | 210 | 210 |
| words per input (min / mean / max) | 32 / 64.5 / 120 | 33 / 65.1 / 118 | 36 / 66.0 / 116 |
| Hinglish share (marker-word heuristic) | 40.1% | 40.0% | 40.0% |
| sentiment neg / neu / pos | 862 / 508 / 250 | 123 / 56 / 31 | 128 / 56 / 26 |
| null rate: order_id / product / city / amount | 19.8 / 16.2 / 36.7 / 32.7% | 20.0 / 20.5 / 43.3 / 31.9% | 20.0 / 21.0 / 30.0 / 30.5% |

Intents in train: late_delivery 226, missing_item 211, damaged_item 211, wrong_item 211,
refund_status 211, payment_issue 194, cancel_order 178, other 178 (val/test: 29/27/27/27/27/25/24/24).
A training row is about 426 tokens with the Qwen3 chat template (274 of those are the system
prompt). The longest is 543, so nothing is truncated at `--max-len 640`.

### Hand check (100 rows)

`data/hand_check_sample.csv` holds 100 rows (70 train, 15 val, 15 test) drawn with seed
`70951 + 4 * 7919`, with columns `id, split, input, output_json, verdict, note`. The review was
done with an AI assistant, in two passes, against the label rules above:

- **Pass 1** (on an earlier version of the data) found no wrong labels but several generator bugs,
  all fixed before the final generation: contradictory fillers ("first order" next to "ordering for
  two years"; "my wife placed it" next to "it's on my brother's account"); "Mere wife" instead of
  "Meri wife"; damage words that did not fit the product ("cracked woollen shawl", a bottle seal on
  a nebuliser), fixed with per-product damage kinds; a cancel template saying "ordered the wrong
  size" used for food; positive rows that were only one "thanks" away from neutral; implausible
  wrong-item swaps (washing machine for a neckband), now limited to a similar price band; inputs
  skewed short (max 90 words), now spread over 32-120 words.
- **Pass 2** (final data): 96 `ok`, 4 `fixed`. The fixes were wording bugs ("Shukravar ko tak" ->
  "Shukravar ko hi"; a "first order" filler contradicting "this keeps happening"), patched in the
  generator and re-checked. The notes column flags remaining cosmetic issues (an ask repeated
  twice, a generic "can you help" after pure praise) and judgement calls on sentiment.

**Checked by hand:** after the two AI-assisted passes, I read all 100 rows and their verdicts myself
against the label rules above and confirmed them.

## Prompt and formatting

`common.py` holds a single system prompt (the schema plus one-line definitions of the intents and
field rules). It is formatted with the model's chat template using `enable_thinking=False`, so
Qwen3 gets an empty `<think></think>` block and answers directly. Training, the base-model
evaluation and `predict.py` all use this same function, so both models see identical inputs.
The training target is the compact JSON with keys in fixed order, followed by `<|im_end|>`.

Model output goes through `parse_generation` (strip `<think>`, strip code fences, take the first
balanced `{...}`, fix trailing commas / Python literals / an unclosed brace) and then
`normalize_output`: case-insensitive keys with aliases, an unknown intent becomes `other`, an
unknown sentiment becomes `neutral`, amounts are coerced to numbers (`"₹1,249"` -> `1249`), `"N/A"`
becomes `null`, and missing keys become `null`.

## Fine-tuning

`train_lora.py`, called from `finetune_colab.ipynb`:

- `Qwen/Qwen3-1.7B` loaded in fp16. LoRA r=16, alpha=32, dropout 0.05 on
  `q,k,v,o,gate,up,down` (17,432,576 trainable parameters, see `answers.md` Q1).
- LoRA weights kept in **fp32** (`autocast_adapter_dtype=True` plus an explicit cast), so the fp16
  GradScaler does not fail with "Attempting to unscale FP16 gradients".
- `fp16=True, bf16=False` (a T4 has no bf16), gradient checkpointing, AdamW, lr 2e-4, cosine
  schedule with 5% warmup, batch 4 x grad-accum 4, 2 epochs (~204 optimizer steps), validation loss
  every 40 steps, seed 6173.
- Prompt tokens are masked with `-100`, so the loss covers only the JSON answer and `<|im_end|>`.
- Outputs: `adapter/`, `loss_curve.png` (train + validation loss), `log_history.json` and
  `train_summary.json`.

Smoke-tested locally on CPU with `trl-internal-testing/tiny-Qwen3ForCausalLM`: training, adapter
save, loss curve, then `predict.py` on the saved adapter and `evaluate.py`. As a check that the
prompt and parsing work with a real Qwen3 chat template, the base `Qwen/Qwen3-0.6B` was run on 8
test rows on CPU: 6/8 strictly valid JSON, 7/8 parseable. Its errors were typical of a base model
(code fences, extra keys, an invented order id). This is not a reported result. The real run
happens on Colab.

## How the models were tested

Both models are scored on the same 210-row `data/test.jsonl`, with the same prompt, greedy
decoding and `max_new_tokens=128`:

```bash
# base model, no fine-tuning
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output outputs/base/preds.jsonl
python evaluate.py --gold data/test.jsonl --pred outputs/base/preds.jsonl

# fine-tuned: the adapter is downloaded from the Hugging Face Hub, merged into the base and run
python predict.py --model-dir $HF_REPO_ID --input data/test.jsonl --output outputs/hub/preds.jsonl
python evaluate.py --gold data/test.jsonl --pred outputs/hub/preds.jsonl --dump-errors 5 --errors-seed 6173
```

**Testing on Hugging Face:** after `push_to_hub.py` uploads the adapter, the notebook runs
`predict.py --model-dir <HF repo id>` with an empty, separate HF cache, so the reported fine-tuned
numbers come from the uploaded files and not from the local copy. `predict.py` sees
`adapter_config.json` in the repo, loads the base model named there (override with `--base-model`),
applies the adapter and merges it.

Metric definitions (`evaluate.py`):

- **Valid JSON (strict):** the share of raw generations that parse as a JSON object as they are,
  after stripping surrounding whitespace and an empty `<think>` block. **Parseable JSON** also
  allows code fences, extra text around the object and light repair. Raw generations come from
  the `preds.jsonl.raw.jsonl` sidecar that `predict.py` writes; the required output file stays
  clean.
- **Field micro-F1** over the 6 fields of every row: TP when the prediction is non-null and
  correct; FP when the prediction is non-null and wrong (including when gold is null); FN when gold
  is non-null and the prediction is wrong or null. A wrong non-null value counts as both FP and FN.
  Strings are compared lowercased with whitespace collapsed and a leading `#` and surrounding
  punctuation stripped. Amounts match within ±1. Intent and sentiment must match exactly.
- **Per-field accuracy:** null == null counts as correct.
- **Exact match:** all 6 fields correct.

## Results

Measured on the 210-row test set, on a Colab T4, 12 Dec 2026. The fine-tuned row uses the adapter
downloaded fresh from the Hub (separate cache, nothing local reused). Its predictions are
byte-identical to those of the local adapter. All raw files (predictions, raw generations, reports,
loss history) are in [results/](results/).

| Model | Valid JSON (strict) | Parseable JSON | Field micro-F1 | Exact match |
|---|---|---|---|---|
| Qwen3-1.7B base (no fine-tuning) | 0.995 | 1.000 | 0.860 | 0.433 |
| Qwen3-1.7B + LoRA (from HF Hub) | **1.000** | 1.000 | **0.986** | **0.929** |

Per-field accuracy:

| Model | intent | sentiment | order_id | product_name | city | amount_inr |
|---|---|---|---|---|---|---|
| base | 0.800 | 0.724 | 0.962 | 0.814 | 0.952 | 0.962 |
| + LoRA | 0.971 | 0.976 | 1.000 | 0.981 | 1.000 | 1.000 |

* Training: 2 epochs, 204 optimizer steps, 17.4M trainable parameters (1.0% of 1.74B), 28.6 min
  in fp16 on a T4, seed 6173 ([results/train_summary.json](results/train_summary.json)).
* The base model already gets the JSON format right. What it lacks is our label definitions.
  * **Sentiment:** it calls 31 matter-of-fact requests `negative`, and labels 18 positive rows
    `neutral` or `negative`.
  * **Intent:** it falls back to `other` for 21 damaged, wrong or late items.
  * Those two fields gain the most: +0.17 for intent and +0.25 for sentiment.

![LoRA loss curve](results/loss_curve.png)

Training loss falls from 0.52 to under 0.03 within 20 steps. Validation loss goes from 0.012
(step 40) to 0.0049 (step 120), then stays flat (0.0049 at step 204). It never rises, so there is
no sign of overfitting the train split. But the second epoch added little, and one epoch would
probably have been enough.

A validation loss this low also says the data is regular. The test rows come from the same
generator, with different seeds and phrase combinations and no near-duplicates across splits.
So 0.986 F1 measures in-distribution synthetic text. Real customer messages would score lower;
the next step would be a small set of real, labelled messages.

Hub repo: <https://huggingface.co/PerfectRahul/qwen3-1.7b-hinglish-complaints-lora>. It holds the
adapter, tokenizer, model card, loss curve and both eval reports.

## Five examples the fine-tuned model got wrong

15 of 210 test rows are wrong, each in exactly one field:
* intent: 6
* sentiment: 5, all `negative` predicted as `neutral`
* product_name: 4

`order_id`, `city` and `amount_inr` have no errors: no ticket number was taken as an order ID, and
no fee as the amount. The five below were picked at random
(`evaluate.py --dump-errors 5 --errors-seed 6173` on [results/finetuned_from_hub.preds.jsonl](results/finetuned_from_hub.preds.jsonl)),
not the first five.

1. **hgx-te-00120, intent:** gold `other`, predicted `payment_issue`. The message says "the coupon
   code is not applying at checkout ... paid rs 1,499 for it". Coupon problems are `other` by our
   definition, but the amount paid pulls toward payment. It's a boundary case of our own label set.
2. **hgx-te-00028, product_name:** gold `2 masala dosa`, predicted `masala dosa`. The label is the
   phrase as written, quantity included, and the model dropped the "2". The same happens in
   hgx-te-00093. Harmless for an agent reading it, but counted as wrong.
3. **hgx-te-00098, sentiment:** gold `negative`, predicted `neutral`. "Charged TWICE. Fix this
   immediately." opens a 13-sentence message whose rest is calm detail (gate, landmark, slot,
   phone number). The model went with the tone of the bulk. All 5 sentiment errors go in this
   direction: anger in a short part of a long, matter-of-fact message.
4. **hgx-te-00086, intent:** gold `wrong_item`, predicted `missing_item`. "Jo mangaya tha wo nahi
   aaya, kuch aur hi bhej diya": the first half ("what I ordered didn't come") reads as missing.
   The second half ("they sent something else instead") is what makes it a wrong item.
5. **hgx-te-00062, intent:** gold `late_delivery`, predicted `damaged_item`. "time pe aaya hi nahi,
   pura plan kharab ho gaya": in the damaged-item rows, *kharab* usually means spoilt goods. Here it
   means the plan was ruined, and the model keyed on the word.

The other two product_name errors are a made-up `gift` where the gold label is null, and
"pooja thali set" copied as "poona thali set".

## predict.py

```bash
python predict.py --model-dir <folder or HF repo id> --input test.jsonl --output preds.jsonl \
    [--base-model Qwen/Qwen3-1.7B] [--batch-size 16] [--max-new-tokens 128] [--device cuda|cpu] [--limit N]
```

- Input rows need `id` and `input`; `output` is optional and ignored.
- Writes exactly one `{"id", "output"}` line per input row, in input order. If generation or
  parsing fails, that row gets intent `other`, sentiment `neutral` and nulls. A failed batch is
  retried row by row.
- Sorts by length for batching, uses left padding and greedy decoding, stops at `<|im_end|>`, and
  runs fp16 on CUDA, fp32 on CPU.

## scratch.py

`sdpa(q, k, v, causal=False, key_padding_mask=None)` in 33 lines of plain PyTorch. It builds one
boolean "blocked" mask from the causal upper triangle and the padding mask (True = ignore), fills
blocked scores with the dtype's minimum instead of `-inf`, applies softmax, then zeroes query rows
whose keys are all blocked. Those rows return zeros instead of NaN, and gradients stay finite.
`tests/test_scratch.py` (42 tests) compares against `torch.nn.functional.scaled_dot_product_attention`
for many shapes: causal, padding, both together, seq_q != seq_k, a value dim different from the
query dim, and fp32/fp16/bf16. It also checks that future/padded keys have no effect, that gradients
match the reference, and `gradcheck`.

## Reproducibility

Dataset master seed 70951 (split seeds 78870 / 86789 / 94708, hand-check sample 102627), training
seed 6173, and the template hold-out is seeded from the master seed as well. Versions are pinned in
`requirements.txt`. On Colab the notebook keeps Colab's own CUDA build of torch and installs the
other pins.
