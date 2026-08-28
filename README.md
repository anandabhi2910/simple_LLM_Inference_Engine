# Mini LLM Inference Engine — Stage 1

## Setup (run on your own machine / Colab, not here)

```bash
pip install torch transformers
python generate.py
```

Uses GPT-2 (124M) by default — small enough to run on CPU in reasonable time,
so you don't need a GPU just to see this stage working. Swap `"gpt2"` for
something like `"gpt2-medium"` or a small Llama variant later once you want a
bigger model.

## What this stage proves

1. `model.forward()` is the ENTIRE model — no shortcuts, no `.generate()`.
2. `generate.py` implements the autoregressive loop by hand: encode prompt →
   forward pass → take last-position logits → argmax → append → repeat.
3. There's NO caching. Every step reprocesses the whole sequence so far.
   Watch `step_times` grow as the sequence gets longer — that's the cost
   Stage 2 (KV cache) eliminates.

## What to actually do with this

- Run it, print `step_times`, and plot them. You should see step time grow
  roughly linearly with sequence length (each step does O(seq_len) work,
  and seq_len grows by 1 each time).
- Once that's *felt*, not just known, move to Stage 2: add a KV cache so each
  step only computes attention for the ONE new token, using the model's
  `past_key_values` output — but write the cache bookkeeping yourself instead
  of relying on `.generate()`.

## Next stages (not yet built)
- Stage 2: KV caching (`past_key_values`), compare timing directly against this
- Stage 3: batching multiple sequences at once (padding + attention masking,
  then continuous batching)
- Stage 4: block-based / paged KV cache manager
- Stage 5: sampling strategies (temperature, top-k, top-p)
