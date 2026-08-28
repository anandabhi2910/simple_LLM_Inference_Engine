# Mini LLM Inference Engine

A from-scratch, staged build of an LLM inference engine using GPT-2 in PyTorch —
built to understand what's actually happening inside serving systems like vLLM,
rather than treating `.generate()` as a black box. Each stage is a standalone
script that proves one specific concept, with real measured evidence (timing,
memory, throughput) rather than just a working demo.

## Setup

Run on your own machine or Colab (a GPU helps but isn't required for most stages):

```bash
pip install torch transformers
python generate.py          # Stage 1
```

Uses GPT-2 (124M) by default — small enough to run on CPU in reasonable time.
Swap `"gpt2"` for `"gpt2-medium"` or another small model once you want to scale up.

## Stages

### Stage 1 — Naive forward pass (`model.py`, `generate.py`)
Manual greedy decoding loop: encode prompt → forward pass → take last-position
logits → argmax → append → repeat. No caching — every step reprocesses the
*entire* sequence generated so far from scratch.

**What it proves:** per-step latency grows as the sequence gets longer, since
attention is recomputed over the whole history every single step.

### Stage 2 — KV caching (`generate_cached.py`)
Same loop, but reuses `past_key_values` across steps instead of recomputing
Key/Value vectors for tokens already processed. Each step only computes
attention for the one new token.

**What it proves:** per-step latency stays roughly flat instead of climbing,
directly comparable against Stage 1's numbers on the same prompt.

### Stage 3 — Sampling (`sample_generate.py`)
Adds temperature, top-k, and top-p (nucleus) sampling on top of the cached
generation loop, as an alternative to greedy argmax decoding.

**What it proves:** greedy decoding collapses into repetition loops (e.g.
"single-ended, single-ended, ..."); sampling with reasonable settings
(temp=0.8, top_k=50, top_p=0.95) avoids this, and different random seeds
produce genuinely different output under identical settings.

### Stage 4 — Static batching (`batch_generate.py`)
Processes multiple prompts together in one padded batch instead of one at a
time. Required correctly handling left-padding and per-sequence
`position_ids` — an initial version had a real bug here (padded sequences
got the wrong position ids, causing degenerate output) that was diagnosed
and fixed.

**What it proves:** batching multiple requests together is faster in
aggregate than running them sequentially, and confirms output correctness
matches single-sequence generation exactly (same prompt, same output,
batched or not).

### Stage 5 — Continuous batching (`continuous_batch.py`)
A simplified scheduler simulation: sequences of different lengths are
admitted into and evicted from a fixed-size active batch dynamically, rather
than waiting for a static batch to fully finish before starting new work.

**What it proves:** under mixed-length concurrent requests, a fixed number
of GPU "slots" can be kept continuously busy — short requests finish and
free their slot for new arrivals while longer requests keep running
alongside them.

### Stage 6 — Paged KV cache allocator (`paged_allocator.py`)
A standalone simulation of the memory-management layer behind PagedAttention
(vLLM): a block-based allocator with a free list, per-sequence block tables,
and copy-on-write prefix sharing.

**What it proves:** splitting the KV cache into fixed-size blocks avoids
reserving oversized contiguous memory per sequence, and sequences sharing a
prefix (e.g. a common system prompt) can share physical blocks — verified by
watching free-block counts and refcounts change as sequences are created,
diverge, and freed.

### Serving — FastAPI endpoint (`server.py`)
Wraps the Stage 2/3 cached generation + sampling logic in a `/generate` REST
endpoint. Deliberately does **not** batch concurrent requests server-side —
it's an honest, simple baseline server, not a claim of a production batching
engine.

### Benchmarking (`benchmark.py`)
Fires concurrent requests at the running server across increasing
concurrency levels (1, 2, 4, 8) and measures throughput (req/s) and p95
latency.

**What it proves:** without server-side batching, throughput plateaus and
per-request latency degrades under concurrent load, since requests queue for
the GPU one at a time — a measured baseline that motivates why continuous
batching (Stage 5) matters for real serving systems.

## Running the server + benchmark

The server was developed and tested via Colab + ngrok (to work around a local
PyTorch/Accelerate compatibility issue on Apple Silicon):

```bash
# In Colab:
pip install fastapi uvicorn pyngrok nest-asyncio
# upload model.py and server.py, then run the server with an ngrok tunnel

# From your own machine, against the printed ngrok URL:
pip install aiohttp
python benchmark.py --url https://your-ngrok-url.ngrok-free.dev
```

## Honest scope notes

- The paged allocator (Stage 6) simulates the memory-management bookkeeping
  only — it is not wired into a real GPU attention kernel (that requires
  custom CUDA, out of scope for this project).
- Continuous batching (Stage 5) recomputes full context each step rather than
  splicing per-sequence KV caches across steps, to keep the scheduling logic
  readable — see the docstring in `continuous_batch.py` for details. This
  means it is not faster than static batching as implemented here; the point
  of the stage is the admission/eviction scheduling behavior, not raw speed.
- No Docker packaging — the server was run and tested directly, not
  containerized.
