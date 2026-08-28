"""
FastAPI server around the Stage 2 KV-cached generation loop.

Design choice (deliberate, see conversation): this server handles ONE
request at a time per call -- no server-side batching of concurrent
requests. That's an honest, simple baseline. The benchmark script measures
how this simple server behaves under concurrent load (multiple users hitting
it at once), which is a legitimate and common thing to measure even for a
non-batched server -- it tells you your baseline throughput ceiling before
you'd add batching.

Run with:
    uvicorn server:app --host 0.0.0.0 --port 8000

Test with:
    curl -X POST http://localhost:8000/generate \
        -H "Content-Type: application/json" \
        -d '{"prompt": "The capital of France is", "max_new_tokens": 20}'
"""
import time
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from model import MiniEngineModel

app = FastAPI(title="Mini LLM Inference Engine")

# Loaded ONCE at server startup, reused across all requests. Loading a
# model per-request would be absurdly slow -- this is a basic but real
# serving decision.
engine = MiniEngineModel("gpt2")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float


def sample_next_token(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Same sampling logic as sample_generate.py -- reused here so the
    server supports temperature/top-k/top-p, not just greedy."""
    import torch.nn.functional as F

    logits = logits / max(temperature, 1e-8)

    if top_k > 0:
        top_k_val = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, top_k_val, dim=-1).values[..., -1, None]
        logits = torch.where(logits < kth_value, torch.full_like(logits, float("-inf")), logits)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        indices_to_remove = sorted_mask.scatter(-1, sorted_indices, sorted_mask)
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    t0 = time.time()

    input_ids = engine.encode(req.prompt)
    prompt_len = input_ids.shape[1]

    generated = input_ids
    past_key_values = None
    current_input = input_ids

    for _ in range(req.max_new_tokens):
        with torch.no_grad():
            outputs = engine.model(
                input_ids=current_input,
                past_key_values=past_key_values,
                use_cache=True,
            )
        logits = outputs.logits
        past_key_values = outputs.past_key_values

        next_token_logits = logits[:, -1, :]
        next_token = sample_next_token(next_token_logits, req.temperature, req.top_k, req.top_p)

        generated = torch.cat([generated, next_token], dim=1)
        current_input = next_token

        if next_token.item() == engine.eos_token_id:
            break

    elapsed = time.time() - t0
    text = engine.decode(generated)

    return GenerateResponse(
        text=text,
        prompt_tokens=prompt_len,
        generated_tokens=generated.shape[1] - prompt_len,
        latency_seconds=elapsed,
    )


@app.get("/health")
def health():
    return {"status": "ok"}