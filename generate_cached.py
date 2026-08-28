"""
Stage 2: manual greedy decoding WITH KV cache.

Key difference from Stage 1: instead of feeding the ENTIRE sequence generated
so far into the model every step, we:
  1. Feed the full prompt ONCE, and ask the model to return its internal
     K,V tensors for every layer (`past_key_values`).
  2. On every subsequent step, feed ONLY the single new token, plus the
     cached K,V from all previous steps. The model internally concatenates
     the new token's K,V onto the cache and attends over all of it — but it
     never RECOMPUTES K,V for tokens it already saw.

This is exactly the caching PagedAttention/vLLM optimize the *memory layout*
of — here we're using HF's default contiguous-tensor cache, not paged, but
the core caching idea (don't recompute K,V for old tokens) is the same.
"""
import time
import torch
from model import MiniEngineModel


def greedy_generate_with_cache(engine: MiniEngineModel, prompt: str, max_new_tokens: int = 100):
    input_ids = engine.encode(prompt)  # (1, prompt_len)

    generated = input_ids
    step_times = []
    past_key_values = None  # will hold cached K,V after the first forward pass

    # The token(s) to feed THIS step. On step 0 it's the whole prompt
    # (we need K,V for every prompt token at least once). On later steps
    # it's just the single most recently generated token.
    current_input = input_ids

    for step in range(max_new_tokens):
        t0 = time.time()

        with torch.no_grad():
            outputs = engine.model(
                input_ids=current_input,
                past_key_values=past_key_values,
                use_cache=True,  # tells the model to return past_key_values
            )

        logits = outputs.logits  # (1, current_input_len, vocab)
        past_key_values = outputs.past_key_values  # updated cache, grown by current_input_len

        # Same as Stage 1: take last position's logits, greedy argmax.
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # (1, 1)

        generated = torch.cat([generated, next_token], dim=1)

        # THE KEY DIFFERENCE: next step's input is ONLY the new token.
        # The cache already holds K,V for everything before it.
        current_input = next_token

        step_times.append(time.time() - t0)

        if next_token.item() == engine.eos_token_id:
            break

    total_time = sum(step_times)
    print(f"\nGenerated {len(step_times)} tokens in {total_time:.3f}s "
          f"({total_time / len(step_times) * 1000:.1f} ms/token avg)")
    print("Compare step_times below to Stage 1 — this should stay roughly FLAT "
          "instead of climbing, because each step only computes K,V for ONE "
          "new token instead of reprocessing the whole sequence.")

    return engine.decode(generated), step_times


if __name__ == "__main__":
    engine = MiniEngineModel("gpt2")

    prompt = "The transformer architecture works by"
    output, step_times = greedy_generate_with_cache(engine, prompt, max_new_tokens=100)

    print("\n--- Output ---")
    print(output)

    print("\n--- Step times (ms) ---")
    for i, t in enumerate(step_times):
        print(f"step {i}: {t*1000:.2f} ms")