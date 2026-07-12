"""
Stage 1: manual greedy decoding, NO KV cache.

Every single new token requires re-running the forward pass over the ENTIRE
sequence generated so far. This is deliberately naive — Stage 2 will add
KV caching and you should time the difference yourself.
"""
import time
import torch
from model import MiniEngineModel


def greedy_generate_no_cache(engine: MiniEngineModel, prompt: str, max_new_tokens: int = 20):
    input_ids = engine.encode(prompt)  # (1, seq_len)

    generated = input_ids
    step_times = []

    for step in range(max_new_tokens):
        t0 = time.time()

        # Full forward pass over the WHOLE sequence so far — this is the
        # wasteful part. At step 0 we process len(prompt) tokens; at step 19
        # we're reprocessing len(prompt) + 19 tokens just to get ONE new one.
        logits = engine.forward(generated)  # (1, seq_len, vocab)

        # We only care about the logits for the LAST position — that's the
        # model's prediction for the next token.
        next_token_logits = logits[:, -1, :]  # (1, vocab)

        # Greedy: just take the argmax. (Stage 5 will add temperature/top-k/top-p.)
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # (1, 1)

        generated = torch.cat([generated, next_token], dim=1)

        step_times.append(time.time() - t0)

        if next_token.item() == engine.eos_token_id:
            break

    total_time = sum(step_times)
    print(f"\nGenerated {len(step_times)} tokens in {total_time:.3f}s "
          f"({total_time / len(step_times) * 1000:.1f} ms/token avg)")
    print("Per-step time is growing as sequence length grows — that's the "
          "O(n^2)-ish cost of recomputing everything from scratch each step. "
          "Print step_times yourself to see the trend clearly.")

    return engine.decode(generated), step_times


if __name__ == "__main__":
    engine = MiniEngineModel("gpt2")  # 124M params, small enough to run fast on CPU

    prompt = "The transformer architecture works by"
    output, step_times = greedy_generate_no_cache(engine, prompt, max_new_tokens=1000)

    print("\n--- Output ---")
    print(output)

    print("\n--- Step times (seconds) ---")
    for i, t in enumerate(step_times):
        print(f"step {i}: {t*1000:.2f} ms")