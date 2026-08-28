"""
Benchmark: measure throughput and p95 latency of the /generate endpoint
under concurrent load.

This tests the SIMPLE server (no server-side batching -- see server.py
docstring) under varying concurrency levels, which is exactly what you'd
want to know as a baseline before deciding whether batching is worth adding:
"how does response time degrade as more users hit the server at once?"

Run this from your own machine (not Colab) against the ngrok URL:
    pip install aiohttp
    python benchmark.py --url https://your-ngrok-url.ngrok-free.dev
"""
import argparse
import asyncio
import time
import statistics
import aiohttp


async def send_one_request(session: aiohttp.ClientSession, url: str, prompt: str, max_new_tokens: int):
    payload = {"prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": 0.8, "top_k": 50, "top_p": 0.95}
    t0 = time.time()
    async with session.post(f"{url}/generate", json=payload) as resp:
        result = await resp.json()
    wall_clock_latency = time.time() - t0  # includes network round-trip, not just server compute
    return wall_clock_latency, result.get("latency_seconds")  # (client-observed, server-reported)


async def run_load_level(url: str, concurrency: int, requests_per_level: int, prompt: str, max_new_tokens: int):
    """
    Fires `requests_per_level` requests total, `concurrency` of them in
    flight at once. E.g. concurrency=4, requests_per_level=20 means: keep
    4 requests running at all times until 20 total have completed.
    """
    client_latencies = []
    server_latencies = []

    async with aiohttp.ClientSession() as session:
        semaphore = asyncio.Semaphore(concurrency)

        async def bounded_request():
            async with semaphore:
                client_lat, server_lat = await send_one_request(session, url, prompt, max_new_tokens)
                client_latencies.append(client_lat)
                if server_lat is not None:
                    server_latencies.append(server_lat)

        t0 = time.time()
        await asyncio.gather(*[bounded_request() for _ in range(requests_per_level)])
        total_wall_time = time.time() - t0

    throughput = requests_per_level / total_wall_time  # requests/sec, the whole point of concurrency

    def p95(values):
        if not values:
            return None
        sorted_vals = sorted(values)
        idx = int(len(sorted_vals) * 0.95)
        idx = min(idx, len(sorted_vals) - 1)
        return sorted_vals[idx]

    return {
        "concurrency": concurrency,
        "total_requests": requests_per_level,
        "total_wall_time": total_wall_time,
        "throughput_req_per_sec": throughput,
        "client_latency_mean": statistics.mean(client_latencies),
        "client_latency_p95": p95(client_latencies),
        "server_latency_mean": statistics.mean(server_latencies) if server_latencies else None,
    }


async def main(url: str):
    prompt = "The capital of France is"
    max_new_tokens = 20

    # Test increasing concurrency levels -- this is the actual experiment.
    # At concurrency=1, requests are fully sequential (baseline). As
    # concurrency rises, requests overlap -- since our server does NOT
    # batch them internally, they still compete for the same GPU, so we
    # expect per-request latency to rise even as total throughput improves
    # (up to some saturation point).
    concurrency_levels = [1, 2, 4, 8]
    requests_per_level = 12  # keep small -- this hits a real Colab GPU, don't hammer it

    print(f"Benchmarking {url}")
    print(f"{'Concurrency':>12} | {'Throughput (req/s)':>20} | {'Client p95 (s)':>16} | {'Server-side mean (s)':>22}")
    print("-" * 80)

    results = []
    for level in concurrency_levels:
        stats = await run_load_level(url, level, requests_per_level, prompt, max_new_tokens)
        results.append(stats)
        print(f"{stats['concurrency']:>12} | {stats['throughput_req_per_sec']:>20.2f} | "
              f"{stats['client_latency_p95']:>16.3f} | {stats['server_latency_mean']:>22.3f}")

    print("\nInterpretation: as concurrency rises, throughput should increase (more work getting")
    print("done per second overall) but per-request p95 latency should ALSO rise, because this")
    print("server processes one request at a time internally -- concurrent requests queue up")
    print("waiting for the GPU, they aren't batched together. That queueing is exactly what")
    print("continuous batching (which you built and simulated separately) is designed to reduce.")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Base URL of the running server, e.g. https://xxxx.ngrok-free.dev")
    args = parser.parse_args()

    asyncio.run(main(args.url))