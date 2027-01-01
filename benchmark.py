"""Measure OpenAI-compatible streaming inference without extra dependencies."""
import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

PROMPTS = (
    "Explain the difference between GPU memory bandwidth and compute throughput.",
    "Write a Python function to validate a JSON object and explain its edge cases.",
    "Describe how BF16 inference differs from INT4 quantization in a large language model.",
    "Propose a reproducible experiment to measure LLM inference latency.",
)

def request(base, model, prompt, max_tokens, timeout, key):
    endpoint = base.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0, "max_tokens": max_tokens, "stream": True,
               "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(endpoint, json.dumps(payload).encode(), headers)
    start = time.perf_counter()
    first = None
    usage = None
    chunks = 0
    completed = False
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                completed = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError("API returned a streaming error")
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
    end = time.perf_counter()
    if not completed:
        raise RuntimeError("Stream ended without [DONE]")
    if first is None:
        raise RuntimeError("Stream produced no content")
    tokens = usage.get("completion_tokens") if usage else None
    duration = end - start
    return {"ok": True, "latency_s": duration, "ttft_s": first - start,
            "completion_tokens": tokens, "content_chunks": chunks,
            "output_tokens_per_s": tokens / duration if tokens is not None else None}

def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values)-1)*p
    lower = int(index)
    upper = min(lower+1, len(values)-1)
    return values[lower] + (values[upper]-values[lower])*(index-lower)

def summarize(rows, elapsed):
    ok = [r for r in rows if r["ok"]]
    all_tokens = [r["completion_tokens"] for r in ok if r["completion_tokens"] is not None]
    return {"requests": len(rows), "successful": len(ok), "elapsed_s": elapsed,
            "requests_per_s": len(ok)/elapsed if elapsed else None,
            "ttft_p50_s": percentile([r["ttft_s"] for r in ok], .5),
            "ttft_p95_s": percentile([r["ttft_s"] for r in ok], .95),
            "latency_p50_s": percentile([r["latency_s"] for r in ok], .5),
            "latency_p95_s": percentile([r["latency_s"] for r in ok], .95),
            "aggregate_output_tokens_per_s": sum(all_tokens)/elapsed if ok and len(all_tokens)==len(ok) and elapsed else None}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.max_tokens) < 1 or args.warmup < 0 or args.timeout <= 0:
        parser.error("Request count, concurrency, max tokens and timeout must be positive; warmup cannot be negative.")
    url = urlparse(args.base_url)
    if url.scheme not in ("http", "https") or not url.netloc or url.username or url.password or url.query:
        parser.error("Use an HTTP(S) base URL without embedded credentials or query parameters.")
    key = os.getenv("OPENAI_API_KEY", "")
    if key and url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Refusing to send an API key over non-loopback HTTP.")
    def run(index):
        try:
            return request(args.base_url, args.model, PROMPTS[index % len(PROMPTS)],
                           args.max_tokens, args.timeout, key)
        except Exception as exc:
            # Do not log request content, credentials, or provider response bodies.
            return {"ok": False, "error_type": type(exc).__name__}
    for i in range(args.warmup):
        warmup = run(i)
        if not warmup["ok"]:
            parser.exit(2, "Warmup failed: " + warmup["error_type"] + "\n")
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(run, range(args.requests)))
    summary = summarize(rows, time.perf_counter()-start)
    result = {"schema": "llm-bench/v1", "model": args.model,
              "concurrency": args.concurrency, "max_tokens": args.max_tokens,
              "warmup": args.warmup, "summary": summary, "samples": rows}
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["successful"] == args.requests else 1

if __name__ == "__main__":
    raise SystemExit(main())
