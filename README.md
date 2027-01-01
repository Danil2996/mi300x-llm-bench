# LLM Inference Bench — ROCm / MI300X evaluation

A small, dependency-free Python benchmark for measuring streaming, OpenAI-compatible LLM inference. The project is intended to explore deployment and performance of open-weight models on AMD Instinct MI300X (192 GB VRAM), using ROCm and vLLM.

## What it measures

- Time to first content (TTFT), p50 and p95.
- End-to-end request latency, p50 and p95.
- Successful requests per second and aggregate output tokens per second.
- Concurrency and fixed maximum generation length, with warmup excluded.
- Machine-readable JSON reports. Tokens are counted from provider usage, not from chunks.

## Run

Requires Python 3.10+ and an already running vLLM/OpenAI-compatible streaming endpoint that supports usage reporting.

```bash
python benchmark.py --base-url http://127.0.0.1:8000/v1 --model YOUR_SERVED_MODEL --requests 8 --concurrency 2 --max-tokens 128 --output result.json
```

For authenticated HTTPS endpoints, set the environment variable `OPENAI_API_KEY` securely before running. Never commit your API key. Model and endpoint setup are separate from the benchmark.

To compare runs, use identical model revisions, prompts, max tokens, software versions and GPU configuration. Record the model dtype/quantization, GPU, ROCm and vLLM versions with your results. Remote measurements include network latency; TTFT measures first content, not internal GPU-only latency.

## Suggested evaluation matrix

| Model precision | Concurrency | Max output tokens |
| --- | --- | --- |
| BF16 (70–72B class) | 1, 2, 4, 8 | 128, 512 |
| INT4 (same model, if supported) | 1, 2, 4, 8 | 128, 512 |

A dense 70B BF16 model has approximately 140 GB of weights before runtime overhead; context capacity depends on KV cache and engine configuration. Compare speed, latency and available memory rather than assuming a quantized model is always faster.

## Reproducibility and status

```bash
python -m unittest -v
```

The included tests use a local mock streaming API. They validate metric calculations and the CLI, not actual GPU performance. **No AMD GPU benchmark results have been collected yet.** The next milestone is a real MI300X run after authorized compute access becomes available.

Further reading: [AMD ROCm documentation](https://rocm.docs.amd.com/) and [vLLM documentation](https://docs.vllm.ai/).
