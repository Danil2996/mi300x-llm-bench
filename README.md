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

## Repeatable ROCm experiment matrix

The [research plan](RESEARCH_PLAN.md) defines a proposed MI300X study with a bounded compute budget and reproducible deliverables. The matrix runner records version metadata, SHA-256 of the benchmark code, per-run JSON, and a CSV summary including failed cases.

Preview the complete matrix without calling a server or spending compute:

```bash
python matrix.py --model YOUR_SERVED_MODEL --revision YOUR_CHECKPOINT_REVISION --precision bf16 --gpu "AMD Instinct MI300X" --rocm YOUR_ROCM_VERSION --engine YOUR_VLLM_VERSION --run-dir results-bf16 --dry-run
```

Remove `--dry-run` only after deploying the selected model on authorized compute. Run INT4 separately with its checkpoint revision and a different output directory. Review the [VRAM planner](https://github.com/Danil2996/llm-vram-planner) before allocating a large model. Do not equate synthetic API tests with GPU performance results.
