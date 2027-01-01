# Proposed AMD Instinct MI300X inference reproducibility study

## Objective

Evaluate practical serving behavior of a 70–72B dense open-weight language model on a single 192 GB AMD Instinct MI300X using ROCm and vLLM. The goal is to create an independently reproducible reference, including configurations that fail rather than only favorable measurements.

## Why this may be useful to AMD developers

- Quantify when BF16 fits and where KV cache limits become important.
- Compare BF16 with a compatible 4-bit checkpoint of the same model family, rather than comparing unrelated models.
- Identify latency/throughput trade-offs and stability at increasing concurrency.
- Record software and checkpoint versions so unexpected regressions can be reproduced.
- Publish implementation code, sanitized configurations, raw timing summaries, and an English-language methodology report. If a reproducible engine bug is found, prepare a minimal reproduction for the appropriate upstream project.

## Milestones and proposed compute budget

These are proposed timeboxes, not awarded credit or measured GPU use. Actual hours depend on the provider's price, approval, capacity and model download speed.

| Phase | Proposed GPU hours | Work and deliverables |
|---|---:|---|
| A. First approved allocation | 8 | Provision a supported ROCm/vLLM environment, record versions, validate model loading and basic serving. |
| B. Precision comparison | 16 | BF16 versus compatible INT4 checkpoint; concurrency 1, 2, 4, 8; output lengths 128, 512; three repetitions each. |
| C. Context and memory | 12 | Compare estimates against observed GPU usage; long-context and cache-pressure cases. |
| D. Reproducibility | 10 | Repeat anomalous cases, verify scripts, record failure modes, produce results and methodology. |
| Buffer | 4 | Recover from setup or download issues, stop and release instances when finished. |

**Total proposed: up to 50 GPU-hours** if the initial allocation and pricing allow. Any request for further credits should follow the actual completed work and provider review, not assume a second allocation.

If phase A demonstrates that the model or quantization is incompatible, report the observed error and revise the experiment; do not claim a comparative result that cannot be measured.

## Suggested follow-up, if first phase is successful

An additional allocation would enable a repeated matrix across two supported ROCm/vLLM versions, longer contexts and a second model checkpoint. This is a separate proposed phase, contingent on first-phase evidence and AMD approval. Deliver a versioned comparison with any confirmed regressions; include both positive and negative findings.

## Current evidence

The benchmark CLI, matrix runner and companion [VRAM planner](https://github.com/Danil2996/llm-vram-planner) are implemented. The tests execute using a CPU-hosted mock streaming API and numerical estimates. No MI300X performance result, vendor endorsement, or grant approval has been claimed.
