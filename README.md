# LLM Inference Benchmark

Empirical latency and throughput benchmarking for Claude and other LLM APIs.

## What it measures

- **Time to first token (TTFT)** — streaming response latency
- **Total completion latency** — end-to-end request time
- **Tokens per second** — inference throughput
- **Parameter sensitivity** — how temperature, top_p, and max_tokens affect performance

## Why this exists

Running 5+ concurrent AI agents (Claude, Codex, Hermes, Plexcode) in production via a custom routing layer (9Router control center) made latency and throughput differences between models operationally critical. This benchmark was built to make empirical decisions about which model to route which task type to.

## Research relevance

Systematic measurement of LLM inference behavior under varying parameters directly informs:
- Model routing decisions in multi-agent systems
- Understanding behavioral consistency vs. parameter drift
- Baseline data for evaluating model updates and regressions

## Usage

```bash
pip install anthropic pandas matplotlib
export ANTHROPIC_API_KEY=your_key
python benchmark_models.py
```

Outputs:
- `benchmark_results/benchmark_raw.csv` — all trial data
- `benchmark_results/summary.csv` — per-model statistics  
- `benchmark_results/performance_charts.png` — visual comparison

## Quick test (no extra dependencies)

```bash
python quick_benchmark.py
```

## Models tested

- claude-opus-4-7
- claude-sonnet-4-6  
- claude-haiku-4-5-20251001

## Parameters swept

| Parameter | Values tested |
|-----------|--------------|
| max_tokens | 100, 500, 1000 |
| temperature | 0.0, 0.5, 1.0 |
| top_p | 0.9, 1.0 |

Total: 54 configurations per run.
