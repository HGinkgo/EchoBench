# EchoBench

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

EchoBench records and replays production LLM requests and benchmarks vLLM and SGLang. It supports multimodal payloads, tool calls, multi-turn agent sessions, and controlled prefix-cache hit-rate tests.

[中文文档](README_CN.md)

## Features

- **Record requests** through a proxy that forwards OpenAI or Anthropic API traffic and saves requests with streaming responses.
- **Replay workloads** from recordings or converted agent datasets, measuring latency, throughput, and cache metrics.
- **Test a target hit rate** by generating requests with a controlled shared prefix and checking the engine's Prometheus counters.
- **Convert external datasets** from Claude Code, ShareGPT/Hermes, and OpenAI messages JSONL.
- **Simulate cache behavior offline** from request block hashes and compare cache budgets.

## Install

Python 3.10 or later is required.

```bash
git clone https://github.com/HGinkgo/EchoBench.git
cd EchoBench
pip install -e "[record,bench]"
```

The `record` extra installs the recording proxy. The `bench` extra installs hit-rate benchmark dependencies. For development, use `pip install -e ".[dev]"`.

## Quick start

### Record production traffic

```bash
echobench --mode record \
  --upstream-endpoint http://localhost:8000 \
  --proxy-port 9090 \
  --recording session.jsonl
```

Point the agent's API URL at `http://localhost:9090`. Replay the resulting JSONL recording later.

### Replay requests

```bash
echobench --mode replay \
  --recording session.jsonl \
  --endpoint http://localhost:8000/v1 \
  --model Qwen3-32B
```

Replay uses live history by default, feeding actual target responses into later turns. Use `--history-mode verbatim` to replay the recorded messages as-is.

### Generate a target hit rate

```bash
echobench --mode hitrate \
  --endpoint http://localhost:8000/v1 \
  --model Qwen3-32B \
  --tokenizer /models/Qwen3-32B \
  --num-requests 100 \
  --input-len 4096 \
  --hit-rate 0.5 \
  --prefix-num 10 \
  --metrics-endpoint http://localhost:8000/metrics \
  --backend vllm
```

`--hit-rate` sets the target shared-prefix ratio. Provide the engine's Prometheus endpoint to verify the measured hit rate.

### Convert and replay an external dataset

```bash
echobench trace-convert session.jsonl conversations.jsonl \
  --output workload.jsonl \
  --max-turns 4

echobench --mode trace \
  --trace-file workload.jsonl \
  --endpoint http://localhost:8000/v1 \
  --model Qwen3-32B \
  --trace-users 4
```

### Simulate cache behavior offline

```bash
echobench --mode trace \
  --trace-file workload.jsonl \
  --cache-budget-gb 16 \
  --budget-sweep
```

Offline simulation estimates hit rates for cache budgets. Use engine metrics from an online run to measure actual hit rates.

## Results and development

Benchmark runs write a JSON result and a Markdown report. Use `echobench report` to regenerate a report and `echobench compare` to compare two runs.

```bash
pytest
ruff check src/ tests/
```

Run `echobench --help` for all options.

## License

Apache License 2.0
