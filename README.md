# EchoBench

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/HGinkgo/EchoBench/blob/main/LICENSE)

Performance benchmarking tool for LLM serving backends (vLLM / SGLang / MindIE / vllm-ascend) under **real agent workloads** — multi-turn, long-context, prefix-cache-heavy traffic.

📖 [中文文档](README_CN.md) · Full parameter reference (every mode, every context profile, all 60 parameters): `echobench --help`

Built on [EvalScope](https://github.com/modelscope/evalscope)'s perf infrastructure, EchoBench measures how an inference stack behaves when actual coding agents hammer it: growing contexts, shared prefixes between turns, tool calls, and concurrent sessions.

EchoBench is based on [ClawPerf](https://github.com/ucm-system/ClawPerf) (Apache-2.0), with SGLang compatibility fixes and a slimmer repository layout.

## Features

**Five benchmark modes, one CLI:**

| Mode | What it does |
|------|--------------|
| `scenario` (default) | Multi-turn long-context workload: N users maintain independent growing conversations (system prefix + user prefix + history + current input), with append-mode compaction. The core agentic-load simulator. |
| `hitrate` | Controlled prefix-cache hit-rate test: prompts with a known `[shared prefix][boundary][unique suffix]` split, prefill, then **target vs measured** hit rate from the server's Prometheus counters. |
| `trace` | KV-cache hit-rate analysis + real replay from a trace file: simulates a block-level prefix cache (LRU/FIFO eviction, budget sweep) and, when the trace carries messages, replays real requests against the endpoint. |
| `record` | Recording proxy: sits between a real agent (Claude Code, etc.) and the LLM endpoint, captures every request/response round-trip as JSONL. |
| `replay` | Replays a recorded JSONL against any endpoint with live-history mode (feeds real responses forward so KV-cache prefixes stay aligned). |

**Three subcommands:**

| Command | Purpose |
|---------|---------|
| `echobench report` | Regenerate a Markdown report (verdict + ASCII charts + findings) from a saved result JSON. |
| `echobench compare` | Side-by-side comparison of two result JSONs (TTFT/decode/hit-rate/victory summary). |
| `echobench trace-convert` | Convert external agent-trace datasets (Claude Code sessions, ShareGPT, OpenAI messages) into replayable traces. |

**Also included:**

- Command-line workflow is reachable without an LLM: `echobench-mock-server` is a FastAPI mock LLM with a trie-based prefix-cache simulator and vLLM-style `/metrics`.
- User arrival scheduling (burst / steady / Poisson), reasoning-token (thinking) detection, early abort on consecutive failures, CI-friendly exit codes (0 ok / 1 config / 2 all-failed / 3 interrupted).
- Layered configuration: **CLI args > `ECHOBENCH_*` env vars > YAML (`--config`) > defaults**.

## Real output

Each mode answers a different question:

| Mode | What it answers |
|------|------|
| `scenario` | growing conversations under load |
| `hitrate` | is the prefix cache actually working? |
| `trace` | your own traffic as the workload |
| `record` & `replay` | capture once, replay anywhere |

## Installation

From source (not published to PyPI):

```bash
git clone https://github.com/HGinkgo/EchoBench.git
cd EchoBench
pip install -e .                          # core: record / replay (lightweight, no torch)
pip install -e ".[bench]"                 # + benchmark modes (scenario / hitrate / trace): evalscope[perf], prettytable, tqdm
pip install -e ".[record]"                # + recording proxy (fastapi/uvicorn)
pip install -e ".[mock-server]"           # + mock LLM server
pip install -e ".[dev]"                   # + development tools (includes the bench stack)
```

Notes:
- **Optional benchmark stack**: the heavy `evalscope[perf]` dependency (pulls torch / transformers / modelscope) lives in the `bench` extra. A pure record/replay install needs only `aiohttp` / `httpx` / `pyyaml`. Running `--mode scenario` / `hitrate` without `bench` exits with a clear `pip install echobench[bench]` hint instead of a traceback.
- **Windows**: works out of the box — EchoBench forces UTF-8 console I/O so help text and reports (✓/✅/█) never crash on GBK code pages, and JSONL readers accept UTF-8 BOM files.
- **No GPU / CI**: `echobench-mock-server` provides a full fake endpoint (trie prefix cache + `/metrics`) — every mode except `trace`-replay runs against it; hit-rate targets are verified end-to-end.

### Container image

Build the image locally (all optional extras preinstalled):

```bash
docker build -t echobench .

# benchmark a service on the host (host networking keeps 127.0.0.1 working).
# The image bundles a tokenizer at /app/tokenizers/qwen3-0.6b; mount your own
# model directory instead when benchmarking a real model.
docker run --rm --net=host -v "$PWD/results:/app/results" \
  echobench \
  --mode scenario --endpoint http://127.0.0.1:8000/v1 --model Qwen3-0.6B \
  --tokenizer /app/tokenizers/qwen3-0.6b \
  --output /app/results/run.json
```

Runs as a non-root user, ships the bundled `examples/` traces and a local tokenizer, and writes its result history to the `/app/results` volume.

## Quick Start

All examples assume a running vLLM-style endpoint (`http://localhost:8000/v1`) and a **local tokenizer
directory** — pass the directory your server loaded the model from. It is loaded strictly offline
(no hub lookup, no download) and drives exact token counting and content generation.

### scenario — multi-user long-context workload

```bash
echobench \
  --endpoint http://localhost:8000/v1 \
  --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \   # local dir: loaded offline, exact tokenization
  --context-profile medium \           # named profile: sys=28K + usr=10K + in=5K
  --num-users 8 \
  --max-turns 20 \
  --metrics-endpoint http://localhost:8000/metrics \
  --output results.json
```

Or use a pre-configured suite that runs several (users × profile) scenarios in sequence:

```bash
echobench --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --suite standard --output results_suite.json
```

### hitrate — controlled prefix-cache hit rate

```bash
echobench --mode hitrate \
  --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --num-requests 100 --input-len 4096 --output-len 128 \
  --cache-block-size 16 \
  --hit-rate 0.5 \                  # target 50% (or --prefix-len 2048)
  --prefix-num 10 \
  --metrics-endpoint http://localhost:8000/metrics --backend vllm \
  --reset-cache
```

The request builder counts the loaded tokenizer's chat template, adjusts each prompt to the requested total token length, and checks the shared prefix against the actual token IDs. The expected hit rate accounts for complete cache blocks using `--cache-block-size`, which should match the serving engine's KV-cache block or page size. The summary prints **EXPECTED vs MEASURED** hit rate (measured from the backend's token counters — `vllm:prefix_cache_hits_total`/`queries_total` or `sglang:cached_tokens_total`/`prompt_tokens_total` — as start/end deltas) plus a per-engine breakdown.

`--hit-rate 0` (or `--prefix-len 0`) builds a **cold-cache baseline**: no shared prefix, no prefill phase, every request unique.

### trace — KV-cache analysis + real replay

```bash
# Local simulation only (no endpoint needed): hit rate at a given budget,
# plus a budget sweep to find the inflection point.
echobench --mode trace --trace-file trace.jsonl --budget-sweep

# Trace with messages → also replays real requests against the endpoint.
# --model-context-length clamps each request's max_tokens to the remaining
# window (exact tokenization when --tokenizer is given) and skips requests
# whose input alone exceeds the window with a clear error.
echobench --mode trace \
  --trace-file trace.jsonl \
  --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --model-context-length 32768 \
  --trace-users 3                    # session-aware concurrency
```

### record & replay — capture a real agent session, then replay it

```bash
# Terminal 1: start the recording proxy (agents point their base URLs here).
# Accepts OpenAI (/v1/chat/completions) AND Anthropic (/v1/messages) clients,
# translating Anthropic→OpenAI on the fly. The recording JSONL is appended
# across restarts (you'll be told how many prior entries are kept).
echobench --mode record --upstream-endpoint http://localhost:8000 \
  --proxy-port 9090 --recording session.jsonl

# Point Claude Code at the proxy, work for a while, Ctrl+C.
# On shutdown the proxy prints a Record Complete summary (entries / success /
# errors / token totals / TTFT) and writes session.jsonl.summary.json.
# Terminal 2: replay the recording against any endpoint with live history.
echobench --mode replay \
  --recording session.jsonl \
  --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --history-mode live
```

Replay extras:

- **Original timeline** — every recorded entry carries `recorded_at` (arrival
  time at the proxy). `--replay-schedule recorded --history-mode verbatim`
  releases each request at its original offset (open-loop, ignores
  `--concurrency`), reproducing the production arrival rhythm; the summary
  reports the scheduling lag.
- **Engine-side hit rate** — pass `--metrics-endpoint ... --backend sglang|vllm`
  to replay and it snapshots the counters around the run, printing the measured
  prefix-cache hit rate. PD deployments: attach only the prefill endpoint
  (P and D both report prompt counters and endpoints are summed).
- **Output-length fallback** — entries with neither `max_tokens` nor
  `max_completion_tokens` fall back to `--default-max-tokens` (default 1024)
  with a per-entry warning instead of silently inflating output.

### report & compare

```bash
echobench report results.json                       # → results.md
echobench compare run_a.json run_b.json --label-a vLLM --label-b SGLang
```

## Trace Datasets

EchoBench consumes the major trace formats used by the agent ecosystem:

| Format | Structure | Examples |
|--------|-----------|----------|
| **kvcache.ai** (native) | `{hash_ids, input_length, block_size?, user_id?}` | kvcache.ai hit-rate simulator |
| **Claude Code sessions** | line-per-message with Anthropic content blocks | Fable-5-traces, kimi-k2.6-claude-code-traces |
| **ShareGPT / Hermes** | `{conversations: [{from: human\|gpt\|system, value}]}` | vLLM & LMCache benchmarks, carnice traces, CodexBench |
| **OpenAI messages** | `{messages: [{role, content, tool_calls}]}` | generic API exports |

Convert external datasets with `trace-convert`, then run `--mode trace`:

```bash
echobench trace-convert session.jsonl sharegpt.jsonl \
  --output trace.jsonl --max-turns 4
```

Trace files you can try right away (ModelScope):

```bash
echobench trace-convert \
  https://www.modelscope.cn/datasets/Glint-Research/Fable-5-traces/... \
  ...
```

## Configuration

Precedence: **CLI args (explicit) > `ECHOBENCH_*` env vars > YAML (`--config`) > dataclass defaults.**

```bash
export ECHOBENCH_ENDPOINT=http://localhost:8000/v1
export ECHOBENCH_MODEL=qwen3
export ECHOBENCH_MAX_TURNS=20
echobench --config config.yaml       # YAML may also carry any of these keys
```

Example `config.yaml`:

```yaml
mode: scenario
context_profile: medium
num_users: 8
max_turns: 20
metrics_endpoint: http://localhost:8000/metrics
backend: vllm
```

### Context profiles & suites

A **profile** is a named context size, so you don't have to invent token counts. `--context-profile <name>` sets all three numbers at once:

| Profile | system prefix | user prefix | input / turn | base context | use it for |
|---------|--------------:|------------:|-------------:|-------------:|------------|
| `fresh`  | 4,000 | 1,500 | 1,500 | **7K** | smoke test, quick sanity check |
| `short`  | 14,000 | 5,000 | 3,000 | **22K** | short chat with a few tool calls |
| `medium` | 28,000 | 10,000 | 5,000 | **43K** | typical coding session |
| `long`   | 50,000 | 18,000 | 7,000 | **75K** | long session, many files + history |
| `full`   | 72,000 | 25,000 | 8,000 | **105K** | approaching a 100K window |
| `xl`     | 150,000 | 45,000 | 10,000 | **205K** | prefill stress (a request can dominate a step) |
| `xxl`    | 300,000 | 80,000 | 12,000 | **392K** | near the largest model windows |

Names are case-insensitive. `--context-profile medium` overrides the raw `--system-prefix-tokens / --user-prefix-tokens / --input-tokens-per-turn` flags.

A **suite** runs the (users × profiles) cross-product in sequence, writing one result file per scenario:

| Suite | user counts | profiles | turns | out/turn | scenarios |
|-------|-------------|----------|------:|---------:|----------:|
| `quick` | 1, 4, 8 | `fresh` | 10 | 256 | 3 |
| `standard` | 1, 8, 16, 32 | `medium` + `long` | 20 | 512 | 8 |
| `full` | 1, 4, 8, 16, 32, 64 | `fresh` → `full` | 30 | 512 | 30 |
| `hitrate` | 1 | `fresh` → `full` | 5 | 128 | 5 |

```bash
# one profile
echobench --mode scenario --context-profile medium --num-users 8 ...

# sweep profiles × users (writes results_<profile>_<users>u.json per scenario)
echobench --mode scenario --suite full --model-context-length 32768 ...

# raw token counts instead of a named profile
echobench --mode scenario --system-prefix-tokens 28000 \
  --user-prefix-tokens 10000 --input-tokens-per-turn 5000 ...
```

`--model-context-length` skips profiles whose base context cannot fit the model window (and clamps trace-replay `max_tokens` to what remains).

📖 Full parameter reference — every mode, every profile and all 60 parameters: `echobench --help`.

### Key options by mode

| Mode | Core options |
|------|--------------|
| All | `--endpoint --model --api-key --tokenizer --request-timeout --output --verbose --config` |
| Reliability | `--no-preflight` (skip the pre-flight probe), `--preflight-retries N` (default 3) |
| scenario | `--num-users --user-arrival --context-profile` or raw `--system-prefix-tokens/--user-prefix-tokens/--input-tokens-per-turn`, `--max-turns --max-context-tokens --compaction-prefix-increment --suite --max-consecutive-failures` |
| hitrate | `--num-requests --input-len --output-len --hit-rate` or `--prefix-len`, `--prefix-num --prefill/--no-prefill --seed` |
| record | `--upstream-endpoint --proxy-port --recording --upstream-api` |
| replay | `--recording --history-mode live\|verbatim --replay-schedule asap\|recorded --default-max-tokens` |
| trace | `--trace-file --cache-budget-tokens/--cache-budget-gb --eviction-policy --trace-block-size --budget-sweep --trace-users --kv-bytes-per-token --model-context-length` |
| Shared concurrency | `--concurrency` (request-level: hitrate/replay/trace); `--trace-users` (session-level: trace) |
| Metrics | `--metrics-endpoint` (repeatable / comma-separated; `name=url` labels) `--metrics-interval --metrics-samples --reset-cache --backend` |
| Pacing | `--user-arrival` (when sessions *join*) and `--request-rate` (requests/second, open-loop) |

### Request rate: open-loop vs closed-loop

Three different knobs, often confused:

| Knob | Controls | Semantics |
|------|----------|-----------|
| `--user-arrival burst\|steady:<s>\|poisson:<λ>` | when each **session/user joins** the benchmark | users then run their turns back-to-back |
| `--concurrency N` | **closed-loop** in-flight request cap (hitrate / replay / trace) | next request starts as soon as one finishes — the server throttles the load |
| `--request-rate R` | **open-loop** request issue rate in req/s | requests are released on a Poisson process at R req/s *regardless of completions* (the `benchmark_serving --request-rate` semantics) |

Closed-loop answers "how fast can the server go at N in flight"; open-loop answers "what happens when traffic arrives at R req/s" — the two are not interchangeable, because a closed loop can never overload the server while an open loop can.

```bash
# 40 requests arriving at 2 req/s (Poisson) — no in-flight cap
echobench --mode hitrate --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --num-requests 40 --input-len 4096 --hit-rate 0.5 \
  --request-rate 2
```

When `--request-rate` is set, `--concurrency` is ignored (true open-loop) and the summary reports the target vs achieved rate plus release skew, e.g. `Release Skew avg/max 1.2 / 8.4 ms`. Applies to `hitrate`, `replay` and `trace` real replay; `scenario` stays closed-loop multi-turn (an agent fires its next request as soon as the previous one returns).

### Multi-instance & PD-disaggregated metrics

PD-disaggregated (and plain multi-replica) services expose **one `/metrics` port per instance**. Pass them all — EchoBench polls every endpoint concurrently and merges them into one fleet-wide view: counters are summed, ratio gauges averaged, and the per-engine breakdown gains one row per instance (engine ids namespaced by endpoint):

```bash
echobench --mode scenario \
  --endpoint http://lb:9000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --metrics-endpoint prefill=http://10.0.0.1:9101/metrics \
  --metrics-endpoint decode=http://10.0.0.2:9102/metrics
```

```
|            Engine | Query Tokens | Hit Tokens | Hit Rate |
| engine prefill:0  |       41,427 |     27,520 |   66.43% |
| engine decode:0   |       40,287 |     26,752 |   66.40% |
|            TOTAL  |       81,714 |     54,272 |   66.42% |
```

`--metrics-endpoint` is repeatable and also accepts comma-separated lists and `label=url` (default label: host:port). `--reset-cache` hits every instance's reset endpoint. In a PD deployment the prefill instance usually carries the prefix-cache hits — this table shows exactly where reuse happens.

## Troubleshooting

### Tokenizer

A **local directory** is loaded strictly offline (`local_files_only=True`), transformers first, ModelScope as fallback — no hub lookup, no download, no hang. A hub id (`Qwen/Qwen3-0.6B`) still uses ModelScope first, then HuggingFace. Force one backend with `ECHOBENCH_TOKENIZER_BACKEND=transformers|modelscope`.

```
INFO:echobench:Loaded local tokenizer from /mnt/model/Qwen3-0.6B [local dir (transformers)] — vocab=151669, chat_template=yes
```

The container image bundles a known-good tokenizer, so you can isolate a tokenizer problem from an endpoint problem in one command:

```bash
docker run --rm echobench --mode scenario \
  --endpoint http://host.docker.internal:8000/v1 --model Qwen3-32B \
  --tokenizer /app/tokenizers/qwen3-0.6b --num-users 1 --max-turns 1 --no-preflight
```

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Tokenizer path '/mnt/model/X' does not exist on this machine` | the path isn't visible inside the container (missing `-v` mount) — the error lists the parent directory's contents | mount it: `-v /mnt/model:/mnt/model:ro` |
| `Failed to load a local tokenizer ... Files present: ...` | the directory has no tokenizer files (weights only), or no backend is installed | point `--tokenizer` at the directory containing `tokenizer.json` / `tokenizer_config.json` |
| `Failed to load tokenizer '<id>' from the model hub` | air-gapped host or a typo in the model id | use `--tokenizer /local/dir` |

### Pre-flight probe

Before a run, EchoBench sends one tiny request to catch a wrong endpoint/model in seconds rather than after content generation. Transport failures (connection reset while the server is still loading its weights, timeouts) are **retried with backoff** (`--preflight-retries`, default 3); 4xx rejections fail immediately. The error keeps only the exception line, not EvalScope's full aiohttp traceback:

```
[EchoBench] Pre-flight: request to http://host:8000/v1/chat/completions failed:
server rejected the probe (status=None, aiohttp.client_exceptions.ClientOSError: [Errno 104] Connection reset by peer).
  Check --endpoint / --model / --api-key, and that the server has finished loading the model.
  If the server is up and serves real traffic, re-run with --no-preflight to skip this probe.
```

If the server serves real traffic but keeps resetting this probe, add `--no-preflight`.

## Output

Every run produces:
- **JSON** (`--output`, default `results_<timestamp>.json`) — config, summary, per-user/per-turn detail (mode-specific), system metrics, timeline.
- **Markdown report** (`<output>.md`) — verdict ✅/⚠️/❌, auto-generated key findings, per-mode summary tables, ASCII TTFT scaling chart, budget sweep / real replay sections for trace mode.

Example verdict section:

```markdown
## Verdict: ✅ GOOD

- **TTFT (P50):** 180ms — instant (GOOD)
- **Decode throughput:** 114.8 tok/s — smooth (GOOD)
```

### Result history

Every run appends one compact line to `echobench_history.jsonl` (config + summary + per-user aggregates, no heavy per-turn arrays). Queryable with `jq`:

```bash
tail -n1 echobench_history.jsonl | jq '.summary.prefix_cache_token_hit_rate'
```

## Architecture

| Module | Role |
|--------|------|
| `cli.py` | Argparse entry point; mode dispatch; subcommands (report/compare/trace-convert); exit codes |
| `cli_modes.py` | Runtime workflows for record, replay, and trace modes |
| `config.py` | `BenchmarkConfig` dataclass; layered config (CLI > env > YAML); validation |
| `context_profiles.py` | Named context profiles + suites |
| `runner.py` | `BenchmarkRunner`: scenario orchestration and mode dispatch |
| `hitrate_runner.py` | Prefix-cache hit-rate execution, request lifecycle, and partial-result saving |
| `runner_common.py` | Shared EvalScope client, preflight, and error helpers |
| `result_writer.py` | JSON result, JSONL history, and Markdown artifact writing |
| `runner_output.py` | Scenario benchmark console summary rendering |
| `hitrate_output.py` | Hit-rate summary tables and performance percentiles |
| `context.py` | `UserContext`: context assembly + compaction with infinite-loop guard |
| `scheduler.py` | Burst/steady/Poisson user arrival generators |
| `player.py` | `ReplayPlayer`: streaming replay engine (live/verbatim, session-aware concurrency) |
| `trace_simulator.py` | Offline prefix-cache simulation (LRU/FIFO, budget sweep) |
| `trace_models.py` | Shared trace request and statistics data models |
| `trace_replay.py` | Real-request replay for message-bearing traces |
| `trace_converter.py` | External trace conversion (Claude Code / ShareGPT / OpenAI) |
| `recorder.py` | Recording proxy (FastAPI, Anthropic↔OpenAI translation on the fly) |
| `recording_app.py` | FastAPI routes for OpenAI and Anthropic proxy requests |
| `recording_report.py` | Recording statistics and shutdown summary |
| `translators.py` | Anthropic↔OpenAI message and tool translation, endpoint normalization |
| `streaming_translators.py` | OpenAI chunk to Anthropic SSE event translation |
| `metrics_parser.py` | Prometheus exposition parsing, backend metric maps, endpoint sample merging |
| `metrics_delta.py` | Prefix-cache counter delta and per-engine hit-rate calculations |
| `system_metrics.py` | Prometheus polling and prefix-cache metric collection |
| `mock_server.py` | Standalone mock LLM server (trie prefix cache, `/metrics`) |
| `report.py` | Markdown reports, verdicts, comparisons |

## Testing Philosophy

EchoBench simulates the **real workload of an Agent system** — not single-shot API calls but sustained multi-turn conversations that push serving backends to their limits:

- **Prefix cache effectiveness** — token-level reuse across turns (a single-request benchmark can't measure this).
- **Compaction under load** — how the system recovers when context hits the window.
- **Latency degradation** — TTFT/TPOT as context grows from 7K to 100K+ tokens.
- **Concurrent pressure** — mixed prefix states from independent user conversations.
- **Real traces** — replay actual agent sessions (Claude Code, ShareGPT, Codex) to measure the stack under the exact access patterns agents generate.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src/ tests/
```

CI (`.github/workflows/ci.yml`): ruff lint, the test suite on Linux (3.10–3.13) + Windows/macOS, and a packaging smoke test (build → `twine check` → install the wheel in a clean venv → run both entry points).

## License

Apache License 2.0
