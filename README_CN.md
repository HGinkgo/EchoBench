# EchoBench

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/HGinkgo/EchoBench/blob/main/LICENSE)

面向 LLM 推理服务（vLLM / SGLang / MindIE / vllm-ascend）的性能基准测试工具，聚焦**真实 Agent 工作负载**：多轮对话、长上下文、前缀缓存密集流量。

📖 [English](README.md) · 完整参数参考（每种模式、每个上下文档位、全部 60 个参数）：`echobench --help`

基于 [EvalScope](https://github.com/modelscope/evalscope) 的 perf 基础设施，EchoBench 衡量推理栈在真实编码 Agent 冲击下的表现：上下文增长、轮次间共享前缀、工具调用、并发会话。

EchoBench 基于 [ClawPerf](https://github.com/ucm-system/ClawPerf)（Apache-2.0），包含 SGLang 兼容修复与仓库精简。

## 特性

**5 种基准模式，统一 CLI：**

| 模式 | 作用 |
|------|------|
| `scenario`（默认） | 多轮长上下文负载：N 个用户各自维护独立增长的对话（系统前缀 + 用户前缀 + 历史 + 当前输入），带追加式压缩。核心 Agent 负载模拟器。 |
| `hitrate` | 受控前缀缓存命中率测试：构造 `[共享前缀][边界][唯一后缀]` 提示，预填充后对比**目标 vs 实测**命中率（取自服务端 Prometheus 计数器）。 |
| `trace` | KV-cache 命中率分析 + 真实回放：本地模拟块级前缀缓存（LRU/FIFO 驱逐、预算扫描）；trace 含 messages 时对端点发真实请求。 |
| `record` | 录制代理：坐在真实 Agent（Claude Code 等）与 LLM 端点之间，把每个请求/响应往返录成 JSONL。 |
| `replay` | 回放录制的 JSONL 到任意端点，支持 live-history 模式（把真实响应回填历史，保证跨模型 KV-cache 前缀对齐）。 |

**3 个子命令：**

| 命令 | 用途 |
|------|------|
| `echobench report` | 从结果 JSON 重新生成 Markdown 报告（结论 + ASCII 图表 + 自动发现）。 |
| `echobench compare` | 两个结果 JSON 并排对比（TTFT/decode/命中率）。 |
| `echobench trace-convert` | 把外部 Agent trace 数据集（Claude Code 会话、ShareGPT、OpenAI messages）转换为可回放 trace。 |

**其他能力：** 无需 LLM 即可跑通命令行流程的 `echobench-mock-server`（FastAPI 模拟 LLM，带 trie 前缀缓存模拟与 vLLM 风格 `/metrics`）；用户到达调度（burst/steady/Poisson）；推理 token（thinking）检测；连续失败提前中止；CI 友好退出码（0 成功 / 1 配置错误 / 2 全部失败 / 3 中断）；分层配置 **CLI 参数 > `ECHOBENCH_*` 环境变量 > YAML（`--config`）> 默认值**。

## 真实运行输出

每种模式回答一个不同的问题：

| 模式 | 回答什么 |
|------|------|
| `scenario` | 负载下不断增长的会话 |
| `hitrate` | 前缀缓存到底有没有生效 |
| `trace` | 用你自己的流量当负载 |
| `record` & `replay` | 录一次，随处回放 |

## 安装

从源码安装（未发布到 PyPI）：

```bash
git clone https://github.com/HGinkgo/EchoBench.git
cd EchoBench
pip install -e .                          # 核心：record / replay（轻量，不含 torch）
pip install -e ".[bench]"                 # + 发压模式（scenario / hitrate / trace）：evalscope[perf]、prettytable、tqdm
pip install -e ".[record]"                # + 录制代理（fastapi/uvicorn）
pip install -e ".[mock-server]"           # + 模拟 LLM 服务
pip install -e ".[dev]"                   # + 开发工具（含 bench 发压栈）
```

说明：
- **发压栈可选**：重量级依赖 `evalscope[perf]`（会引入 torch / transformers / modelscope）放在 `bench` extra 中。纯 record/replay 安装只需 `aiohttp` / `httpx` / `pyyaml`。未装 `bench` 时运行 `--mode scenario` / `hitrate` 会给出清晰的 `pip install echobench[bench]` 提示并退出，而非裸 traceback。
- **Windows**：开箱即用 —— EchoBench 强制 UTF-8 控制台 I/O，帮助文本与报告（✓/✅/█）在 GBK 代码页下不会崩溃，JSONL 读取接受 UTF-8 BOM 文件。
- **无 GPU / CI**：`echobench-mock-server` 提供完整的假端点（trie 前缀缓存 + `/metrics`）——除 `trace` 回放外的所有模式都能对着它跑；命中率目标经过端到端验证。

### 容器镜像

本地构建镜像（预装全部可选依赖）：

```bash
docker build -t echobench .

# 压测宿主机上的服务（host 网络保证 127.0.0.1 可用）。
# 镜像内置 tokenizer 位于 /app/tokenizers/qwen3-0.6b；压测真实模型时
# 改为挂载你自己的模型目录。
docker run --rm --net=host -v "$PWD/results:/app/results" \
  echobench \
  --mode scenario --endpoint http://127.0.0.1:8000/v1 --model Qwen3-0.6B \
  --tokenizer /app/tokenizers/qwen3-0.6b \
  --output /app/results/run.json
```

以非 root 用户运行，内置 `examples/` trace 与本地 tokenizer，结果历史写入 `/app/results` 卷。

## 快速开始

以下示例假设已有 vLLM 风格端点（`http://localhost:8000/v1`）。

### scenario — 多用户长上下文负载

```bash
echobench \
  --endpoint http://localhost:8000/v1 \
  --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --context-profile medium \        # 命名档位：sys=28K + usr=10K + in=5K
  --num-users 8 \
  --max-turns 20 \
  --metrics-endpoint http://localhost:8000/metrics \
  --output results.json
```

或使用预置套件（依次运行多个 users × profile 场景）：

```bash
echobench --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --suite standard --output results_suite.json
```

### hitrate — 受控前缀缓存命中率

```bash
echobench --mode hitrate \
  --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --num-requests 100 --input-len 4096 --output-len 128 \
  --hit-rate 0.5 \                  # 目标 50%（或用 --prefix-len 2048）
  --prefix-num 10 \
  --metrics-endpoint http://localhost:8000/metrics --backend vllm \
  --reset-cache
```

摘要输出**目标 vs 实测**命中率（实测来自后端 token 计数器的前后差值——vLLM 的 `prefix_cache_hits_total`/`queries_total`，SGLang 的 `cached_tokens_total`/`prompt_tokens_total`）及按引擎分解。

`--hit-rate 0`（或 `--prefix-len 0`）构造**冷缓存基线**：无共享前缀、跳过预填充阶段，每条请求都唯一。

### trace — KV-cache 分析 + 真实回放

```bash
# 仅本地模拟（无需端点）：给定预算下的命中率，以及找拐点的预算扫描。
echobench --mode trace --trace-file trace.jsonl --budget-sweep

# trace 带 messages → 同时对端点发真实请求回放。
# --model-context-length 会把每个请求的 max_tokens 裁剪到剩余窗口
# （给了 --tokenizer 时精确分词），仅输入就超窗的请求会被明确跳过。
echobench --mode trace \
  --trace-file trace.jsonl \
  --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --model-context-length 32768 \
  --trace-users 3                    # 会话级并发
```

### record & replay — 录制真实 Agent 会话再回放

```bash
# 终端 1：启动录制代理（Agent 把 base URL 指向这里）。
# 同时接受 OpenAI（/v1/chat/completions）与 Anthropic（/v1/messages）客户端，
# Anthropic→OpenAI 实时互译。录制文件跨重启追加（会提示保留了已有条数）。
echobench --mode record --upstream-endpoint http://localhost:8000 \
  --proxy-port 9090 --recording session.jsonl

# 把 Claude Code 指向代理，工作一会儿，Ctrl+C。
# 代理停止时打印 Record Complete 汇总（条数/成功/失败/token 总量/TTFT），
# 并写出 session.jsonl.summary.json。
# 终端 2：用 live 历史模式回放到任意端点。
echobench --mode replay \
  --recording session.jsonl \
  --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --history-mode live
```

回放增强：

- **原始时间轴**——每条录制带 `recorded_at`（到达代理的时刻）。
  `--replay-schedule recorded --history-mode verbatim` 按原始到达偏移逐条
  释放请求（开环，忽略 `--concurrency`），还原线上发压节奏；摘要给出调度偏差。
- **引擎侧命中率**——回放时传 `--metrics-endpoint ... --backend sglang|vllm`，
  会在运行前后快照计数器并打印实测前缀缓存命中率。PD 部署只挂 prefill
  端点（P/D 都上报 prompt 计数器，多端点是求和的）。
- **输出长度兜底**——条目既无 `max_tokens` 也无 `max_completion_tokens` 时，
  退回 `--default-max-tokens`（默认 1024）并逐条告警，不再静默膨胀输出。

### report & compare

```bash
echobench report results.json                       # → results.md
echobench compare run_a.json run_b.json --label-a vLLM --label-b SGLang
```

## Trace 数据集支持

EchoBench 支持 Agent 生态的主流 trace 格式：

| 格式 | 结构 | 代表数据集 |
|------|------|-----------|
| **kvcache.ai**（原生） | `{hash_ids, input_length, block_size?, user_id?}` | kvcache.ai 命中率模拟器 |
| **Claude Code 会话** | 每行一条消息（Anthropic content blocks） | Fable-5-traces、kimi-k2.6-claude-code-traces |
| **ShareGPT / Hermes** | `{conversations: [{from: human\|gpt\|system, value}]}` | vLLM 与 LMCache 基准、carnice、CodexBench |
| **OpenAI messages** | `{messages: [{role, content, tool_calls}]}` | 通用 API 导出 |

外部数据集先转换再回放：

```bash
echobench trace-convert session.jsonl sharegpt.jsonl \
  --output trace.jsonl --max-turns 4
```

ModelScope 上可直接体验的数据集：`Glint-Research/Fable-5-traces`、`armand0e/kimi-k2.6-claude-code-traces`、`kai-os/carnice-glm5-hermes-traces`、`Inferact/codex_swebenchpro_traces` 等（Claude Code 与 ShareGPT 格式均已实测验证）。

## 配置

优先级：**CLI 参数（显式传入）> `ECHOBENCH_*` 环境变量 > YAML（`--config`）> dataclass 默认值。**

```bash
export ECHOBENCH_ENDPOINT=http://localhost:8000/v1
export ECHOBENCH_MODEL=qwen3
export ECHOBENCH_MAX_TURNS=20
echobench --config config.yaml
```

示例 `config.yaml`：

```yaml
mode: scenario
context_profile: medium
num_users: 8
max_turns: 20
metrics_endpoint: http://localhost:8000/metrics
backend: vllm
```

### 上下文档位与套件

**档位（profile）** 就是「命名的上下文大小」，免去自己拼 token 数。`--context-profile <名称>` 一次性设定三个数字：

| 档位 | 系统前缀 | 用户前缀 | 每轮输入 | 基础上下文 | 适用场景 |
|------|--------:|--------:|--------:|----------:|----------|
| `fresh`  | 4,000 | 1,500 | 1,500 | **7K** | 冒烟测试、快速自检 |
| `short`  | 14,000 | 5,000 | 3,000 | **22K** | 短对话 + 少量工具调用 |
| `medium` | 28,000 | 10,000 | 5,000 | **43K** | 典型编码会话 |
| `long`   | 50,000 | 18,000 | 7,000 | **75K** | 长会话、多文件 + 长历史 |
| `full`   | 72,000 | 25,000 | 8,000 | **105K** | 接近 100K 窗口 |
| `xl`     | 150,000 | 45,000 | 10,000 | **205K** | 预填充压力测试（单请求可能主导一步） |
| `xxl`    | 300,000 | 80,000 | 12,000 | **392K** | 接近最大模型窗口 |

档位名大小写不敏感。`--context-profile medium` 会覆盖原生的 `--system-prefix-tokens / --user-prefix-tokens / --input-tokens-per-turn`。

**套件（suite）** 会按序跑完（并发用户 × 档位）的笛卡尔积，每个场景各写一份结果文件：

| 套件 | 并发用户 | 档位 | 轮数 | 每轮输出 | 场景数 |
|------|----------|------|-----:|---------:|-------:|
| `quick` | 1, 4, 8 | `fresh` | 10 | 256 | 3 |
| `standard` | 1, 8, 16, 32 | `medium` + `long` | 20 | 512 | 8 |
| `full` | 1, 4, 8, 16, 32, 64 | `fresh` → `full` | 30 | 512 | 30 |
| `hitrate` | 1 | `fresh` → `full` | 5 | 128 | 5 |

```bash
# 单个档位
echobench --mode scenario --context-profile medium --num-users 8 ...

# 扫描「档位 × 并发」（每个场景写 results_<档位>_<用户数>u.json）
echobench --mode scenario --suite full --model-context-length 32768 ...

# 不用档位，直接写原始 token 数
echobench --mode scenario --system-prefix-tokens 28000 \
  --user-prefix-tokens 10000 --input-tokens-per-turn 5000 ...
```

`--model-context-length` 会跳过基础上下文放不进模型窗口的档位（并把 trace 回放的 `max_tokens` 裁剪到剩余窗口）。

📖 完整参数参考 —— 每种模式、每个档位、全部 60 个参数：`echobench --help`。

### 各模式关键参数

| 模式 | 核心参数 |
|------|----------|
| 全部 | `--endpoint --model --api-key --tokenizer --request-timeout --output --verbose --config` |
| 可靠性 | `--no-preflight`（跳过预检探针）、`--preflight-retries N`（默认 3） |
| scenario | `--num-users --user-arrival --context-profile` 或原生 `--system-prefix-tokens/--user-prefix-tokens/--input-tokens-per-turn`，`--max-turns --max-context-tokens --compaction-prefix-increment --suite --max-consecutive-failures` |
| hitrate | `--num-requests --input-len --output-len --hit-rate` 或 `--prefix-len`，`--prefix-num --prefill/--no-prefill --seed` |
| record | `--upstream-endpoint --proxy-port --recording --upstream-api` |
| replay | `--recording --history-mode live\|verbatim --replay-schedule asap\|recorded --default-max-tokens` |
| trace | `--trace-file --cache-budget-tokens/--cache-budget-gb --eviction-policy --trace-block-size --budget-sweep --trace-users --kv-bytes-per-token --model-context-length` |
| 共享并发 | `--concurrency`（请求级：hitrate/replay/trace）；`--trace-users`（会话级：trace） |
| 指标 | `--metrics-endpoint`（可重复 / 逗号分隔；支持 `名称=url` 标签）`--metrics-interval --metrics-samples --reset-cache --backend` |
| 节奏控制 | `--user-arrival`（会话**加入**时机）与 `--request-rate`（请求/秒，开环） |

### 请求频率：开环 vs 闭环

三个容易混淆的旋钮：

| 旋钮 | 控制什么 | 语义 |
|------|----------|------|
| `--user-arrival burst\|steady:<秒>\|poisson:<λ>` | 每个**会话/用户何时加入**压测 | 加入后该用户各轮请求背靠背发送 |
| `--concurrency N` | **闭环**在途请求上限（hitrate / replay / trace） | 一个请求完成才发下一个 —— 服务端自身限速 |
| `--request-rate R` | **开环**请求发出速率（req/s） | 按泊松过程以 R req/s 发请求，**与是否完成无关**（等同 `benchmark_serving --request-rate` 语义） |

闭环回答"服务端在 N 并发下能跑多快"；开环回答"当流量以 R req/s 到达时会发生什么"——两者不可互换，因为闭环永远不会压垮服务端，开环会。

```bash
# 40 个请求以 2 req/s（泊松）到达 —— 不限制在途数量
echobench --mode hitrate --endpoint http://localhost:8000/v1 --model Qwen3-32B \
  --tokenizer /mnt/model/Qwen3-32B \
  --num-requests 40 --input-len 4096 --hit-rate 0.5 \
  --request-rate 2
```

设置 `--request-rate` 后 `--concurrency` 会被忽略（真开环），摘要会给出目标 vs 实测速率与发送偏差，例如 `Release Skew avg/max 1.2 / 8.4 ms`。适用于 `hitrate`、`replay` 与 `trace` 真实回放；`scenario` 保持闭环多轮语义（Agent 在上一个请求返回后立刻发下一个）。

### 多实例 / PD 分离服务的指标采集

PD 分离（以及普通多副本）服务会**每个实例暴露一个 `/metrics` 端口**。把它们全部传入——EchoBench 并发轮询所有端点并聚合成一个全局视图：计数器求和、比率类指标取均值、per-engine 明细按实例分行（引擎号带端点命名空间）：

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

`--metrics-endpoint` 可重复指定，也接受逗号分隔列表和 `标签=url`（默认标签为 host:port）。`--reset-cache` 会对每个实例的 reset 端口逐一重置。PD 部署中前缀缓存命中通常发生在 prefill 实例——这张表能直接看出复用发生在哪里。

## 常见问题排查

### Tokenizer

**本地目录**一律严格离线加载（`local_files_only=True`），优先 transformers，失败再试 ModelScope——不查 hub、不下载、不卡住。hub 模型 id（如 `Qwen/Qwen3-0.6B`）则优先 ModelScope，再试 HuggingFace。可用 `ECHOBENCH_TOKENIZER_BACKEND=transformers|modelscope` 强制指定后端。

```
INFO:echobench:Loaded local tokenizer from /mnt/model/Qwen3-0.6B [local dir (transformers)] — vocab=151669, chat_template=yes
```

镜像里内置了一份可用的 tokenizer，可以用一条命令把"tokenizer 问题"和"端点问题"区分开：

```bash
docker run --rm echobench --mode scenario \
  --endpoint http://host.docker.internal:8000/v1 --model Qwen3-32B \
  --tokenizer /app/tokenizers/qwen3-0.6b --num-users 1 --max-turns 1 --no-preflight
```

| 现象 | 原因 | 解决 |
|------|------|------|
| `Tokenizer path '/mnt/model/X' does not exist on this machine` | 容器内看不到该路径（漏挂载）；报错会列出父目录内容 | 挂载：`-v /mnt/model:/mnt/model:ro` |
| `Failed to load a local tokenizer ... Files present: ...` | 目录里没有 tokenizer 文件（只有权重），或后端未安装 | 指向含 `tokenizer.json` / `tokenizer_config.json` 的目录 |
| `Failed to load tokenizer '<id>' from the model hub` | 离线机器或模型 id 写错 | 改用 `--tokenizer /本地目录` |

### 预检探针（pre-flight）

正式跑之前 EchoBench 会发一个极小请求做预检，几秒内就能发现 endpoint/模型写错，而不是等到生成完内容才发现整轮全错。**传输类失败**（服务还在加载权重导致的连接被重置、超时）会带退避重试（`--preflight-retries`，默认 3 次）；4xx 则立即失败。报错只保留异常行，不再打印 EvalScope 的整段 aiohttp traceback：

```
[EchoBench] Pre-flight: request to http://host:8000/v1/chat/completions failed:
server rejected the probe (status=None, aiohttp.client_exceptions.ClientOSError: [Errno 104] Connection reset by peer).
  Check --endpoint / --model / --api-key, and that the server has finished loading the model.
  If the server is up and serves real traffic, re-run with --no-preflight to skip this probe.
```

若服务实际可用、但总是重置这个探针，加上 `--no-preflight` 即可跳过。

## 输出

每次运行生成：
- **JSON**（`--output`，默认 `results_<timestamp>.json`）— 配置、摘要、按用户/按轮明细（模式相关）、系统指标、时间线。
- **Markdown 报告**（`<output>.md`）— 结论 ✅/⚠️/❌、自动关键发现、各模式汇总表、ASCII TTFT 缩放图；trace 模式含预算扫描与真实回放小节。

示例结论：

```markdown
## Verdict: ✅ GOOD

- **TTFT (P50):** 180ms — instant (GOOD)
- **Decode throughput:** 114.8 tok/s — smooth (GOOD)
```

### 结果历史

每次运行向 `echobench_history.jsonl` 追加一行紧凑记录（配置 + 摘要 + 按用户聚合，不含逐轮大数组），可用 `jq` 查询：

```bash
tail -n1 echobench_history.jsonl | jq '.summary.prefix_cache_token_hit_rate'
```

## 架构

| 模块 | 职责 |
|------|------|
| `cli.py` | argparse 入口；模式分发；子命令（report/compare/trace-convert）；退出码 |
| `cli_modes.py` | record、replay、trace 模式的执行流程 |
| `config.py` | `BenchmarkConfig`；分层配置（CLI > env > YAML）；校验 |
| `context_profiles.py` | 命名上下文档位与套件 |
| `runner.py` | `BenchmarkRunner`：scenario 编排与模式分发 |
| `hitrate_runner.py` | 前缀缓存命中率压测、请求生命周期与部分结果保存 |
| `runner_common.py` | EvalScope 客户端、预检查与错误处理公共逻辑 |
| `result_writer.py` | JSON 结果、JSONL 历史及 Markdown 报告写入 |
| `runner_output.py` | 场景压测终端汇总报告渲染 |
| `hitrate_output.py` | 命中率压测汇总表与性能分位数展示 |
| `context.py` | `UserContext`：上下文组装 + 带死循环防护的压缩 |
| `scheduler.py` | burst/steady/Poisson 用户到达生成器 |
| `player.py` | `ReplayPlayer`：流式回放引擎（live/verbatim、会话级并发） |
| `trace_simulator.py` | 离线前缀缓存模拟（LRU/FIFO、预算扫描） |
| `trace_models.py` | trace 请求与统计信息共享数据模型 |
| `trace_replay.py` | 含 messages 的 trace 真实请求回放 |
| `trace_converter.py` | 外部 trace 转换（Claude Code / ShareGPT / OpenAI） |
| `recorder.py` | 录制代理（FastAPI，Anthropic↔OpenAI 在线翻译） |
| `recording_app.py` | OpenAI 与 Anthropic 代理请求的 FastAPI 路由 |
| `recording_report.py` | 录制统计与退出摘要 |
| `translators.py` | Anthropic↔OpenAI 消息/工具翻译、端点归一化 |
| `streaming_translators.py` | OpenAI 流式 chunk 到 Anthropic SSE 事件的转换 |
| `metrics_parser.py` | Prometheus 文本解析、后端指标映射、端点样本合并 |
| `metrics_delta.py` | 前缀缓存计数器差值与按引擎命中率计算 |
| `system_metrics.py` | Prometheus 轮询与前缀缓存指标采集 |
| `mock_server.py` | 独立模拟 LLM 服务（trie 前缀缓存、`/metrics`） |
| `report.py` | Markdown 报告、结论、对比 |

## 测试哲学

EchoBench 模拟**真实 Agent 系统的工作负载**——不是单次 API 调用，而是持续多轮对话挤压推理后端：

- **前缀缓存有效性**——跨轮 token 级复用（单请求基准无法测量）。
- **压缩压力**——上下文到达窗口上限时系统如何恢复。
- **延迟退化**——上下文从 7K 增长到 100K+ 时 TTFT/TPOT 的变化。
- **并发压力**——独立用户会话产生的混合前缀状态。
- **真实 trace**——回放真实 Agent 会话（Claude Code、ShareGPT、Codex），让堆栈承受 Agent 产生的确切访问模式。

## 开发

```bash
pip install -e ".[dev]"
pytest
ruff check src/ tests/
```

CI（`.github/workflows/ci.yml`）：ruff 静态检查；Linux（3.10–3.13）+ Windows/macOS 全量测试；打包烟测（构建 → `twine check` → 干净 venv 安装 wheel → 跑两个入口命令）。

## License

Apache License 2.0
