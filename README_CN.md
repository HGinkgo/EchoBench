# EchoBench

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

面向 vLLM 和 SGLang 的请求录制与压测工具。它可以录制线上多模态、工具调用和 Agent 多轮请求，再回放到推理引擎，也可以构造指定前缀缓存命中率的压测请求。

[English](README.md)

## 功能

- **录制请求**：通过代理转发 OpenAI 或 Anthropic API 请求，并保存请求与流式响应。
- **回放请求**：将录制文件或转换后的 Agent 数据集回放到推理引擎，统计延迟、吞吐和缓存指标。
- **固定命中率压测**：按目标命中率构造请求，并通过引擎的 Prometheus 指标核对实测结果。
- **转换外部数据集**：支持 Claude Code、ShareGPT/Hermes 和 OpenAI messages JSONL。
- **离线缓存模拟**：根据请求块哈希估算缓存命中率，并扫描不同缓存预算。

## 安装

需要 Python 3.10 或更新版本。

```bash
git clone https://github.com/HGinkgo/EchoBench.git
cd EchoBench
pip install -e "[record,bench]"
```

`record` 安装录制代理依赖，`bench` 安装命中率压测依赖。开发环境使用 `pip install -e ".[dev]"`。

## 快速开始

### 录制线上请求

```bash
echobench --mode record \
  --upstream-endpoint http://localhost:8000 \
  --proxy-port 9090 \
  --recording session.jsonl
```

将 Agent 的 API 地址指向 `http://localhost:9090`。结束录制后，使用生成的 JSONL 文件回放。

### 回放请求

```bash
echobench --mode replay \
  --recording session.jsonl \
  --endpoint http://localhost:8000/v1 \
  --model Qwen3-32B
```

默认使用 live history，将目标引擎的实际回复用于后续轮次。使用 `--history-mode verbatim` 可按录制内容回放。

### 构造固定命中率请求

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

`--hit-rate` 指定目标共享前缀比例。要核对实测命中率，需要提供引擎的 Prometheus 指标地址。

### 转换并回放外部数据集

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

### 离线缓存模拟

```bash
echobench --mode trace \
  --trace-file workload.jsonl \
  --cache-budget-gb 16 \
  --budget-sweep
```

离线模拟用于估算缓存预算下的命中率。实际引擎命中率以在线压测时采集的引擎指标为准。

## 结果与开发

压测结果保存为 JSON，并生成 Markdown 报告。`echobench report` 可重新生成报告，`echobench compare` 可比较两次运行。

```bash
pytest
ruff check src/ tests/
```

更多参数可运行 `echobench --help` 查看。

## License

Apache License 2.0
