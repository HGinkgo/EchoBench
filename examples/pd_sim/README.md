# Multi-instance metrics example

This example runs two vLLM instances behind a round-robin proxy and checks that EchoBench aggregates their Prometheus metrics.

On the inference server:

```bash
bash examples/pd_sim/start_pd_sim.sh
```

After both instances are ready, run a hit-rate test from the client:

```bash
echobench --mode hitrate \
  --endpoint http://<server>:9150/v1 \
  --model qwen3 \
  --metrics-endpoint prefill=http://<server>:9155/metrics \
  --metrics-endpoint decode=http://<server>:9156/metrics \
  --num-requests 40 \
  --input-len 4096 \
  --hit-rate 0.5 \
  --prefix-num 2 \
  --output-len 32 \
  --concurrency 4 \
  --reset-cache
```

The report includes per-instance metrics and a combined total. Stop the containers with:

```bash
docker rm -f echobench-pd-a echobench-pd-b echobench-rr
```
