#!/usr/bin/env bash
set -euo pipefail

# Month 4 RunPod Master A/B/C/D Benchmark Runner (1x RTX 4090 / L4, ~90 min, ~$0.75-$1.50)
export HF_HUB_ENABLE_HF_TRANSFER=1
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
mkdir -p results

echo "=== [1/6] Install deps & compile Linux C++ (-O3) hot path ==="
pip install -q hf_transfer vllm transformers accelerate fastapi uvicorn httpx py-spy tabulate
g++ -O3 -shared -fPIC -o native/fast_ops.so native/fast_ops.cpp

echo "=== [2/6] Pre-generate deterministic workload traces ==="
python runpod/generate_traces.py --out-dir runpod/traces

wait_health() {
  for _ in $(seq 1 90); do
    curl -sf http://127.0.0.1:8000/health >/dev/null && return 0
    sleep 2
  done
  echo "Server failed healthcheck!" && exit 1
}

run_suite() {
  local NAME=$1
  local STYLE=$2
  for RATE in 1 2 4 8; do
    python runpod/bench_client.py --api-style "$STYLE" --model "$MODEL_ID" \
      --trace runpod/traces/trace_poisson_mixed.jsonl --rate "$RATE" --max-duration 45 \
      --out "results/${NAME}_mixed_r${RATE}.json"
  done
  python runpod/bench_client.py --api-style "$STYLE" --model "$MODEL_ID" \
    --trace runpod/traces/trace_shared_prefix.jsonl --rate 4 --max-duration 45 \
    --out "results/${NAME}_prefix.json"
  python runpod/bench_client.py --api-style "$STYLE" --model "$MODEL_ID" \
    --trace runpod/traces/trace_cancellation.jsonl --rate 4 --max-duration 45 \
    --out "results/${NAME}_cancel.json"
}

echo "=== [3/6] Engine A: Naive HuggingFace generate() Baseline ==="
HF_MODEL_ID="$MODEL_ID" uvicorn runpod.naive_hf_server:app --host 127.0.0.1 --port 8000 &
PID=$!
wait_health
run_suite "engineA_hf" "mini"
kill "$PID" && wait "$PID" || true
sleep 3

echo "=== [4/6] Engine B/C: mini-vllm Continuous Batching + CUDA Graphs + C++ ==="
uvicorn engine.server:app --host 127.0.0.1 --port 8000 &
PID=$!
wait_health
py-spy record -o results/mini_vllm_cpu.svg --pid "$PID" --duration 15 &
run_suite "engineC_mini_vllm" "mini"
curl -s http://127.0.0.1:8000/v1/stats > results/mini_vllm_final_stats.json
kill "$PID" && wait "$PID" || true
sleep 3

echo "=== [5/6] Engine D: Production vLLM V1 Ceiling ==="
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_ID" --dtype bfloat16 --enable-prefix-caching --port 8000 &
PID=$!
wait_health
run_suite "engineD_vllm" "openai"
kill "$PID" && wait "$PID" || true

echo "=== [6/6] Bundling Month 4 Benchmarks ==="
tar -czf month4_benchmarks.tar.gz results/*.json results/*.svg
ls -lh month4_benchmarks.tar.gz
echo "DONE! Download month4_benchmarks.tar.gz locally and TERMINATE THIS POD IMMEDIATELY."
