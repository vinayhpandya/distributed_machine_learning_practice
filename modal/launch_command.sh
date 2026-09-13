#!/bin/bash

export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_DEBUG=DEBUG

# TRAIN_STRATEGY: "ddp" (default) or "fsdp"
# BENCHMARK_STEPS: if set, caps training to a short run for timing comparisons
# ENABLE_PROFILER: "true" to enable torch.profiler tracing (off by default)
export TRAIN_STRATEGY="${TRAIN_STRATEGY:-ddp}"
export BENCHMARK_STEPS="${BENCHMARK_STEPS:-}"
export ENABLE_PROFILER="${ENABLE_PROFILER:-false}"
# SMOKE_TEST: tiny (~5-step) real run that still saves+pushes -- validates the
# save/push path before committing to a full run.
export SMOKE_TEST="${SMOKE_TEST:-false}"

echo "TRAIN_STRATEGY=${TRAIN_STRATEGY} BENCHMARK_STEPS=${BENCHMARK_STEPS:-<unset>} ENABLE_PROFILER=${ENABLE_PROFILER} SMOKE_TEST=${SMOKE_TEST}"

torchrun --nnodes=1 --nproc-per-node=2 training.py