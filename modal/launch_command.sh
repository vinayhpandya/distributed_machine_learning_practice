#!/bin/bash

export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_DEBUG=INFO

torchrun --nnodes=1 --nproc-per-node=2 training.py