#!/usr/bin/env bash
# Print the indices of the N least-used GPUs with at least 70 GB of memory (default N=1), comma separated.
# Use as: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(bash pick_gpu.sh) python ...
n="${1:-1}"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
  | awk -F', ' '$3 > 70000 {print $2, $1}' | sort -n | head -n "$n" | awk '{print $2}' | paste -sd, -
