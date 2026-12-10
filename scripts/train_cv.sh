#!/usr/bin/env bash
set -euo pipefail

for split in random scaffold; do
  for fold in 0 1 2 3 4; do
    for seed in 0 1; do
      smell-train \
        --data artifacts/dataset \
        --config configs/base.yaml \
        --split "${split}" \
        --fold "${fold}" \
        --seed "${seed}"
    done
  done
done
