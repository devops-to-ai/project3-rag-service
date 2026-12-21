#!/usr/bin/env bash
set -euo pipefail

for size in 400 800 1200; do
  RAG_CHUNK_SIZE=$size RAG_CHUNK_OVERLAP=$((size / 7)) python -m rag.ingest > /dev/null
  for k in 2 4 6; do
    echo "chunk_size=$size top_k=$k"
    RAG_CHUNK_SIZE=$size RAG_TOP_K=$k python -m rag.evaluate --output reports/sweep_${size}_${k}.json \
      | grep -E 'hit_rate|mrr|pass_through|refusal'
  done
done
