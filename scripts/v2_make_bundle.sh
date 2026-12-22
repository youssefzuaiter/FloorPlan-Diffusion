#!/bin/sh
# Pack v2 code + data for Colab: outputs/v2/floorplan-v2-bundle.tar.gz (upload it to the top of My Drive).
# Refuses to run with uncommitted changes in src/, so the bundle always matches a git commit (v1 lesson I-series).
set -e
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain -- src scripts)" ]; then
  echo "uncommitted changes in src/ or scripts/: commit first" >&2; exit 1
fi
mkdir -p outputs/v2
git rev-parse HEAD > outputs/v2/COMMIT
tar -czf outputs/v2/floorplan-v2-bundle.tar.gz \
  -s ",^,floorplan-diffusion/," \
  src/__init__.py src/data src/utils src/v2 \
  data/processed/v2/floors.jsonl data/processed/v2/meta.json \
  -C outputs/v2 COMMIT
echo "bundle for commit $(cat outputs/v2/COMMIT):"; ls -lh outputs/v2/floorplan-v2-bundle.tar.gz
