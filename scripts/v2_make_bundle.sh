#!/bin/sh
# Pack v2 code + data for Colab: outputs/v2/<name>. Usage: scripts/v2_make_bundle.sh [name.tar.gz] [start.pt]
# With start.pt, its weights go along as start.pt (src.v2.train --init).
# Refuses to run with uncommitted changes in src/, so the bundle always matches a git commit (v1 lesson I-series).
set -e
NAME="${1:-floorplan-v2-bundle.tar.gz}"
START="$2"
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain -- src scripts)" ]; then
  echo "uncommitted changes in src/ or scripts/: commit first" >&2; exit 1
fi
mkdir -p outputs/v2
git rev-parse HEAD > outputs/v2/COMMIT
EXTRA=COMMIT
if [ -n "$START" ]; then cp "$START" outputs/v2/start.pt; EXTRA="COMMIT start.pt"; fi
tar -czf "outputs/v2/$NAME" \
  -s ",^,floorplan-diffusion/," \
  src/__init__.py src/data src/utils src/v2 scripts/v2_outline_eval.py scripts/v2_outline_check.py \
  data/processed/v2/floors.jsonl data/processed/v2/meta.json \
  -C outputs/v2 $EXTRA
rm -f outputs/v2/start.pt
echo "bundle for commit $(cat outputs/v2/COMMIT):"; ls -lh "outputs/v2/$NAME"
