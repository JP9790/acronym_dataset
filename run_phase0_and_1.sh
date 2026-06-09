#!/usr/bin/env bash
# Phase 0 + Phase 1 setup for Contact-GraspNet training with custom CAD meshes.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== Phase 0: dataset skeleton + acronym_tools ==="
python3 acronym_dataset/setup_phase0.py --dataset "$ROOT/datasets/forge_acronym"

echo ""
echo "=== Phase 1: prepare meshes from stl_files/ ==="
python3 acronym_dataset/prepare_meshes.py \
  --config acronym_dataset/config/objects.yaml \
  --output "$ROOT/datasets/forge_acronym"

echo ""
echo "Done. Inspect: $ROOT/datasets/forge_acronym/manifest.json"
