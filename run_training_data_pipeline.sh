#!/usr/bin/env bash
# Full Contact-GraspNet training-data pipeline for forge components + CTAG gripper.
# Run on a machine with enough CPU/GPU/RAM. Steps are numbered; skip completed ones.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATASET="$ROOT/datasets/forge_acronym"
CONDA_ENV="${CONDA_ENV:-contact_graspnet}"

echo "Workspace: $ROOT"
echo "Dataset:   $DATASET"
echo ""
echo "Activate env first:  conda activate $CONDA_ENV"
echo ""

cat <<'EOF'
# ─── Install extras (once) ───────────────────────────────────────────────
pip install pymeshfix pybullet fast-simplification h5py pyyaml
pip install -e third_party/acronym
python grasp_eval/prepare_gripper_mesh.py

# ─── Phase 1: watertight meshes + splits ───────────────────────────────
python acronym_dataset/prepare_meshes.py \
  --config acronym_dataset/config/objects.yaml \
  --output datasets/forge_acronym

# Verify watertight in manifest.json (is_watertight: true for all objects)

# ─── Phase 2: PyBullet grasps/*.h5 (CTAG gripper, tabletop) ──────────
# All objects (~hours depending on num_candidates):
python acronym_dataset/phase2_pybullet_grasps.py \
  --config acronym_dataset/config/phase2_pybullet.yaml

# One object at a time (recommended on weak machines):
python acronym_dataset/phase2_pybullet_grasps.py --object_id bushing_v1
python acronym_dataset/phase2_pybullet_grasps.py --object_id bracket_model_v1
python acronym_dataset/phase2_pybullet_grasps.py --object_id bracket_right_v1

# Debug with GUI:
# python acronym_dataset/phase2_pybullet_grasps.py --object_id bushing_v1 --gui

# ─── Phase 3: mesh_contacts (CTAG contact points) ─────────────────────
python tools/create_contact_infos_custom.py datasets/forge_acronym

# ─── Phase 4: tabletop scene_contacts (~days; parallelize start_index) ─
export PYOPENGL_PLATFORM=egl

# Small pilot (100 scenes, 1–3 of your parts):
python tools/create_table_top_scenes.py datasets/forge_acronym \
  --num_grasp_scenes 100 \
  --min_num_objects 1 \
  --max_num_objects 3 \
  --gripper_path grasp_eval/cache/CTAG2F120_meters_simplified.obj \
  --output_dir scene_contacts \
  --start_index 0

# Full training set (10k scenes) — run multiple terminals with different start_index:
# python tools/create_table_top_scenes.py datasets/forge_acronym \
#   --num_grasp_scenes 2500 --start_index 0 ...
# python tools/create_table_top_scenes.py datasets/forge_acronym \
#   --num_grasp_scenes 5000 --start_index 2500 ...

# Visualize one scene:
# python tools/create_table_top_scenes.py datasets/forge_acronym \
#   --load_existing scene_contacts/000000.npz -vis

# ─── Phase 5: train Contact-GraspNet ─────────────────────────────────
python contact_graspnet/train.py \
  --ckpt_dir checkpoints/forge_bracket_bushing \
  --data_path datasets/forge_acronym

# ─── Phase 6: inference on Isaac depth ─────────────────────────────────
python isaac_sim/run_isaac_inference.py \
  --ckpt_dir checkpoints/forge_bracket_bushing \
  --np_path test_data/isaac_bop/frame_000000.npz
EOF
