# ACRONYM dataset setup (Phases 0–2) + training commands

Custom **bushing / bracket** meshes + **CTAG2F120** gripper for Contact-GraspNet training.

## Quick command sheet

```bash
cd ~/catkin_ws/src/contact_graspnet
conda activate contact_graspnet
pip install -r acronym_dataset/requirements.txt
pip install -e third_party/acronym

# Print full pipeline commands (does not run heavy steps):
bash acronym_dataset/run_training_data_pipeline.sh
```

## Input files (`stl_files/`)

| File | Role |
|------|------|
| `bushing.obj` | Train object |
| `bracket_model.obj` | Train object |
| `bracket_right.obj` | Train object (auto mm→m) |
| `CTAG2F120.stl` | Gripper for Phase 2 + contact mapping |

---

## Phase 1 — Watertight meshes

```bash
python grasp_eval/prepare_gripper_mesh.py   # cache CTAG STL (once)
python acronym_dataset/prepare_meshes.py
```

- Uses **pymeshfix** to make meshes watertight (`make_watertight: true`)
- Fails if `require_watertight: true` and repair did not succeed
- Output: `datasets/forge_acronym/meshes/`, `splits/`, `manifest.json`

---

## Phase 2 — PyBullet grasps (`grasps/*.h5`)

Uses **CTAG gripper** + **tabletop placement** per component.

```bash
# All objects (heavy):
python acronym_dataset/phase2_pybullet_grasps.py

# One object (recommended):
python acronym_dataset/phase2_pybullet_grasps.py --object_id bushing_v1
python acronym_dataset/phase2_pybullet_grasps.py --object_id bracket_model_v1
python acronym_dataset/phase2_pybullet_grasps.py --object_id bracket_right_v1
```

Config: `acronym_dataset/config/phase2_pybullet.yaml`

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `num_candidates` | 3000 | Simulated poses per object |
| `min_successful_grasps` | 200 | Warn if fewer |
| `max_saved_grasps` | 2000 | Cap per H5 file |

Output: `datasets/forge_acronym/grasps/Bushing_bushing_v1_<hash>_1.0.h5` etc.

---

## Phase 3 — `mesh_contacts/` (CTAG contacts)

```bash
python tools/create_contact_infos_custom.py datasets/forge_acronym
```

---

## Phase 4 — `scene_contacts/` (tabletop clutter)

```bash
export PYOPENGL_PLATFORM=egl

python tools/create_table_top_scenes.py datasets/forge_acronym \
  --num_grasp_scenes 100 \
  --min_num_objects 1 \
  --max_num_objects 3 \
  --gripper_path grasp_eval/cache/CTAG2F120_meters_simplified.obj \
  --start_index 0
```

Scale to 10k scenes with parallel `--start_index` (see `run_training_data_pipeline.sh`).

---

## Phase 5 — Train

```bash
python contact_graspnet/train.py \
  --ckpt_dir checkpoints/forge_bracket_bushing \
  --data_path datasets/forge_acronym
```

---

## File map

```
acronym_dataset/
  prepare_meshes.py           # Phase 1 + watertight
  watertight_repair.py
  phase2_pybullet_grasps.py   # Phase 2
  ctag_gripper.py             # CTAG adapter for contacts
  config/objects.yaml
  config/phase2_pybullet.yaml
  run_training_data_pipeline.sh
tools/
  create_contact_infos_custom.py
```
