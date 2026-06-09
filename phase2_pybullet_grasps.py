#!/usr/bin/env python3
"""
Phase 2: Generate ACRONYM-style grasps/*.h5 using PyBullet + CTAG gripper on a tabletop.

Places each component mesh on a table, samples 6-DoF grasps, simulates lift success,
writes grasps/Category_objectid_<hash>_scale.h5 for create_contact_infos_custom.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import List, Tuple

import h5py
import numpy as np
import trimesh
import trimesh.transformations as tra
import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ctag_gripper import CtagGripperAdapter  # noqa: E402


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


def load_manifest_objects(dataset_root: str) -> list:
    manifest = os.path.join(dataset_root, "manifest.json")
    with open(manifest, "r", encoding="utf-8") as f:
        return json.load(f)["objects"]


def center_mesh(mesh: trimesh.Trimesh) -> Tuple[trimesh.Trimesh, np.ndarray]:
    center = np.mean(mesh.vertices, axis=0)
    mesh = mesh.copy()
    mesh.vertices -= center
    T_obj_world = tra.translation_matrix(center)
    return mesh, T_obj_world


def object_hash(mesh_path: str) -> str:
    return hashlib.md5(mesh_path.encode("utf-8")).hexdigest()


def h5_filename(category: str, object_id: str, mesh_path: str, scale: float) -> str:
    return f"{category}_{object_id}_{object_hash(mesh_path)}_{scale}.h5"


def sample_grasp_candidates(
    mesh: trimesh.Trimesh,
    cfg: dict,
) -> np.ndarray:
    """Return Mx4x4 grasp poses in centered object frame (CTAG convention)."""
    samp = cfg["sampling"]
    n_pts = int(samp["num_surface_points"])
    n_cand = int(samp["num_candidates"])
    tilt = np.radians(float(samp["approach_tilt_max_deg"]))
    steps = int(samp["inplane_rot_steps"])
    offset = float(samp["pre_grasp_offset_m"])

    pts, face_idx = trimesh.sample.sample_surface(mesh, n_pts)
    normals = mesh.face_normals[face_idx]
    candidates = []

    for pt, n in zip(pts, normals):
        n = n / (np.linalg.norm(n) + 1e-12)
        if n[2] > -0.2:
            continue
        for inplane in np.linspace(0, 2 * np.pi, steps, endpoint=False):
            y_axis = np.array([-np.sin(inplane), np.cos(inplane), 0.0])
            z_axis = -n
            if abs(np.dot(z_axis, np.array([0, 0, 1]))) > np.cos(tilt):
                continue
            x_axis = np.cross(y_axis, z_axis)
            if np.linalg.norm(x_axis) < 1e-6:
                continue
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            y_axis /= np.linalg.norm(y_axis)
            R = np.stack([x_axis, y_axis, z_axis], axis=1)
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = pt + z_axis * offset
            candidates.append(T)

    if not candidates:
        raise RuntimeError("No grasp candidates sampled; check mesh normals / tilt settings")

    arr = np.array(candidates, dtype=np.float64)
    if len(arr) > n_cand:
        idx = np.random.choice(len(arr), n_cand, replace=False)
        arr = arr[idx]
    return arr


def _import_pybullet():
    import pybullet as p
    import pybullet_data

    return p, pybullet_data


def _pb_body_from_mesh(p, vertices, faces, mass, rgba=(0.6, 0.4, 0.2, 1.0)):
    verts = vertices.reshape(-1).astype(np.float64)
    indices = faces.reshape(-1).astype(np.int32)
    col = p.createCollisionShape(p.GEOM_MESH, vertices=verts, indices=indices)
    vis = p.createVisualShape(
        p.GEOM_MESH, vertices=verts, indices=indices, rgbaColor=list(rgba)
    )
    return p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis)


def _set_pose(p, body, T: np.ndarray):
    quat = tra.quaternion_from_matrix(T)
    p.resetBasePositionAndOrientation(body, T[:3, 3].tolist(), [quat[1], quat[2], quat[3], quat[0]])


def simulate_grasp_batch(
    mesh: trimesh.Trimesh,
    T_obj_world: np.ndarray,
    candidates_obj: np.ndarray,
    gripper: CtagGripperAdapter,
    cfg: dict,
) -> np.ndarray:
    """Return boolean success mask for each candidate (object-centered grasp poses)."""
    p, pb_data = _import_pybullet()
    sim = cfg["simulation"]
    table_cfg = cfg["table"]
    gui = bool(sim.get("gui", False))
    cid = p.connect(p.GUI if gui else p.DIRECT)
    p.setAdditionalSearchPath(pb_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    tx, ty, tz = table_cfg["size_xyz"]
    table_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[tx / 2, ty / 2, tz / 2])
    table_z = float(table_cfg["z_center"])
    table_id = p.createMultiBody(0, table_col)
    p.resetBasePositionAndOrientation(table_id, [0, 0, table_z], [0, 0, 0, 1])

    hull = mesh.convex_hull
    obj_id = _pb_body_from_mesh(p, hull.vertices, hull.faces, mass=0.1)
    _set_pose(p, obj_id, T_obj_world)
    for _ in range(int(sim.get("settle_steps", 120))):
        p.stepSimulation()

    g_verts = gripper.collision_mesh.vertices
    g_faces = gripper.collision_mesh.faces
    grip_id = _pb_body_from_mesh(p, g_verts, g_faces, mass=0.0, rgba=(0.2, 0.6, 0.9, 0.9))

    lift_dist = float(sim.get("lift_distance_m", 0.08))
    lift_min = float(sim.get("lift_success_delta_m", 0.02))
    successes = np.zeros(len(candidates_obj), dtype=bool)

    for i, T_grip_obj in enumerate(candidates_obj):
        T_grip_world = T_obj_world @ T_grip_obj
        _set_pose(p, grip_id, T_grip_world)
        for _ in range(int(sim.get("grasp_hold_steps", 60))):
            p.stepSimulation()

        obj_pos_before, _ = p.getBasePositionAndOrientation(obj_id)
        obj_pos_before = np.array(obj_pos_before)

        constraint = p.createConstraint(
            grip_id, -1, obj_id, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0]
        )
        T_lift = T_grip_world.copy()
        T_lift[:3, 3] += T_grip_world[:3, 2] * lift_dist
        for step in range(int(sim.get("lift_steps", 80))):
            alpha = (step + 1) / float(sim["lift_steps"])
            T_step = T_grip_world.copy()
            T_step[:3, 3] = (1 - alpha) * T_grip_world[:3, 3] + alpha * T_lift[:3, 3]
            _set_pose(p, grip_id, T_step)
            p.stepSimulation()

        obj_pos_after, _ = p.getBasePositionAndOrientation(obj_id)
        obj_pos_after = np.array(obj_pos_after)
        p.removeConstraint(constraint)

        delta = float(np.linalg.norm(obj_pos_after - obj_pos_before))
        successes[i] = delta >= lift_min

        _set_pose(p, obj_id, T_obj_world)
        for _ in range(20):
            p.stepSimulation()

    p.disconnect()
    return successes


def write_h5(
    out_path: str,
    rel_mesh_path: str,
    scale: float,
    grasps: np.ndarray,
    success: np.ndarray,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("object/file", data=np.bytes_(rel_mesh_path))
        f.create_dataset("object/scale", data=np.float32(scale))
        f.create_dataset("grasps/transforms", data=grasps.astype(np.float32))
        f.create_dataset("grasps/qualities/flex/object_in_gripper", data=success.astype(np.uint8))


def place_object_on_table(mesh: trimesh.Trimesh, table_z: float) -> np.ndarray:
    """Return T_obj_world placing centered mesh resting on table top."""
    bounds = mesh.bounds
    z_min = bounds[0, 2]
    T = tra.translation_matrix([0.0, 0.0, table_z - z_min + 0.001])
    return T


def process_object(entry: dict, dataset_root: str, cfg: dict, gripper: CtagGripperAdapter) -> dict:
    mesh_path = entry["absolute_mesh_path"]
    if not os.path.exists(mesh_path):
        mesh_path = os.path.join(dataset_root, entry["mesh_path"])
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    if not mesh.is_watertight:
        print(f"  WARNING: {entry['object_id']} not watertight — re-run prepare_meshes.py")

    mesh, T_center = center_mesh(mesh)
    T_obj_world = place_object_on_table(mesh, float(cfg["table"]["z_center"]) + cfg["table"]["size_xyz"][2] / 2)

    print(f"  sampling candidates...")
    candidates = sample_grasp_candidates(mesh, cfg)
    print(f"  simulating {len(candidates)} grasps in PyBullet...")
    success = simulate_grasp_batch(mesh, T_obj_world, candidates, gripper, cfg)

    ok = np.where(success)[0]
    min_ok = int(cfg["sampling"]["min_successful_grasps"])
    if len(ok) < min_ok:
        print(f"  WARNING: only {len(ok)} successful grasps (wanted {min_ok})")

    max_save = int(cfg["sampling"]["max_saved_grasps"])
    if len(ok) > max_save:
        ok = np.random.choice(ok, max_save, replace=False)

    grasps = candidates[ok]
    labels = success[ok].astype(np.uint8)

    scale = float(cfg["h5"]["scale"])
    fname = h5_filename(entry["category"], entry["object_id"], entry["mesh_path"], scale)
    out_path = os.path.join(dataset_root, "grasps", fname)
    write_h5(out_path, entry["mesh_path"], scale, grasps, labels)

    return {
        "object_id": entry["object_id"],
        "h5_file": fname,
        "num_candidates": len(candidates),
        "num_success": int(len(ok)),
        "h5_path": out_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config", "phase2_pybullet.yaml"),
    )
    parser.add_argument("--dataset", default="")
    parser.add_argument("--object_id", default="", help="Process one object only")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(resolve(args.config))
    if args.dataset:
        cfg["dataset_root"] = args.dataset
    dataset_root = resolve(cfg["dataset_root"])
    if args.gui:
        cfg["simulation"]["gui"] = True

    print("Preparing CTAG gripper mesh cache...")
    gripper_cfg = resolve(cfg["gripper_config"])
    sys.path.insert(0, os.path.join(BASE_DIR, "grasp_eval"))
    from prepare_gripper_mesh import prepare  # noqa: WPS433

    prepare(gripper_cfg, force=False)
    gripper = CtagGripperAdapter(gripper_cfg)

    objects = load_manifest_objects(dataset_root)
    if args.object_id:
        objects = [o for o in objects if o["object_id"] == args.object_id]
    if not objects:
        raise SystemExit("No objects found in manifest.json")

    os.makedirs(os.path.join(dataset_root, "grasps"), exist_ok=True)
    results = []
    for entry in objects:
        print(f"\n=== {entry['category']}/{entry['object_id']} ===")
        results.append(process_object(entry, dataset_root, cfg, gripper))

    summary_path = os.path.join(dataset_root, "phase2_grasp_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {summary_path}")
    print("Next: python tools/create_contact_infos_custom.py", dataset_root)


if __name__ == "__main__":
    main()
