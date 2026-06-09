#!/usr/bin/env python3
"""
Phase 1: Prepare custom CAD OBJ files for ACRONYM-style Contact-GraspNet training.

Reads meshes from stl_files/, repairs/simplifies, writes to datasets/forge_acronym/meshes/
and creates splits/*.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Dict, List, Tuple

import numpy as np
import trimesh
import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from watertight_repair import make_watertight, watertight_stats  # noqa: E402
UNIT_SCALE = {"meters": 1.0, "meter": 1.0, "m": 1.0, "millimeters": 0.001, "mm": 0.001, "cm": 0.01}


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


def detect_units(extent: np.ndarray) -> str:
    max_dim = float(np.max(extent))
    if max_dim > 3.0:
        return "millimeters"
    if max_dim > 0.5:
        return "meters_large"
    return "meters"


def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, process=False, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def repair_mesh(mesh: trimesh.Trimesh, cfg: dict) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    if cfg.get("fill_holes", True):
        try:
            trimesh.repair.fill_holes(mesh)
        except Exception:
            try:
                mesh.fill_holes()
            except Exception:
                pass
    try:
        mesh.fix_normals()
    except Exception:
        pass
    return mesh


def simplify_mesh(mesh: trimesh.Trimesh, target_faces: int, max_before: int) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_before:
        return mesh
    target = max(1000, min(target_faces, len(mesh.faces) - 1))
    print(f"  simplifying {len(mesh.faces)} -> ~{target} faces")
    try:
        import fast_simplification

        reduction = 1.0 - float(target) / float(len(mesh.faces))
        verts, faces = fast_simplification.simplify(
            mesh.vertices.astype(np.float64),
            mesh.faces.astype(np.int32),
            target_reduction=reduction,
        )
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    except Exception as exc_fast:
        try:
            return mesh.simplify_quadric_decimation(target)
        except Exception as exc:
            print(f"  warning: simplify failed ({exc_fast}; {exc}), keeping original")
            return mesh


def process_object(entry: dict, proc_cfg: dict, output_root: str) -> dict:
    src = resolve_path(entry["source"])
    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing source mesh: {src}")

    category = entry["category"]
    object_id = entry["object_id"]
    units = entry.get("units", "auto")

    print(f"\n[{category}/{object_id}] <- {src}")
    mesh = load_mesh(src)

    if units in ("auto", "detect"):
        detected = detect_units(mesh.bounds[1] - mesh.bounds[0])
        units = "millimeters" if detected == "millimeters" else "meters"
        print(f"  auto units: {units}")

    scale = UNIT_SCALE.get(units.lower().replace("millimeters", "mm"), 1.0)
    if scale != 1.0:
        mesh.apply_scale(scale)
        print(f"  scaled by {scale} ({units} -> meters)")

    mesh = repair_mesh(mesh, proc_cfg)
    mesh = simplify_mesh(
        mesh,
        int(proc_cfg.get("target_faces", 20000)),
        int(proc_cfg.get("max_faces_before_simplify", 30000)),
    )
    if proc_cfg.get("make_watertight", True):
        mesh = make_watertight(mesh, verbose=True)

    extent = mesh.bounds[1] - mesh.bounds[0]
    min_e = float(proc_cfg.get("min_extent_m", 0.005))
    max_e = float(proc_cfg.get("max_extent_m", 0.50))
    if float(np.max(extent)) > max_e or float(np.min(extent)) < 0:
        print(f"  warning: unusual extent {extent} — verify CAD units")
    if float(np.max(extent)) < min_e:
        print(f"  warning: mesh very small (max extent {np.max(extent):.4f} m)")

    wstats = watertight_stats(mesh)
    is_watertight = wstats["is_watertight"]
    is_volume = wstats["is_volume"]
    print(f"  faces={len(mesh.faces)} watertight={is_watertight} volume={is_volume}")
    if proc_cfg.get("require_watertight", False) and not is_watertight:
        raise RuntimeError(f"Mesh {object_id} is not watertight after repair")
    print(f"  bounds (m): min={mesh.bounds[0]} max={mesh.bounds[1]}")
    print(f"  extent (m): {extent}")

    out_dir = os.path.join(output_root, "meshes", category)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{object_id}.obj")
    mesh.export(out_path)

    rel_mesh = os.path.join("meshes", category, f"{object_id}.obj")
    return {
        "category": category,
        "object_id": object_id,
        "source": entry["source"],
        "mesh_path": rel_mesh,
        "absolute_mesh_path": out_path,
        "units_applied": units,
        "num_faces": int(len(mesh.faces)),
        "num_vertices": int(len(mesh.vertices)),
        "extent_m": extent.tolist(),
        "bounds_min_m": mesh.bounds[0].tolist(),
        "bounds_max_m": mesh.bounds[1].tolist(),
        "is_watertight": is_watertight,
        "is_volume": is_volume,
    }


def write_splits(processed: List[dict], output_root: str) -> None:
    by_category: Dict[str, List[str]] = {}
    for p in processed:
        by_category.setdefault(p["category"], []).append(
            f"{p['category']}/{p['object_id']}.json"
        )

    splits_dir = os.path.join(output_root, "splits")
    os.makedirs(splits_dir, exist_ok=True)

    for category, entries in sorted(by_category.items()):
        split_path = os.path.join(splits_dir, f"{category}.json")
        payload = {"train": sorted(entries), "test": sorted(entries)}
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote {split_path}")


def create_empty_dirs(output_root: str) -> None:
    for sub in ("grasps", "mesh_contacts", "scene_contacts"):
        os.makedirs(os.path.join(output_root, sub), exist_ok=True)


def link_uniform_quaternions(output_root: str) -> None:
    src = os.path.join(BASE_DIR, "uniform_quaternions")
    dst = os.path.join(output_root, "uniform_quaternions")
    if os.path.exists(dst):
        return
    if os.path.isdir(src):
        os.symlink(os.path.relpath(src, output_root), dst)
        print(f"Linked uniform_quaternions -> {src}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config", "objects.yaml"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(BASE_DIR, "datasets", "forge_acronym"),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_root = os.path.abspath(args.output)
    proc_cfg = cfg.get("mesh_processing", {})

    os.makedirs(output_root, exist_ok=True)
    create_empty_dirs(output_root)
    link_uniform_quaternions(output_root)

    processed = []
    for entry in cfg["objects"]:
        processed.append(process_object(entry, proc_cfg, output_root))

    write_splits(processed, output_root)

    manifest = {
        "dataset_name": cfg.get("dataset_name", "forge_acronym"),
        "objects": processed,
        "next_steps": [
            "Phase 2: generate grasps/*.h5 per object (FleX or PyBullet)",
            "python tools/create_contact_infos.py datasets/forge_acronym",
            "python tools/create_table_top_scenes.py datasets/forge_acronym",
        ],
    }
    manifest_path = os.path.join(output_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {manifest_path}")

    not_watertight = [p["object_id"] for p in processed if not p["is_watertight"]]
    if not_watertight:
        print("\nWARNING: These meshes are not watertight:", not_watertight)
        print("  For best results run Manifold watertight pass (see acronym_dataset/README.md)")
    print(f"\nPhase 1 complete. Dataset root: {output_root}")


if __name__ == "__main__":
    main()
