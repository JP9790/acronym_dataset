"""Make triangle meshes watertight using pymeshfix with scale sanity checks."""

from __future__ import annotations

import numpy as np
import trimesh


def make_watertight(mesh: trimesh.Trimesh, verbose: bool = True) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()

    orig_max = float(np.max(mesh.bounds[1] - mesh.bounds[0]))

    try:
        import pymeshfix

        if verbose:
            print("  pymeshfix repair...")
        tin = pymeshfix.MeshFix(mesh.vertices.astype(np.float64), mesh.faces.astype(np.int32))
        tin.repair(joincomp=True, remove_smallest_components=True)
        repaired = trimesh.Trimesh(
            vertices=np.asarray(tin.points), faces=np.asarray(tin.faces), process=False
        )
        new_max = float(np.max(repaired.bounds[1] - repaired.bounds[0]))
        if new_max > 0.5 * orig_max:
            mesh = repaired
        elif verbose:
            print(f"  pymeshfix extent {new_max:.4f} << {orig_max:.4f} m; keeping simplified mesh")
    except ImportError as exc:
        raise ImportError("pip install pymeshfix pyvista") from exc

    try:
        trimesh.repair.fill_holes(mesh)
    except Exception:
        pass
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    try:
        mesh.fix_normals()
    except Exception:
        pass
    return mesh


def watertight_stats(mesh: trimesh.Trimesh) -> dict:
    return {
        "is_watertight": bool(mesh.is_watertight),
        "is_volume": bool(mesh.is_volume),
    }
