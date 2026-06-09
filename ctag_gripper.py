"""CTAG2F120 gripper adapter compatible with Contact-GraspNet contact tools."""

from __future__ import annotations

import os
import sys

import numpy as np
import trimesh.transformations as tra

GRASP_EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "grasp_eval")
sys.path.insert(0, GRASP_EVAL_DIR)

from custom_gripper import CustomGripper, load_gripper_config  # noqa: E402


class CtagGripperAdapter:
    """
    Minimal PandaGripper-compatible API for mesh_utils contact mapping.

    Frame: origin at jaw center, +Z approach, +Y jaw opening (same as CustomGripper).
    """

    def __init__(self, config_path=None, q=None):
        if config_path is None:
            config_path = os.path.join(GRASP_EVAL_DIR, "config", "ctag2f120_gripper.yaml")
        self.config = load_gripper_config(config_path)
        self._custom = CustomGripper(self.config)
        self.q = self.config["max_opening_m"] / 2.0 if q is None else float(q)
        self.joint_limits = [0.0, self.config["max_opening_m"]]

        extent = self._custom.mesh.bounds[1] - self._custom.mesh.bounds[0]
        z_contact = float(max(extent[2] * 0.35, 0.01))
        left = np.array([0.0, -self.q, z_contact, 1.0])
        right = np.array([0.0, self.q, z_contact, 1.0])
        self.contact_ray_origins = np.array([left, right])
        finger_axis = right[:3] - left[:3]
        finger_axis /= np.linalg.norm(finger_axis) + 1e-12
        self.contact_ray_directions = np.array([finger_axis, -finger_axis])

    @property
    def hand(self) -> trimesh.Trimesh:
        return self._custom.mesh

    @property
    def collision_mesh(self) -> trimesh.Trimesh:
        return self._custom.collision_mesh

    def get_closing_rays_contact(self, transform: np.ndarray):
        return transform[:3, :].dot(self.contact_ray_origins.T).T, transform[:3, :3].dot(
            self.contact_ray_directions.T
        ).T


# Late import for type hint
import trimesh
