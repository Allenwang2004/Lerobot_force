#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
URDF loading and mesh path resolution for SO arm dynamics.

This module provides utilities for:
1. Loading URDF files with Pinocchio
2. Resolving relative mesh paths (e.g., "assets/..." → absolute path)
3. Extracting kinematic chain information
4. Validating robot configuration
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class URDFLoader:
    """Load and validate URDF files for SO arm dynamics computation."""

    def __init__(self, urdf_path: str | Path, base_dir: Optional[str | Path] = None):
        """
        Initialize URDF loader.

        Args:
            urdf_path: Path to URDF file (absolute or relative to base_dir)
            base_dir: Base directory for resolving relative mesh paths.
                      If None, uses parent directory of urdf_path.

        Raises:
            FileNotFoundError: If URDF file not found
        """
        self.urdf_path = Path(urdf_path)

        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF file not found: {self.urdf_path}")

        # Determine base directory for mesh resolution
        if base_dir is None:
            self.base_dir = self.urdf_path.parent
        else:
            self.base_dir = Path(base_dir)

        logger.info(f"URDF Loader initialized:")
        logger.info(f"  URDF: {self.urdf_path}")
        logger.info(f"  Base dir: {self.base_dir}")

        self._model = None
        self._data = None
        self._joint_names = None
        self._link_names = None

    def load(self) -> Tuple:
        """
        Load URDF and return Pinocchio model and data objects.

        Returns:
            Tuple of (pinocchio_model, pinocchio_data)

        Raises:
            ImportError: If pinocchio not installed
            RuntimeError: If URDF loading fails
        """
        try:
            import pinocchio as pin
        except ImportError as e:
            raise ImportError(
                "pinocchio is required for URDF loading. "
                "Install with: pip install pinocchio"
            ) from e

        try:
            # Load URDF with pinocchio
            # Use buildModelFromUrdf to create a model with fixed base
            self._model = pin.buildModelFromUrdf(str(self.urdf_path))
            self._data = pin.Data(self._model)

            logger.info(f"✅ URDF loaded successfully")
            logger.info(f"   Joints: {len(self._model.joints)}")
            logger.info(f"   Links: {len(self._model.frames)}")

            return self._model, self._data

        except Exception as e:
            raise RuntimeError(f"Failed to load URDF: {e}") from e

    @property
    def model(self):
        """Get Pinocchio model (loads if not already loaded)."""
        if self._model is None:
            self.load()
        return self._model

    @property
    def data(self):
        """Get Pinocchio data object (loads if not already loaded)."""
        if self._data is None:
            self.load()
        return self._data

    def get_joint_names(self) -> list[str]:
        """
        Get list of joint names in kinematic chain.

        Returns:
            List of joint names (excluding fixed/world joints)
        """
        if self._joint_names is not None:
            return self._joint_names

        try:
            import pinocchio as pin
        except ImportError as e:
            raise ImportError("pinocchio required") from e

        model = self.model

        # Get all joint names except fixed joints and universe
        joint_names = []
        for joint_idx in range(1, model.njoints):  # Skip universe (index 0)
            joint = model.joints[joint_idx]
            if joint.nq > 0:  # Skip fixed joints
                joint_names.append(model.names[joint_idx])

        self._joint_names = joint_names
        logger.info(f"Extracted {len(joint_names)} active joints")
        return joint_names

    def get_link_names(self) -> list[str]:
        """
        Get list of link names.

        Returns:
            List of link names (frames)
        """
        if self._link_names is not None:
            return self._link_names

        model = self.model

        # Get all frame names
        link_names = []
        for frame_idx in range(model.nframes):
            frame_name = model.frames[frame_idx].name
            if frame_name not in ["universe", "root_joint"]:
                link_names.append(frame_name)

        self._link_names = link_names
        logger.info(f"Extracted {len(link_names)} links")
        return link_names

    def get_kinematics_summary(self) -> dict:
        """
        Get summary of robot kinematics.

        Returns:
            Dictionary with kinematics info
        """
        model = self.model

        return {
            "nq": model.nq,  # Configuration space dimension
            "nv": model.nv,  # Velocity space dimension
            "njoints": model.njoints,  # Number of joints
            "nframes": model.nframes,  # Number of frames
            "joint_names": self.get_joint_names(),
            "link_names": self.get_link_names(),
        }

    def print_summary(self) -> None:
        """Print robot kinematics summary."""
        summary = self.get_kinematics_summary()

        print("\n" + "=" * 60)
        print("URDF Kinematics Summary")
        print("=" * 60)
        print(f"Configuration space dimension (nq): {summary['nq']}")
        print(f"Velocity space dimension (nv):      {summary['nv']}")
        print(f"Number of joints:                   {summary['njoints']}")
        print(f"Number of frames:                   {summary['nframes']}")

        print("\nJoint names:")
        for i, name in enumerate(summary["joint_names"], 1):
            print(f"  {i:2d}. {name}")

        print(f"\nTotal active joints: {len(summary['joint_names'])}")
        print("=" * 60 + "\n")


def resolve_mesh_path(relative_path: str, base_dir: Path) -> Optional[Path]:
    """
    Resolve a mesh path from a URDF file.

    URDF files often use relative paths like "assets/mesh.stl".
    This function resolves them relative to the URDF's directory.

    Args:
        relative_path: Mesh path from URDF (e.g., "assets/mesh.stl")
        base_dir: Base directory for resolution (usually URDF parent dir)

    Returns:
        Absolute path if file exists, None otherwise
    """
    resolved = base_dir / relative_path
    if resolved.exists():
        return resolved
    return None


if __name__ == "__main__":
    import sys

    # Example usage
    if len(sys.argv) > 1:
        urdf_file = sys.argv[1]
    else:
        # Try to find SO101 URDF
        urdf_file = Path(__file__).parent.parent / "SOARM101" / "SO101" / "so101_new_calib.urdf"

    try:
        loader = URDFLoader(urdf_file)
        loader.load()
        loader.print_summary()
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)
