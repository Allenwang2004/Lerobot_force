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

"""Canonical output dataclass produced by both LPF and EKF estimator backends."""

from dataclasses import dataclass

import numpy as np


@dataclass
class TorqueEstimate:
    """All torque terms from a single estimation step (N·m).

    Produced by both LPFEstimator and EKFEstimator with identical field names.
    Fields with ``tau_`` prefix are torques in N·m.
    ``tau_var`` is zero for LPF (no variance estimate available).
    """

    # ── Filtered state ────────────────────────────────────────────────────────
    vel_rad: np.ndarray       # joint velocity (rad/s) — EKF posterior or comp-filtered
    current_filtered: np.ndarray  # current value used for filtered/current display
    tau_ext: np.ndarray       # external torque estimate (N·m)
    tau_var: np.ndarray       # τ_ext posterior variance P[2,2]; zeros for LPF

    # ── Model terms — always populated ───────────────────────────────────────
    tau_motor: np.ndarray     # signed motor torque from current (N·m)
    tau_gravity: np.ndarray   # G(q) gravity torque (N·m)
    tau_friction: np.ndarray  # B(dq) or B(dq,N) friction (N·m)
    tau_coriolis: np.ndarray  # C(q,dq)·dq Coriolis term (N·m)
    tau_inertial: np.ndarray  # M(q)·ddq inertial term (N·m); smooth for EKF, FD for LPF
    tau_model: np.ndarray     # sum: gravity + friction + coriolis + inertial

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.tau_ext.shape)

    def __array__(self, dtype=None):
        arr = np.asarray(self.tau_ext)
        return arr.astype(dtype) if dtype is not None else arr
