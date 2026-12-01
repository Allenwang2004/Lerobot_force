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

"""Helpers for loading and resolving SO follower friction calibration."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

DEFAULT_FRICTION_MODEL = "stribeck_load_dep"
MODEL_A_NAME = "coulomb_viscous_load_dep"
MODEL_B_NAME = "stribeck_load_dep"
MODEL_C_NAME = MODEL_B_NAME
MODEL_LOAD_DEPENDENT_NAMES = {MODEL_A_NAME, MODEL_B_NAME}
MODEL_BREAKAWAY_BASE = {
    MODEL_A_NAME: "coulomb_Fc",
    MODEL_B_NAME: "stribeck_Fs",
}
MODEL_ALIASES = {
    "model_a": MODEL_A_NAME,
    "model_b": MODEL_B_NAME,
    "model_c": MODEL_C_NAME,
    "coulomb": MODEL_A_NAME,
    "coulomb_viscous": MODEL_A_NAME,
    "coulomb+viscous": MODEL_A_NAME,
    "coulomb_viscous_load_dep": MODEL_A_NAME,
    "coulomb_viscous_load_dep_v2": MODEL_A_NAME,
    "stribeck": MODEL_B_NAME,
    "stribeck_viscous": MODEL_B_NAME,
    "stribeck+viscous": MODEL_B_NAME,
    "stribeck_load_dep": MODEL_C_NAME,
    "stribeck_load_dep_v2": MODEL_C_NAME,
}
MODEL_ENTRY_ALIASES = {
    MODEL_A_NAME: (
        MODEL_A_NAME,
        "coulomb_viscous",
        "coulomb",
        "coulomb+viscous",
        "model_a",
    ),
    MODEL_B_NAME: (
        MODEL_B_NAME,
        "stribeck",
        "stribeck_viscous",
        "stribeck+viscous",
        "model_b",
        "model_c",
    ),
}


def normalize_friction_model_name(model_name: str | None) -> str:
    if not model_name:
        return DEFAULT_FRICTION_MODEL
    normalized = model_name.strip().lower()
    return MODEL_ALIASES.get(normalized, normalized)


def friction_model_uses_load_dependency(model_name: str | None) -> bool:
    return normalize_friction_model_name(model_name) in MODEL_LOAD_DEPENDENT_NAMES


def build_dynamics_calibration_path(
    robot_id: str,
    calibration_dir: str | Path | None = None,
) -> Path:
    base_dir = Path(calibration_dir) if calibration_dir is not None else HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower"
    return base_dir / f"{robot_id}_dynamics.json"


@lru_cache(maxsize=32)
def load_dynamics_calibration_payload(
    robot_id: str,
    calibration_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    calibration_path = build_dynamics_calibration_path(robot_id, calibration_dir=calibration_dir)
    if not calibration_path.is_file():
        return None
    return json.loads(calibration_path.read_text())


def save_dynamics_calibration_payload(
    payload: dict[str, Any],
    robot_id: str,
    calibration_dir: str | Path | None = None,
) -> Path:
    calibration_path = build_dynamics_calibration_path(robot_id, calibration_dir=calibration_dir)
    calibration_path.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(payload)
    payload.setdefault("robot_id", robot_id)
    payload.setdefault("robot_type", payload.get("robot_type", "so101_follower"))
    payload.setdefault("calibrated_at_utc", datetime.now(timezone.utc).isoformat())

    calibration_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    load_dynamics_calibration_payload.cache_clear()
    return calibration_path


# ── Zero-load τ_ext tare ──────────────────────────────────────────────────────
# A per-joint constant offset measured with an EMPTY gripper (τ_ext should be 0
# there; what remains is gravity/friction model residual). Subtracted from the
# published τ_ext at runtime. Produced by scripts/hpi_tare_zero_load.py.

def build_tau_ext_tare_path(
    robot_id: str,
    calibration_dir: str | Path | None = None,
) -> Path:
    base_dir = Path(calibration_dir) if calibration_dir is not None else HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower"
    return base_dir / f"{robot_id}_tau_ext_tare.json"


def load_tau_ext_tare(
    robot_id: str,
    motor_names: list[str],
    calibration_dir: str | Path | None = None,
) -> dict[str, float] | None:
    """Return {motor: tare_offset_Nm} or None when no tare file exists.

    Missing motors default to 0.0 so a partial tare never breaks the pipeline.
    """
    tare_path = build_tau_ext_tare_path(robot_id, calibration_dir=calibration_dir)
    if not tare_path.is_file():
        return None
    payload = json.loads(tare_path.read_text())
    offsets = payload.get("tau_ext_tare_Nm", {})
    return {m: float(offsets.get(m, 0.0)) for m in motor_names}


def load_tcp_wrench_tare(
    robot_id: str,
    calibration_dir: str | Path | None = None,
) -> list[float] | None:
    """Return the 6-vector TCP wrench tare [fx,fy,fz,tx,ty,tz] or None.

    Measured on the joint-tared τ_ext (the Jacobian projection is pose-dependent,
    so a zero-mean joint signal does NOT give a zero-mean wrench — both tares are
    needed, stacked: τ̃ = τ − τ_tare, then w̃ = DLS(τ̃) − w_tare).
    """
    tare_path = build_tau_ext_tare_path(robot_id, calibration_dir=calibration_dir)
    if not tare_path.is_file():
        return None
    payload = json.loads(tare_path.read_text())
    wrench = payload.get("tcp_wrench_tare", None)
    if wrench is None:
        return None
    return [float(v) for v in wrench]


def save_tau_ext_tare(
    offsets_Nm: dict[str, float],
    robot_id: str,
    calibration_dir: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    tare_path = build_tau_ext_tare_path(robot_id, calibration_dir=calibration_dir)
    tare_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "robot_id": robot_id,
        "tared_at_utc": datetime.now(timezone.utc).isoformat(),
        "tau_ext_tare_Nm": {m: float(v) for m, v in offsets_Nm.items()},
    }
    if metadata:
        payload.update(metadata)
    tare_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return tare_path


def _get_robot_defaults(robot_type: str) -> dict[str, Any]:
    if robot_type == "so101_follower":
        from .motor_parameters import SO101_FOLLOWER_FRICTION_DEFAULTS

        return SO101_FOLLOWER_FRICTION_DEFAULTS
    if robot_type == "so101_leader":
        from .motor_parameters import SO101_LEADER_FRICTION_DEFAULTS

        return SO101_LEADER_FRICTION_DEFAULTS
    raise ValueError(f"Unknown robot_type: {robot_type}")


def resolve_active_friction_model(
    robot_type: str,
    robot_id: str | None = None,
    friction_model: str | None = None,
    calibration_dir: str | Path | None = None,
) -> str:
    if friction_model:
        return normalize_friction_model_name(friction_model)

    payload = load_dynamics_calibration_payload(robot_id, calibration_dir=calibration_dir) if robot_id else None
    if isinstance(payload, dict):
        selected_model = payload.get("selected_model") or payload.get("active_model") or payload.get("default_model")
        if selected_model:
            return normalize_friction_model_name(str(selected_model))

    _get_robot_defaults(robot_type)
    return DEFAULT_FRICTION_MODEL


def _extract_motor_entry(payload: dict[str, Any] | None, motor_name: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}

    per_motor = payload.get("per_motor")
    if not isinstance(per_motor, dict):
        per_motor = payload.get("friction_parameters")
    if not isinstance(per_motor, dict):
        return {}

    motor_entry = per_motor.get(motor_name, {})
    return motor_entry if isinstance(motor_entry, dict) else {}


def _extract_model_entry(motor_entry: dict[str, Any], model_name: str) -> dict[str, Any]:
    models = motor_entry.get("models")
    if isinstance(models, dict):
        for candidate in MODEL_ENTRY_ALIASES.get(model_name, (model_name,)):
            model_entry = models.get(candidate)
            if isinstance(model_entry, dict):
                return model_entry

    if model_name == MODEL_A_NAME:
        direct_keys = {"viscous_B", "coulomb_Fc", "epsilon", "kappa"}
    elif model_name == MODEL_B_NAME:
        direct_keys = {"viscous_B", "coulomb_Fc", "epsilon", "Fs", "stribeck_Fs", "vs", "stribeck_vs", "kappa", "delta"}
    else:
        direct_keys = {"viscous_B", "coulomb_Fc", "epsilon"}

    if any(key in motor_entry for key in direct_keys):
        return motor_entry
    return {}


def resolve_friction_parameters(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
    calibration_dir: str | Path | None = None,
) -> dict[str, float | str]:
    defaults = _get_robot_defaults(robot_type)
    payload = load_dynamics_calibration_payload(robot_id, calibration_dir=calibration_dir) if robot_id else None
    motor_entry = _extract_motor_entry(payload, motor_name)
    selected_model = normalize_friction_model_name(
        friction_model
        or motor_entry.get("selected_model")
        or (payload.get("selected_model") if isinstance(payload, dict) else None)
        or defaults.get("selected_model")
        or DEFAULT_FRICTION_MODEL
    )

    model_entry = _extract_model_entry(motor_entry, selected_model)
    viscous_B = float(model_entry.get("viscous_B", defaults["viscous_B"]))
    coulomb_Fc = float(model_entry.get("coulomb_Fc", defaults["coulomb_Fc"]))
    epsilon = float(model_entry.get("epsilon", defaults["epsilon"]))
    stribeck_Fs = float(model_entry.get("stribeck_Fs", model_entry.get("Fs", motor_entry.get("stribeck_Fs", coulomb_Fc))))
    stribeck_vs = float(model_entry.get("stribeck_vs", model_entry.get("vs", motor_entry.get("stribeck_vs", 0.1))))
    kappa = float(model_entry.get("kappa", defaults.get("kappa", 0.0)))
    delta = float(model_entry.get("delta", defaults.get("delta", 2.0)))

    return {
        "model_name": selected_model,
        "viscous_B": viscous_B,
        "coulomb_Fc": coulomb_Fc,
        "epsilon": epsilon,
        "stribeck_Fs": stribeck_Fs,
        "stribeck_vs": stribeck_vs,
        "kappa": kappa,
        "delta": delta,
    }


def get_friction_viscous_B(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["viscous_B"]
    )


def get_friction_coulomb_Fc(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["coulomb_Fc"]
    )


def get_friction_epsilon(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["epsilon"]
    )


def get_friction_stribeck_Fs(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["stribeck_Fs"]
    )


def get_friction_stribeck_vs(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["stribeck_vs"]
    )


def get_friction_kappa(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["kappa"]
    )


def get_friction_delta(
    motor_name: str,
    robot_type: str = "so101_follower",
    robot_id: str | None = None,
    friction_model: str | None = None,
) -> float:
    return float(
        resolve_friction_parameters(
            motor_name,
            robot_type=robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
        )["delta"]
    )