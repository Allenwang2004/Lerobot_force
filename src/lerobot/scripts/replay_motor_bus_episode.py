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
Replay a recorded motor-bus episode on the physical robot.

Reads a CSV produced by ``lerobot-record-motor-bus`` and replays the joint
positions back to the follower arm at the original rate.  A new CSV with the
robot's live observations during the replay is optionally written so the two
recordings (original vs replay) can be compared with
``lerobot-benchmark-estimators``.

Typical workflow — compare loaded vs unloaded behaviour::

    # 1. Record baseline motion (no load)
    lerobot-record-motor-bus \\
        --robot.type=so101_follower \\
        --robot.port=/dev/ttyACM0 \\
        --robot.id=my_arm_002 \\
        --teleop.type=so101_leader \\
        --teleop.port=/dev/ttyACM1 \\
        --duration_s=20 \\
        --output_dir=motor_recordings/boxes \\
        --session_name=no_box

    # 2. Attach heavy box, replay the exact same motion
    lerobot-replay-motor-bus-episode \\
        --robot.type=so101_follower \\
        --robot.port=/dev/ttyACM0 \\
        --robot.id=my_arm_002 \\
        --csv_path=motor_recordings/boxes/no_box.csv \\
        --output_dir=motor_recordings/boxes \\
        --session_name=heavy_box

    # 3. Compare the two recordings side-by-side
    lerobot-benchmark-estimators \\
        --csv_path=motor_recordings/boxes/heavy_box.csv \\
        --robot_id=my_arm_002 \\
        --visualize=true

Safety notes:
  - The arm moves smoothly to the first recorded position before playback
    starts (``--goto_duration_s``, default 3 s).  Keep hands clear.
  - Use ``--speed`` < 1.0 to slow down playback during verification.
  - Ctrl+C stops playback and holds the arm at its current position.
"""

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from pprint import pformat
from typing import Optional

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    so_follower,
    unitree_g1 as unitree_g1_robot,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import (
    init_rerun,
    log_motor_signals_to_rerun,
    send_so_arm_blueprint,
    shutdown_rerun,
)

logger = logging.getLogger(__name__)

_MOTOR_OBS_SUFFIXES = (".pos", ".vel_hw", ".current_raw", ".load_raw")


@dataclass
class ReplayMotorBusEpisodeConfig:
    # ── Required ─────────────────────────────────────────────────────────────
    robot: RobotConfig
    # CSV produced by lerobot-record-motor-bus to replay.
    csv_path: str

    # ── Playback control ──────────────────────────────────────────────────────
    # Speed multiplier.  1.0 = real-time.  0.5 = half speed (safer for first run).
    # Values > 1 compress time; values between 0 and 1 stretch it.
    speed: float = 1.0
    # Duration (s) for the smooth move from current position to the first frame.
    # Set to 0 to skip (dangerous if arm is far from start).
    goto_duration_s: float = 3.0
    # Rate (Hz) used for the goto interpolation.
    goto_hz: float = 50.0

    # ── Recording ─────────────────────────────────────────────────────────────
    # Record new motor observations during the replay (for comparison with original).
    record: bool = True
    # Directory for the new CSV + JSON sidecar.
    output_dir: str = "motor_recordings"
    # Filename stem.  Auto-generated from UTC timestamp when None.
    session_name: Optional[str] = None


# ── CSV loading ───────────────────────────────────────────────────────────────

def _load_recording(csv_path: Path) -> tuple[list[dict], dict]:
    meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
    meta: dict = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        logger.warning("No sidecar at %s — motor names inferred from CSV columns.", meta_path)
    rows: list[dict] = []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows, meta


def _infer_motor_names(row: dict) -> list[str]:
    return [key[:-4] for key in row if key.endswith(".pos")]


# ── Safe initial move ─────────────────────────────────────────────────────────

def _goto_position(
    robot: Robot,
    motor_names: list[str],
    target_deg: dict[str, float],
    duration_s: float,
    hz: float,
) -> None:
    """Linearly interpolate from the current position to target_deg over duration_s."""
    if duration_s <= 0:
        robot.send_action({f"{m}.pos": v for m, v in target_deg.items()})
        return

    period = 1.0 / max(hz, 1.0)
    n_steps = max(1, int(duration_s * hz))

    obs = robot.get_observation()
    start_pos = {m: float(obs[f"{m}.pos"]) for m in motor_names}

    logger.info("Moving to start position over %.1f s ...", duration_s)
    for step in range(1, n_steps + 1):
        t = step / n_steps
        action = {f"{m}.pos": start_pos[m] + t * (target_deg[m] - start_pos[m]) for m in motor_names}
        robot.send_action(action)
        precise_sleep(period)
    logger.info("At start position.")


# ── Replay loop ───────────────────────────────────────────────────────────────

def _replay_loop(
    robot: Robot,
    motor_names: list[str],
    rows: list[dict],
    speed: float,
    record: bool,
    writer: Optional["csv.DictWriter"],
    obs_keys: set[str],
) -> int:
    n = 0
    start_wall = time.perf_counter()
    import rerun as rr

    logger.info(
        "Replaying %d frames at %.1fx speed. Ctrl+C to stop.", len(rows), speed
    )

    try:
        for i, row in enumerate(rows):
            step_start = time.perf_counter()
            elapsed_orig = row["elapsed_s"]

            # Build position action from recorded positions
            action = {f"{m}.pos": row[f"{m}.pos"] for m in motor_names}
            robot.send_action(action)

            obs = robot.get_observation()
            elapsed_now = time.perf_counter() - start_wall
            rr.set_time_seconds("elapsed_s", elapsed_now)
            log_motor_signals_to_rerun(obs, motor_names)

            # Optionally record new observations
            if record and writer is not None:
                csv_row: dict = {"elapsed_s": elapsed_now, "timestamp_s": time.time()}
                for key in obs_keys:
                    val = obs.get(key)
                    if val is not None:
                        csv_row[key] = float(val)
                writer.writerow(csv_row)

            n += 1

            # Sleep to maintain the original rate scaled by speed
            if speed > 0 and i < len(rows) - 1:
                recorded_dt = rows[i + 1]["elapsed_s"] - elapsed_orig
                target_dt = recorded_dt / speed
                busy = time.perf_counter() - step_start
                to_sleep = target_dt - busy
                if to_sleep > 0:
                    precise_sleep(to_sleep)

    except KeyboardInterrupt:
        logger.info("Replay stopped early at frame %d / %d.", n, len(rows))

    return n


# ── Main ──────────────────────────────────────────────────────────────────────

@parser.wrap()
def replay_motor_bus_episode(cfg: ReplayMotorBusEpisodeConfig):
    init_logging()
    logger.info(pformat(asdict(cfg)))

    csv_path = Path(cfg.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Recording not found: {csv_path}")

    rows, meta = _load_recording(csv_path)
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")

    motor_names: list[str] = meta.get("motor_names") or _infer_motor_names(rows[0])
    recorded_hz: float = float(meta.get("sample_hz", 100.0))

    logger.info(
        "Loaded %d samples at %.0f Hz, %d motors: %s",
        len(rows), recorded_hz, len(motor_names), motor_names,
    )

    robot = make_robot_from_config(cfg.robot)
    _fresh_rerun = init_rerun(session_name="replay_motor_bus_episode")

    # Prepare recording output (before connect so paths are ready)
    writer = None
    csv_file = None
    meta_path = None

    if cfg.record:
        obs_keys = {f"{m}{s}" for m in motor_names for s in _MOTOR_OBS_SUFFIXES}
        fieldnames = ["elapsed_s", "timestamp_s"] + [
            f"{m}{s}" for m in motor_names for s in _MOTOR_OBS_SUFFIXES
        ]
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = cfg.session_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_csv = out_dir / f"{stem}.csv"
        meta_path = out_dir / f"{stem}_meta.json"

        replay_meta = {
            "robot_type": cfg.robot.type,
            "robot_id": getattr(robot, "id", None),
            "motor_names": motor_names,
            "sample_hz": recorded_hz / cfg.speed,
            "duration_s": rows[-1]["elapsed_s"] / cfg.speed if rows else 0.0,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "replayed_from": str(csv_path),
            "replay_speed": cfg.speed,
            "fields": fieldnames,
        }
        logger.info("Recording to %s", out_csv)
        csv_file = open(out_csv, "w", newline="")  # noqa: SIM115
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
    else:
        obs_keys = set()
        fieldnames = []
        out_dir = None
        stem = None
        out_csv = None

    if _fresh_rerun:
        send_so_arm_blueprint(motor_names=motor_names)

    try:
        robot.connect()

        # Move smoothly to the first recorded position
        first_pos = {m: rows[0][f"{m}.pos"] for m in motor_names}
        _goto_position(robot, motor_names, first_pos, cfg.goto_duration_s, cfg.goto_hz)

        # Small pause so the arm settles
        time.sleep(0.5)

        n = _replay_loop(
            robot=robot,
            motor_names=motor_names,
            rows=rows,
            speed=cfg.speed,
            record=cfg.record,
            writer=writer,
            obs_keys=obs_keys,
        )

        if cfg.record and meta_path is not None and csv_file is not None:
            csv_file.close()
            csv_file = None
            replay_meta["n_samples"] = n
            replay_meta["actual_hz"] = round(n / max(rows[-1]["elapsed_s"] / cfg.speed, 1e-3), 1)
            meta_path.write_text(json.dumps(replay_meta, indent=2))
            logger.info("Saved %d samples → %s", n, out_csv)
            logger.info("Metadata          → %s", meta_path)

    finally:
        if csv_file is not None:
            csv_file.close()
        robot.disconnect()
        shutdown_rerun()


def main():
    register_third_party_plugins()
    replay_motor_bus_episode()


if __name__ == "__main__":
    main()
