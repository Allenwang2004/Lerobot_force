# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import numbers
import os
import socket

import numpy as np

from lerobot.types import RobotAction, RobotObservation

from .constants import ACTION, ACTION_PREFIX, OBS_PREFIX, OBS_STR
from .import_utils import require_package

_RERUN_DEFAULT_PORT = 9876


def rerun_viewer_is_live(port: int = _RERUN_DEFAULT_PORT) -> bool:
    """Return True if a Rerun viewer is already listening on *port* (localhost)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def init_rerun(
    session_name: str = "lerobot_control_loop", ip: str | None = None, port: int | None = None
) -> bool:
    """Initialize the Rerun SDK and connect to a viewer.

    Returns:
        True  — a fresh viewer was spawned; callers should send their blueprint.
        False — an existing viewer was reused; blueprint is intentionally skipped
                to preserve the current layout.
    """
    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    batch_size = os.getenv("RERUN_FLUSH_NUM_BYTES", "8000")
    os.environ["RERUN_FLUSH_NUM_BYTES"] = batch_size
    rr.init(session_name)
    memory_limit = os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "10%")
    if ip and port:
        rr.connect_grpc(url=f"rerun+http://{ip}:{port}/proxy")
        return False  # remote viewer — never override its layout
    else:
        already_running = rerun_viewer_is_live()
        if already_running:
            rr.connect_grpc(url=f"rerun+http://127.0.0.1:{_RERUN_DEFAULT_PORT}/proxy")
        else:
            rr.spawn(memory_limit=memory_limit)
        return not already_running


def shutdown_rerun() -> None:
    """Shuts down the Rerun SDK gracefully."""

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    rr.rerun_shutdown()
# Rolling window (s) shown in the contact tab, so small events stay readable.
_CONTACT_WINDOW_S = 15.0

# (entity subpath, legend name, RGB colour, line width) for the contact-tab series.
_CONTACT_SERIES_STYLE: list[tuple[str, str, tuple[int, int, int], float]] = [
    ("tcp/press_force",            "press force (raw)",    (150, 150, 150), 1.0),
    ("contact/press_force_zeroed", "press force (zeroed)", (31, 119, 180), 2.5),
    ("contact/on_threshold_n",     "on threshold",         (214, 39, 40), 1.0),
    ("contact/off_threshold_n",    "off threshold",        (255, 127, 14), 1.0),
    ("contact/state",              "contact (1) / free (0)", (44, 160, 44), 2.5),
    ("tcp/wrench_local/fx",        "fx (gripper)",         (214, 39, 40), 1.5),
    ("tcp/wrench_local/fy",        "fy (gripper)",         (44, 160, 44), 1.5),
    ("tcp/wrench_local/fz",        "fz (gripper, press axis)", (31, 119, 180), 2.5),
    ("tcp/wrench/fx",              "fx (world)",           (214, 39, 40), 1.5),
    ("tcp/wrench/fy",              "fy (world)",           (44, 160, 44), 1.5),
    ("tcp/wrench/fz",              "fz (world, up)",       (31, 119, 180), 2.5),
]


def _log_contact_series_styles(prefix: str = "") -> None:
    """Log static colours / names / widths for the contact-tab series."""
    import rerun as rr

    p = f"{prefix}/" if prefix else ""
    for path, name, color, width in _CONTACT_SERIES_STYLE:
        rr.log(f"{p}{path}", rr.SeriesLines(colors=[color], names=[name], widths=[width]), static=True)


def _make_contact_tab(prefix: str = ""):
    """Contact tab: press force with thresholds, contact state, gripper vs world force."""
    import rerun.blueprint as rrb

    p = f"{prefix}/" if prefix else ""
    # Signals are logged without rr.set_time, so they live on the default log_time timeline.
    rolling = [
        rrb.VisibleTimeRange(
            "log_time",
            start=rrb.TimeRangeBoundary.cursor_relative(seconds=-_CONTACT_WINDOW_S),
            end=rrb.TimeRangeBoundary.cursor_relative(),
        )
    ]

    def view(name: str, paths: list[str], **kwargs):
        return rrb.TimeSeriesView(
            origin="/",
            contents=[f"+ /{p}{path}" for path in paths],
            name=name,
            time_ranges=rolling,
            **kwargs,
        )

    return rrb.Vertical(
        view(
            "Press force along gripper z (N)",
            ["tcp/press_force", "contact/press_force_zeroed", "contact/on_threshold_n", "contact/off_threshold_n"],
        ),
        view("Contact state", ["contact/state"], axis_y=rrb.ScalarAxis(range=(-0.1, 1.1))),
        rrb.Horizontal(
            view("Force in gripper frame (N)", [f"tcp/wrench_local/{c}" for c in ("fx", "fy", "fz")]),
            view("Force in world frame (N)", [f"tcp/wrench/{c}" for c in ("fx", "fy", "fz")]),
        ),
        row_shares=[3, 1, 2],
        name="Contact",
    )


def _make_so_arm_blueprint(motor_names: list[str], camera_names: list[str], prefix: str = ""):
    """Build a Rerun blueprint with camera views (left) and per-joint time-series panels (right).

    All signals are present in every panel. Only estimated/torque and model/motor are
    visible by default; raw and filtered signals start hidden but can be toggled with one click.
    """
    import rerun as rr
    import rerun.blueprint as rrb

    # Paths (relative to joint/{motor}/) that are ON by default; raw/filtered start hidden.
    _VISIBLE_BY_DEFAULT = {
        "estimated/tau_ext",
        "model/tau_motor",
        "model/tau_model",
        "model/tau_gravity",
        "model/tau_friction",
        "model/tau_coriolis",
        "model/tau_inertial",
    }

    _ALL_SIGNAL_PATHS = [
        # raw
        "raw/pos", "raw/vel_hw", "raw/current", "raw/load", "raw/current_signed",
        # filtered
        "filtered/vel_rad", "filtered/current",
        # model
        "model/tau_motor", "model/tau_gravity", "model/tau_friction",
        "model/tau_coriolis", "model/tau_inertial", "model/tau_model",
        # estimated
        "estimated/tau_ext", "estimated/tau_var",
    ]

    _HIDDEN = rr.DescribedComponentBatch(
        rr.components.Visible([False]),
        rr.ComponentDescriptor("rerun.components.Visible"),
    )
    _SHOWN = rr.DescribedComponentBatch(
        rr.components.Visible([True]),
        rr.ComponentDescriptor("rerun.components.Visible"),
    )

    # Desired grid layout (left col top→bottom, right col top→bottom):
    #   row 0: shoulder_lift | shoulder_pan
    #   row 1: elbow_flex    | wrist_roll
    #   row 2: wrist_flex    | gripper
    # rrb.Grid fills row-by-row left-to-right, so interleave left/right.
    _GRID_ORDER = [
        "shoulder_lift", "shoulder_pan",
        "elbow_flex",    "wrist_roll",
        "wrist_flex",    "gripper",
    ]
    motor_set = set(motor_names)
    ordered = [m for m in _GRID_ORDER if m in motor_set]
    # Append any motors not in the preferred order at the end
    ordered += [m for m in motor_names if m not in set(ordered)]

    p = f"{prefix}/" if prefix else ""

    joint_views = []
    for m in ordered:
        joint_views.append(
            rrb.TimeSeriesView(
                origin=f"{p}joint/{m}",
                name=m.replace("_", " ").title(),
                # All entities in this view start hidden; only torque + motor are shown.
                defaults=[_HIDDEN],
                overrides={
                    f"{p}joint/{m}/{path}": [_SHOWN]
                    for path in _VISIBLE_BY_DEFAULT
                },
            )
        )

    camera_views = [
        rrb.Spatial2DView(origin=f"observation.{c}", name=c.replace("_", " ").title())
        for c in camera_names
    ]

    # TCP wrench — forces (fx,fy,fz) left stack, torques (tx,ty,tz) right stack
    tcp_wrench_view = rrb.Grid(
        rrb.Vertical(
            *[rrb.TimeSeriesView(origin=f"{p}tcp/wrench/{c}", name=c) for c in ("fx", "fy", "fz")]
        ),
        rrb.Vertical(
            *[rrb.TimeSeriesView(origin=f"{p}tcp/wrench/{c}", name=c) for c in ("tx", "ty", "tz")]
        ),
        grid_columns=2,
    )

    # HPI panel — gripper signals side by side
    hpi_view = rrb.Horizontal(
        rrb.TimeSeriesView(origin=f"{p}hpi/gripper/tau_ext", name="Gripper τ_ext"),
        rrb.TimeSeriesView(origin=f"{p}hpi/gripper/q",       name="Gripper q (rad)"),
        rrb.TimeSeriesView(origin=f"{p}hpi/gripper/dq",      name="Gripper dq (rad/s)"),
    )

    signal_tabs = None
    if joint_views:
        signal_tabs = rrb.Tabs(
            _make_contact_tab(prefix),
            rrb.Vertical(
                rrb.Grid(*joint_views, grid_columns=2),
                tcp_wrench_view,
                hpi_view,
                row_shares=[4, 1, 1],
                name="Joints",
            ),
            active_tab=0,
        )

    if camera_views and signal_tabs is not None:
        main_view = rrb.Horizontal(
            rrb.Vertical(*camera_views),
            signal_tabs,
            column_shares=[1, 2],
        )
    elif signal_tabs is not None:
        main_view = signal_tabs
    elif camera_views:
        main_view = rrb.Vertical(*camera_views)
    else:
        return None

    return rrb.Blueprint(
        main_view,
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


def send_so_arm_blueprint(
    motor_names: list[str] | None = None,
    camera_names: list[str] | None = None,
    prefix: str = "",
) -> None:
    """Send the SO arm Rerun layout blueprint to the active viewer.

    Call this after init_rerun() and after motor/camera names are known
    (i.e. after pipeline setup and robot.connect()).

    Args:
        prefix: Optional string prepended to all entity paths (e.g. "no_box").
                Lets multiple recordings coexist in one Rerun session under
                separate namespaces.
    """
    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    blueprint = _make_so_arm_blueprint(
        motor_names=motor_names or [],
        camera_names=camera_names or [],
        prefix=prefix,
    )
    if blueprint is not None:
        rr.send_blueprint(blueprint)
    _log_contact_series_styles(prefix)


def log_motor_signals_to_rerun(
    observation: RobotObservation,
    motor_names: list[str],
    prefix: str = "",
) -> None:
    """Log SO arm motor signals to Rerun under an organized per-joint hierarchy.

    Path structure:
        [{prefix}/]joint/{motor}/raw/        — unprocessed register values
        [{prefix}/]joint/{motor}/filtered/   — complementary-filtered and EMA-smoothed signals
        [{prefix}/]joint/{motor}/estimated/  — physics-estimated external torque
        [{prefix}/]joint/{motor}/model/      — individual dynamics model terms

    Only keys present in `observation` are logged, so this is safe to call
    regardless of which processor steps are active.

    Args:
        prefix: Optional namespace prefix (e.g. "no_box"). When set, all paths
                are logged under ``{prefix}/joint/...`` so multiple runs can
                coexist in one Rerun session without overwriting each other.
    """
    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    _MOTOR_SIGNAL_MAP: list[tuple[str, str]] = [
        # (obs_key_suffix, rerun_subpath)
        # Keys use the new slash-namespaced format: "{motor}.{category}/{signal}"
        # --- raw ---
        ("pos",                        "raw/pos"),
        ("vel_hw",                     "raw/vel_hw"),
        ("current_raw",                "raw/current"),
        ("load_raw",                   "raw/load"),
        ("current_raw_signed",         "raw/current_signed"),
        # --- filtered ---
        ("filtered/vel_rad",           "filtered/vel_rad"),
        ("filtered/current",           "filtered/current"),
        # --- model terms ---
        ("model/tau_motor",            "model/tau_motor"),
        ("model/tau_gravity",          "model/tau_gravity"),
        ("model/tau_friction",         "model/tau_friction"),
        ("model/tau_coriolis",         "model/tau_coriolis"),
        ("model/tau_inertial",         "model/tau_inertial"),
        ("model/tau_model",            "model/tau_model"),
        # --- estimated ---
        ("estimated/tau_ext",          "estimated/tau_ext"),
        ("estimated/tau_var",          "estimated/tau_var"),
    ]

    p = f"{prefix}/" if prefix else ""

    for motor in motor_names:
        for suffix, subpath in _MOTOR_SIGNAL_MAP:
            # New-style keys use "{motor}.{category}/{signal}" (slash-namespaced).
            # Raw keys still use "{motor}.{signal}" (dot-separated, no slash).
            key = f"{motor}.{suffix}"
            if key in observation:
                rr.log(f"{p}joint/{motor}/{subpath}", rr.Scalars(float(observation[key])))

    # TCP wrench — logged directly under tcp/wrench/* to match blueprint origin
    for component in ("fx", "fy", "fz", "tx", "ty", "tz"):
        key = f"tcp/wrench/{component}"
        if key in observation:
            rr.log(f"{p}tcp/wrench/{component}", rr.Scalars(float(observation[key])))

    # Gripper-frame wrench and press force (TCPWrenchProcessorStep, publish_local_wrench)
    for component in ("fx", "fy", "fz", "tx", "ty", "tz"):
        key = f"tcp/wrench_local/{component}"
        if key in observation:
            rr.log(f"{p}{key}", rr.Scalars(float(observation[key])))
    if "tcp/press_force" in observation:
        rr.log(f"{p}tcp/press_force", rr.Scalars(float(observation["tcp/press_force"])))

    # Contact detection (ContactDetectorProcessorStep)
    for key in ("contact/state", "contact/press_force_zeroed", "contact/on_threshold_n", "contact/off_threshold_n"):
        if key in observation:
            rr.log(f"{p}{key}", rr.Scalars(float(observation[key])))

    # HPI signals
    for sig in ("tau_ext", "q", "dq"):
        key = f"hpi/gripper/{sig}"
        if key in observation:
            rr.log(f"{p}hpi/gripper/{sig}", rr.Scalars(float(observation[key])))

def _is_scalar(x):
    return isinstance(x, (float | numbers.Real | np.integer | np.floating)) or (
        isinstance(x, np.ndarray) and x.ndim == 0
    )


def log_rerun_data(
    observation: RobotObservation | None = None,
    action: RobotAction | None = None,
    compress_images: bool = False,
) -> None:
    """
    Logs observation and action data to Rerun for real-time visualization.

    This function iterates through the provided observation and action dictionaries and sends their contents
    to the Rerun viewer. It handles different data types appropriately:
    - Scalars values (floats, ints) are logged as `rr.Scalars`.
    - 3D NumPy arrays that resemble images (e.g., with 1, 3, or 4 channels first) are transposed
      from CHW to HWC format, (optionally) compressed to JPEG and logged as `rr.Image` or `rr.EncodedImage`.
    - 1D NumPy arrays are logged as a series of individual scalars, with each element indexed.
    - Other multi-dimensional arrays are flattened and logged as individual scalars.

    Keys are automatically namespaced with "observation." or "action." if not already present.

    Args:
        observation: An optional dictionary containing observation data to log.
        action: An optional dictionary containing action data to log.
        compress_images: Whether to compress images before logging to save bandwidth & memory in exchange for cpu and quality.
    """

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    if observation:
        for k, v in observation.items():
            if v is None:
                continue
            key = k if str(k).startswith(OBS_PREFIX) else f"{OBS_STR}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
            elif isinstance(v, np.ndarray):
                arr = v
                # Convert CHW -> HWC when needed
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np.transpose(arr, (1, 2, 0))
                if arr.ndim == 1:
                    for i, vi in enumerate(arr):
                        rr.log(f"{key}_{i}", rr.Scalars(float(vi)))
                else:
                    img_entity = rr.Image(arr).compress() if compress_images else rr.Image(arr)
                    rr.log(key, img_entity, static=True)

    if action:
        for k, v in action.items():
            if v is None:
                continue
            key = k if str(k).startswith(ACTION_PREFIX) else f"{ACTION}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
            elif isinstance(v, np.ndarray):
                if v.ndim == 1:
                    for i, vi in enumerate(v):
                        rr.log(f"{key}_{i}", rr.Scalars(float(vi)))
                else:
                    # Fall back to flattening higher-dimensional arrays
                    flat = v.flatten()
                    for i, vi in enumerate(flat):
                        rr.log(f"{key}_{i}", rr.Scalars(float(vi)))
