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

"""Rerun visualization backend.

Live control-loop streaming to the Rerun viewer (:func:`log_rerun_data`). Callers usually select a
backend at runtime through the dispatch in :mod:`lerobot.utils.visualization_utils` rather than
importing from here directly. Requires the ``viz`` extra (``pip install 'lerobot[viz]'``).
"""

import logging
import numbers
import os
import socket

import numpy as np

from lerobot.configs import DEPTH_MILLIMETER_UNIT, infer_depth_unit
from lerobot.lerobot_types import PolicyPrediction, RobotAction, RobotObservation

from .constants import ACTION, ACTION_PREFIX, OBS_IMAGES, OBS_PREFIX, OBS_STR, PREDICTION
from .import_utils import require_package

logger = logging.getLogger(__name__)

# (height, width) of each image entity logged so far, so policy overlays given in image
# fractions can be scaled to pixels.
_IMAGE_SIZES: dict[str, tuple[int, int]] = {}

_RERUN_DEFAULT_PORT = 9876

# Set by `send_so_arm_blueprint`: a hand-made layout is active, so `log_rerun_data` must not replace
# it with its automatic grid. Reset by `init_rerun`.
_CUSTOM_LAYOUT_ACTIVE = False


def rerun_viewer_is_live(port: int = _RERUN_DEFAULT_PORT) -> bool:
    """Return True if a Rerun viewer is already listening on *port* (localhost)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _is_scalar(x):
    return isinstance(x, (float | numbers.Real | np.integer | np.floating)) or (
        isinstance(x, np.ndarray) and x.ndim == 0
    )


def init_rerun(
    session_name: str = "lerobot_control_loop", ip: str | None = None, port: int | None = None
) -> bool:
    """
    Initializes the Rerun SDK for visualizing the control loop.

    A local viewer that is already running is reused instead of spawning a second one.

    Args:
        session_name: Name of the Rerun session.
        ip: Optional IP for connecting to a Rerun server.
        port: Optional port for connecting to a Rerun server.

    Returns:
        True if a fresh viewer was spawned (callers should send their blueprint); False if a remote
        or already-running viewer is used (its current layout is kept).
    """
    global _CUSTOM_LAYOUT_ACTIVE

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    # Reset the blueprint cache for the new session.
    log_rerun_data.blueprint = None  # type: ignore[attr-defined]
    log_rerun_data.blueprint_paths = None  # type: ignore[attr-defined]
    _IMAGE_SIZES.clear()
    _CUSTOM_LAYOUT_ACTIVE = False

    batch_size = os.getenv("RERUN_FLUSH_NUM_BYTES", "8000")
    os.environ["RERUN_FLUSH_NUM_BYTES"] = batch_size
    rr.init(session_name)
    memory_limit = os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "10%")
    if ip and port:
        rr.connect_grpc(url=f"rerun+http://{ip}:{port}/proxy")
        return False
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
    global _CUSTOM_LAYOUT_ACTIVE
    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    blueprint = _make_so_arm_blueprint(
        motor_names=motor_names or [],
        camera_names=camera_names or [],
        prefix=prefix,
    )
    if blueprint is not None:
        rr.send_blueprint(blueprint)
        _CUSTOM_LAYOUT_ACTIVE = True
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


def _build_blueprint(
    observation_paths: set[str],
    action_paths: set[str],
    image_paths: set[str],
    text_paths: set[str] = frozenset(),  # type: ignore[assignment]
):
    """Build a Rerun blueprint laying out images, scalar series and text panels in separate views.

    Each image (camera or predicted frame) gets a spatial view, observation and action scalars each
    get a time-series view, and each predicted text gets a text panel. All arranged in a grid.
    """

    # Safe + zero-overhead: `log_rerun_data` already ran the `require_package` guard and imported rerun.
    import rerun.blueprint as rrb

    views = [rrb.Spatial2DView(origin=path, name=path) for path in sorted(image_paths)]

    if observation_paths:
        views.append(rrb.TimeSeriesView(name="observation", contents=sorted(observation_paths)))
    if action_paths:
        views.append(rrb.TimeSeriesView(name="action", contents=sorted(action_paths)))
    views += [rrb.TextDocumentView(origin=path, name=path) for path in sorted(text_paths)]

    return rrb.Blueprint(rrb.Grid(*views))


def _ensure_blueprint(
    observation_paths: set[str],
    action_paths: set[str],
    image_paths: set[str],
    text_paths: set[str] = frozenset(),  # type: ignore[assignment]
) -> None:
    """Send the blueprint on the first data, and again whenever an entity that needs a view appears.

    Predictions can show up long after the first observation (e.g. on the first predicted chunk),
    so the layout grows with them instead of being frozen by the first call.
    """
    if _CUSTOM_LAYOUT_ACTIVE:
        return
    groups = (observation_paths, action_paths, image_paths, text_paths)
    known = getattr(log_rerun_data, "blueprint_paths", None)
    if getattr(log_rerun_data, "blueprint", None) is None or known is None:
        known = tuple(set() for _ in groups)
    elif all(new <= seen for new, seen in zip(groups, known, strict=True)):
        return

    merged = tuple(seen | new for seen, new in zip(known, groups, strict=True))
    if not any(merged):
        return

    # Safe + zero-overhead: `log_rerun_data` already ran the `require_package` guard and imported rerun.
    import rerun as rr

    blueprint = _build_blueprint(*merged)
    log_rerun_data.blueprint = blueprint  # type: ignore[attr-defined]
    log_rerun_data.blueprint_paths = merged  # type: ignore[attr-defined]
    rr.send_blueprint(blueprint)


def _log_image(rr, key: str, arr: np.ndarray, image_paths: set[str], compress_images: bool) -> None:
    """Log a 2D/3D array as an image (CHW -> HWC when needed; single-channel as depth)."""
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        # At record time, the depth unit is inferred from the frame type.
        depth_unit = infer_depth_unit(arr.dtype)
        img_entity = rr.DepthImage(
            arr,
            meter=1000.0 if depth_unit == DEPTH_MILLIMETER_UNIT else 1.0,
            colormap=rr.components.Colormap.Viridis,
        )
    else:
        img_entity = rr.Image(arr).compress() if compress_images else rr.Image(arr)
    rr.log(key, entity=img_entity, static=True)
    image_paths.add(key)
    _IMAGE_SIZES[key] = (arr.shape[0], arr.shape[1])


def _camera_entity(camera: str) -> str | None:
    """Entity a camera's frames were logged under, for a policy-side feature key or a robot key.

    The control loop logs robot cameras as ``observation.<name>`` while a policy refers to them by
    feature key (``observation.images.<name>``); both resolve to whichever was actually logged.
    """
    name = camera.removeprefix(f"{OBS_IMAGES}.").removeprefix(OBS_PREFIX)
    for entity in (camera, f"{OBS_STR}.{name}", f"{OBS_IMAGES}.{name}"):
        if entity in _IMAGE_SIZES:
            return entity
    return None


def _log_prediction(
    rr,
    prediction: PolicyPrediction,
    observation_paths: set[str],
    image_paths: set[str],
    text_paths: set[str],
    compress_images: bool,
) -> None:
    """Log the first environment of a policy's prediction, named after what it predicts.

    A predicted ``observation.images.top`` is logged as ``prediction.images.top`` and predicted
    language as ``prediction.<style>``. Boxes are logged under their camera's entity instead, so they
    draw over its image.
    """
    for key, value in prediction.get("observation", {}).items():
        path = f"{PREDICTION}.{key.removeprefix(OBS_PREFIX)}"
        arr = value[0].numpy(force=True)
        if arr.ndim == 1:
            rr.log(path, rr.Scalars(arr.astype(float)))
            observation_paths.add(path)
        else:
            _log_image(rr, path, arr, image_paths, compress_images)
    for style, texts in prediction.get("language", {}).items():
        text = texts[0]
        path = f"{PREDICTION}.{style}"
        rr.log(path, rr.TextDocument(text))
        text_paths.add(path)
    for camera_key, answers in prediction.get("boxes", {}).items():
        answer = answers[0]
        camera = _camera_entity(camera_key)
        if camera is None:
            logger.debug("Skipping predicted boxes: camera %r was not logged", camera_key)
            continue
        height, width = _IMAGE_SIZES[camera]
        detections = answer["detections"]
        boxes = np.asarray([d["bbox"] for d in detections], dtype=float).reshape(-1, 4)
        boxes = boxes * (width, height, width, height)
        # Under the camera's entity so they draw over its image; no detections clears them.
        entity = f"{camera}/{PREDICTION}"
        if len(boxes):
            labels = [d["label"] for d in detections]
            rr.log(
                entity, rr.Boxes2D(array=boxes, array_format=rr.Box2DFormat.XYXY, labels=labels), static=True
            )
        else:
            rr.log(entity, rr.Clear(recursive=False), static=True)


def log_rerun_data(
    observation: RobotObservation | None = None,
    action: RobotAction | None = None,
    compress_images: bool = False,
    prediction: PolicyPrediction | None = None,
) -> None:
    """
    Logs observation, action and policy-prediction data to Rerun for real-time visualization.

    This function iterates through the provided observation and action dictionaries and sends their contents
    to the Rerun viewer. It handles different data types appropriately:
    - Scalars values (floats, ints) are logged as `rr.Scalars`.
    - 3D NumPy arrays that resemble images (e.g., with 1, 3, or 4 channels first) are transposed
      from CHW to HWC format, (optionally) compressed to JPEG and logged as `rr.Image` or `rr.EncodedImage`.
    - 1D NumPy arrays are logged as a single `rr.Scalars` batch under one entity path, so that every
      dimension shares the same view instead of being split across one view per element.
    - Multi-dimensional **action** arrays are flattened and logged as a single `rr.Scalars` batch.

    Keys are automatically namespaced with "observation." or "action." if not already present.

    On the first call, a blueprint is built and sent so observation and action scalars get separate
    time-series views and each image gets its own spatial view.

    Args:
        observation: An optional dictionary containing observation data to log.
        action: An optional dictionary containing action data to log.
        compress_images: Whether to compress images before logging to save bandwidth & memory in exchange for cpu and quality.
        prediction: An optional `PolicyPrediction`, of which the first environment is logged, named
            after what it predicts: a predicted ``observation.images.top`` as ``prediction.images.top``,
            language as ``prediction.<style>`` in text panels, and boxes over the camera they are on.
    """

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    observation_paths: set[str] = set()
    action_paths: set[str] = set()
    image_paths: set[str] = set()
    text_paths: set[str] = set()

    if observation:
        for k, v in observation.items():
            if v is None:
                continue
            key = k if str(k).startswith(OBS_PREFIX) else f"{OBS_STR}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
                observation_paths.add(key)
            elif isinstance(v, np.ndarray):
                if v.ndim == 1:
                    rr.log(key, rr.Scalars(v.astype(float)))
                    observation_paths.add(key)
                else:
                    _log_image(rr, key, v, image_paths, compress_images)

    if action:
        for k, v in action.items():
            if v is None:
                continue
            key = k if str(k).startswith(ACTION_PREFIX) else f"{ACTION}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
                action_paths.add(key)
            elif isinstance(v, np.ndarray):
                # Flatten any (incl. higher-dimensional) array into a single batched Scalars
                rr.log(key, rr.Scalars(v.reshape(-1).astype(float)))
                action_paths.add(key)

    if prediction:
        _log_prediction(rr, prediction, observation_paths, image_paths, text_paths, compress_images)

    _ensure_blueprint(observation_paths, action_paths, image_paths, text_paths)
