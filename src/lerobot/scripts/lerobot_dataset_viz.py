#!/usr/bin/env python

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
""" Visualize data of **all** frames of any episode of a dataset of type LeRobotDataset.

Requires: pip install 'lerobot[dataset_viz]'  (includes dataset + viz extras)

Note: The last frame of the episode doesn't always correspond to a final state.
That's because our datasets are composed of transition from state to state up to
the antepenultimate state associated to the ultimate action to arrive in the final state.
However, there might not be a transition from a final state to another state.

Note: This script aims to visualize the data used to train the neural networks.
~What you see is what you get~. When visualizing image modality, it is often expected to observe
lossy compression artifacts since these images have been decoded from compressed mp4 videos to
save disk space. The compression factor applied has been tuned to not affect success rate.

Examples:

- Visualize data stored on a local machine:
```
local$ lerobot-dataset-viz \
    --repo-id lerobot/pusht \
    --episode-index 0
```

- Visualize data stored on a distant machine with a local viewer:
```
distant$ lerobot-dataset-viz \
    --repo-id lerobot/pusht \
    --episode-index 0 \
    --save 1 \
    --output-dir path/to/directory

local$ scp distant:path/to/directory/lerobot_pusht_episode_0.rrd .
local$ rerun lerobot_pusht_episode_0.rrd
```

- Visualize data stored on a distant machine through streaming:
```
distant$ lerobot-dataset-viz \
    --repo-id lerobot/pusht \
    --episode-index 0 \
    --mode distant \
    --grpc-port 9876

local$ rerun rerun+http://IP:GRPC_PORT/proxy
```

"""

import argparse
import gc
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.data
import tqdm

from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import ACTION, DONE, OBS_STATE, REWARD
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import send_so_arm_blueprint

_SO_MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]

_SUFFIX_TO_RERUN: dict[str, str] = {
    # raw
    "pos":                    "raw/pos",
    "vel_hw":                 "raw/vel_hw",
    "current_raw":            "raw/current",
    "load_raw":               "raw/load",
    "current_raw_signed":     "raw/current_signed",
    # filtered
    "filtered/vel_rad":       "filtered/vel_rad",
    "filtered/current":       "filtered/current",
    # estimated
    "estimated/tau_ext":      "estimated/tau_ext",
    # model
    "model/tau_motor":        "model/tau_motor",
    "model/tau_gravity":      "model/tau_gravity",
    "model/tau_friction":     "model/tau_friction",
    "model/tau_coriolis":     "model/tau_coriolis",
    "model/tau_inertial":     "model/tau_inertial",
    "model/tau_model":        "model/tau_model",
    # legacy — kept for backwards-compat with older datasets
    "vel_rad":                "filtered/vel_rad",
    "current_raw_signed_lp":  "filtered/current",
    "torque_estimated":       "estimated/tau_ext",
    "torque_motor_signed":    "model/tau_motor",
    "torque_gravity":         "model/tau_gravity",
    "torque_friction":        "model/tau_friction",
    "torque_coriolis":        "model/tau_coriolis",
    "torque_inertial":        "model/tau_inertial",
    "torque_model":           "model/tau_model",
}

# Signals that don't follow the {motor}.{suffix} pattern — matched by full key name.
_EXTRA_SIGNAL_ROUTING: dict[str, str] = {
    "tcp/wrench/fx":       "tcp/wrench/fx",
    "tcp/wrench/fy":       "tcp/wrench/fy",
    "tcp/wrench/fz":       "tcp/wrench/fz",
    "tcp/wrench/tx":       "tcp/wrench/tx",
    "tcp/wrench/ty":       "tcp/wrench/ty",
    "tcp/wrench/tz":       "tcp/wrench/tz",
    "hpi/gripper/tau_ext": "hpi/gripper/tau_ext",
    "hpi/gripper/q":       "hpi/gripper/q",
    "hpi/gripper/dq":      "hpi/gripper/dq",
}


def _build_extra_routing(state_names: list[str]) -> list[tuple[int, str]]:
    """Return (col_index, rerun_path) for tcp/wrench and hpi/gripper signals."""
    routing = []
    for idx, name in enumerate(state_names):
        rr_path = _EXTRA_SIGNAL_ROUTING.get(name)
        if rr_path is not None:
            routing.append((idx, rr_path))
    return routing


def _build_so_routing(state_names: list[str]) -> list[tuple[int, str]]:
    """Return (col_index, rerun_path) for each recognised SO motor signal."""
    motor_set = set(_SO_MOTOR_NAMES)
    routing = []
    for idx, name in enumerate(state_names):
        parts = name.split(".", 1)
        if len(parts) != 2:
            continue
        motor, suffix = parts
        if motor not in motor_set:
            continue
        sub = _SUFFIX_TO_RERUN.get(suffix)
        if sub is not None:
            routing.append((idx, f"joint/{motor}/{sub}"))
    return routing


def to_hwc_uint8_numpy(chw_float32_torch: torch.Tensor) -> np.ndarray:
    assert chw_float32_torch.dtype == torch.float32
    assert chw_float32_torch.ndim == 3
    c, h, w = chw_float32_torch.shape
    assert c < h and c < w, f"expect channel first images, but instead {chw_float32_torch.shape}"
    hwc_uint8_numpy = (chw_float32_torch * 255).type(torch.uint8).permute(1, 2, 0).numpy()
    return hwc_uint8_numpy


def visualize_dataset(
    dataset: LeRobotDataset,
    episode_index: int,
    batch_size: int = 32,
    num_workers: int = 0,
    mode: str = "local",
    web_port: int = 9090,
    grpc_port: int = 9876,
    save: bool = False,
    output_dir: Path | None = None,
    display_compressed_images: bool = False,
    **kwargs,
) -> Path | None:
    if save:
        assert output_dir is not None, (
            "Set an output directory where to write .rrd files with `--output-dir path/to/directory`."
        )

    repo_id = dataset.repo_id

    logging.info("Loading dataloader")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    logging.info("Starting Rerun")

    if mode not in ["local", "distant"]:
        raise ValueError(mode)

    from lerobot.utils.import_utils import require_package

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    spawn_local_viewer = mode == "local" and not save
    rr.init(f"{repo_id}/episode_{episode_index}", spawn=spawn_local_viewer)

    # Manually call python garbage collector after `rr.init` to avoid hanging in a blocking flush
    # when iterating on a dataloader with `num_workers` > 0
    # TODO(rcadene): remove `gc.collect` when rerun version 0.16 is out, which includes a fix
    gc.collect()

    if mode == "distant":
        server_uri = rr.serve_grpc(grpc_port=grpc_port)
        logging.info(f"Connect to a Rerun Server: rerun rerun+http://IP:{grpc_port}/proxy")
        rr.serve_web_viewer(open_browser=False, web_port=web_port, connect_to=server_uri)

    logging.info("Logging to Rerun")

    action_names = dataset.meta.names.get(ACTION) or []
    raw_state_names = dataset.meta.names.get(OBS_STATE) or []
    state_names: list[str] = list(raw_state_names) if isinstance(raw_state_names, list) else []

    # Build SO arm joint routing if this dataset contains SO motor features.
    so_routing = _build_so_routing(state_names)
    extra_routing = _build_extra_routing(state_names)
    all_routed_indices = {idx for idx, _ in so_routing} | {idx for idx, _ in extra_routing}
    cam_names = [k.replace("observation.images.", "") for k in dataset.meta.camera_keys]
    if so_routing or extra_routing:
        motor_names = [m for m in _SO_MOTOR_NAMES if any(m in path for _, path in so_routing)]
        send_so_arm_blueprint(motor_names=motor_names or None, camera_names=cam_names or None)

    first_index = None
    for batch in tqdm.tqdm(dataloader, total=len(dataloader)):
        if first_index is None:
            first_index = batch["index"][0].item()
        # iterate over the batch
        for i in range(len(batch["index"])):
            rr.set_time("frame_index", sequence=batch["index"][i].item() - first_index)
            rr.set_time("timestamp", timestamp=batch["timestamp"][i].item())

            # display each camera image — log under observation.{cam} to match the blueprint origin
            for key in dataset.meta.camera_keys:
                img = to_hwc_uint8_numpy(batch[key][i])
                img_entity = rr.Image(img).compress() if display_compressed_images else rr.Image(img)
                cam_name = key.replace("observation.images.", "")
                rr.log(f"observation.{cam_name}", entity=img_entity)

            # display each dimension of action space (e.g. actuators command)
            if ACTION in batch:
                for dim_idx, val in enumerate(batch[ACTION][i]):
                    dim_name = action_names[dim_idx] if dim_idx < len(action_names) else str(dim_idx)
                    rr.log(f"{ACTION}/{dim_name}", rr.Scalars(val.item()))

            # display observed state — SO motor signals go to joint/{motor}/... hierarchy;
            # tcp/wrench and hpi/gripper go to their canonical paths;
            # any remaining features fall back to the flat state/ namespace.
            if OBS_STATE in batch:
                state_vec = batch[OBS_STATE][i]
                if so_routing or extra_routing:
                    for col_idx, rerun_path in so_routing:
                        rr.log(rerun_path, rr.Scalars(float(state_vec[col_idx])))
                    for col_idx, rerun_path in extra_routing:
                        rr.log(rerun_path, rr.Scalars(float(state_vec[col_idx])))
                    for dim_idx, val in enumerate(state_vec):
                        if dim_idx not in all_routed_indices:
                            dim_name = state_names[dim_idx] if dim_idx < len(state_names) else str(dim_idx)
                            rr.log(f"state/{dim_name}", rr.Scalars(val.item()))
                else:
                    for dim_idx, val in enumerate(state_vec):
                        dim_name = state_names[dim_idx] if dim_idx < len(state_names) else str(dim_idx)
                        rr.log(f"state/{dim_name}", rr.Scalars(val.item()))

            if DONE in batch:
                rr.log(DONE, rr.Scalars(batch[DONE][i].item()))

            if REWARD in batch:
                rr.log(REWARD, rr.Scalars(batch[REWARD][i].item()))

            if "next.success" in batch:
                rr.log("next.success", rr.Scalars(batch["next.success"][i].item()))

    if mode == "local" and save:
        # save .rrd locally
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        repo_id_str = repo_id.replace("/", "_")
        rrd_path = output_dir / f"{repo_id_str}_episode_{episode_index}.rrd"
        rr.save(rrd_path)
        return rrd_path

    elif mode == "distant":
        # stop the process from exiting since it is serving the websocket connection
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Ctrl-C received. Exiting.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Name of hugging face repository containing a LeRobotDataset dataset (e.g. `lerobot/pusht`).",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        required=True,
        help="Episode to visualize.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Root directory for the dataset stored locally (e.g. `--root data`). By default, the dataset will be loaded from hugging face cache folder, or downloaded from the hub if available.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory path to write a .rrd file when `--save 1` is set.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size loaded by DataLoader.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of processes of Dataloader for loading the data.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="local",
        help=(
            "Mode of viewing between 'local' or 'distant'. "
            "'local' requires data to be on a local machine. It spawns a viewer to visualize the data locally. "
            "'distant' creates a server on the distant machine where the data is stored. "
            "Visualize the data by connecting to the server with `rerun rerun+http://IP:GRPC_PORT/proxy` on the local machine."
        ),
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=9090,
        help="Web port for rerun.io when `--mode distant` is set.",
    )
    parser.add_argument(
        "--ws-port",
        type=int,
        help="deprecated, please use --grpc-port instead.",
    )
    parser.add_argument(
        "--grpc-port",
        type=int,
        default=9876,
        help="gRPC port for rerun.io when `--mode distant` is set.",
    )
    parser.add_argument(
        "--save",
        type=int,
        default=0,
        help=(
            "Save a .rrd file in the directory provided by `--output-dir`. "
            "It also deactivates the spawning of a viewer. "
            "Visualize the data by running `rerun path/to/file.rrd` on your local machine."
        ),
    )

    parser.add_argument(
        "--tolerance-s",
        type=float,
        default=1e-4,
        help=(
            "Tolerance in seconds used to ensure data timestamps respect the dataset fps value"
            "This is argument passed to the constructor of LeRobotDataset and maps to its tolerance_s constructor argument"
            "If not given, defaults to 1e-4."
        ),
    )

    parser.add_argument(
        "--display-compressed-images",
        action="store_true",
        help="If set, display compressed images in Rerun instead of uncompressed ones.",
    )

    args = parser.parse_args()
    kwargs = vars(args)
    repo_id = kwargs.pop("repo_id")
    root = Path(kwargs.pop("root")).expanduser().resolve() if kwargs.get("root") else None
    tolerance_s = kwargs.pop("tolerance_s")

    if kwargs["ws_port"] is not None:
        logging.warning(
            "--ws-port is deprecated and will be removed in future versions. Please use --grpc-port instead."
        )
        logging.warning("Setting grpc_port to ws_port value.")
        kwargs["grpc_port"] = kwargs.pop("ws_port")

    init_logging()
    logging.info("Loading dataset")
    dataset = LeRobotDataset(repo_id, episodes=[args.episode_index], root=root, tolerance_s=tolerance_s)

    visualize_dataset(dataset, **vars(args))


if __name__ == "__main__":
    main()
