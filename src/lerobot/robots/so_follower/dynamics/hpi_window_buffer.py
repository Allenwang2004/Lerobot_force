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

"""Rolling buffer that assembles the HPI temporal window during rollout.

Temporal coverage must match the training ``delta_timestamps`` exactly, so the
buffer stores the full dense history and downsamples to ``window`` frames.

At 30 Hz, 2 seconds of history = 60 consecutive frames. The training dataset
uses ``delta_timestamps`` to fetch 10 frames uniformly spaced over those 60
(one sample every ~6.67 frames ≈ 0.22 s). The rollout buffer must reproduce
the same sparse sampling:

    dense buffer length  = round(span_s × fps)  = round(2.0 × 30) = 60
    output frames        = window = 10
    stride               = 60 / (10 - 1) ≈ 6.67 → indices via linspace

At each 30 Hz control step:
  1. Push the current 9-dim HPI observation into a 60-slot deque.
  2. Sample 10 frames at linspace(0, 59, 10) indices (oldest → newest).
  3. Write ``obs["observation.hpi"]`` as the resulting ``(10, 9)`` array.

``build_dataset_frame`` detects the pre-assembled ndarray and passes it
through unchanged; ``prepare_observation_for_inference`` adds the batch
dimension → ``(1, 10, 9)`` tensor, matching training.

The buffer is zero-initialised so early-episode steps have zero-padded
history. Contact typically happens after the approach phase, so padding is
acceptable in practice.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import ObservationProcessorStep, ProcessorStepRegistry, RobotObservation

from .tcp_wrench_processor import _HPI_SIGNAL_NAMES


@ProcessorStepRegistry.register("hpi_window_buffer")
@dataclass
class HpiWindowBuffer(ObservationProcessorStep):
    """Reproduce the training delta_timestamps window in real-time.

    At 30 Hz, ``span_s=2.0`` means a 60-frame dense buffer from which
    ``window=10`` frames are uniformly sampled (stride ~6.67 frames ≈ 0.22 s),
    matching the ``hpi_delta_timestamps`` offsets produced by ``ACTConfig``.

    Args:
        window:  Number of output frames (must match ``ACTConfig.hpi_window``).
        dim:     HPI vector dimension (must match ``ACTConfig.hpi_dim``).
        span_s:  Time span covered by the window in seconds.
        fps:     Control-loop frequency used to convert span_s to frame count.
    """

    window: int = 10
    dim: int = 9
    span_s: float = 2.0
    fps: int = 30

    _dense_buf: deque = field(default=None, init=False, repr=False)
    _sample_indices: np.ndarray = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # +1 so the oldest slot sits at exactly -span_s (e.g. index 0 = -60/30 = -2.0s).
        # Without +1 the buffer is 60 slots → oldest at -(59/30)=-1.967s, not -2.0s.
        dense_len = max(round(self.span_s * self.fps) + 1, self.window)
        self._dense_buf = deque(
            [np.zeros(self.dim, dtype=np.float32) for _ in range(dense_len)],
            maxlen=dense_len,
        )
        # Uniformly spaced indices from oldest (0) to newest (dense_len-1).
        # Using round() so indices stay within [0, dense_len-1].
        self._sample_indices = np.round(
            np.linspace(0, dense_len - 1, self.window)
        ).astype(int)

    def reset(self) -> None:
        """Clear the buffer — call between episodes."""
        self.__post_init__()

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        # observation.hpi is already declared by TCPWrenchProcessorStep.
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        frame = np.array(
            [float(obs.get(key, 0.0)) for key in _HPI_SIGNAL_NAMES],
            dtype=np.float32,
        )
        self._dense_buf.append(frame)
        buf_list = list(self._dense_buf)
        # Sample window frames from the dense history: shape (window, dim)
        obs["observation.hpi"] = np.stack(
            [buf_list[i] for i in self._sample_indices], axis=0
        )
        return obs
