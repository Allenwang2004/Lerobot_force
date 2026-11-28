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

"""Binary contact detection from the gripper-frame press force.

``ContactDetector`` turns the scalar ``tcp/press_force`` (N) into FREE / CONTACT
with a two-threshold hysteresis and consecutive-frame debouncing:

    FREE    → CONTACT  after ``on_frames``  consecutive samples with f > on_threshold_n
    CONTACT → FREE     after ``off_frames`` consecutive samples with f < off_threshold_n

where f = press_force − offset. ``rezero()`` sets the offset to the mean press force
over the last ``rezero_window_s`` seconds; call it while the tool is in free space
(e.g. right before an approach) to remove the slowly varying bias left by tool
weight and calibration error.

``ContactDetectorProcessorStep`` runs the detector inside the live observation
pipeline, after ``TCPWrenchProcessorStep``.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    ObservationProcessorStep,
    ProcessorStepRegistry,
    RobotObservation,
)

logger = logging.getLogger(__name__)


class ContactState(IntEnum):
    FREE = 0
    CONTACT = 1


class ContactDetector:
    """Hysteresis + debounce contact detector on a scalar press force (N)."""

    def __init__(
        self,
        on_threshold_n: float,
        off_threshold_n: float,
        on_frames: int = 3,
        off_frames: int = 5,
        rezero_window_s: float = 0.3,
    ) -> None:
        if off_threshold_n > on_threshold_n:
            raise ValueError(
                f"off_threshold_n ({off_threshold_n}) must be <= on_threshold_n ({on_threshold_n})"
            )
        if on_frames < 1 or off_frames < 1:
            raise ValueError("on_frames and off_frames must be >= 1")
        if rezero_window_s <= 0:
            raise ValueError("rezero_window_s must be > 0")
        self.on_threshold_n = float(on_threshold_n)
        self.off_threshold_n = float(off_threshold_n)
        self.on_frames = int(on_frames)
        self.off_frames = int(off_frames)
        self.rezero_window_s = float(rezero_window_s)
        self.reset()

    def reset(self) -> None:
        """Back to FREE with zero offset and empty history."""
        self.state = ContactState.FREE
        self.offset_n = 0.0
        self.zeroed_force_n = 0.0
        self._streak = 0
        self._history: deque[tuple[float, float]] = deque()

    def update(self, press_force: float, t: float) -> ContactState:
        """Feed one sample.

        Args:
            press_force: raw press force (N), before offset removal.
            t: sample time (s), monotonically non-decreasing.

        Returns:
            The state after this sample.
        """
        press_force = float(press_force)
        self._history.append((float(t), press_force))
        while self._history and self._history[0][0] < t - self.rezero_window_s:
            self._history.popleft()

        f = press_force - self.offset_n
        self.zeroed_force_n = f

        if self.state is ContactState.FREE:
            self._streak = self._streak + 1 if f > self.on_threshold_n else 0
            if self._streak >= self.on_frames:
                self.state, self._streak = ContactState.CONTACT, 0
        else:
            self._streak = self._streak + 1 if f < self.off_threshold_n else 0
            if self._streak >= self.off_frames:
                self.state, self._streak = ContactState.FREE, 0
        return self.state

    def rezero(self) -> float:
        """Set the offset to the mean raw press force over the last ``rezero_window_s``.

        Call only while the tool is in free space: the state is set back to FREE.
        Returns the new offset (N); with no history yet the offset is left unchanged.
        """
        if self._history:
            self.offset_n = float(np.mean([f for _, f in self._history]))
            self.zeroed_force_n = self._history[-1][1] - self.offset_n
        self.state, self._streak = ContactState.FREE, 0
        return self.offset_n


@ProcessorStepRegistry.register("contact_detection")
@dataclass
class ContactDetectorProcessorStep(ObservationProcessorStep):
    """Live FREE / CONTACT detection from ``tcp/press_force``.

    Must run after ``TCPWrenchProcessorStep`` with ``publish_local_wrench=True``.
    When ``rezero_on_start`` is set, the offset is taken from the first
    ``rezero_window_s`` seconds of samples, so keep the arm still in free space
    when the loop starts.

    Published obs keys (saved to the dataset):
      contact/state             — 0 = FREE, 1 = CONTACT
      contact/press_force_zeroed — press_force − offset (N)

    Display-only keys (not declared as features, so not saved to the dataset):
      contact/on_threshold_n, contact/off_threshold_n, contact/offset_n
    """

    on_threshold_n: float = 1.0
    off_threshold_n: float = 0.5
    on_frames: int = 3
    off_frames: int = 5
    rezero_window_s: float = 0.3
    rezero_on_start: bool = True

    _detector: ContactDetector = field(init=False, repr=False)
    _t_start: Optional[float] = field(default=None, init=False, repr=False)
    _start_rezero_done: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self._detector = ContactDetector(
            on_threshold_n=self.on_threshold_n,
            off_threshold_n=self.off_threshold_n,
            on_frames=self.on_frames,
            off_frames=self.off_frames,
            rezero_window_s=self.rezero_window_s,
        )
        self._start_rezero_done = not self.rezero_on_start

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        obs = features.get(PipelineFeatureType.OBSERVATION, {})
        obs["contact/state"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs["contact/press_force_zeroed"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        if "tcp/press_force" not in obs:
            return obs
        t = time.perf_counter()
        if self._t_start is None:
            self._t_start = t
        detector = self._detector
        detector.update(obs["tcp/press_force"], t)
        if not self._start_rezero_done and t - self._t_start >= self.rezero_window_s:
            offset = detector.rezero()
            self._start_rezero_done = True
            logger.info("ContactDetector: start-up rezero, offset = %.3f N", offset)

        obs["contact/state"] = float(detector.state)
        obs["contact/press_force_zeroed"] = float(detector.zeroed_force_n)
        obs["contact/on_threshold_n"] = detector.on_threshold_n
        obs["contact/off_threshold_n"] = detector.off_threshold_n
        obs["contact/offset_n"] = detector.offset_n
        return obs

    def reset(self) -> None:
        self._detector.reset()
        self._t_start = None
        self._start_rezero_done = not self.rezero_on_start
