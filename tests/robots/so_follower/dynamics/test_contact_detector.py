#!/usr/bin/env python
"""Tests for ContactDetector / ContactDetectorProcessorStep (N4)."""

from __future__ import annotations

import numpy as np
import pytest

from lerobot.robots.so_follower.dynamics.contact_detector import (
    ContactDetector,
    ContactDetectorProcessorStep,
    ContactState,
)

DT = 1.0 / 30.0


def _run(detector: ContactDetector, forces) -> list[ContactState]:
    return [detector.update(f, i * DT) for i, f in enumerate(forces)]


def test_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        ContactDetector(on_threshold_n=0.5, off_threshold_n=1.0)


def test_debounce_needs_consecutive_frames():
    det = ContactDetector(on_threshold_n=1.0, off_threshold_n=0.5, on_frames=3, off_frames=5)
    # Two-frame spikes separated by a low sample never confirm contact.
    states = _run(det, [2.0, 2.0, 0.0, 2.0, 2.0, 0.0])
    assert all(s is ContactState.FREE for s in states)
    # The third consecutive high sample does.
    states = _run(det, [2.0, 2.0, 2.0])
    assert states == [ContactState.FREE, ContactState.FREE, ContactState.CONTACT]


def test_hysteresis_holds_contact_between_thresholds():
    det = ContactDetector(on_threshold_n=1.0, off_threshold_n=0.5, on_frames=1, off_frames=2)
    _run(det, [2.0])
    assert det.state is ContactState.CONTACT
    # 0.7 N is below on but above off: stays in contact.
    assert all(s is ContactState.CONTACT for s in _run(det, [0.7] * 10))
    # Two frames below off: back to free.
    assert _run(det, [0.2, 0.2])[-1] is ContactState.FREE


def test_noisy_free_space_never_triggers():
    rng = np.random.default_rng(0)
    det = ContactDetector(on_threshold_n=1.0, off_threshold_n=0.5)
    noise = rng.normal(0.0, 0.2, size=3000)  # 5 sigma below on threshold
    assert all(s is ContactState.FREE for s in _run(det, noise))


def test_step_contact_detected_within_on_frames():
    det = ContactDetector(on_threshold_n=1.0, off_threshold_n=0.5, on_frames=3)
    forces = [0.0] * 30 + [2.0] * 30
    states = _run(det, forces)
    first_contact = states.index(ContactState.CONTACT)
    assert first_contact == 30 + 3 - 1


def test_rezero_removes_constant_bias():
    det = ContactDetector(on_threshold_n=1.0, off_threshold_n=0.5, on_frames=1, rezero_window_s=0.3)
    bias = 1.5  # above the on threshold: without rezero this reads as contact
    _run(det, [bias] * 30)
    assert det.state is ContactState.CONTACT
    offset = det.rezero()
    assert offset == pytest.approx(bias)
    assert det.state is ContactState.FREE
    t0 = 30 * DT
    assert det.update(bias + 0.2, t0) is ContactState.FREE
    assert det.update(bias + 2.0, t0 + DT) is ContactState.CONTACT


def test_rezero_uses_only_recent_window():
    det = ContactDetector(on_threshold_n=1.0, off_threshold_n=0.5, rezero_window_s=0.3)
    _run(det, [5.0] * 30 + [0.4] * 30)  # last 0.3 s are all 0.4
    assert det.rezero() == pytest.approx(0.4)


def test_processor_step_publishes_keys_and_skips_without_press_force():
    step = ContactDetectorProcessorStep(on_threshold_n=1.0, off_threshold_n=0.5, rezero_on_start=False)
    assert step.observation({"foo": 1.0}) == {"foo": 1.0}
    out = step.observation({"tcp/press_force": 0.1})
    for key in ("contact/state", "contact/press_force_zeroed", "contact/on_threshold_n", "contact/off_threshold_n"):
        assert key in out
    assert out["contact/state"] == 0.0


def test_processor_step_declares_only_saved_features():
    from lerobot.configs.types import PipelineFeatureType

    step = ContactDetectorProcessorStep()
    features = step.transform_features({PipelineFeatureType.OBSERVATION: {}})
    assert set(features[PipelineFeatureType.OBSERVATION]) == {"contact/state", "contact/press_force_zeroed"}
