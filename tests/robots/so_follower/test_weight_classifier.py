"""Light/heavy classifier on weighing features (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from lerobot.robots.so_follower.weight_classifier import (
    WeightClassifier,
    cross_validate,
    delta_features,
    examples_from_entries,
    midpoint_threshold,
    weighing_values,
)

NAMES = ("fz_slef_up", "fz_up")


def _entries(rng: np.random.Generator, sessions: int = 3, per_session: int = 8) -> list[dict]:
    entries = []
    for s in range(sessions):
        drift = rng.normal(0, 0.05)
        empty = {"fz_slef_up": -0.6 + drift, "fz_up": -2.0 + drift, "fz_slef_down": 0.5, "fz_down": 1.0}
        entries.append({"kind": "empty_reference", "session": f"s{s}", "index": 0, "weigh_means": empty})
        for i in range(per_session):
            heavy = i % 2 == 0
            delta = (0.95 if heavy else 0.70) + rng.normal(0, 0.04)
            means = {
                "fz_slef_up": empty["fz_slef_up"] + delta,
                "fz_up": empty["fz_up"] + 1.4 * delta,
                "fz_slef_down": 0.5,
                "fz_down": 1.0,
            }
            strokes = [{"stroke": 0, "direction": "up", "fz": means["fz_up"], "fz_slef": means["fz_slef_up"]}]
            entries.append(
                {
                    "kind": "episode",
                    "episode_index": len(entries),
                    "session": f"s{s}",
                    "empty_reference_index": 0,
                    "is_heavy": heavy,
                    "weigh_means": means,
                    "strokes": strokes,
                }
            )
    return entries


def test_examples_subtract_the_session_empty_reference():
    entries = _entries(np.random.default_rng(0))
    x, y, groups = examples_from_entries(entries, NAMES)
    assert x.shape == (24, 2) and y.sum() == 12 and set(groups) == {"s0", "s1", "s2"}
    assert np.all(x[y, 0] > 0.8) and np.all(x[~y, 0] < 0.85)


def test_first_stroke_feature_uses_the_run_mean_reference():
    values = weighing_values(
        {"fz_slef_up": 1.0}, [{"stroke": 0, "direction": "up", "fz": 2.0, "fz_slef": 0.9}]
    )
    assert values["fz_slef_up_s0"] == 0.9
    assert delta_features(
        values, {"fz_slef_up": 0.4, "fz_up": 1.0}, ("fz_slef_up_s0", "fz_up_s0")
    ).tolist() == (pytest.approx([0.5, 1.0]))


def test_classifier_and_threshold_separate_and_round_trip(tmp_path):
    x, y, groups = examples_from_entries(_entries(np.random.default_rng(1)), NAMES)
    cv = cross_validate(x, y, groups, NAMES)
    assert cv["scheme"] == "leave-one-session-out" and cv["n"] == 24
    assert cv["classifier_accuracy"] == 1.0 and cv["threshold_accuracy"] == 1.0
    model = WeightClassifier(feature_names=NAMES).fit(x, y)
    model.save(tmp_path / "m.json")
    loaded = WeightClassifier.load(tmp_path / "m.json")
    np.testing.assert_allclose(loaded.probability(x), model.probability(x))
    assert midpoint_threshold(x[:, 0], y) == pytest.approx((x[y, 0].mean() + x[~y, 0].mean()) / 2)


def test_single_session_falls_back_to_leave_one_out():
    x, y, groups = examples_from_entries(_entries(np.random.default_rng(2), sessions=1), NAMES)
    assert cross_validate(x, y, groups, NAMES)["scheme"].startswith("leave-one-episode-out")


def test_height_segmentation_reads_the_height_cut_means():
    entries = _entries(np.random.default_rng(2), sessions=2, per_session=4)
    for e in entries:  # height-cut values: the schedule ones shifted by 1 N
        e["weigh_means_height"] = {k: v + 1.0 for k, v in e["weigh_means"].items()}
        e["strokes_height"] = e.get("strokes", [])
    x_schedule, _, _ = examples_from_entries(entries, NAMES)
    x_height, _, _ = examples_from_entries(entries, NAMES, "height")
    np.testing.assert_allclose(x_height, x_schedule)  # both sides shift: the deltas are equal
    model = WeightClassifier(feature_names=NAMES, segmentation="height")
    assert model.segmentation == "height"
