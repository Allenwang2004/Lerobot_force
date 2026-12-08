"""Recording the scripted weight-sort run as full weight-sort episodes (no hardware)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.robots.so_follower.dynamics.weigh_routine import WeighRoutineConfig, build_stroke_trajectory
from lerobot.robots.so_follower.leader_alignment import SO_MOTORS
from lerobot.robots.so_follower.weight_sort_episode import load_episode_entries, stroke_blocks
from lerobot.robots.so_follower.weight_sort_run_recorder import RunRecorder

NAMES = [f"{m}.pos" for m in SO_MOTORS]
WEIGH = WeighRoutineConfig(warmup_s=0.1, n_strokes=1, hold_s=0.1, stroke_duration_s=0.2, edge_s=0.0, fps=30.0)
BOTTOM = np.array([0.0, 10.0, 60.0, -40.0, 90.0, 30.0])


def _weighing_result(load: float = 1.0) -> SimpleNamespace:
    """A WeighRunResult-like result following the stroke schedule (one frame per target)."""
    top = BOTTOM.copy()
    top[1] -= 10.0
    targets, phases, strokes = build_stroke_trajectory(BOTTOM, top, WEIGH)
    tcp_z = 0.3 - 0.01 * np.asarray(targets)[:, 1]
    n = len(targets)
    return SimpleNamespace(frames={
        "phase": np.asarray(phases), "stroke": np.asarray(strokes), "tcp_z": tcp_z,
        "fz": np.full(n, load), "fz_slef": np.full(n, load),
    })


class _Dataset:
    """Enough of LeRobotDataset for the recorder: frames buffered per episode, saved on save_episode."""

    def __init__(self, root: Path):
        self.root = root
        self.features = {"action": {"dtype": "float32", "shape": (6,), "names": NAMES},
                         "observation.state": {"dtype": "float32", "shape": (6,), "names": NAMES}}
        self.buffer: list[dict] = []
        self.episodes: list[list[dict]] = []
        self.cleared = 0

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    def add_frame(self, frame: dict) -> None:
        self.buffer.append(frame)

    def save_episode(self) -> None:
        self.episodes.append(self.buffer)
        self.buffer = []

    def clear_episode_buffer(self) -> None:
        self.buffer = []
        self.cleared += 1


def _obs(elbow: float = 60.0) -> dict[str, float]:
    return {**dict.fromkeys(NAMES, 0.0), "elbow_flex.pos": elbow}


def _record_box(rec: RunRecorder, result, placed_bin: str, n_pick: int = 5, n_approach: int = 3, n_place: int = 4):
    action = dict.fromkeys(NAMES, 1.0)
    for _ in range(n_pick):
        rec.on_tick(_obs(), action)
    rec.mark("to_weigh")
    for _ in range(n_approach):
        rec.on_tick(_obs(), action)
    rec.mark("weigh")
    for _ in range(len(result.frames["fz"])):
        rec.on_tick(_obs(), action)
    rec.set_weighing(result)
    rec.mark("place")
    for _ in range(n_place):
        rec.on_tick(_obs(), action)
    return rec.finish_episode(placed_bin)


def test_run_recorder_saves_a_full_episode_like_lerobot_record(tmp_path):
    ds = _Dataset(tmp_path)
    rec = RunRecorder(ds, lambda obs: obs, WEIGH, session="s1")
    rec.add_empty_reference(_weighing_result(load=0.0))
    rec.start_episode(30.0, False, "left")
    result = _weighing_result(load=0.8)
    index = _record_box(rec, result, placed_bin="left")

    assert index == 0 and ds.num_episodes == 1 and rec.saved == 1
    n_weigh = len(result.frames["fz"])
    frames = ds.episodes[0]
    assert len(frames) == 5 + 3 + n_weigh + 4
    assert all(f["task"] == "Sort the object by weight" for f in frames)
    assert frames[0]["action"].shape == (6,)

    empty, entry = load_episode_entries(tmp_path)
    assert empty["kind"] == "empty_reference" and empty["index"] == 0 and empty["source"] == "scripted_replay"
    assert entry["kind"] == "episode" and entry["source"] == "scripted_replay"
    assert (entry["mass_g"], entry["is_heavy"], entry["bin"]) == (30.0, False, "left")
    assert entry["empty_reference_index"] == 0
    assert entry["split_tasks"] == {"pick": "Pick up the object", "place": "Place the object in the left bin"}
    assert entry["segments"] == {"pick": [0, 5], "to_weigh": [5, 8], "weigh": [8, 8 + n_weigh],
                                 "place": [8 + n_weigh, 12 + n_weigh]}
    assert entry["length"] == 12 + n_weigh
    assert entry["stroke_blocks"] == stroke_blocks(8, WEIGH)
    assert entry["weigh_means"]["fz_slef_up"] == pytest.approx(0.8)
    json.dumps(entry)  # written as JSON


def test_run_recorder_discards_a_box_placed_against_its_label(tmp_path):
    ds = _Dataset(tmp_path)
    rec = RunRecorder(ds, lambda obs: obs, WEIGH, session="s1")
    rec.start_episode(50.0, True, "right")
    assert _record_box(rec, _weighing_result(), placed_bin="left") is None  # misclassified as light
    assert ds.num_episodes == 0 and ds.cleared == 1 and rec.discarded == 1
    assert not (tmp_path / "weight_sort_episodes.jsonl").exists()


def test_run_recorder_discards_incomplete_boxes_and_ignores_ticks_outside_episodes(tmp_path):
    ds = _Dataset(tmp_path)
    seen = []
    rec = RunRecorder(ds, lambda obs: seen.append(obs) or obs, WEIGH, session="s1")
    rec.on_tick(_obs(), dict.fromkeys(NAMES, 0.0))  # outside an episode: estimator fed, nothing recorded
    assert len(seen) == 1 and ds.buffer == []
    rec.start_episode(30.0, False, "left")
    rec.on_tick(_obs(), {"elbow_flex.pos": 61.0})  # partial command: the rest from the measured pose
    assert ds.buffer[0]["action"][2] == pytest.approx(61.0)
    rec.discard("pick failed")
    assert ds.cleared == 1 and not rec.active
    rec.discard("again")  # no-op when nothing is being recorded
    assert ds.cleared == 1
    rec.start_episode(30.0, False, "left")
    assert rec.finish_episode("left") is None  # no weighing, no segments
    assert ds.num_episodes == 0


def _scripted_module():
    path = Path(__file__).parents[3] / "scripts" / "hpi_sort_by_weight_scripted.py"
    spec = importlib.util.spec_from_file_location("hpi_sort_by_weight_scripted", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_attach_recorder_follows_the_strategy_phases(tmp_path):
    """The hooks turn the strategy's pick / weigh / place calls into one saved episode per correct box,
    record empty weighings as references, and discard a trial that ends without a place."""
    module = _scripted_module()
    ds = _Dataset(tmp_path)
    rec = RunRecorder(ds, lambda obs: obs, WEIGH, session="s1")
    action = dict.fromkeys(NAMES, 1.0)

    def ticks(n):
        for _ in range(n):
            rec.on_tick(_obs(), action)

    routine = SimpleNamespace(approach=lambda *a, **k: ticks(3), run=None)
    weighing = _weighing_result(0.9)

    def run(*a, **k):
        ticks(len(weighing.frames["fz"]))
        return weighing

    routine.run = run
    strategy = SimpleNamespace(
        _routine=routine,
        _pick=lambda ctx, timer, trial=0: ticks(5) or (True, 1.0),
        _place=lambda ctx, timer, bin_name: ticks(4) or "clip",
        _finish_trial=lambda *a, **k: None,
    )
    cfg = SimpleNamespace(strategy=SimpleNamespace(true_masses_g=[50.0, 30.0], heavy_bin="right"),
                          record=SimpleNamespace(masses_g=[30.0, 50.0]))
    module.attach_recorder(strategy, rec, cfg)

    strategy._routine.run()  # empty reference at the start (no box)
    # trial 0: 50 g, weighed, placed right -> saved
    strategy._pick(None, None, 0)
    strategy._routine.approach()
    strategy._routine.run()
    strategy._place(None, None, "right")
    strategy._finish_trial()
    # trial 1: 30 g, pick fails -> discarded when the trial ends
    strategy._pick(None, None, 1)
    strategy._finish_trial()

    assert ds.num_episodes == 1 and rec.saved == 1 and rec.discarded == 1
    entries = load_episode_entries(tmp_path)
    assert [e["kind"] for e in entries] == ["empty_reference", "episode"]
    assert (entries[1]["mass_g"], entries[1]["bin"]) == (50.0, "right")


@pytest.mark.dataset
def test_run_recorder_with_a_real_dataset(tmp_path):
    from lerobot.datasets import LeRobotDataset

    features = {"action": {"dtype": "float32", "shape": (6,), "names": NAMES},
                "observation.state": {"dtype": "float32", "shape": (6,), "names": NAMES}}
    ds = LeRobotDataset.create("local/run_rec", fps=30, features=features, root=tmp_path / "ds", use_videos=False)
    rec = RunRecorder(ds, lambda obs: obs, WEIGH, session="s1")
    rec.add_empty_reference(_weighing_result(0.0))
    for mass, heavy, bin_name in [(30.0, False, "left"), (50.0, True, "right")]:
        rec.start_episode(mass, heavy, bin_name)
        _record_box(rec, _weighing_result(1.0 if heavy else 0.7), placed_bin=bin_name)
    ds.finalize()

    loaded = LeRobotDataset("local/run_rec", root=tmp_path / "ds")
    assert loaded.meta.total_episodes == 2
    entries = [e for e in load_episode_entries(tmp_path / "ds") if e["kind"] == "episode"]
    assert [loaded.meta.episodes[e["episode_index"]]["length"] for e in entries] == [e["length"] for e in entries]
    assert [e["bin"] for e in entries] == ["left", "right"]
