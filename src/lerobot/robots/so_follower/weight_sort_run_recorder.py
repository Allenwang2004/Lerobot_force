"""Record the scripted weight-sort run (replayed pick, program weighing, replayed place) as data.

Used by ``scripts/hpi_sort_by_weight_scripted.py --record.repo_id=...``. Every box becomes one full
episode in the format of ``lerobot-record --weight_sort`` (docs/project/REAL_DATA_COLLECTION.md): task
"Sort the object by weight", segments ``pick`` / ``to_weigh`` / ``weigh`` / ``place``, and a line in
``weight_sort_episodes.jsonl`` with the same fields (plus ``"source": "scripted_replay"``), so the
``split`` / ``flags`` conversions and the weight classifier read it unchanged. The empty-gripper
weighings become ``empty_reference`` lines, as in the teleoperated recordings.

Labels come from the true mass of each box (``--strategy.true_masses_g``), never from the verdict.
A box that the run put into the other bin than its true mass says is discarded, so the recorded place
always matches the label; so are failed picks and boxes left in the gripper (bin full).

The record hook is called after every command sent to the arm (``on_tick``); the frame is the
observation read right after it, through the same torque-estimator pipeline as ``lerobot-record``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from .dynamics.weigh_routine import WeighRoutineConfig
from .weight_sort_episode import (
    FULL_TASK,
    PICK_TASK,
    PLACE_TASKS,
    append_episode_entry,
    stroke_blocks,
    weighing_summaries,
)

logger = logging.getLogger(__name__)

SOURCE = "scripted_replay"
SEGMENTS = ("pick", "to_weigh", "weigh", "place")


class RunRecorder:
    """Turns the ticks of a scripted weight-sort run into full weight-sort episodes.

    Call order per box: :meth:`start_episode`, then ticks; :meth:`mark` ``to_weigh`` / ``weigh`` /
    ``place`` as the run reaches them; :meth:`set_weighing` with the box's weighing result;
    :meth:`finish_episode` after the place (or :meth:`discard`). Ticks outside an episode only feed
    the estimator. Empty-gripper weighings: :meth:`add_empty_reference`.
    """

    def __init__(self, dataset: Any, observation_pipeline: Any, weigh_cfg: WeighRoutineConfig, session: str):
        from lerobot.utils.constants import ACTION, OBS_STR

        self.dataset = dataset
        self.pipeline = observation_pipeline
        self.weigh_cfg = weigh_cfg
        self.session = session
        self._obs_prefix, self._action_prefix = OBS_STR, ACTION
        self._action_names = list(dataset.features[ACTION]["names"])
        self.active = False
        self.saved = 0
        self.discarded = 0
        self._empty_count = 0
        self._last_positions: dict[str, float] = {}

    # ------------------------------------------------------------------ ticks

    def on_tick(self, raw_observation: dict[str, Any], action: dict[str, Any]) -> None:
        """One command was sent and ``raw_observation`` read after it: add a frame if recording."""
        observation = self.pipeline(raw_observation)
        self._last_positions = {k: float(v) for k, v in raw_observation.items() if k.endswith(".pos")}
        if not self.active:
            return
        from lerobot.utils.feature_utils import build_dataset_frame

        # A command may carry only some joints; the others keep their measured position.
        full_action = {name: float(action.get(name, self._last_positions.get(name, 0.0)))
                       for name in self._action_names}
        frame = {
            **build_dataset_frame(self.dataset.features, observation, prefix=self._obs_prefix),
            **build_dataset_frame(self.dataset.features, full_action, prefix=self._action_prefix),
            "task": FULL_TASK,
        }
        self.dataset.add_frame(frame)
        self._frames += 1

    # ------------------------------------------------------------------ episode

    def start_episode(self, mass_g: float, is_heavy: bool, bin_name: str) -> None:
        if self.active:
            self.discard("a new box started before the last one finished")
        self.active = True
        self._frames = 0
        self._bounds = {"pick": 0}
        self._labels = {"mass_g": float(mass_g), "is_heavy": bool(is_heavy), "bin": bin_name}
        self._weighing: Any = None
        self._weighings = 0

    def mark(self, segment: str) -> None:
        """The run reached ``segment`` (to_weigh, weigh, place): the next frame starts it."""
        if self.active and segment not in self._bounds:
            self._bounds[segment] = self._frames

    def set_weighing(self, result: Any) -> None:
        """The box's weighing (a ``WeighRunResult``); more than one weighing invalidates the box."""
        if self.active:
            self._weighing = result
            self._weighings += 1

    def discard(self, reason: str) -> None:
        if not self.active:
            return
        self.dataset.clear_episode_buffer()
        self.active = False
        self.discarded += 1
        logger.warning("Recording: box discarded (%s)", reason)

    def finish_episode(self, placed_bin: str) -> int | None:
        """Save the box as an episode after its place; returns the episode index, or None if discarded."""
        if not self.active:
            return None
        if placed_bin != self._labels["bin"]:
            self.discard(f"placed in the {placed_bin} bin, but its true mass {self._labels['mass_g']:g} g "
                         f"belongs in the {self._labels['bin']} bin")
            return None
        if self._weighings != 1 or self._weighing is None:
            self.discard(f"{self._weighings} weighings (expected 1)")
            return None
        missing = [s for s in SEGMENTS if s not in self._bounds]
        if missing:
            self.discard(f"segments {missing} never started")
            return None
        b = self._bounds
        n_weigh = len(self._weighing.frames["fz"])
        if b["place"] - b["weigh"] != n_weigh:
            self.discard(f"weigh segment has {b['place'] - b['weigh']} frames, the weighing logged {n_weigh}")
            return None

        episode_index = self.dataset.num_episodes
        self.dataset.save_episode()
        self.active = False
        self.saved += 1
        entry = {
            "kind": "episode", "episode_index": episode_index, "session": self.session, "source": SOURCE,
            "empty_reference_index": self._empty_count - 1, **self._labels, "task": FULL_TASK,
            "split_tasks": {"pick": PICK_TASK, "place": PLACE_TASKS[self._labels["bin"]]},
            "length": self._frames,
            "segments": {
                "pick": [0, b["to_weigh"]],
                "to_weigh": [b["to_weigh"], b["weigh"]],
                "weigh": [b["weigh"], b["place"]],
                "place": [b["place"], self._frames],
            },
            "stroke_blocks": stroke_blocks(b["weigh"], self.weigh_cfg),
            "weigh": asdict(self.weigh_cfg),
            **weighing_summaries(self._weighing.frames, self.weigh_cfg),
        }
        append_episode_entry(self.dataset.root, entry)
        logger.info("Recording: saved episode %d (%g g, %s bin, %d frames)", episode_index,
                    self._labels["mass_g"], self._labels["bin"], self._frames)
        return episode_index

    # ------------------------------------------------------------------ empty reference

    def add_empty_reference(self, result: Any) -> None:
        """An empty-gripper weighing (not recorded as frames), as an ``empty_reference`` line."""
        append_episode_entry(self.dataset.root, {
            "kind": "empty_reference", "session": self.session, "index": self._empty_count, "source": SOURCE,
            **weighing_summaries(result.frames, self.weigh_cfg), "weigh": asdict(self.weigh_cfg),
        })
        self._empty_count += 1
