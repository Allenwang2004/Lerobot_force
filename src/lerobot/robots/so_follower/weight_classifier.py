"""Light / heavy classifier on the weighing strokes (docs/project/TODO_weight_sorting.md, section C).

Input: the per-run stroke means of the weighing (``weigh_routine.run_means``: ``fz_up``,
``fz_down``, ``fz_slef_up``, ``fz_slef_down`` in N) minus those of the session's empty-gripper
reference, as in E033. Model: standardized logistic regression (numpy only, so it runs on the
Thor without extra packages). It must beat the midpoint threshold on one feature (the rule of
``classify_two_references``), evaluated with sessions held out: weighings of one session are
alike, so a random split would overstate the accuracy.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FEATURES = ("fz_slef_up", "fz_slef_down", "fz_up", "fz_down")
FIRST_STROKE_FEATURES = ("fz_slef_up_s0", "fz_up_s0")  # only the first lift of the weighing
BASELINE_FEATURE = "fz_slef_up"  # E033's classify feature


def weighing_values(means: dict[str, float], strokes: list[dict[str, Any]] | None = None) -> dict[str, float]:
    """Run means (``fz_slef_up``, ...) plus per-stroke means named ``<feature>_<direction>_s<k>``."""
    values = {k: float(v) for k, v in means.items()}
    for row in strokes or []:
        for f in ("fz", "fz_slef"):
            values[f"{f}_{row['direction']}_s{row['stroke']}"] = float(row[f])
    return values


def delta_features(
    values: dict[str, float], empty_means: dict[str, float], names: tuple[str, ...]
) -> np.ndarray:
    """(len(names),) weighing values minus the empty-gripper reference, N.

    A per-stroke value (``..._s<k>``) is referenced to the empty run mean of the same feature.
    """
    return np.array([values[n] - float(empty_means[re.sub(r"_s\d+$", "", n)]) for n in names], dtype=float)


@dataclass
class WeightClassifier:
    """Logistic regression on standardized delta features; ``predict`` gives is_heavy."""

    feature_names: tuple[str, ...] = DEFAULT_FEATURES
    # How the strokes were cut: "schedule" (the program's up/down timetable) or "height" (TCP
    # height; needed when the policy makes the stroke). The deployment must cut the same way.
    segmentation: str = "schedule"
    l2: float = 1.0  # ridge penalty on the weights (not the bias), standardized units
    mean: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray, iterations: int = 50) -> WeightClassifier:
        """x (N, F) delta features in N, y (N,) 1 = heavy. Newton's method on the penalized log-loss."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(set(y.tolist())) != 2:
            raise ValueError("need both light and heavy examples")
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        z = np.hstack([(x - mean) / scale, np.ones((len(x), 1))])
        w = np.zeros(z.shape[1])
        penalty = np.full(z.shape[1], self.l2)
        penalty[-1] = 0.0
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-z @ w))
            grad = z.T @ (p - y) + penalty * w
            hess = z.T @ (z * (p * (1 - p))[:, None]) + np.diag(penalty) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.mean, self.scale = mean.tolist(), scale.tolist()
        self.weights, self.bias = w[:-1].tolist(), float(w[-1])
        return self

    def probability(self, x: np.ndarray) -> np.ndarray:
        """P(heavy) for x (N, F) or (F,)."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        z = (x - np.asarray(self.mean)) / np.asarray(self.scale)
        return 1.0 / (1.0 + np.exp(-(z @ np.asarray(self.weights) + self.bias)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.probability(x) >= 0.5

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> WeightClassifier:
        doc = json.loads(Path(path).read_text())
        doc["feature_names"] = tuple(doc["feature_names"])
        return cls(**doc)


def midpoint_threshold(values: np.ndarray, y: np.ndarray) -> float:
    """Midpoint between the light and heavy means of one feature (``classify_two_references``)."""
    values = np.asarray(values, dtype=float)
    y = np.asarray(y, dtype=bool)
    return float((values[y].mean() + values[~y].mean()) / 2)


SEGMENTATION_KEYS = {
    "schedule": ("weigh_means", "strokes"),
    "height": ("weigh_means_height", "strokes_height"),
}


def examples_from_entries(
    entries: list[dict[str, Any]], names: tuple[str, ...], segmentation: str = "schedule"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Delta features, labels and session ids from ``weight_sort_episodes.jsonl`` lines.

    ``segmentation`` picks the stroke means cut by the schedule or by the TCP height.

    Returns:
        x (N, F) N, y (N,) bool is_heavy, groups (N,) session id of each episode.
    """
    means_key, strokes_key = SEGMENTATION_KEYS[segmentation]
    refs = {(e["session"], e["index"]): e[means_key] for e in entries if e["kind"] == "empty_reference"}
    xs, ys, groups = [], [], []
    for e in entries:
        if e["kind"] != "episode":
            continue
        ref = refs.get((e["session"], e["empty_reference_index"]))
        if ref is None:
            raise ValueError(
                f"episode {e['episode_index']}: empty reference {e['empty_reference_index']} missing"
            )
        xs.append(delta_features(weighing_values(e[means_key], e.get(strokes_key)), ref, names))
        ys.append(bool(e["is_heavy"]))
        groups.append(e["session"])
    return np.asarray(xs), np.asarray(ys), np.asarray(groups)


def cross_validate(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    names: tuple[str, ...],
    l2: float = 1.0,
    segmentation: str = "schedule",
) -> dict[str, Any]:
    """Hold out one session at a time; compare the classifier with the midpoint threshold.

    With a single session it holds out one episode at a time instead and says so in ``scheme``
    (that overstates the accuracy: the held-out weighing shares the session's drift).
    """
    unique = sorted(set(groups.tolist()))
    if len(unique) > 1:
        folds = [(g, groups == g) for g in unique]
        scheme = "leave-one-session-out"
    else:
        folds = [(str(i), np.arange(len(y)) == i) for i in range(len(y))]
        scheme = "leave-one-episode-out (single session: optimistic)"
    baseline_col = names.index(BASELINE_FEATURE) if BASELINE_FEATURE in names else 0
    rows = []
    for name, test in folds:
        train = ~test
        if len(set(y[train].tolist())) < 2:
            continue
        model = WeightClassifier(feature_names=names, segmentation=segmentation, l2=l2).fit(
            x[train], y[train]
        )
        threshold = midpoint_threshold(x[train, baseline_col], y[train])
        rows.append(
            {
                "held_out": name,
                "n": int(test.sum()),
                "classifier_correct": int((model.predict(x[test]) == y[test]).sum()),
                "threshold_correct": int(((x[test, baseline_col] >= threshold) == y[test]).sum()),
            }
        )
    n = sum(r["n"] for r in rows)
    return {
        "scheme": scheme,
        "segmentation": segmentation,
        "baseline_feature": names[baseline_col],
        "folds": rows,
        "n": n,
        "classifier_accuracy": sum(r["classifier_correct"] for r in rows) / n if n else float("nan"),
        "threshold_accuracy": sum(r["threshold_correct"] for r in rows) / n if n else float("nan"),
    }
