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

"""Signal filtering utilities.

This module provides several filters that can be used by estimator backends:

- `MovingAverageFilter` (default `SignalFilter` alias): simple sliding-window
  moving-average — deterministic, zero-parameter latency roughly equal to
  half the window length. Good when you want predictable smoothing and no
  exponential weighting.
- `EMAFilter`: the original exponential moving-average (alpha computed from
  cutoff). Kept for backward compatibility and available as `EMAFilter`.
- `OneEuroFilter`: adaptive filter that preserves responsiveness on rapid
  changes while smoothing slow variations — useful for interactive signals.

The previously-named `SignalFilter` (EMA) is retained under the name
`EMAFilter`, but `SignalFilter` is now aliased to `MovingAverageFilter` to
make the moving average the default choice.
"""

import math
from collections import deque
import numpy as np


class EMAFilter:
    """Exponential moving-average (EMA) low-pass filter.

    Implements alpha = dt / (rc + dt), where rc = 1 / (2π · cutoff_hz).
    Supports both online (sample-by-sample) and batch (whole-array) use.
    """

    def __init__(self, n_signals: int, cutoff_hz: float) -> None:
        self.n_signals = n_signals
        self.cutoff_hz = cutoff_hz
        self._state: np.ndarray | None = None
        self._prev_time: float | None = None

    def reset(self) -> None:
        self._state = None
        self._prev_time = None

    def step(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if self._state is None or t is None or self._prev_time is None or self.cutoff_hz <= 0:
            self._state = x.copy()
        else:
            dt = max(t - self._prev_time, 1e-9)
            rc = 1.0 / (2.0 * math.pi * self.cutoff_hz)
            alpha = dt / (rc + dt)
            self._state = self._state + alpha * (x - self._state)
        if t is not None:
            self._prev_time = t
        return self._state.copy()

    @classmethod
    def apply_batch(
        cls,
        signal: np.ndarray,
        cutoff_hz: float,
        timestamps: np.ndarray | None = None,
        sample_hz: float | None = None,
    ) -> np.ndarray:
        signal = np.asarray(signal, dtype=float)
        squeeze = signal.ndim == 1
        if squeeze:
            signal = signal[:, np.newaxis]
        N, _ = signal.shape
        if N == 0:
            return signal[:, 0] if squeeze else signal
        if float(cutoff_hz) <= 0:
            return signal[:, 0].copy() if squeeze else signal.copy()

        rc = 1.0 / (2.0 * math.pi * float(cutoff_hz))
        if timestamps is not None:
            ts = np.asarray(timestamps, dtype=float)
        elif sample_hz is not None:
            ts = np.arange(N) / max(float(sample_hz), 1e-9)
        else:
            ts = np.arange(N, dtype=float)

        out = np.empty_like(signal)
        out[0] = signal[0]
        for i in range(1, N):
            dt = max(float(ts[i] - ts[i - 1]), 1e-9)
            alpha = dt / (rc + dt)
            out[i] = out[i - 1] + alpha * (signal[i] - out[i - 1])

        return out[:, 0] if squeeze else out


class MovingAverageFilter:
    """Simple sliding-window moving-average filter.

    Parameters
    - n_signals: number of parallel signals (vector length)
    - cutoff_hz: interpreted as the approximate cutoff frequency; used with
      `sample_hz` to compute a window length as `window = max(1, int(round(sample_hz/cutoff_hz)))`.
      If cutoff_hz <= 0 the filter is passthrough.
    - sample_hz: assumed sampling frequency used to convert cutoff_hz to window size.
    - window_samples: optional explicit window length (overrides cutoff_hz/sample_hz).
    """

    def __init__(
        self,
        n_signals: int,
        cutoff_hz: float | None = 0.0,
        sample_hz: float = 100.0,
        window_samples: int | None = None,
    ) -> None:
        self.n_signals = int(n_signals)
        self.cutoff_hz = 0.0 if cutoff_hz is None else float(cutoff_hz)
        self.sample_hz = float(sample_hz)
        if window_samples is not None:
            self.window = max(1, int(window_samples))
        else:
            if self.cutoff_hz <= 0:
                self.window = 1
            else:
                # window approximates sample_hz / cutoff
                self.window = max(1, int(round(self.sample_hz / max(self.cutoff_hz, 1e-9))))
        # circular buffer + running sum for an exact sliding mean.
        self._buf = np.zeros((self.window, self.n_signals), dtype=float)
        self._sum = np.zeros(self.n_signals, dtype=float)
        self._idx = 0
        self._count = 0

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._sum.fill(0.0)
        self._idx = 0
        self._count = 0

    def step(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_signals:
            raise ValueError("input length does not match n_signals")
        if self.window == 1 or self.cutoff_hz <= 0:
            # passthrough
            return x.copy()

        # insert into circular buffer and maintain the rolling sum
        if self._count == self.window:
            self._sum -= self._buf[self._idx]
        self._buf[self._idx] = x
        self._sum += x
        self._idx = (self._idx + 1) % self.window
        self._count = min(self._count + 1, self.window)
        # compute mean across the available window contents
        return (self._sum / float(self._count)).copy()

    @classmethod
    def apply_batch(
        cls,
        signal: np.ndarray,
        cutoff_hz: float | None,
        timestamps: np.ndarray | None = None,
        sample_hz: float | None = 100.0,
        window_samples: int | None = None,
    ) -> np.ndarray:
        signal = np.asarray(signal, dtype=float)
        squeeze = signal.ndim == 1
        if squeeze:
            signal = signal[:, np.newaxis]
        N, D = signal.shape
        if N == 0:
            return signal[:, 0] if squeeze else signal
        if window_samples is not None:
            w = max(1, int(window_samples))
        else:
            if cutoff_hz is None or float(cutoff_hz) <= 0:
                w = 1
            else:
                s = sample_hz if sample_hz is not None else 100.0
                w = max(1, int(round(float(s) / float(cutoff_hz))))
        if w == 1:
            return signal[:, 0].copy() if squeeze else signal.copy()
        # Use convolution for efficiency
        kernel = np.ones(w, dtype=float) / float(w)
        out = np.empty_like(signal)
        for j in range(D):
            col = signal[:, j]
            # 'valid' conv produces length N-w+1; use 'same' with mode='full' then trim
            conv = np.convolve(col, kernel, mode="full")[:N]
            # For the first (w-1) samples, compute incremental averages
            for i in range(min(w - 1, N)):
                out[i, j] = np.mean(col[: i + 1])
            for i in range(w - 1, N):
                out[i, j] = conv[i]
        return out[:, 0] if squeeze else out


class OneEuroFilter:
    """One Euro filter (simple adaptive low-pass).

    Keeps a fast response on rapid changes while smoothing low-frequency
    variations. Parameters:
    - freq: nominal sampling frequency (Hz)
    - min_cutoff: minimum cutoff frequency
    - beta: speed sensitivity (higher -> more responsive)
    - d_cutoff: cutoff for derivative low-pass
    """

    def __init__(
        self,
        n_signals: int,
        freq: float = 100.0,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self.n_signals = int(n_signals)
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        rc = 1.0 / (2.0 * math.pi * float(cutoff))
        return 1.0 / (1.0 + rc / max(dt, 1e-9))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def step(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_signals:
            raise ValueError("input length does not match n_signals")
        now = t if t is not None else None
        if self._x_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x.copy()
        # estimate dt
        if now is None:
            dt = 1.0 / self.freq
        else:
            # use stored timestamps indirectly by assuming consistent freq if not provided
            dt = 1.0 / self.freq
        dx = (x - self._x_prev) / max(dt, 1e-9)
        # low-pass derivative
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = self._dx_prev + a_d * (dx - self._dx_prev)
        # adapt cutoff
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = np.vectorize(lambda c: self._alpha(c, dt))(cutoff)
        x_hat = self._x_prev + a * (x - self._x_prev)
        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.copy()
        return x_hat


# Default alias: make moving average the default SignalFilter
SignalFilter = MovingAverageFilter


def complementary_filter_update(
    state: float, delta_hw: float, v_fd: float, dt: float, cutoff_hz: float
) -> float:
    """One step of the complementary velocity filter (high-pass hw + low-pass finite-diff)."""
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    alpha = rc / (rc + dt)
    return alpha * (state + delta_hw) + (1.0 - alpha) * v_fd
