"""Memory-bounded d-prime calculations and descriptive regional summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import AREAS, Recording, frame_selection


def _moments(U: np.ndarray, V: np.ndarray, frames: np.ndarray, neuron_batch: int,
             frame_batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-neuron mean/std without materializing the full recording."""
    n = U.shape[1]
    means = np.full(n, np.nan)
    stds = np.full(n, np.nan)
    for lo in range(0, n, neuron_batch):
        hi = min(n, lo + neuron_batch)
        total = np.zeros(hi - lo, dtype=np.float64)
        total_sq = np.zeros_like(total)
        count = np.zeros(hi - lo, dtype=np.int64)
        left = U[:, lo:hi].T
        for start in range(0, len(frames), frame_batch):
            block = np.asarray(left @ V[:, frames[start:start + frame_batch]], dtype=np.float64)
            valid = np.isfinite(block)
            values = np.where(valid, block, 0)
            total += values.sum(axis=1)
            total_sq += (values * values).sum(axis=1)
            count += valid.sum(axis=1)
        good = count > 0
        mu = np.divide(total, count, out=np.full(hi-lo, np.nan), where=good)
        variance = np.divide(total_sq, count, out=np.full(hi-lo, np.nan), where=good) - mu**2
        means[lo:hi] = mu
        stds[lo:hi] = np.sqrt(np.maximum(variance, 0))
    return means, stds


def dprime_from_svd(recording: Recording, stimulus_ids=(0, 2), position_limit: float = 40,
                    neuron_batch: int = 1024, frame_batch: int = 2048) -> pd.DataFrame:
    """Original notebook's d'=2*(mean_leaf-mean_circle)/(std_leaf+std_circle)."""
    if neuron_batch < 1 or frame_batch < 1:
        raise ValueError("Batch sizes must be positive")
    frames, labels, _ = frame_selection(recording, stimulus_ids, position_limit)
    m0, s0 = _moments(recording.U, recording.V, frames[labels == 0], neuron_batch, frame_batch)
    m1, s1 = _moments(recording.U, recording.V, frames[labels == 1], neuron_batch, frame_batch)
    denom = s0 + s1
    dp = np.divide(2 * (m1 - m0), denom, out=np.full_like(denom, np.nan),
                   where=np.isfinite(denom) & (denom > 0))
    area_names = np.full(len(dp), "Other", dtype=object)
    for name, codes in AREAS.items():
        area_names[np.isin(recording.area, codes)] = name
    return pd.DataFrame({"session": recording.session.name,
                         "neuron_index": np.arange(len(dp)), "area_code": recording.area,
                         "area": area_names, "x": recording.x, "y": recording.y,
                         "dprime": dp, "stimulus_0": stimulus_ids[0], "stimulus_1": stimulus_ids[1]})


def summarize(table: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Fraction selective among neurons with a finite d-prime, with counts."""
    if threshold <= 0:
        raise ValueError("Selectivity threshold must be positive")
    rows = []
    grouping = ["session", "stimulus_0", "stimulus_1", "area"]
    for keys, values in table.groupby(grouping, sort=False):
        dp = values.dprime.to_numpy()
        valid = np.isfinite(dp)
        n_valid = int(valid.sum())
        n_selective = int((np.abs(dp[valid]) >= threshold).sum())
        rows.append(dict(zip(grouping, keys), n_neurons=len(dp), n_valid=n_valid,
                         n_selective=n_selective, threshold=threshold,
                         fraction_selective=n_selective / n_valid if n_valid else np.nan))
    return pd.DataFrame(rows)
