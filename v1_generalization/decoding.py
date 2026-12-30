"""Trial-grouped within-session and exploratory population-level transfer GLMs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import AREAS, Recording, actual_lick_labels, frame_selection

FEATURES = ("mean", "std", "q10", "q25", "median", "q75", "q90")
PAIR_NAMES = (("sup_before", "unsup_before"), ("sup_after", "unsup_before"),
              ("unsup_before", "sup_before"), ("unsup_before", "sup_after"),
              ("unsup_after", "sup_after"), ("sup_after", "unsup_after"))


@dataclass
class Samples:
    name: str
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray


def population_features(recording: Recording, stimulus_ids=(0, 2), position_limit: float = 40,
                        task: str = "stimulus", frame_batch: int = 64, stride: int = 1) -> Samples:
    """Extract consistent, neuron-order-invariant V1 features for selected frames.

    Same summary features are used across animals, not matched/padded neuron columns.
    A per-session SVD supplied by the dataset is treated as prior preprocessing.
    """
    if frame_batch < 1 or stride < 1:
        raise ValueError("frame_batch and stride must be positive")
    frames, labels, groups = frame_selection(recording, stimulus_ids, position_limit, require_trials=True)
    frames, labels, groups = frames[::stride], labels[::stride], groups[::stride]
    U_v1 = recording.U[:, np.isin(recording.area, AREAS["V1"])].T
    if U_v1.shape[0] < 2:
        raise ValueError("At least two V1 neurons are required")
    X = np.empty((len(frames), len(FEATURES)), dtype=np.float64)
    for start in range(0, len(frames), frame_batch):
        choice = frames[start:start + frame_batch]
        activity = np.asarray(U_v1 @ recording.V[:, choice], dtype=np.float64)
        activity = np.where(np.isfinite(activity), activity, np.nan)
        quantiles = np.nanpercentile(activity, [10, 25, 50, 75, 90], axis=0).T
        block = np.column_stack((np.nanmean(activity, axis=0), np.nanstd(activity, axis=0), quantiles))
        X[start:start + len(choice)] = block
    if task == "lick":
        labels = actual_lick_labels(recording, frames)
    elif task != "stimulus":
        raise ValueError("task must be 'stimulus' or 'lick'")
    valid = np.isfinite(X).all(axis=1)
    if np.unique(labels[valid]).size != 2:
        raise ValueError(f"{recording.session.name}: both target classes are not present")
    return Samples(recording.session.name, X[valid], labels[valid], groups[valid])


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced",
                                                             random_state=42))


def _metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0), "n_test": len(y)}


def within_session(sample: Samples, n_splits: int = 5) -> pd.DataFrame:
    """Hold out entire trials; fit the scaler and classifier only on training frames."""
    # Require at least one held-out trial containing each class.
    max_splits = min(n_splits, *(len(np.unique(sample.groups[sample.y == c])) for c in (0, 1)))
    if max_splits < 2:
        raise ValueError(f"{sample.name}: insufficient trial groups for grouped validation")
    splitter = StratifiedGroupKFold(n_splits=max_splits, shuffle=True, random_state=42)
    rows = []
    for fold, (train, test) in enumerate(splitter.split(sample.X, sample.y, sample.groups), 1):
        assert not set(sample.groups[train]) & set(sample.groups[test])
        if np.unique(sample.y[train]).size < 2 or np.unique(sample.y[test]).size < 2:
            continue
        est = model().fit(sample.X[train], sample.y[train])
        rows.append({"session": sample.name, "fold": fold, "n_train_trials": len(np.unique(sample.groups[train])),
                     "n_test_trials": len(np.unique(sample.groups[test])), **_metrics(sample.y[test], est.predict(sample.X[test]))})
    if not rows:
        raise ValueError(f"{sample.name}: no fold had both classes in train and test")
    return pd.DataFrame(rows)


def transfer(source: Samples, target: Samples) -> dict:
    """Train on one recording, predict another without fitting on the target."""
    if source.name == target.name:
        raise ValueError("Transfer requires distinct recordings")
    est = model().fit(source.X, source.y)
    return {"source": source.name, "target": target.name,
            "n_source_trials": len(np.unique(source.groups)), "n_target_trials": len(np.unique(target.groups)),
            **_metrics(target.y, est.predict(target.X))}
