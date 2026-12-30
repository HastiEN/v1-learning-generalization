"""Session manifest, Figshare downloads, and aligned neural/behavioral inputs."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import urllib.request
import shutil
import warnings

import numpy as np


ARTICLE_ID = 28811129
FIGSHARE = "https://api.figshare.com/v2"
# Final anatomical mapping used in the supplied notebook's neu_area_ID function.
AREAS = {"V1": (8,), "mHV": (0, 1, 2, 9), "lHV": (5, 6), "aHV": (3, 4)}


@dataclass(frozen=True)
class Session:
    name: str
    recording: str
    behavior: str
    transform: str

    @property
    def svd(self) -> str:
        return f"{self.recording}_SVD_dec.npy"

    @property
    def files(self) -> tuple[str, ...]:
        return self.behavior, self.transform, self.svd


SESSIONS = (
    Session("sup_before", "VR2_2021_03_20_1", "Beh_sup_train1_before_learning.npy", "VR2_2021_03_20_trans.npz"),
    Session("sup_after", "VR2_2021_04_06_1", "Beh_sup_train1_after_learning.npy", "VR2_2021_04_06_trans.npz"),
    Session("unsup_before", "TX105_2022_10_08_2", "Beh_unsup_train1_before_learning.npy", "TX105_2022_10_08_trans.npz"),
    Session("unsup_after", "TX105_2022_10_19_2", "Beh_unsup_train1_after_learning.npy", "TX105_2022_10_19_trans.npz"),
    Session("sup_test", "VR2_2021_04_11_1", "Beh_sup_test1.npy", "VR2_2021_04_11_trans.npz"),
    Session("unsup_test", "TX105_2022_10_21_1", "Beh_unsup_test1.npy", "TX105_2022_10_21_trans.npz"),
)


def download(root: Path, sessions=SESSIONS, include_example: bool = False) -> None:
    """Download only the named files, using the original Figshare article metadata."""
    root.mkdir(parents=True, exist_ok=True)
    names = {name for s in sessions for name in s.files}
    if include_example:
        names.add("VR2_2021_03_20_1_example_raw_spk.npy")
    with urllib.request.urlopen(f"{FIGSHARE}/articles/{ARTICLE_ID}", timeout=60) as response:
        files = {f["name"]: f for f in json.load(response)["files"]}

    missing = names - files.keys()
    if missing:
        raise FileNotFoundError(f"Dataset manifest does not contain: {sorted(missing)}")

    for name in sorted(names):
        info = files[name]
        dest = root / name
        size = info.get("size")
        if dest.exists() and size is not None and dest.stat().st_size == size:
            print(f"Already present: {name}")
            continue
        if dest.exists() and size is None:
            print(f"Already present (size unknown): {name}")
            continue
        temp = dest.with_suffix(dest.suffix + ".part")
        print(f"Downloading: {name}")
        try:
            with urllib.request.urlopen(f"{FIGSHARE}/file/download/{info['id']}", timeout=120) as response:
                with temp.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
            if size is not None and temp.stat().st_size != size:
                raise IOError(f"Size mismatch for {name}: expected {size} bytes")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


@dataclass
class Recording:
    session: Session
    U: np.ndarray  # components x neurons
    V: np.ndarray  # components x frames
    area: np.ndarray
    x: np.ndarray
    y: np.ndarray
    behavior: dict


def _trusted_dict(path: Path) -> dict:
    # The source dataset stores dictionaries as NumPy object arrays. Never use
    # allow_pickle=True on arbitrary or untrusted files.
    return np.load(path, allow_pickle=True).item()


def load_recording(root: Path, session: Session, components: int | None = None) -> Recording:
    for name in session.files:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing {root / name}. Run the download command first.")
    beh = _trusted_dict(root / session.behavior)[session.recording]
    svd = _trusted_dict(root / session.svd)
    U, V = np.asarray(svd["U"]), np.asarray(svd["V"])
    if U.ndim != 2 or V.ndim != 2 or U.shape[0] != V.shape[0]:
        raise ValueError(f"SVD factor shape mismatch for {session.name}: {U.shape}, {V.shape}")
    if components is not None:
        if not 1 <= components <= U.shape[0]:
            raise ValueError(f"components must be between 1 and {U.shape[0]}")
        U, V = U[:components], V[:components]
    with np.load(root / session.transform, allow_pickle=False) as t:
        area = np.ravel(t["iarea"])
        # Coordinate scaling follows the original notebook.
        x, y = np.ravel(t["xpos"]) / 0.75, np.ravel(t["ypos"]) / 0.5
    if not (U.shape[1] == len(area) == len(x) == len(y)):
        raise ValueError(f"SVD neuron count does not align with retinotopic metadata: {session.name}")
    if not np.any(area == AREAS["V1"][0]):
        raise ValueError(f"No neurons with V1 label 8 in {session.name}; check the dataset area mapping.")
    return Recording(session, U, V, area, x, y, beh)


def _wall_name(behavior: dict, stimulus_id: int) -> str:
    """Resolve stimulus ID to recorded frame-level wall name (no guessed IDs)."""
    ids = np.asarray(behavior["stim_id"]).ravel()
    for key in ("UniqWalls", "WallName"):
        if key not in behavior:
            continue
        walls = np.asarray(behavior[key]).ravel()
        if len(walls) != len(ids):
            continue
        found = np.unique(walls[ids == stimulus_id].astype(str))
        if found.size == 1:
            return str(found[0])
        if found.size > 1:
            raise ValueError(f"Ambiguous wall names for stimulus {stimulus_id}: {found}")
    raise ValueError(f"Unable to identify wall name for stimulus {stimulus_id}")


def frame_selection(recording: Recording, stimulus_ids=(0, 2), position_limit: float = 40,
                    require_trials: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return original frame indices, binary stimulus labels, and trial IDs."""
    b = recording.behavior
    fields = [np.ravel(b[k]) for k in ("ft_WallID", "ft_Pos", "ft_move")]
    if require_trials:
        fields.append(np.ravel(b["ft_trInd"]))
    lengths = [recording.V.shape[1], *(len(x) for x in fields)]
    n = min(lengths)
    if len(set(lengths)) > 1:
        warnings.warn(f"{recording.session.name}: truncating arrays to shared leading {n} frames "
                      f"(lengths={lengths}); confirm time alignment", stacklevel=2)
    walls, pos, move = fields[0][:n].astype(str), fields[1][:n], fields[2][:n]
    first, second = (_wall_name(b, int(i)) for i in stimulus_ids)
    if first == second:
        raise ValueError("Both stimuli map to the same wall name")
    allowed = (move > 0) & (pos < position_limit) & ((walls == first) | (walls == second))
    groups = np.asarray(fields[3][:n], dtype=float) if require_trials else np.full(n, np.nan)
    if require_trials:
        allowed &= np.isfinite(groups)
    frames = np.flatnonzero(allowed)
    labels = (walls[frames] == second).astype(int)
    if frames.size == 0 or np.unique(labels).size != 2:
        raise ValueError(f"Both selected stimuli must have valid moving frames: {recording.session.name}")
    return frames, labels, groups[frames]


def actual_lick_labels(recording: Recording, frames: np.ndarray) -> np.ndarray:
    """Observed lick event at a frame, never stimulus-derived pseudo-labels."""
    licks = np.asarray(recording.behavior["LickFr"], dtype=float).ravel()
    licks = licks[np.isfinite(licks)]
    # Only valid integer frame indices; ignore out-of-range events.
    licks = licks[(licks >= 0) & (licks < recording.V.shape[1]) & (licks == np.floor(licks))].astype(int)
    return np.isin(frames, licks).astype(int)
