import tempfile
import unittest
from pathlib import Path

import numpy as np

from v1_generalization.data import Session, Recording, frame_selection, actual_lick_labels, load_recording
from v1_generalization.selectivity import dprime_from_svd, summarize
from v1_generalization.decoding import population_features, within_session, transfer
from v1_generalization.__main__ import analyze


def example(name="sup_before", seed=1):
    rng = np.random.default_rng(seed)
    n_trials, frames_per_trial = 24, 8
    groups = np.repeat(np.arange(n_trials), frames_per_trial)
    label = groups % 2
    raw = rng.normal(0, .3, (6, len(groups))) + label * 1.2
    # Example exact factorization: identity component basis times neural traces.
    U = np.eye(6)
    V = raw
    area = np.array([8, 8, 8, 8, 5, 0])
    behavior = {
        "stim_id": np.array([0, 2]),
        "UniqWalls": np.array(["circle1", "leaf1"]),
        "ft_WallID": np.where(label, "leaf1", "circle1"),
        "ft_Pos": np.full(len(groups), 10),
        "ft_move": np.ones(len(groups)),
        "ft_trInd": groups.astype(float),
        "LickFr": np.array([1., 9., 17., -1., np.nan, 1e6]),
    }
    s = Session(name, f"mouse_{name}", f"{name}_beh.npy", f"{name}_trans.npz")
    return Recording(s, U, V, area, np.arange(6), np.arange(6), behavior)


class AnalysisTests(unittest.TestCase):
    def test_selectivity_matches_source_formula(self):
        r = example()
        frames, labels, _ = frame_selection(r)
        raw = r.U.T @ r.V
        a, b = raw[:, frames[labels == 0]], raw[:, frames[labels == 1]]
        expected = 2 * (b.mean(axis=1)-a.mean(axis=1)) / (b.std(axis=1)+a.std(axis=1))
        table = dprime_from_svd(r, neuron_batch=2, frame_batch=7)
        np.testing.assert_allclose(table.dprime, expected, rtol=1e-10)
        self.assertEqual(list(table.area[:4]), ["V1"] * 4)
        counts = summarize(table)
        self.assertEqual(int(counts.loc[counts.area == "V1", "n_valid"].iloc[0]), 4)

    def test_licks_are_observed_events(self):
        r = example()
        frames, stimulus_labels, _ = frame_selection(r, require_trials=True)
        licks = actual_lick_labels(r, frames)
        self.assertEqual(np.count_nonzero(licks), 3)
        self.assertFalse(np.array_equal(licks, stimulus_labels))

    def test_population_features_invariant_to_neuron_order(self):
        original = example()
        permutation = np.array([4, 2, 0, 5, 3, 1])
        shuffled = Recording(original.session, original.U[:, permutation], original.V,
                             original.area[permutation], original.x[permutation],
                             original.y[permutation], original.behavior)
        a = population_features(original, frame_batch=6)
        b = population_features(shuffled, frame_batch=11)
        np.testing.assert_allclose(a.X, b.X, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(a.y, b.y)

    def test_grouped_and_cross_session_decoding(self):
        a = population_features(example("sup_before", 1))
        b = population_features(example("unsup_before", 2))
        within = within_session(a)
        self.assertFalse(within.empty)
        self.assertTrue(within.balanced_accuracy.between(0, 1).all())
        cross = transfer(a, b)
        self.assertEqual(cross["source"], "sup_before")
        self.assertEqual(cross["target"], "unsup_before")
        self.assertTrue(0 <= cross["balanced_accuracy"] <= 1)

    def test_load_and_cli_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = directory / "raw"
            data.mkdir()
            sessions = []
            for name in ("sup_before", "unsup_before"):
                r = example(name)
                s = r.session
                sessions.append(s)
                np.save(data / s.behavior, {s.recording: r.behavior})
                np.save(data / s.svd, {"U": r.U, "V": r.V})
                np.savez(data / s.transform, iarea=r.area, xpos=r.x, ypos=r.y)
                loaded = load_recording(data, s)
                self.assertEqual(loaded.U.shape, r.U.shape)
            output = directory / "out"
            summary, within, cross = analyze(data, output, stride=1, sessions=tuple(sessions))
            self.assertFalse(summary.empty)
            self.assertFalse(within.empty)
            self.assertFalse(cross.empty)
            for name in ("neuron_selectivity.csv", "regional_selectivity.csv", "within_session_glm.csv",
                         "cross_session_glm.csv", "skipped_decoders.csv", "figures/v1_selectivity_distributions.png"):
                self.assertTrue((output / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
