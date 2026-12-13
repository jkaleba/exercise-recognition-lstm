import csv
import json
import unittest
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from exercise_recognition.data import (CLASSES, FEATURES, HIPS, JOINTS, PREPROCESS, SHOULDERS,
                                       Recording, group, labeled_starts, load_recordings, normalize,
                                       read_labels, read_pose, verify_manifest, visibility, window_counts)
from exercise_recognition.evaluation import continuous_predictions, continuous_scores, join_timeline
from exercise_recognition.models import ARCHITECTURES, ExerciseModel


class SequenceTests(unittest.TestCase):
    def test_pose_audit_counts_duplicate_missing_zero_and_nonfinite(self):
        frames, points, stats = read_pose(StringIO(
            "frame_number,landmark,x,y,z\n"
            "52,NOSE,0,0,0\n"
            "52,LEFT_EYE,0.2,0.3,0\n"
            "52,LEFT_EYE,0.3,0.4,0\n"
            "52,RIGHT_EYE,inf,0.4,0\n"
            "53,LEFT_SHOULDER,0.3,0.4,0\n"
        ))
        np.testing.assert_array_equal(frames, [52, 53])
        self.assertEqual(stats["duplicate_rows"], 2)
        self.assertEqual(stats["duplicate_keys"], 1)
        self.assertEqual(stats["missing_keys"], 30)
        self.assertEqual(stats["nonfinite_xy_rows"], 1)
        self.assertEqual(stats["zero_xy_rows"], 1)
        np.testing.assert_array_equal(visibility(points, True).sum(axis=1), [0, 1])
        label_frames, labels = read_labels(StringIO("0053,-001,0016\n0052,-001,-001\n"))
        np.testing.assert_array_equal(label_frames, [52, 53])
        np.testing.assert_array_equal(labels, [-1, 16])

    def test_normalization_and_transform_expiry(self):
        frames = np.array([4, 5, 6, 7, 8, 9, 10, 12, 13])
        points = np.full((len(frames), JOINTS, 2), 0.6, dtype=np.float32)
        points[:, HIPS] = (0.5, 0.7)
        points[:, SHOULDERS] = (0.5, 0.5)
        points[1:5, HIPS[0]] = 0
        points[1, 0] = (np.nan, 0.5)
        points[6, SHOULDERS] = (0.5, 0.7)
        points[7, HIPS[0]] = 0
        features, usable, native = normalize(frames, points, **PREPROCESS)
        self.assertEqual(features.shape, (len(frames), 51))
        np.testing.assert_array_equal(native, [True, False, False, False, False, True, False, False, True])
        np.testing.assert_array_equal(usable, [True, True, True, True, False, True, True, False, True])
        np.testing.assert_allclose(features[0, [0, JOINTS, 2 * JOINTS]], [0.5, -0.5, 1], atol=1e-6)
        np.testing.assert_array_equal(features[1, [0, JOINTS, 2 * JOINTS]], [0, 0, 0])
        np.testing.assert_array_equal(features[4], 0)
        np.testing.assert_array_equal(features[7], 0)

    def test_supervised_windows_stop_at_label_and_pose_boundaries(self):
        frames = np.array([1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
        labels = np.array([1, 1, 1, 1, 1, -1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2])
        usable = np.ones_like(frames, dtype=bool)
        usable[11] = False
        starts = labeled_starts(frames, usable, labels, 3, 2)
        np.testing.assert_array_equal(frames[starts], [1, 8, 14, 16])
        counts = window_counts(labels, starts, 3)
        np.testing.assert_array_equal(counts[:, :2], [[8, 9], [2, 2], [6, 5]])

    def test_continuous_decisions_independent_of_labels_and_count_pose_gaps(self):
        class FixedModel(torch.nn.Module):
            def forward(self, inputs):
                result = torch.zeros((len(inputs), len(CLASSES)))
                result[:, 2] = 1
                return result

        frames = np.array([1, 2, 3, 4, 5, 8, 9, 10, 11, 12])
        label_frames = np.arange(1, 15)
        recording = Recording("001_fixture", frames, np.zeros((len(frames), FEATURES), dtype=np.float32),
                              np.ones(len(frames), dtype=bool), label_frames,
                              np.array([-1, 1, 1, 1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3]))
        config = {"window_length": 3, "stride": 2, "batch_size": 64}
        model = FixedModel()
        decisions, predictions = continuous_predictions(recording, model, config, "cpu")
        np.testing.assert_array_equal(decisions, [1, 3, 5, 7, 9, 11])
        np.testing.assert_array_equal(predictions, [0, 3, 3, 0, 0, 3])
        timeline = join_timeline(recording, decisions, predictions, 3, 2)
        self.assertEqual([row[4] for row in timeline],
                         ["background", "crosses_start", "background", "crosses_start", "interior",
                          "interior", "interior"])
        self.assertEqual(continuous_scores(timeline)["all_exercise"]["coverage"], 2 / 5)
        recording.annotations[:] = -1
        _, changed = continuous_predictions(recording, model, config, "cpu")
        np.testing.assert_array_equal(changed, predictions)

    def test_model_shapes_order_invariance_and_lstm_state_reset(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        poses = torch.randn(4, 16, FEATURES)
        for name in ARCHITECTURES:
            with self.subTest(architecture=name), torch.inference_mode():
                model = ExerciseModel(name).eval()
                before = model(poses)
                self.assertEqual(before.shape, (4, 16))
                model(torch.randn_like(poses))
                torch.testing.assert_close(before, model(poses))
                reversed_output = model(poses.flip(1))
                if name == "mean_mlp":
                    torch.testing.assert_close(before, reversed_output)
                else:
                    self.assertFalse(torch.allclose(before, reversed_output))


class PreparedArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path("outputs/data")
        if not (cls.data / "manifest.json").is_file():
            raise unittest.SkipTest("Run prepare to verify the supplied archive")

    def test_audit_controls(self):
        audit = json.loads((self.data / "audit.json").read_text(encoding="utf-8"))
        raw = audit["raw_window_statistics"]
        self.assertEqual([raw[length]["total"]["windows"] for length in ("16", "32", "64")], [15131, 10547, 2409])
        self.assertEqual(raw["32"]["total"]["exercise_frames"], 147142)
        self.assertEqual(audit["recordings"]["016_fd0hyvd1"]["labels_without_pose"], 3523)
        self.assertEqual(audit["recordings"]["017_j99jnke1"]["pose_frame_range"][0], 52)
        self.assertEqual(audit["video"]["avi_frames"], 8738)

    def test_manifest_and_all_indexed_windows(self):
        manifest = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        verify_manifest(manifest)
        self.assertIn("017_uyfowze1_", manifest["recordings"])
        self.assertIn("019_vxozvze1_", manifest["recordings"])
        recordings = load_recordings(self.data, manifest["recordings"])
        labels = {name: recording.labels for name, recording in recordings.items()}
        for length in (16, 32):
            with (self.data / f"windows_{length}.csv").open(newline="", encoding="utf-8") as file:
                indexed = set()
                classes = {}
                for row in csv.DictReader(file):
                    name = row["recording"]
                    recording = recordings[name]
                    first, last, label = (int(row[key]) for key in ("start_frame", "end_frame", "label"))
                    start = int(np.searchsorted(recording.frames, first))
                    self.assertEqual(row["group"], group(name))
                    self.assertEqual(last, first + length - 1)
                    np.testing.assert_array_equal(recording.frames[start:start + length], np.arange(first, last + 1))
                    self.assertTrue(recording.usable[start:start + length].all())
                    self.assertTrue((labels[name][start:start + length] == label).all())
                    self.assertNotIn((name, first), indexed)
                    indexed.add((name, first))
                    classes.setdefault(group(name), set()).add(label)
            for partition in [manifest["test"], *manifest["initial"].values(),
                              *(groups for fold in manifest["folds"] for groups in fold.values())]:
                self.assertEqual(set.union(*(classes[prefix] for prefix in partition)), set(CLASSES))


if __name__ == "__main__":
    unittest.main()
