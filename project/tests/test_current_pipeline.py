"""Synthetic contract checks for the 63- and 196-feature pipelines."""
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from collect_sequences import save_clip, session_counts, undo_clip
from collect_static import write_sample
from dynamic_features import (BASE_SCHEMA, COMBINED_SCHEMA, FEATURE_SIZES, GEOMETRY_SCHEMA,
                              VELOCITY_SCHEMA, augment_base, base_landmarks, clip_features,
                              extend_features, validate_base)
from dynamic_model import load_dynamic_model
from gesture_segmenter import GestureSegmenter
from audit_segmentation import replay
from prepare_dynamic_dataset import main as prepare_dynamic, sequence_features
from prepare_static_dataset import STATIC_FIELDS, detected_hand_features, hand_features
from realtime_dynamic import predict
from dynamic_features import XY_SCHEMA as DYNAMIC_XY_SCHEMA
from run_pilot import locked_clip_splits
from static_features import XY_SCHEMA as STATIC_XY_SCHEMA, augment_static, project_features
from train_dynamic import build_model
from train_dynamic_experiments import fit_model, fold_features, lopo_folds
from train_dynamic_vocabulary import split_signer_clips


def frame(wrist=.45, other=None, observed_hand=True):
    points = np.full((75, 3), np.nan, dtype=np.float32)
    visibility = np.zeros(75, dtype=np.float32)
    points[11:13] = [[.4, .35, .1], [.6, .35, .1]]
    visibility[11:13] = 1
    for side, pose_wrist, y in [(33, 15, wrist), (54, 16, other)]:
        if y is None:
            continue
        points[pose_wrist] = [.48, y, .1]
        visibility[pose_wrist] = 1
        if observed_hand:
            index = np.arange(21)
            points[side:side+21] = np.column_stack(
                (.48 + index * .003, y - index**2 * .0001, index * .0002))
            visibility[side:side+21] = 1
    return points, visibility


def example_clip():
    return [(1000 + i / 20, *frame(None if i in (5, 6, 7) else .45 - i * .005))
            for i in range(15)]


class TestVocabularySplit(unittest.TestCase):
    def test_shared_and_single_signer_labels_have_disjoint_clips(self):
        labels = np.array(["HELLO"] * 10 + ["HOW_ARE_YOU"] * 5)
        people = np.array(["a"] * 5 + ["b"] * 5 + ["a"] * 5)
        train, val, test = split_signer_clips(labels, people, 42)
        np.testing.assert_array_equal(np.sort(np.concatenate((train, val, test))), np.arange(15))
        for indices in (train, val, test):
            self.assertEqual(set(zip(people[indices], labels[indices])),
                             {("a", "HELLO"), ("b", "HELLO"), ("a", "HOW_ARE_YOU")})


class TestStatic(unittest.TestCase):
    def test_2d_projection_has_no_depth_scale_and_augmentation_keeps_wrist(self):
        xy = np.column_stack((np.linspace(0, .4, 21), np.linspace(0, .2, 21)))
        one = np.column_stack((xy, np.zeros(21)))
        two = np.column_stack((xy, np.linspace(0, .9, 21)))
        base = np.stack([a / np.linalg.norm(a, axis=1).max() for a in (one, two)]).reshape(2, 63)
        projected = project_features(base, STATIC_XY_SCHEMA)
        self.assertEqual(projected.shape, (2, 42))
        np.testing.assert_allclose(projected[0], projected[1])
        augmented = augment_static(base, np.random.default_rng(42))
        np.testing.assert_array_equal(augmented[:, :3], 0)
        self.assertFalse(np.array_equal(base, augmented))

    def test_unmirrored_handedness_and_collected_csv(self):
        points = np.asarray([[.4 + i * .01, .3 + i * .003, .2 - i * .004] for i in range(21)])
        result = SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=[
                SimpleNamespace(x=x, y=y, z=z) for x, y, z in points
            ])],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Right")])])
        label, features = detected_hand_features(result, 640, 480)
        self.assertEqual(label, "Right")
        self.assertEqual(features.shape, (63,))
        np.testing.assert_array_equal(features, hand_features(points, 640, 480, True))
        self.assertTrue(np.all(features[:3] == 0))
        self.assertAlmostEqual(np.linalg.norm(features.reshape(21, 3)[-1]), 1.)
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(STATIC_FIELDS)
        write_sample(writer, "A", "p02", "s02", features)
        row, = csv.DictReader(io.StringIO(stream.getvalue()))
        self.assertEqual((row["label"], row["source"], row["person"], row["session"], row["path"]),
                         ("A", "webcam", "p02", "s02", ""))
        self.assertTrue(row["group_id"])
        np.testing.assert_array_equal(np.float32([row[f"f{i}"] for i in range(63)]), features)
        result.multi_hand_landmarks *= 2
        self.assertEqual(detected_hand_features(result, 640, 480), (None, None))


class TestDynamic(unittest.TestCase):
    def test_98_features_remove_depth_and_presence_but_keep_rejection(self):
        base = clip_features(example_clip(), 640, 480, BASE_SCHEMA)
        projected = extend_features(base, DYNAMIC_XY_SCHEMA)
        self.assertEqual(projected.shape, (30, 98))
        np.testing.assert_array_equal(projected.reshape(30, 49, 2), base_landmarks(base)[..., :2])
        no_hands = [(i * .05, *frame(None)) for i in range(20)]
        model = Mock(schema=DYNAMIC_XY_SCHEMA)
        self.assertEqual(predict(no_hands, model, 640, 480, .65, .1)[0], "NO HAND")
        model.probabilities.assert_not_called()

    def test_saved_clip_and_inference_have_identical_features(self):
        buffer = example_clip()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(label="HELLO", person="p02", session="s01", width=640, height=480)
            path = save_clip(root, buffer, meta)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(set(saved.files), {"points", "times", "visibility", "metadata"})
                self.assertEqual(json.loads(saved["metadata"].item())["schema"], 1)
                self.assertEqual(saved["times"][0], 0)
                base = sequence_features(saved["points"], saved["times"], 640, 480, saved["visibility"])
            for schema, size in FEATURE_SIZES.items():
                expected = extend_features(base, schema)
                self.assertEqual(expected.shape, (30, size))
                stub = Mock(schema=schema, classes=["HELLO", "YES"])
                stub.probabilities.return_value = np.array([[.8, .2]])
                self.assertEqual(predict(buffer, stub, 640, 480, .65, .10)[0], "HELLO")
                np.testing.assert_array_equal(stub.probabilities.call_args.args[0][0], expected)
            self.assertEqual(session_counts(root, "p02", "s01")["HELLO"], 1)
            self.assertEqual(session_counts(root, "p02", "s02")["HELLO"], 0)
            self.assertEqual(session_counts(root, "p03", "s01")["HELLO"], 0)
            backup = undo_clip(path)
            self.assertEqual(session_counts(root, "p02", "s01")["HELLO"], 0)
            self.assertTrue(backup.is_file())
            backup.rename(path)
            self.assertEqual(session_counts(root, "p02", "s01")["HELLO"], 1)

    def test_augmentation_and_derived_features_respect_missing_landmarks(self):
        base = clip_features(example_clip(), 640, 480, BASE_SCHEMA)
        original = base.copy()
        augmented = augment_base(base, np.random.default_rng(5))
        validate_base(augmented)
        np.testing.assert_array_equal(base, original)
        coords = base_landmarks(augmented)
        observed = coords[..., 3].astype(bool)
        np.testing.assert_array_equal(observed, base_landmarks(base)[..., 3])
        self.assertTrue((coords[..., :3][~observed] == 0).all())
        self.assertFalse(np.array_equal(augmented, base))
        np.testing.assert_array_equal(augmented, augment_base(base, np.random.default_rng(5)))
        velocity = extend_features(augmented, VELOCITY_SCHEMA)[:, 196:199]
        wrist = observed[:, 7]
        np.testing.assert_array_equal(velocity[1:, 2], wrist[1:] & wrist[:-1])
        self.assertTrue((velocity[velocity[:, 2] == 0] == 0).all())
        geometry = extend_features(augmented, GEOMETRY_SCHEMA)
        self.assertTrue((geometry[~wrist, 196:210] == 0).all())
        self.assertTrue((geometry[:, 210:] == 0).all())  # No right hand at any point.

    def test_shoulder_and_timestamp_validation(self):
        buffer = example_clip()
        for _, _, visibility in buffer:
            visibility[11] = 0
        with self.assertRaisesRegex(ValueError, "shoulders"):
            clip_features(buffer, 640, 480, BASE_SCHEMA)
        buffer[1] = buffer[0]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            clip_features(buffer, 640, 480, BASE_SCHEMA)

    def test_bidirectional_architecture_forward_shape(self):
        import torch

        model = build_model("BiGRU", FEATURE_SIZES[COMBINED_SCHEMA], 2).eval()
        self.assertTrue(model.rnn.bidirectional)
        with torch.inference_mode():
            result = model(torch.zeros(2, 30, FEATURE_SIZES[COMBINED_SCHEMA]))
        self.assertEqual(tuple(result.shape), (2, 2))
        self.assertTrue(result.isfinite().all())

    def test_neural_experiment_checkpoint_loads_in_weights_only_mode(self):
        model = build_model("BiGRU", FEATURE_SIZES[BASE_SCHEMA], 2).eval()
        data = clip_features(example_clip(), 640, 480, BASE_SCHEMA)[None]
        options = SimpleNamespace(features=BASE_SCHEMA, epochs=1, batch_size=1)
        classes = list(np.asarray(["HELLO", "YES"]))
        trained = (model, model.state_dict(), {"fit_seconds": 0.}, [{"epoch": 1}])
        with tempfile.TemporaryDirectory() as tmp, patch("train_dynamic_experiments.train_one", return_value=trained):
            out = Path(tmp)
            fit_model("BiGRU", data, np.array([0]), classes, options, "cpu", 42, out)
            loaded = load_dynamic_model(out / "bigru.pt")
            self.assertEqual(loaded.classes, classes)
            self.assertEqual(loaded.probabilities(data).shape, (1, 2))

    def test_research_checkpoint_requires_opt_in(self):
        model = build_model("BiGRU", FEATURE_SIZES[BASE_SCHEMA], 2).eval()
        data = clip_features(example_clip(), 640, 480, BASE_SCHEMA)[None]
        options = SimpleNamespace(features=BASE_SCHEMA, epochs=1, batch_size=1)
        trained = (model, model.state_dict(), {"fit_seconds": 0.}, [{"epoch": 1}])
        with tempfile.TemporaryDirectory() as tmp, patch("train_dynamic_experiments.train_one", return_value=trained):
            path = Path(tmp)
            fit_model("BiGRU", data, np.array([0]), ["MORE", "UNKNOWN"], options, "cpu", 42, path)
            checkpoint = path / "bigru.pt"
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                load_dynamic_model(checkpoint)
            self.assertEqual(load_dynamic_model(checkpoint, allow_research=True).classes, ["MORE", "UNKNOWN"])

    def test_prepared_aliases_merge_participants_without_editing_raw_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.mkdir()
            raw = save_clip(capture, example_clip(), dict(
                person="p02", session="s01", label="HELLO", width=640, height=480))
            before = raw.read_bytes()
            output = root / "prepared.npz"
            options = ["prepare_dynamic_dataset.py", "--data", str(capture), "--output", str(output),
                       "--person-alias", "p02", "p01"]
            with patch.object(sys, "argv", options), patch("sys.stdout", new_callable=io.StringIO):
                prepare_dynamic()
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(data["people"].tolist(), ["p01"])
                self.assertEqual(data["source_people"].tolist(), ["p02"])
                self.assertEqual(json.loads(data["person_aliases"].item()), {"p02": "p01"})
            self.assertEqual(raw.read_bytes(), before)


class TestSegmentation(unittest.TestCase):
    def setUp(self):
        self.segmenter = GestureSegmenter()
        self.stamp = 0.

    def play(self, count, wrist, other=None, hand=True, width=640):
        clips = []
        for _ in range(count):
            self.stamp = round(self.stamp + .05, 6)
            clip = self.segmenter.update(self.stamp, *frame(wrist, other, hand), width, 480)
            if clip is not None:
                clips.append(clip)
        return clips

    def test_requires_rest_debounces_trims_and_rearms(self):
        self.assertFalse(self.play(16, .45))  # Starting with a raised hand does not arm.
        self.assertFalse(self.play(10, .85))
        self.assertFalse(self.play(2, .45))
        self.assertFalse(self.play(4, .85))
        self.assertFalse(self.play(12, .45))
        self.assertFalse(self.play(3, None))
        self.assertFalse(self.play(4, .45))
        clip, = self.play(14, .85)
        self.assertEqual(len(clip), 19)
        self.assertTrue(np.isnan(clip[12][1][33]).all())
        self.assertTrue(all(np.diff([row[0] for row in clip]) > 0))
        self.assertTrue(clip[-1][1][33, 1] < .5)
        self.assertFalse(self.play(12, .45))
        self.assertEqual(len(self.play(10, .85)), 1)

    def test_two_hands_need_observed_rest_and_camera_change_discards(self):
        self.play(10, .85, .85)
        self.play(12, .45, .45)
        self.assertFalse(self.play(12, .85, None))
        self.assertEqual(self.segmenter.state, "RECORDING")
        self.assertEqual(len(self.play(10, .85, .85, hand=False)), 1)
        self.play(12, .45)
        self.assertFalse(self.play(10, .85, width=800))
        self.assertEqual(self.segmenter.state, "READY")

    def test_discontinuity_and_timeout_cancel_without_a_clip(self):
        self.play(10, .85)
        self.play(12, .45)
        self.stamp += 1
        self.assertFalse(self.play(1, .45))
        self.assertIn("interrupted", self.segmenter.rejection)
        self.play(10, .85)
        self.assertFalse(self.play(120, .45))
        self.assertIn("timed out", self.segmenter.rejection)

    def test_offline_replay_runs_the_same_segmenter_and_hand_gate(self):
        frames = [frame(.85)] * 12 + [frame(.45)] * 16 + [frame(.85)] * 12
        points, visibility = map(np.stack, zip(*frames))
        counts, reasons = replay(points, visibility, np.arange(len(points)) / 20, 640, 480)
        self.assertEqual((counts["emitted_events"], counts["inference_ready_events"]), (1, 1))
        self.assertFalse(reasons)


class TestLOPO(unittest.TestCase):
    def test_reservation_and_augmented_holdout_isolation(self):
        people = np.repeat(["p01", "p02", "p03", "p04"], 2)
        labels = np.tile(["HELLO", "YES"], 4)
        folds = lopo_folds(labels, people, ["p04"])
        self.assertEqual([person for person, _, _ in folds], ["p01", "p02", "p03"])
        base = np.repeat(clip_features(example_clip(), 640, 480, BASE_SCHEMA)[None], 8, axis=0)
        for person, train, held in folds:
            self.assertEqual(set(people[held]), {person})
            self.assertFalse({person, "p04"} & set(people[train]))
            x, y, held_x = fold_features(base, labels, train, held, BASE_SCHEMA, 2, 42)
            np.testing.assert_array_equal(held_x, base[held])
            np.testing.assert_array_equal(x[:len(train)], base[train])
            np.testing.assert_array_equal(y, np.tile(labels[train], 3))
            self.assertEqual(len(x), 3 * len(train))

    def test_lopo_refuses_single_signer_and_unlearnable_held_out_class(self):
        with self.assertRaisesRegex(ValueError, "at least two development"):
            lopo_folds(np.array(["HELLO", "YES"]), np.array(["p01", "p01"]), [])
        with self.assertRaisesRegex(ValueError, "no training examples"):
            lopo_folds(np.array(["HELLO", "YES", "HELLO"]), np.array(["p01", "p01", "p02"]), [])

    def test_manifest_requires_a_complete_disjoint_partition_and_matching_labels(self):
        labels = np.tile(["HELLO", "YES"], 3)
        people, sessions = np.repeat("mock", 6), np.repeat("s01", 6)
        clips = np.arange(6).astype(str)
        header = "clip,person,session,label,split\n"
        body = "".join(f"{clip},mock,s01,{label},{split}\n"
                       for clip, label, split in zip(clips, labels, np.repeat(["train", "val", "test"], 2)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            path.write_text(header + body, encoding="utf-8")
            splits = locked_clip_splits(path, labels, people, sessions, clips)
            np.testing.assert_array_equal(np.concatenate(splits), np.arange(6))
            path.write_text(header + body.replace("mock,s01,HELLO", "mock,wrong,HELLO", 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata disagree"):
                locked_clip_splits(path, labels, people, sessions, clips)
            path.write_text(header + body + "0,mock,s01,HELLO,test\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate clip"):
                locked_clip_splits(path, labels, people, sessions, clips)


if __name__ == "__main__":
    unittest.main()
