"""Contracts for shared webcam inputs and rejection accounting."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluate_webcam_dynamic import IDLE, outcome, plan_trials, score_window, summarize
from realtime_static import static_display_labels
from test_current_pipeline import example_clip


class TestWebcamEvaluation(unittest.TestCase):
    def test_static_numeric_ids_follow_manifest_in_estimator_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = run / "schema" / "aug_1" / "mlp" / "model.joblib"
            model = SimpleNamespace(classes_=[1, 0, 2])
            with self.assertRaisesRegex(ValueError, "class map"):
                static_display_labels(model, checkpoint)
            (run / "config.json").write_text(json.dumps({"task": "static", "classes": ["A", "B", "C"]}),
                                             encoding="utf-8")
            self.assertEqual(list(static_display_labels(model, checkpoint)), ["B", "A", "C"])

    def test_plan_contains_all_known_and_both_negative_types(self):
        trials = plan_trials(["YES", "NO", "UNKNOWN"], 2, 3, 1, 42)
        self.assertEqual(trials, plan_trials(["NO", "UNKNOWN", "YES"], 2, 3, 1, 42))
        self.assertCountEqual([label for label, _ in trials],
                              ["YES", "YES", "NO", "NO", "UNKNOWN", "UNKNOWN", "UNKNOWN", IDLE])

    def test_rejection_and_extra_word_are_distinct_outcomes(self):
        self.assertEqual(outcome("HELLO", []), ("missed_segment", []))
        self.assertEqual(outcome("HELLO", ["UNKNOWN"]), ("rejected_known", []))
        self.assertEqual(outcome("HELLO", ["HELLO", "HELLO"]), ("wrong_or_extra_word", ["HELLO", "HELLO"]))
        self.assertEqual(outcome("UNKNOWN", ["UNCERTAIN", "NO HAND"]), ("rejected_negative", []))
        self.assertEqual(outcome(IDLE, ["NO"]), ("false_accept", ["NO"]))

    def test_every_model_receives_same_window_and_reports_negative_separately(self):
        models = {"BiGRU": object(), "CNN": object(), "archived": object()}
        args = SimpleNamespace(mode="timed", confidence=.65, margin=.1)
        frames = example_clip()
        captured = ([frames], frames[0][0], 640, 480, 2.5)
        with patch("evaluate_webcam_dynamic.predict", side_effect=[
            ("UNKNOWN", [], ""), ("HELLO", [], ""), ("NO HAND", [], ""),
        ]) as classify:
            rows, events = score_window(args, models, captured, 1, "UNKNOWN", "Adjust your hair")
        for call, model in zip(classify.call_args_list, models.values(), strict=True):
            self.assertIs(call.args[0], frames)
            self.assertEqual(call.args[1:], (model, 640, 480, .65, .1))
        self.assertEqual(len(events), 3)
        report = summarize(rows)
        self.assertEqual(report["BiGRU"]["unknown_motion"]["event_decisions"], {"UNKNOWN": 1})
        self.assertEqual(report["archived"]["unknown_motion"]["false_accept_rate"], 0.)
        self.assertEqual(report["CNN"]["unknown_motion"]["false_accept_rate"], 1.)
        self.assertIsNone(report["CNN"]["idle_no_hand"]["false_accept_rate"])

    def test_auto_counts_a_prompt_even_when_no_segment_is_emitted(self):
        args = SimpleNamespace(mode="auto", confidence=.65, margin=.1)
        rows, events = score_window(args, {"BiGRU": object()}, ([], 0., 640, 480, 7.), 1, "YES", "Sign YES")
        self.assertEqual(events, [])
        self.assertEqual(summarize(rows)["BiGRU"]["known"]["outcomes"], {"missed_segment": 1})
