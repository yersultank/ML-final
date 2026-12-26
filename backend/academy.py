"""Lesson-scoped model selection and scoring for browser practice."""

from collections import deque
from dataclasses import dataclass
import json

import numpy as np

from dynamic_model import load_dynamic_model
from prepare_static_dataset import hand_features
from realtime_static import decide, static_display_labels
from realtime_dynamic import predict_auto
from static_features import load_static_model, project_features


STATIC_SCHEMA = 'mediapipe_hands_unmirrored_v1'
DYNAMIC_SCHEMA = 'mediapipe_holistic_unmirrored_v1'


@dataclass(frozen=True)
class LessonModel:
    key: str
    version: str
    model: object
    labels: tuple
    landmark_schema: str
    feature_schema: str
    gate: dict | None = None

    def capabilities(self):
        return dict(key=self.key, model_version=self.version, labels=self.labels,
                    landmark_schema=self.landmark_schema, feature_schema=self.feature_schema)


def load_lesson_models(project, dynamic, dynamic_version):
    registry = {}
    try:
        path = project / 'models/static/best_static.joblib'
        model, schema = load_static_model(path)
        labels = tuple(str(label) for label in static_display_labels(model, path))
        registry['letters'] = LessonModel('letters', 'static/best_static', model, labels, STATIC_SCHEMA, schema)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'Academy letters unavailable: {error}', flush=True)

    def add_dynamic(key, version, model):
        if model is not None:
            labels = tuple(label for label in model.classes if label != 'UNKNOWN')
            registry[key] = LessonModel(key, version, model, labels, DYNAMIC_SCHEMA, model.schema)

    add_dynamic('core', dynamic_version, dynamic)
    for key, version in (
        ('new-words', 'teammates_new8_lopo_20261226_v1/refit/1d_cnn'),
        ('full-vocabulary', 'team_vocab_clip_v1/full/1d_cnn/1d_cnn'),
    ):
        try:
            model = load_dynamic_model(project / 'experiments' / f'{version}.pt', allow_research=True)
            add_dynamic(key, version, model)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            print(f'Academy {key} unavailable: {error}', flush=True)
    motion_dir = project / 'experiments' / 'motion_letters_jz_balanced_v1'
    try:
        report = json.loads((motion_dir / 'report.json').read_text(encoding='utf-8'))
        checkpoint = report['checkpoint']
        gate = report['gate']
        if (checkpoint not in ('random_forest.joblib', 'svm.joblib') or report['validation']['correct'] < 1 or
                report['validation']['wrong'] or report['validation']['other_accepted'] or
                not all(type(gate.get(key)) in (int, float) and 0 <= gate[key] <= 1 for key in ('confidence', 'margin'))):
            raise ValueError('Motion letters have no usable validation gate')
        motion = load_dynamic_model(motion_dir / checkpoint, allow_research=True)
        if motion.classes != ['J', 'UNKNOWN', 'Z']:
            raise ValueError('Unexpected motion letter vocabulary')
        registry['motion-letters'] = LessonModel('motion-letters', motion_dir.name + '/' + checkpoint,
                                                 motion, ('J', 'Z'), DYNAMIC_SCHEMA, motion.schema, gate)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'Academy motion letters unavailable: {error}', flush=True)
    return registry


def score_motion_letter(lesson, frames, width, height):
    label, _, _ = predict_auto(frames, lesson.model, width, height,
                               threshold=lesson.gate['confidence'], margin=lesson.gate['margin'])
    return label if label in lesson.labels else None


def score_letter(lesson, payload, *, confidence=.75, margin=.15):
    width, height = payload.get('width'), payload.get('height')
    if any(type(size) is not int or not 1 <= size <= 8192 for size in (width, height)):
        raise ValueError('Expected image width and height in pixels.')
    frames = payload.get('frames')
    if not isinstance(frames, list) or not 5 <= len(frames) <= 120:
        raise ValueError('Expected a bounded sequence of hand frames.')

    history = deque(maxlen=7)
    previous_hand = None
    detected = 0
    multiple = 0
    for hands in frames:
        if not isinstance(hands, list) or len(hands) > 2:
            raise ValueError('Expected zero, one or two hands.')
        if len(hands) != 1:
            multiple += len(hands) == 2
            history.clear()
            previous_hand = None
            continue
        hand = hands[0]
        if not isinstance(hand, dict) or hand.get('handedness') not in ('Left', 'Right'):
            raise ValueError('Expected MediaPipe hand landmarks and handedness.')
        xyz = hand.get('landmarks')
        if (not isinstance(xyz, list) or len(xyz) != 21 or any(
                not isinstance(point, list) or len(point) != 3 or any(
                    type(value) not in (int, float) or not -100 <= value <= 100 for value in point)
                for point in xyz)):
            raise ValueError('Expected 21 finite XYZ landmarks.')
        handedness = hand['handedness']
        if previous_hand != handedness:
            history.clear()
        previous_hand = handedness
        features = hand_features(xyz, width, height, is_left=handedness == 'Right')
        if features is None:
            history.clear()
            continue
        detected += 1
        features = project_features(features, lesson.feature_schema)
        history.append(lesson.model.predict_proba(features[None])[0])

    if multiple and detected < 5:
        return 'one_hand', None
    if not detected:
        return ('one_hand' if multiple else 'no_hand'), None
    label, _, accepted = decide(history, lesson.labels, confidence, margin)
    return ('recognized', label) if accepted else ('uncertain', None)
