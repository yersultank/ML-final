"""Local HTTP inference for a single clip of ASL landmarks."""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1] / 'project'
sys.path.insert(0, str(PROJECT))

from dynamic_model import load_dynamic_model
from realtime_dynamic import predict
from sequence_features import N_POINTS
if __package__:
    from .academy import STATIC_SCHEMA, load_lesson_models, score_letter, score_motion_letter
    from .translator import check_event, read_gates, translator_capabilities
else:
    from academy import STATIC_SCHEMA, load_lesson_models, score_letter, score_motion_letter
    from translator import check_event, read_gates, translator_capabilities

PORT = 8765
SCHEMA = 'mediapipe_holistic_unmirrored_v1'
CHECKPOINT = PROJECT / 'experiments' / 'team_lopo_09_v1' / 'refit' / '1d_cnn.pt'
MODEL_VERSION = 'team_lopo_09_v1/refit/1d_cnn'
MAX_BYTES = 2 * 1024 * 1024
MAX_FRAMES = 240
REJECTIONS = {'UNKNOWN': 'unknown', 'NO HAND': 'no_hand', 'UNCERTAIN': 'uncertain',
              'BAD RECORDING': 'bad_recording'}


def number_in_range(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def decode_clip(payload):
    if not isinstance(payload, dict) or payload.get('schema') != SCHEMA:
        raise ValueError('Unsupported landmark schema.')
    width, height = payload.get('width'), payload.get('height')
    if any(type(size) is not int or not 1 <= size <= 8192 for size in (width, height)):
        raise ValueError('Expected image width and height in pixels.')
    frames = payload.get('frames')
    if not isinstance(frames, list) or not 4 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f'Expected 4 to {MAX_FRAMES} frames.')

    decoded = []
    previous = -1
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError('Expected a frame object.')
        stamp, landmarks = frame.get('time_s'), frame.get('landmarks')
        if not number_in_range(stamp, 0, 10) or stamp <= previous:
            raise ValueError('Clip-relative timestamps must increase and stay within 10 seconds.')
        if not isinstance(landmarks, list) or len(landmarks) != N_POINTS:
            raise ValueError('Expected 33 pose, 21 left-hand and 21 right-hand landmarks.')
        points = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
        visibility = np.zeros(N_POINTS, dtype=np.float32)
        for index, landmark in enumerate(landmarks):
            if landmark is None:
                continue
            if (not isinstance(landmark, list) or len(landmark) != 4
                    or not all(number_in_range(coord, -100, 100) for coord in landmark[:3])
                    or not number_in_range(landmark[3], 0, 1)
                    or (index >= 33 and landmark[3] != 1)):
                raise ValueError('Expected [x, y, z, visibility] or null for each landmark.')
            points[index], visibility[index] = landmark[:3], landmark[3]
        decoded.append((stamp, points, visibility))
        previous = stamp
    if decoded[-1][0] - decoded[0][0] < 0.4:
        raise ValueError('Clip must span at least 0.4 seconds.')
    return decoded, width, height


def capabilities(model):
    return {
        'status': 'available' if model is not None else 'model_unavailable',
        'model_version': MODEL_VERSION if model is not None else None,
        'feature_schema': model.schema if model is not None else None,
        'landmark_schema': SCHEMA,
        'labels': [label for label in model.classes if label not in REJECTIONS] if model is not None else [],
        'mode': 'timed_clip',
    }


def classify(model, payload):
    frames, width, height = decode_clip(payload)
    label, scores, detail = predict(frames, model, width, height, threshold=.65, margin=.10)
    return {
        'status': REJECTIONS.get(label, 'recognized'),
        'label': None if label in REJECTIONS else label,
        'candidates': [{'label': name, 'score': score} for name, score in scores if name not in REJECTIONS],
        'model_version': MODEL_VERSION,
        'detail': detail,
    }


class InferenceServer(HTTPServer):
    def __init__(self, address, model, lessons=None):
        self.model = model
        self.lessons = lessons or {}
        self.translator_gates = read_gates()
        super().__init__(address, InferenceHandler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(5)
        return connection, address


class InferenceHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/api/v1/capabilities':
            self.send_json(200, capabilities(self.server.model))
        elif self.path == '/api/v1/academy/capabilities':
            self.send_json(200, {'models': [model.capabilities() for model in self.server.lessons.values()]})
        elif self.path == '/api/v1/translator/capabilities':
            self.send_json(200, translator_capabilities(self.server.lessons, self.server.translator_gates))
        else:
            self.send_json(404, {'error': 'Unknown endpoint.'})

    def do_POST(self):
        parts = self.path.split('/')
        practice = len(parts) == 6 and parts[:4] == ['', 'api', 'v1', 'academy'] and parts[-1] == 'check'
        translation = self.path == '/api/v1/translator/event'
        if self.path != '/api/v1/dynamic/clip' and not practice and not translation:
            self.send_json(404, {'error': 'Unknown endpoint.'})
            return
        lesson = self.server.lessons.get(parts[4]) if practice else None
        if (practice and lesson is None) or (not practice and not translation and self.server.model is None):
            self.send_json(503, {'status': 'model_unavailable', 'error': 'Model unavailable'})
            return
        if self.headers.get_content_type() != 'application/json':
            self.send_json(415, {'error': 'Expected application/json.'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self.send_json(413, {'error': 'Invalid request body length.'})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if translation:
                result = check_event(self.server.lessons, self.server.translator_gates, payload, decode_clip)
            elif practice:
                result = self.check_lesson(lesson, payload)
            else:
                result = classify(self.server.model, payload)
        except (ValueError, RecursionError):
            self.send_json(400, {'error': 'Invalid clip JSON or landmark data.'})
            return
        self.send_json(200, result)

    def check_lesson(self, lesson, payload):
        if (not isinstance(payload, dict) or payload.get('schema') != lesson.landmark_schema
                or payload.get('target') not in lesson.labels):
            raise ValueError('The model does not support this lesson or input schema.')
        if lesson.landmark_schema == STATIC_SCHEMA:
            status, label = score_letter(lesson, payload)
        elif lesson.key == 'motion-letters':
            frames, width, height = decode_clip(payload)
            label = score_motion_letter(lesson, frames, width, height)
            status = 'recognized' if label else 'uncertain'
        else:
            result = classify(lesson.model, payload)
            status, label = result['status'], result['label']
            if status == 'bad_recording' and result['detail'] == 'not enough visible shoulders':
                status = 'shoulders_missing'
        if status == 'recognized':
            status = 'match' if label == payload['target'] else 'different'
        return dict(status=status, label=label, model_version=lesson.version)


def main():
    try:
        model = load_dynamic_model(CHECKPOINT)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'Model unavailable: {error}', file=sys.stderr)
        model = None
    lessons = load_lesson_models(PROJECT, model, MODEL_VERSION)
    with InferenceServer(('127.0.0.1', PORT), model, lessons) as server:
        print(f'SignBridge inference API at http://127.0.0.1:{PORT}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
