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
    def __init__(self, address, model):
        self.model = model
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
        else:
            self.send_json(404, {'error': 'Unknown endpoint.'})

    def do_POST(self):
        if self.path != '/api/v1/dynamic/clip':
            self.send_json(404, {'error': 'Unknown endpoint.'})
            return
        if self.server.model is None:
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
            result = classify(self.server.model, payload)
        except (ValueError, RecursionError):
            self.send_json(400, {'error': 'Invalid clip JSON or landmark data.'})
            return
        self.send_json(200, result)


def main():
    try:
        model = load_dynamic_model(CHECKPOINT)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'Model unavailable: {error}', file=sys.stderr)
        model = None
    with InferenceServer(('127.0.0.1', PORT), model) as server:
        print(f'SignBridge inference API at http://127.0.0.1:{PORT}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
