"""Collect one labeled webcam clip per independent gesture repetition."""
import argparse
import json
from pathlib import Path
import re
import time
import uuid
from datetime import datetime, timezone

import numpy as np
from sequence_features import extract_raw, SCHEMA_VERSION, LEFT, RIGHT

DEFAULT_CLASSES = ["A", "B", "C", "D", "E", "L", "O", "HELLO", "THANK_YOU", "UNKNOWN"]


def main():
    import cv2
    import mediapipe as mp

    p = argparse.ArgumentParser()
    p.add_argument("--person", required=True, help="Pseudonymous participant ID, e.g. p01")
    p.add_argument("--session", required=True, help="Recording session, e.g. s01")
    p.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--seconds", type=float, default=2.5)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "data_v2")
    a = p.parse_args()
    if a.reps < 1 or a.seconds < 1:
        p.error("Positive reps and duration >= 1s required")
    for value in (a.person, a.session, *a.classes):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            p.error("Use letters, digits, underscores or hyphens for identifiers")
    a.output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open camera")
    window = "SignBridge - sequence collection"
    done = False

    def show(frame, title, subtitle=""):
        preview = cv2.flip(frame, 1)  # inference is NOT mirrored
        cv2.putText(preview, title, (12, 35), cv2.FONT_HERSHEY_SIMPLEX, .75, (0,255,0), 2)
        cv2.putText(preview, subtitle, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
        cv2.imshow(window, preview)
        return cv2.waitKey(1) & 255

    try:
        with mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=.6,
                                           min_tracking_confidence=.6) as holistic:
            for label in a.classes:
                recorded = 0
                while recorded < a.reps:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Camera read failed")
                    key = show(frame, f"{label}: {recorded}/{a.reps}", "S: record | N: next class | Q: quit")
                    if key == ord("q"):
                        done = True
                        break
                    if key == ord("n"):
                        break
                    if key != ord("s"):
                        continue
                    start = time.monotonic()
                    cancelled = False
                    while time.monotonic() - start < 2:
                        ok, frame = cap.read()
                        if not ok:
                            raise RuntimeError("Camera read failed")
                        if show(frame, f"Get ready: {label}", "Q: quit") == ord("q"):
                            done = cancelled = True
                            break
                    if cancelled:
                        break
                    holistic.reset()  # clear tracking state between independent takes
                    points, visibility, timestamps = [], [], []
                    start = time.monotonic()
                    height, width = frame.shape[:2]
                    while time.monotonic() - start < a.seconds:
                        ok, frame = cap.read()
                        if not ok:
                            raise RuntimeError("Camera read failed")
                        if frame.shape[:2] != (height, width):
                            raise RuntimeError("Camera resolution changed mid-recording")
                        t = time.monotonic() - start
                        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        pts, vis = extract_raw(results)
                        points.append(pts)
                        visibility.append(vis)
                        timestamps.append(t)
                        for group, connections in (
                            (results.pose_landmarks, mp.solutions.holistic.POSE_CONNECTIONS),
                            (results.left_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS),
                            (results.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)):
                            if group is not None:
                                mp.solutions.drawing_utils.draw_landmarks(frame, group, connections)
                        if show(frame, f"REC {label}: {len(points)} frames", "Perform the whole sign | Q: discard and quit") == ord("q"):
                            done = cancelled = True
                            break
                    if cancelled:
                        break
                    arr = np.array(points, dtype=np.float32)
                    if len(arr) < 10:
                        print("Rejected: too few frames; retry or lower processing load.")
                        continue
                    detected = np.isfinite(arr[:, LEFT, :]).all(axis=(1,2)) | np.isfinite(arr[:, RIGHT, :]).all(axis=(1,2))
                    if label != "UNKNOWN" and detected.mean() < .5:
                        print("Rejected: hand not detected in at least half of frames; retry.")
                        continue
                    # One file = one recording, never silently overwrite.
                    clip_id = uuid.uuid4().hex
                    meta = dict(schema=SCHEMA_VERSION, person=a.person, session=a.session,
                                label=label, clip_id=clip_id, width=width, height=height,
                                created_utc=datetime.now(timezone.utc).isoformat(),
                                mirror_inference=False, duration_requested=a.seconds,
                                mediapipe_version=mp.__version__)
                    dest = a.output / f"{a.person}_{a.session}_{label}_{clip_id}.npz"
                    np.savez_compressed(dest, points=arr, visibility=np.array(visibility, dtype=np.float32),
                                        times=np.array(timestamps, dtype=np.float64),
                                        metadata=json.dumps(meta))
                    recorded += 1
                    print(f"Saved {label} {recorded}/{a.reps}: {len(arr)} frames; hand detected {detected.mean():.0%}")
                if done:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
