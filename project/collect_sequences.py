"""Collect resumable V2 clips with timed or experimental automatic boundaries."""
import argparse
import json
import math
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from gesture_segmenter import GestureSegmenter, SEGMENTER_VERSION
from prepare_dynamic_dataset import EXCLUDED_LABELS
from sequence_features import clip_arrays, extract_raw, hand_detection_ratio, SCHEMA_VERSION

DEFAULT_CLASSES = ["A", "B", "C", "D", "E", "L", "O", "HELLO", "THANK_YOU", "UNKNOWN"]


def validate_identifiers(parser, args):
    if args.reps < 1 or len(set(args.classes)) != len(args.classes):
        parser.error("--reps must be positive and --classes must not contain duplicates")
    for value in (args.person, args.session, *args.classes):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            parser.error("Use letters, digits, underscores or hyphens for identifiers")


def window_key(cv2, window):
    key = cv2.waitKey(1) & 255
    try:
        closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        closed = True
    if closed or key == 27:
        return ord("q")
    return ord(chr(key).lower()) if 65 <= key <= 90 else key


def session_counts(root, person, session):
    """Count unique clip IDs for this session across both capture modes."""
    counts = Counter()
    seen = set()
    for path in sorted(root.glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(data["metadata"].item())
                if (meta["schema"], meta["person"], meta["session"]) != (SCHEMA_VERSION, person, session):
                    continue
                clip_id = meta["clip_id"]
                if clip_id not in seen and {"points", "visibility", "times"} <= set(data.files):
                    seen.add(clip_id)
                    counts[meta["label"]] += 1
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            print(f"Skipping unreadable clip {path.name}: {exc}")
    return counts


def save_clip(root, frames, metadata):
    if len(frames) < 10:
        raise ValueError("Too few frames; repeat the sign")
    points, visibility, times = clip_arrays(frames)
    if metadata["label"] != "UNKNOWN" and hand_detection_ratio(points) < .5:
        raise ValueError("Hands visible in fewer than half the frames")
    clip_id = uuid.uuid4().hex
    meta = dict(metadata, schema=SCHEMA_VERSION, clip_id=clip_id, mirror_inference=False,
                created_utc=datetime.now(timezone.utc).isoformat())
    dest = root / f"{meta['person']}_{meta['session']}_{meta['label']}_{clip_id}.npz"
    partial = dest.with_suffix(".npz.partial")
    handle = partial.open("xb")
    try:
        with handle:
            np.savez_compressed(handle, points=points, visibility=visibility, times=times,
                                metadata=json.dumps(meta))
        if dest.exists():
            raise FileExistsError(dest)
        partial.rename(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def undo_clip(path):
    """Recoverable undo. The extension keeps the take out of V2 audit/preparation."""
    dest = path.with_suffix(".undone")
    if dest.exists():
        raise FileExistsError(dest)
    path.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", required=True, help="Pseudonymous ID, e.g. p02")
    parser.add_argument("--session", required=True, help="Recording session, e.g. s01")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--reps", type=int, default=10, help="Total per class in this session")
    parser.add_argument("--seconds", type=float, default=2.5, help="Timed capture length")
    parser.add_argument("--auto", action="store_true", help="Experimental raised-hand segmentation")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data_v2")
    args = parser.parse_args()
    validate_identifiers(parser, args)
    if EXCLUDED_LABELS & {label.upper() for label in args.classes}:
        parser.error("DOG and SEE_YOU_LATER are retired classes")
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be at least 1")
    counts = session_counts(args.output, args.person, args.session)
    labels = [label for label in args.classes if counts[label] < args.reps]
    for label in args.classes:
        print(f"{label}: {counts[label]}/{args.reps} existing", flush=True)
    if not labels:
        return

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open camera")
    window = "SignBridge - V2 sequence collection"
    segmenter = GestureSegmenter()
    confidence = .5 if args.auto else .6
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=confidence,
                                           min_tracking_confidence=confidence) as holistic:
            for label in labels:
                armed, deadline, last_size = False, None, None
                frames, saved = [], []
                note = ""
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Camera read failed")
                    stamp = time.perf_counter()
                    height, width = frame.shape[:2]
                    if last_size is not None and last_size != (width, height):
                        armed, deadline = False, None
                        frames.clear()
                        segmenter.reset()
                        holistic.reset()
                        note = "Camera size changed; press S to retry"
                    last_size = (width, height)
                    complete = counts[label] >= args.reps
                    recording = deadline is not None and stamp >= deadline
                    clip = None
                    if armed or recording:
                        if recording and not frames:
                            holistic.reset()
                        result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        points, visibility = extract_raw(result)
                        if armed:
                            clip = segmenter.update(stamp, points, visibility, width, height)
                        else:
                            frames.append((stamp, points, visibility))
                            if stamp - frames[0][0] >= args.seconds:
                                clip, frames = frames, []
                                deadline = None
                        for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
                            mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp.solutions.holistic.HAND_CONNECTIONS)
                    if clip is not None:
                        meta = dict(person=args.person, session=args.session, label=label,
                                    width=width, height=height, mediapipe_version=mp.__version__,
                                    capture_mode=SEGMENTER_VERSION if args.auto else "timed",
                                    duration_requested=None if args.auto else args.seconds)
                        try:
                            saved.append(save_clip(args.output, clip, meta))
                            counts[label] += 1
                            note = f"Saved {len(clip)} frames"
                            print(f"{label} {counts[label]}/{args.reps}: {note}", flush=True)
                            complete = counts[label] >= args.reps
                            if complete:
                                armed = False
                                segmenter.reset()
                        except ValueError as error:
                            note = f"Rejected: {error}"
                            print(note, flush=True)

                    preview = cv2.flip(frame, 1)
                    if complete:
                        status = "Target reached. N: next or U: undo"
                    elif armed:
                        status = {"WAIT FOR REST": "Lower hands with wrists in view",
                                  "READY": "Raise hand, sign, then lower all signing hands",
                                  "RECORDING": "Recording gesture"}[segmenter.state]
                        status = segmenter.rejection or status
                        if segmenter.line_y is not None:
                            y = int(segmenter.line_y * height)
                            cv2.line(preview, (0, y), (width, y), (0, 230, 230), 2)
                    elif deadline is not None:
                        status = "Recording timed clip" if recording else f"Get ready: {deadline - stamp:.1f}s"
                    else:
                        status = "Press S to arm auto capture" if args.auto else "Press S for a timed take"
                    for y, line in [(32, f"{label}: {counts[label]}/{args.reps} | {status}"),
                                    (60, "S: start/pause | U: undo this run | N: next | Q: quit"),
                                    (86, note)]:
                        cv2.putText(preview, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 235, 100), 2)
                    cv2.imshow(window, preview)
                    key = window_key(cv2, window)
                    if key == ord("q"):
                        return
                    if key == ord("n"):
                        break
                    if key == ord("s") and not complete:
                        if args.auto:
                            armed = not armed
                            segmenter.reset()
                            holistic.reset()
                        elif deadline is None:
                            deadline = time.perf_counter() + 2
                    if key == ord("u") and saved:
                        undo_clip(saved[-1])
                        saved.pop()
                        counts[label] -= 1
                        note = "Last take moved to .undone"
                        print(f"{label}: {note}", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
