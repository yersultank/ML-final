"""Collect one baseline-format static hand row per prompted webcam repetition."""
import argparse
import csv
import time
import uuid
from pathlib import Path

from collect_sequences import validate_identifiers, window_key
from prepare_static_dataset import LETTERS, STATIC_FIELDS, detected_hand_features


def write_sample(writer, label, person, session, features):
    writer.writerow([label, "webcam", person, session, uuid.uuid4().hex, "", *features])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--classes", nargs="+", choices=LETTERS, default=LETTERS)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="New CSV file; must not exist")
    args = parser.parse_args()
    validate_identifiers(parser, args)
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error("--output must be a new .csv file")
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open camera")
    window = "SignBridge - 63-feature static collection"
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as out, \
                mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=.5,
                                         min_tracking_confidence=.5) as hands:
            writer = csv.writer(out)
            writer.writerow(STATIC_FIELDS)
            out.flush()
            for label in args.classes:
                recorded, deadline = 0, None
                note = "Relax your hand between repetitions"
                while recorded < args.reps:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Camera read failed")
                    height, width = frame.shape[:2]
                    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    _, features = detected_hand_features(result, width, height)
                    for hand in result.multi_hand_landmarks or []:
                        mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                    stamp = time.monotonic()
                    if deadline is not None and stamp >= deadline:
                        deadline = None
                        if features is None:
                            note = "Retry with one fully visible hand"
                        else:
                            write_sample(writer, label, args.person, args.session, features)
                            out.flush()
                            recorded += 1
                            note = "Saved. Relax your hand before the next take."
                            print(f"Saved {label} {recorded}/{args.reps}", flush=True)
                    preview = cv2.flip(frame, 1)
                    status = note if deadline is None else f"Hold the sign: {deadline - stamp:.1f}s"
                    for y, line in [(35, f"{label}: {recorded}/{args.reps} | {status}"),
                                    (66, "S: capture after countdown | N: next | Q: quit")]:
                        cv2.putText(preview, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (80, 235, 100), 2)
                    cv2.imshow(window, preview)
                    key = window_key(cv2, window)
                    if key == ord("q"):
                        return
                    if key == ord("n"):
                        break
                    if key == ord("s") and deadline is None:
                        deadline = time.monotonic() + 2
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
