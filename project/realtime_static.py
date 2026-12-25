"""Live ASL alphabet demo. Uses the same feature function as training."""
import argparse
import csv
import json
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def decide(history, classes, confidence=0.75, margin=0.15, min_frames=5):
    if not history:
        return "NO HAND", [], False
    p = np.mean(history, axis=0)
    order = np.argsort(p)[::-1]
    top = [(str(classes[i]), float(p[i])) for i in order[:3]]
    lead = top[0][1] - (top[1][1] if len(top) > 1 else 0.0)
    # Also require majority agreement across individual frames.
    votes = sum(np.argmax(row) == order[0] for row in history)
    accepted = (len(history) >= min_frames and top[0][1] >= confidence
                and lead >= margin and votes >= 0.7 * len(history))
    return (top[0][0] if accepted else "UNCERTAIN"), top, accepted


def static_display_labels(estimator, checkpoint):
    """Resolve a pilot's encoded class IDs using its recorded training vocabulary."""
    labels = np.asarray(estimator.classes_)
    if labels.dtype.kind in "US" or all(isinstance(label, str) for label in labels):
        return labels
    if labels.dtype.kind not in "iu":
        raise ValueError("Static checkpoint has unsupported class IDs")
    # Pilot layout is run/schema/augmentation/model/checkpoint.
    if len(checkpoint.parents) < 4:
        raise ValueError("Numeric static checkpoint requires its pilot config.json")
    manifest = checkpoint.parents[3] / "config.json"
    if not manifest.is_file():
        raise ValueError(f"Numeric static checkpoint requires its pilot class map at {manifest}")
    config = json.loads(manifest.read_text(encoding="utf-8"))
    vocabulary = config.get("classes", [])
    if (config.get("task") != "static" or len(vocabulary) != len(labels)
            or not all(isinstance(label, str) and label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                       and len(label) == 1 for label in vocabulary)
            or len(set(vocabulary)) != len(labels)
            or not np.array_equal(np.sort(labels), np.arange(len(vocabulary)))):
        raise ValueError(f"Static checkpoint class IDs do not match {manifest}")
    return np.asarray(vocabulary)[labels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/static/best_static.joblib"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.75)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--evaluate", action="store_true",
                        help="Collect one independent manual check per letter with SPACE")
    parser.add_argument("--output", type=Path, help="Write evaluated letters to a new CSV file")
    args = parser.parse_args()
    if args.output is not None and (not args.evaluate or args.output.exists()):
        parser.error("--output requires --evaluate and a new file path")
    if not 0 <= args.confidence <= 1 or not 0 <= args.margin <= 1:
        parser.error("confidence and margin must be from 0 to 1")
    import cv2
    import mediapipe as mp
    from prepare_static_dataset import detected_hand_features
    from static_features import load_static_model, project_features

    try:
        model, schema = load_static_model(args.model)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    classes = static_display_labels(model, args.model)
    history = deque(maxlen=7)
    previous_hand = None
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera not available. Close other camera apps or try --camera 1.")
    window = "SignBridge - Static Recognition"
    checks = []
    targets = sorted(str(c) for c in classes) if args.evaluate else []
    try:
        with ExitStack() as output, mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                       min_detection_confidence=0.5,
                                       min_tracking_confidence=0.5) as hands:
            writer = None
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                handle = output.enter_context(args.output.open("x", newline="", encoding="utf-8"))
                writer = csv.writer(handle)
                writer.writerow(("attempt", "expected", "decision", "correct", "candidates", "model", "schema",
                                 "confidence", "margin", "width", "height"))
                handle.flush()
            last = time.perf_counter()
            fps = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Could not read camera frame")
                    break
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                landmarks = result.multi_hand_landmarks or []
                status, top, accepted = "NO HAND", [], False
                hand_label, features = detected_hand_features(result, w, h)
                if features is not None:
                    features = project_features(features, schema)
                    if not features.any():
                        features = None
                if features is not None:
                    if previous_hand != hand_label:
                        history.clear()
                    previous_hand = hand_label
                    history.append(model.predict_proba(features.reshape(1, -1))[0])
                    status, top, accepted = decide(history, classes, args.confidence, args.margin)
                else:
                    history.clear()
                    previous_hand = None
                    if len(landmarks) > 1:
                        status = "SHOW ONE HAND"
                for hand in landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                # Model processes original pixels. Only the displayed preview is mirrored.
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                current = 1 / max(now - last, 1e-6)
                fps = current if fps == 0 else 0.9 * fps + 0.1 * current
                last = now
                cv2.rectangle(frame, (0, 0), (w, min(h, 155 if targets else 125)), (25, 25, 25), -1)
                color = (80, 235, 100) if accepted else (100, 200, 255)
                cv2.putText(frame, f"Sign: {status}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, color, 2, cv2.LINE_AA)
                line = " | ".join(f"{c}: {p:.0%}" for c, p in top)
                cv2.putText(frame, line, (12, 64), cv2.FONT_HERSHEY_SIMPLEX,
                            0.58, (235, 235, 235), 1, cv2.LINE_AA)
                cv2.putText(frame, f"FPS {fps:.1f} | Q or Esc: quit", (12, 94),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1, cv2.LINE_AA)
                if targets:
                    if len(checks) < len(targets):
                        cv2.putText(frame, f"Show {targets[len(checks)]} ({len(checks)+1}/{len(targets)}), then SPACE",
                                    (12, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
                    else:
                        cv2.putText(frame, "Evaluation finished. Press Q.", (12, 125),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xff
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == 32 and len(checks) < len(targets):
                    expected = targets[len(checks)]
                    checks.append((expected, status))
                    if writer is not None:
                        writer.writerow((len(checks), expected, status, expected == status, json.dumps(top),
                                         str(args.model.resolve()), schema, args.confidence, args.margin, w, h))
                        handle.flush()
                    print(f"Expected {expected} | Predicted {status} | {'OK' if expected == status else 'MISS'}", flush=True)
                    history.clear()
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if checks:
        correct = sum(a == b for a, b in checks)
        print(f"Webcam check: {correct}/{len(checks)} correct ({correct/len(checks):.1%})")
        print("Incorrect/rejected:", [(a, b) for a, b in checks if a != b])


if __name__ == "__main__":
    main()
