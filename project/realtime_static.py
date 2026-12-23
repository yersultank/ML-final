"""Live ASL alphabet demo. Uses the same feature function as training."""
import argparse
import time
from collections import deque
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/static/best_static.joblib"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.75)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--evaluate", action="store_true",
                        help="Collect one independent manual check per letter with SPACE")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.margin <= 1:
        parser.error("confidence and margin must be from 0 to 1")
    import cv2
    import mediapipe as mp
    import joblib
    from prepare_static_dataset import hand_features

    model = joblib.load(args.model)
    classes = model.classes_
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
        with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                       min_detection_confidence=0.5,
                                       min_tracking_confidence=0.5) as hands:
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
                handedness = result.multi_handedness or []
                status, top, accepted = "NO HAND", [], False
                if len(landmarks) == 1 and len(handedness) == 1:
                    hand_label = handedness[0].classification[0].label
                    if previous_hand != hand_label:
                        history.clear()
                    previous_hand = hand_label
                    points = [(p.x, p.y, p.z) for p in landmarks[0].landmark]
                    features = hand_features(points, w, h, hand_label == "Right")
                    if features is not None:
                        history.append(model.predict_proba(features.reshape(1, -1))[0])
                        status, top, accepted = decide(history, classes, args.confidence, args.margin)
                    else:
                        history.clear()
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
