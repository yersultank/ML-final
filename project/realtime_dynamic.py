"""Live isolated-gesture testing and experimental sliding-window preview."""
import argparse
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np


def infer_duration(folder, classes):
    """Match a typical captured training clip rather than guessing its duration."""
    durations = []
    for path in sorted(folder.rglob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(data["metadata"].item())
                if meta["label"] not in classes:
                    continue
                t = np.asarray(data["times"], dtype=float).reshape(-1)
                if len(t) >= 4 and np.isfinite(t).all():
                    span = float(t[-1] - t[0])
                    if 0.4 <= span <= 10:
                        durations.append(span)
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return float(np.median(durations)) if durations else None


def extract_landmarks(result):
    """Raw unmirrored pose 33 + anatomical left hand 21 + right hand 21."""
    points = np.full((75, 3), np.nan, dtype=np.float32)
    visibility = np.zeros(75, dtype=np.float32)
    for item, start, count in [
        (result.pose_landmarks, 0, 33),
        (result.left_hand_landmarks, 33, 21),
        (result.right_hand_landmarks, 54, 21),
    ]:
        if item is not None and len(item.landmark) == count:
            for i, p in enumerate(item.landmark):
                points[start+i] = (p.x, p.y, p.z)
                visibility[start+i] = float(p.visibility) if start == 0 else 1.
    return points, visibility


def decide(probs, classes, threshold, margin):
    order = np.argsort(probs)[::-1]
    top = [(str(classes[i]), float(probs[i])) for i in order[:3]]
    lead = top[0][1] - (top[1][1] if len(top) > 1 else 0)
    label = top[0][0] if top[0][1] >= threshold and lead >= margin else "UNCERTAIN"
    return label, top


def predict(buffer, model, classes, width, height, threshold, margin):
    import torch
    from prepare_dynamic_dataset import sequence_features
    try:
        t = np.asarray([x[0] for x in buffer], dtype=np.float64)
        p = np.stack([x[1] for x in buffer])
        v = np.stack([x[2] for x in buffer])
        features = sequence_features(p, t, width, height, v, 30)
    except (ValueError, IndexError) as exc:
        return "BAD RECORDING", [], str(exc)
    # No detected hands is an explicit rejection; do not hallucinate a word.
    if not np.any(features.reshape(30, 49, 4)[:, 7:, 3]):
        return "NO HAND", [], "No usable hand landmarks"
    with torch.inference_mode():
        probs = torch.softmax(model(torch.from_numpy(features[None])), dim=1)[0].numpy()
    label, top = decide(probs, classes, threshold, margin)
    return label, top, ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/dynamic/best_dynamic.pt"))
    parser.add_argument("--data", type=Path, default=Path("data_v2"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--confidence", type=float, default=.65)
    parser.add_argument("--margin", type=float, default=.10)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--live", action="store_true", help="Experimental sliding-window preview")
    args = parser.parse_args()
    if args.evaluate and args.live:
        parser.error("Use either --evaluate or --live, not both")
    if args.reps < 1 or not 0 <= args.confidence <= 1 or not 0 <= args.margin <= 1:
        parser.error("invalid reps, confidence or margin")
    import cv2
    import mediapipe as mp
    import torch
    from train_dynamic import build_model

    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    if checkpoint["frames"] != 30 or checkpoint["input_size"] != 196:
        raise ValueError("Checkpoint is incompatible with current dynamic feature schema")
    if checkpoint.get("feature_schema") != "v2_body_mask_196":
        raise ValueError("Wrong checkpoint feature schema")
    classes = checkpoint["classes"]
    model = build_model(checkpoint["architecture"], 196, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    duration = args.duration if args.duration is not None else infer_duration(args.data, classes)
    if duration is None:
        duration = 2.0
        print("No matching training clips for duration estimation; defaulting to 2.0s.")
    if not 0.4 <= duration <= 10:
        parser.error("--duration must be between 0.4 and 10 seconds")
    print(f"Model: {checkpoint['architecture']} | Capture duration: {duration:.2f}s")
    print("SPACE: begin a clip (after countdown); Q/Esc: quit")
    targets = list(classes) * args.reps if args.evaluate else []
    random.Random(42).shuffle(targets)
    checks = []
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable. Close other webcam apps or use --camera 1.")
    window = "SignBridge - Dynamic Recognition"
    state = "IDLE"
    deadline = 0.
    started = 0.
    buffer = deque()
    prediction, top, detail = "READY", [], ""
    last_inference = 0.
    live_history = deque(maxlen=3)
    last_size = None
    try:
        with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1,
                                            min_detection_confidence=.5,
                                            min_tracking_confidence=.5) as holistic:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Cannot read camera frame")
                    break
                stamp = time.perf_counter()
                h, w = frame.shape[:2]
                if last_size is not None and last_size != (w, h):
                    buffer.clear()
                    live_history.clear()
                    state = "IDLE"
                last_size = (w, h)
                result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                points, vis = extract_landmarks(result)
                if args.live:
                    buffer.append((stamp, points, vis))
                    # Keep one sample before the left edge for better window coverage.
                    while len(buffer) > 2 and buffer[1][0] <= stamp-duration:
                        buffer.popleft()
                    if len(buffer) >= 4 and stamp-buffer[0][0] >= duration*.95 and stamp-last_inference >= .25:
                        label, top, detail = predict(buffer, model, classes, w, h,
                                                     args.confidence, args.margin)
                        live_history.append(label)
                        prediction = label if len(live_history) == 3 and len(set(live_history)) == 1 else "UNCERTAIN"
                        last_inference = stamp
                elif state == "COUNTDOWN" and stamp >= deadline:
                    state = "RECORDING"
                    started = stamp
                    buffer.clear()
                if not args.live and state == "RECORDING":
                    buffer.append((stamp, points, vis))
                    if stamp-started >= duration:
                        prediction, top, detail = predict(buffer, model, classes, w, h,
                                                         args.confidence, args.margin)
                        buffer.clear()
                        state = "IDLE"
                        print("Predicted:", prediction, "|", " ".join(f"{a}={b:.1%}" for a,b in top),
                              ("| "+detail) if detail else "", flush=True)
                        if targets and len(checks) < len(targets):
                            expected = targets[len(checks)]
                            checks.append((expected, prediction))
                            print(f"Expected {expected} | Predicted {prediction} | "
                                  f"{'OK' if expected == prediction else 'MISS'}", flush=True)

                draw = mp.solutions.drawing_utils
                draw.draw_landmarks(frame, result.pose_landmarks, mp.solutions.holistic.POSE_CONNECTIONS)
                draw.draw_landmarks(frame, result.left_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
                draw.draw_landmarks(frame, result.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
                frame = cv2.flip(frame, 1)
                cv2.rectangle(frame, (0,0), (w,min(h,174)), (24,24,24), -1)
                if args.live:
                    title = f"Live preview: {prediction}"
                elif state == "COUNTDOWN":
                    title = f"Get ready: {max(0.,deadline-stamp):.1f}"
                elif state == "RECORDING":
                    title = f"RECORDING: {max(0.,duration-(stamp-started)):.1f}s left"
                else:
                    title = f"Prediction: {prediction}"
                cv2.putText(frame, title, (12,31), cv2.FONT_HERSHEY_SIMPLEX, .72,
                            (80,235,100) if state=="RECORDING" else (235,235,235), 2, cv2.LINE_AA)
                cv2.putText(frame, " | ".join(f"{a}: {b:.0%}" for a,b in top), (12,60),
                            cv2.FONT_HERSHEY_SIMPLEX, .47, (235,235,235), 1, cv2.LINE_AA)
                controls = "Q/Esc: quit" if args.live else "SPACE: record | Q/Esc: quit"
                cv2.putText(frame, controls, (12,85), cv2.FONT_HERSHEY_SIMPLEX, .55,
                            (210,210,210), 1, cv2.LINE_AA)
                if targets:
                    line = (f"Show {targets[len(checks)]} ({len(checks)+1}/{len(targets)})"
                            if len(checks) < len(targets) else "Evaluation finished. Press Q.")
                elif args.live:
                    line = "Experimental window preview - not continuous translation"
                else:
                    line = "Keep both shoulders and hands in view"
                cv2.putText(frame, line, (12,112), cv2.FONT_HERSHEY_SIMPLEX, .5,
                            (180,220,255), 1, cv2.LINE_AA)
                if detail and state == "IDLE":
                    cv2.putText(frame, detail[:85], (12,140), cv2.FONT_HERSHEY_SIMPLEX, .45,
                                (120,190,255), 1, cv2.LINE_AA)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xff
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == 32 and not args.live and state == "IDLE" and (not targets or len(checks) < len(targets)):
                    state = "COUNTDOWN"
                    deadline = time.perf_counter()+1.0
                    prediction, top, detail = "READY", [], ""
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if checks:
        correct = sum(a == b for a,b in checks)
        print(f"Webcam check: {correct}/{len(checks)} correct ({correct/len(checks):.1%})")
        for name in classes:
            rows = [(a,b) for a,b in checks if a == name]
            if rows:
                print(f"{name}: {sum(a==b for a,b in rows)}/{len(rows)}")
        print("Incorrect/rejected:", [(a,b) for a,b in checks if a!=b])


if __name__ == "__main__":
    main()
