"""Live isolated-gesture testing with timed, automatic and windowed capture."""
import argparse
import json
import os
import random
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np

from dynamic_features import BASE_SCHEMA, FIRST_HAND, base_landmarks, clip_features, extend_features
from dynamic_model import load_dynamic_model
from gesture_segmenter import GestureSegmenter
from sequence_features import LEFT, RIGHT, clip_arrays, extract_raw, hand_detection_ratio


def speak_label(label):
    command = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Speech; "
        "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "try { "
        "try { "
        "$english = $voice.GetInstalledVoices() | Where-Object { "
        "$_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en' } | Select-Object -First 1; "
        "if ($english) { $voice.SelectVoice($english.VoiceInfo.Name) }; "
        "} catch { }; "
        "$voice.Speak($env:SIGNBRIDGE_SPOKEN_LABEL) "
        "} finally { $voice.Dispose() }"
    )
    return subprocess.Popen(
        ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
        env={**os.environ, 'SIGNBRIDGE_SPOKEN_LABEL': label.replace('_', ' ').lower()},
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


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


def decide(probs, classes, threshold, margin):
    order = np.argsort(probs)[::-1]
    top = [(str(classes[i]), float(probs[i])) for i in order[:3]]
    lead = top[0][1] - (top[1][1] if len(top) > 1 else 0)
    label = top[0][0] if top[0][1] >= threshold and lead >= margin else "UNCERTAIN"
    return label, top


def predict(buffer, model, width, height, threshold, margin):
    try:
        base = clip_features(buffer, width, height, BASE_SCHEMA)
        features = extend_features(base, model.schema)
    except (ValueError, IndexError) as exc:
        return "BAD RECORDING", [], str(exc)
    # No detected hands is an explicit rejection; do not hallucinate a word.
    if not np.any(base_landmarks(base)[:, FIRST_HAND:, 3]):
        return "NO HAND", [], "No usable hand landmarks"
    probs = model.probabilities(features[None])[0]
    label, top = decide(probs, model.classes, threshold, margin)
    return label, top, ""


def predict_auto(buffer, model, width, height, threshold, margin):
    if hand_detection_ratio(clip_arrays(buffer)[0]) < .5:
        return "BAD RECORDING", [], "Too few visible hand frames"
    return predict(buffer, model, width, height, threshold, margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/dynamic/best_dynamic.pt"))
    parser.add_argument("--research-vocabulary", action="store_true",
                        help="Allow an explicitly marked research checkpoint for local preview")
    parser.add_argument("--data", type=Path, default=Path("data_v2"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--confidence", type=float, default=.65)
    parser.add_argument("--margin", type=float, default=.10)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--speak", action="store_true", help="Speak one stable word per gesture in Windows live preview")
    parser.add_argument("--reps", type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Experimental sliding-window preview")
    modes.add_argument("--auto", action="store_true", help="Experimental automatic gesture boundaries")
    args = parser.parse_args()
    if args.speak and (not args.live or os.name != 'nt'):
        parser.error("--speak requires --live on Windows")
    if args.evaluate and (args.live or args.auto):
        parser.error("--evaluate uses timed capture")
    if args.auto and args.duration is not None:
        parser.error("--duration applies to timed capture or window preview")
    if args.reps < 1 or not 0 <= args.confidence <= 1 or not 0 <= args.margin <= 1:
        parser.error("invalid reps, confidence or margin")
    import cv2
    import mediapipe as mp
    try:
        model = load_dynamic_model(args.model, allow_research=args.research_vocabulary)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    classes = model.classes
    duration = args.duration
    if not args.auto:
        if duration is None:
            duration = infer_duration(args.data, classes)
        if duration is None:
            duration = 2.0
            print("No matching training clips for duration estimation; defaulting to 2.0s.")
        if not 0.4 <= duration <= 10:
            parser.error("--duration must be between 0.4 and 10 seconds")
    print(f"Model: {model.architecture} | Features: {model.schema}")
    if args.speak:
        print("Live vocabulary:", ', '.join(label for label in classes if label != 'UNKNOWN'))
        print("Sign one word, then move both hands out of frame to rearm. Q/Esc: quit.")
    if args.research_vocabulary:
        print("Local research preview. Vocabulary and thresholds are experimental.")
    if args.auto:
        print("Experimental auto segmentation. Lower hands, raise to sign, then lower them again.")
    elif not args.live:
        print(f"SPACE: begin a {duration:.2f}s clip after countdown; Q/Esc: quit")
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
    segmenter = GestureSegmenter()
    prediction, top, detail = "READY", [], ""
    last_inference = 0.
    live_history = deque(maxlen=3)
    last_size = None
    announced = False
    no_hands_since = None
    speaker = None
    voice_enabled = args.speak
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
                    segmenter.reset()
                    state = "IDLE"
                    announced = False
                    no_hands_since = None
                last_size = (w, h)
                result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                points, vis = extract_raw(result)
                if args.auto:
                    previous = segmenter.state
                    clip = segmenter.update(stamp, points, vis, w, h)
                    if previous != segmenter.state and segmenter.state == "RECORDING":
                        prediction, top, detail = "RECORDING", [], ""
                    if clip is not None:
                        prediction, top, detail = predict_auto(clip, model, w, h, args.confidence, args.margin)
                        print("Predicted:", prediction, "|", " ".join(f"{a}={b:.1%}" for a, b in top),
                              detail, flush=True)
                    elif segmenter.rejection:
                        prediction, top, detail = "RETRY", [], ""
                elif args.live:
                    if speaker is not None and (exit_code := speaker.poll()) is not None:
                        speaker = None
                        if exit_code:
                            voice_enabled = False
                            print("Windows speech is unavailable. The live preview will continue.", flush=True)
                    hands_visible = np.isfinite(points[LEFT]).all() or np.isfinite(points[RIGHT]).all()
                    if args.speak and not hands_visible:
                        if no_hands_since is None:
                            no_hands_since = stamp
                        if stamp - no_hands_since >= .5:
                            buffer.clear()
                            live_history.clear()
                            announced = False
                            prediction, top, detail = "READY", [], ""
                    else:
                        no_hands_since = None
                    can_sample = not args.speak or (hands_visible and not announced)
                    if can_sample:
                        buffer.append((stamp, points, vis))
                    # Keep one sample before the left edge for better window coverage.
                    while len(buffer) > 2 and buffer[1][0] <= stamp-duration:
                        buffer.popleft()
                    if can_sample and (
                        len(buffer) >= 4 and stamp-buffer[0][0] >= duration*.95 and stamp-last_inference >= .25
                    ):
                        classify = predict_auto if args.speak else predict
                        label, top, detail = classify(buffer, model, w, h, args.confidence, args.margin)
                        live_history.append(label)
                        prediction = label if len(live_history) == 3 and len(set(live_history)) == 1 else "UNCERTAIN"
                        last_inference = stamp
                        if args.speak and prediction != 'UNKNOWN' and prediction in classes:
                            announced = True
                            print(f"Live word: {prediction}", flush=True)
                            if voice_enabled and speaker is None:
                                try:
                                    speaker = speak_label(prediction)
                                except OSError:
                                    voice_enabled = False
                                    print("Windows speech is unavailable. The live preview will continue.", flush=True)
                elif state == "COUNTDOWN" and stamp >= deadline:
                    state = "RECORDING"
                    started = stamp
                    buffer.clear()
                if not (args.live or args.auto) and state == "RECORDING":
                    buffer.append((stamp, points, vis))
                    if stamp-started >= duration:
                        prediction, top, detail = predict(buffer, model, w, h,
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
                if args.auto:
                    title = f"Auto preview: {prediction}"
                    if segmenter.line_y is not None:
                        line_y = int(segmenter.line_y * h)
                        cv2.line(frame, (0, line_y), (w, line_y), (0, 230, 230), 2)
                elif args.live:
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
                controls = "Q/Esc: quit" if args.live or args.auto else "SPACE: record | Q/Esc: quit"
                cv2.putText(frame, controls, (12,85), cv2.FONT_HERSHEY_SIMPLEX, .55,
                            (210,210,210), 1, cv2.LINE_AA)
                if targets:
                    line = (f"Show {targets[len(checks)]} ({len(checks)+1}/{len(targets)})"
                            if len(checks) < len(targets) else "Evaluation finished. Press Q.")
                elif args.auto:
                    line = segmenter.rejection or f"Experimental segmentation | {segmenter.state}"
                elif args.live:
                    if args.speak:
                        line = "Hands out of frame for next word" if announced else "Experimental: show one word"
                    else:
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
                if key == 32 and not (args.live or args.auto) and state == "IDLE" and (not targets or len(checks) < len(targets)):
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
        if speaker is not None and speaker.poll() is None:
            speaker.terminate()
            speaker.wait()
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
