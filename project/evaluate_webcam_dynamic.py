"""Compare trusted dynamic checkpoints on the very same prompted webcam windows."""
import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from collect_sequences import window_key
from dynamic_model import load_dynamic_model
from gesture_segmenter import SEGMENTER_VERSION, GestureSegmenter
from realtime_dynamic import predict, predict_auto
from sequence_features import extract_raw

IDLE = "IDLE_NO_HAND"
UNKNOWN = "UNKNOWN"
REJECTED = {"NO HAND", "BAD RECORDING", "UNCERTAIN", UNKNOWN}
NEGATIVES = ("Touch your chin", "Adjust your hair", "Raise and lower a relaxed hand")
ATTEMPT_FIELDS = ("attempt", "model", "target", "instruction", "segments", "decisions", "accepted_words",
                  "outcome", "width", "height", "window_seconds")
EVENT_FIELDS = ("attempt", "model", "target", "event", "start_s", "end_s", "decision", "candidates", "detail")


def plan_trials(classes, reps, unknown_reps, idle_reps, seed):
    trials = [(label, f"Sign {label}") for label in sorted(set(classes) - {UNKNOWN}) for _ in range(reps)]
    trials.extend((UNKNOWN, NEGATIVES[i % len(NEGATIVES)]) for i in range(unknown_reps))
    trials.extend((IDLE, "Keep both hands outside the frame") for _ in range(idle_reps))
    random.Random(seed).shuffle(trials)
    return trials


def outcome(target, decisions):
    accepted = [decision for decision in decisions if decision not in REJECTED]
    if target in (UNKNOWN, IDLE):
        result = "false_accept" if accepted else "rejected_negative"
    elif not decisions:
        result = "missed_segment"
    elif not accepted:
        result = "rejected_known"
    elif accepted == [target]:
        result = "correct"
    else:
        result = "wrong_or_extra_word"
    return result, accepted


def summarize(rows):
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    report = {}
    for model, attempts in by_model.items():
        groups = {
            "known": [r for r in attempts if r["target"] not in (UNKNOWN, IDLE)],
            "unknown_motion": [r for r in attempts if r["target"] == UNKNOWN],
            "idle_no_hand": [r for r in attempts if r["target"] == IDLE],
        }
        report[model] = {}
        for group, items in groups.items():
            outcomes = Counter(item["outcome"] for item in items)
            metrics = {
                "attempts": len(items),
                "outcomes": dict(outcomes),
                "no_event_windows": sum(item["segments"] == 0 for item in items),
                "multiple_event_windows": sum(item["segments"] > 1 for item in items),
                "event_decisions": dict(Counter(label for item in items for label in item["decisions"])),
                "accepted_word_count": sum(len(item["accepted_words"]) for item in items),
            }
            if group == "known":
                metrics["correct_word_rate"] = outcomes["correct"] / len(items) if items else None
                metrics["word_coverage"] = sum(bool(item["accepted_words"]) for item in items) / len(items) if items else None
            else:
                metrics["false_accept_rate"] = outcomes["false_accept"] / len(items) if items else None
            report[model][group] = metrics
    return report


def capture_window(cv2, camera, holistic, window, segmenter, target, instruction, index, total, seconds):
    deadline = start = None
    frames, events = [], []
    size = None
    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Camera read failed. Results for completed windows were saved.")
        stamp = time.perf_counter()
        height, width = frame.shape[:2]
        if deadline is not None and stamp >= deadline:
            if start is None:
                start, size = stamp, (width, height)
            if size != (width, height):
                raise RuntimeError("Camera resolution changed during capture. Start a new run.")
            result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            points, visibility = extract_raw(result)
            sample = (stamp, points, visibility)
            if segmenter is None:
                frames.append(sample)
            else:
                event = segmenter.update(*sample, width, height)
                if event is not None:
                    events.append(event)
            if stamp - start >= seconds:
                return [frames] if segmenter is None else events, start, width, height, stamp - start

        preview = cv2.flip(frame, 1)
        if start is not None and segmenter is not None and segmenter.line_y is not None:
            y = int(segmenter.line_y * height)
            cv2.line(preview, (0, y), (width, y), (0, 230, 230), 2)
        status = "SPACE: start | Q/Esc: quit"
        if start is not None:
            phase = "RECORDING" if segmenter is None else segmenter.state
            status = f"{phase} | {max(0., seconds - (stamp - start)):.1f}s left"
        elif deadline is not None:
            status = f"Get ready: {deadline - stamp:.1f}s"
        cv2.rectangle(preview, (0, 0), (width, min(height, 100)), (24, 24, 24), -1)
        for y, text in [(25, f"{index}/{total} | {target}"), (53, instruction), (82, status)]:
            cv2.putText(preview, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1)
        cv2.imshow(window, preview)
        key = window_key(cv2, window)
        if key == ord("q"):
            return None
        if key == 32 and deadline is None:
            holistic.reset()
            deadline = time.perf_counter() + 1.


def score_window(args, models, captured, index, target, instruction):
    events, start, width, height, elapsed = captured
    classify = predict_auto if args.mode == "auto" else predict
    attempts, details = [], []
    for name, model in models.items():
        decisions = []
        for number, frames in enumerate(events, 1):
            label, candidates, detail = classify(frames, model, width, height, args.confidence, args.margin)
            decisions.append(label)
            details.append(dict(attempt=index, model=name, target=target, event=number,
                                start_s=frames[0][0] - start, end_s=frames[-1][0] - start,
                                decision=label, candidates=json.dumps(candidates), detail=detail))
        result, accepted = outcome(target, decisions)
        attempts.append(dict(attempt=index, model=name, target=target, instruction=instruction,
                             segments=len(events), decisions=decisions, accepted_words=accepted,
                             outcome=result, width=width, height=height, window_seconds=elapsed))
    return attempts, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=2, action="append", required=True, metavar=("NAME", "FILE"))
    parser.add_argument("--research-vocabulary", action="store_true",
                        help="Allow checkpoints explicitly marked for local research")
    parser.add_argument("--labels", nargs="+", help="Prompt only these known model labels")
    parser.add_argument("--mode", choices=("timed", "auto"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh results directory")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--duration", type=float, required=True, help="Seconds per prompted window")
    parser.add_argument("--reps", type=int, default=3, help="Attempts per known class")
    parser.add_argument("--unknown-reps", type=int, default=3)
    parser.add_argument("--idle-reps", type=int, default=3)
    parser.add_argument("--confidence", type=float, default=.65)
    parser.add_argument("--margin", type=float, default=.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.4 <= args.duration <= 10 or not 0 <= args.confidence <= 1 or not 0 <= args.margin <= 1:
        parser.error("Require a 0.4 to 10 second window and score thresholds in [0, 1]")
    if min(args.reps, args.unknown_reps, args.idle_reps) < 0 or not any(
            (args.reps, args.unknown_reps, args.idle_reps)):
        parser.error("Use nonnegative repetition counts and at least one attempt")
    if args.output.exists() or len({name for name, _ in args.model}) != len(args.model):
        parser.error("Use a fresh output directory and unique model names")
    try:
        models = {name: load_dynamic_model(Path(path), allow_research=args.research_vocabulary)
                  for name, path in args.model}
    except FileNotFoundError as error:
        parser.error(str(error))
    classes = set(next(iter(models.values())).classes)
    if any(set(model.classes) != classes for model in models.values()):
        parser.error("All compared checkpoints must have the same class vocabulary")
    prompted = set(args.labels) if args.labels else classes - {UNKNOWN}
    if not prompted <= classes - {UNKNOWN}:
        parser.error("--labels must be recognized vocabulary classes. Use --unknown-reps for UNKNOWN prompts.")
    trials = plan_trials(prompted, args.reps, args.unknown_reps, args.idle_reps, args.seed)
    if not trials:
        parser.error("The prompt plan is empty")

    import cv2
    import mediapipe as mp

    camera = cv2.VideoCapture(args.camera)
    window = "SignBridge - paired dynamic webcam evaluation"
    rows = []
    try:
        if not camera.isOpened():
            raise SystemExit("Camera unavailable. Close other webcam apps or use --camera 1.")
        args.output.mkdir(parents=True, exist_ok=False)
        config = dict(mode=args.mode, duration=args.duration, camera=args.camera, seed=args.seed,
                      confidence=args.confidence, margin=args.margin, prompts=trials,
                      research_vocabulary=args.research_vocabulary,
                      detector=dict(mediapipe=mp.__version__, model_complexity=1, confidence=.5),
                      models={name: dict(path=str(Path(path).resolve()), schema=models[name].schema,
                                         architecture=models[name].architecture, classes=models[name].classes)
                              for name, path in args.model})
        if args.mode == "auto":
            config["segmenter"] = dict(version=SEGMENTER_VERSION, settings=asdict(GestureSegmenter().settings))
        (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        with (args.output / "attempts.csv").open("x", newline="", encoding="utf-8") as attempt_file, \
                (args.output / "events.csv").open("x", newline="", encoding="utf-8") as event_file, \
                mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=.5,
                                               min_tracking_confidence=.5) as holistic:
            attempts, events = csv.DictWriter(attempt_file, ATTEMPT_FIELDS), csv.DictWriter(event_file, EVENT_FIELDS)
            attempts.writeheader()
            events.writeheader()
            try:
                for index, (target, instruction) in enumerate(trials, 1):
                    segmenter = GestureSegmenter() if args.mode == "auto" else None
                    captured = capture_window(cv2, camera, holistic, window, segmenter, target, instruction,
                                              index, len(trials), args.duration)
                    if captured is None:
                        break
                    scored, details = score_window(args, models, captured, index, target, instruction)
                    for row in scored:
                        attempts.writerow({**row, "decisions": json.dumps(row["decisions"]),
                                           "accepted_words": json.dumps(row["accepted_words"])})
                    events.writerows(details)
                    attempt_file.flush()
                    event_file.flush()
                    rows.extend(scored)
                    print(f"{index}/{len(trials)} {target} | " + " | ".join(
                        f"{r['model']}: {', '.join(r['decisions']) or 'NO SEGMENT'}" for r in scored), flush=True)
            finally:
                summary = dict(planned_windows=len(trials), completed_windows=len(rows) // len(models),
                               models=summarize(rows))
                (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"Saved {summary['completed_windows']}/{len(trials)} windows to {args.output}", flush=True)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
