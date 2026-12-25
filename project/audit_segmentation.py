"""Replay archived V2 clips through the automatic segmenter without fitting thresholds."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from dynamic_features import BASE_SCHEMA, clip_features
from gesture_segmenter import SEGMENTER_VERSION, GestureSegmenter
from prepare_dynamic_dataset import LABELS
from sequence_features import SCHEMA_VERSION, hand_detection_ratio, resample


def replay(points, visibility, times, width, height):
    # Validate the raw contract before feeding original frames at their original timestamps.
    resample(points, visibility, times)
    segmenter = GestureSegmenter()
    counts = Counter(clips=1)
    states, rejections = set(), set()
    for stamp, frame, vis in zip(times, points, visibility):
        event = segmenter.update(stamp, frame, vis, width, height)
        states.add(segmenter.state)
        if segmenter.rejection:
            rejections.add(segmenter.rejection)
        if event is None:
            continue
        counts["emitted_events"] += 1
        if hand_detection_ratio(np.stack([row[1] for row in event])) >= .5:
            try:
                clip_features(event, width, height, BASE_SCHEMA)
            except ValueError:
                counts["preprocessing_rejections"] += 1
            else:
                counts["inference_ready_events"] += 1
    counts["clips_armed"] = int(bool(states & {"READY", "RECORDING"}))
    counts["clips_entered_recording"] = int("RECORDING" in states)
    counts["clips_with_event"] = int(counts["emitted_events"] > 0)
    counts["clips_with_multiple_events"] = int(counts["emitted_events"] > 1)
    counts["clips_with_inference_ready_event"] = int(counts["inference_ready_events"] > 0)
    counts["clips_ended_recording"] = int(segmenter.state == "RECORDING")
    return counts, rejections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    if args.output.exists() or not args.data.is_dir():
        parser.error("Use an existing capture directory and a fresh output file")
    totals = Counter()
    by_label = defaultdict(Counter)
    by_mode, rejections = Counter(), Counter()
    skipped = 0
    for path in sorted(args.data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as clip:
            meta = json.loads(clip["metadata"].item())
            if meta["schema"] != SCHEMA_VERSION:
                raise ValueError(f"Unexpected raw schema in {path.name}")
            label = meta["label"]
            if label not in LABELS:
                skipped += 1
                continue
            counts, reasons = replay(clip["points"], clip["visibility"], clip["times"],
                                     meta["width"], meta["height"])
        totals.update(counts)
        by_label[label].update(counts)
        by_mode[meta.get("capture_mode", "legacy_without_mode")] += 1
        rejections.update(reasons)
    if not totals["clips"]:
        parser.error("No clips from the current dynamic vocabulary")
    payload = {
        "dataset": str(args.data.resolve()), "version": SEGMENTER_VERSION,
        "settings": asdict(GestureSegmenter().settings), "other_labels_skipped": skipped,
        "protocol": "Independent replay of each archived clip. No injected frames or annotated boundaries.",
        "limitation": "Counts describe replay yield on these recorded windows. Live segmentation quality is Not measured yet.",
        "capture_modes": dict(by_mode), "overall": dict(totals), "by_label": dict(by_label),
        "clips_with_rejection_reason": dict(rejections),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2)
    print(json.dumps(payload["overall"], indent=2))


if __name__ == "__main__":
    main()
