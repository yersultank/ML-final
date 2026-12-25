"""Extract normalized hand landmarks from an ASL alphabet image dataset.

Run with --help for options. Import hand_features in the realtime classifier
so training and inference use exactly the same feature representation.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np

LETTERS = tuple(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in "JZ")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STATIC_FIELDS = ["label", "source", "person", "session", "group_id", "path"] + [
    f"f{i}" for i in range(63)
]


def hand_features(points, width, height, is_left):
    """Return 63 wrist-centred, scale-normalized coordinates."""
    p = np.asarray(points, dtype=np.float32).copy()
    if p.shape != (21, 3) or not np.isfinite(p).all():
        return None
    if width <= 0 or height <= 0:
        return None
    p[:, 1] *= height / width
    p -= p[0].copy()
    if is_left:
        p[:, 0] *= -1
    scale = float(np.max(np.linalg.norm(p, axis=1)))
    if scale < 1e-6:
        return None
    return (p / scale).reshape(-1)


def detected_hand_features(result, width, height):
    """Apply the baseline convention to exactly one hand from original pixels."""
    hands = result.multi_hand_landmarks or []
    handedness = result.multi_handedness or []
    if len(hands) != 1 or len(handedness) != 1 or not handedness[0].classification:
        return None, None
    label = handedness[0].classification[0].label
    if label not in {"Left", "Right"}:
        return None, None
    points = [(p.x, p.y, p.z) for p in hands[0].landmark]
    # MediaPipe labels assume mirrored input. The three entry points use original pixels.
    return label, hand_features(points, width, height, is_left=label == "Right")


def find_dataset(root, classes):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset folder not found: {root}")
    candidates = []
    for folder in [root, *root.rglob("*")]:
        if folder.is_dir() and all((folder / c).is_dir() for c in classes):
            candidates.append(folder)
    if not candidates:
        raise ValueError(f"No folder containing all requested class folders under {root}")
    if len(candidates) > 1:
        raise ValueError("Several datasets found. Specify the exact folder:\n" +
                         "\n".join(str(p) for p in candidates))
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("prepared/static_landmarks.csv"))
    parser.add_argument("--classes", nargs="+", choices=LETTERS, default=list(LETTERS))
    parser.add_argument("--limit", type=int, default=300,
                        help="Maximum images per class; 0 means all images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if len(set(args.classes)) != len(args.classes):
        parser.error("Duplicate classes")
    try:
        dataset = find_dataset(args.dataset, args.classes)
    except ValueError as error:
        parser.error(str(error))
    import cv2
    import mediapipe as mp

    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    counts = []
    total = 0
    print(f"Dataset: {dataset}", flush=True)
    try:
        with tmp.open("w", newline="", encoding="utf-8") as out, \
                mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                         min_detection_confidence=0.5) as hands:
            writer = csv.writer(out)
            writer.writerow(STATIC_FIELDS)
            for label in args.classes:
                files = sorted(p for p in (dataset / label).rglob("*")
                               if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
                if args.limit and len(files) > args.limit:
                    files = rng.sample(files, args.limit)
                valid = 0
                unreadable = 0
                for i, path in enumerate(files, 1):
                    try:
                        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    except (OSError, ValueError, cv2.error):
                        image = None
                    if image is None:
                        unreadable += 1
                    else:
                        result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                        _, features = detected_hand_features(result, image.shape[1], image.shape[0])
                        if features is not None:
                            rel = path.relative_to(dataset).as_posix()
                            writer.writerow([label, "asl_alphabet", "", "", rel, rel, *features])
                            valid += 1
                    if i % 100 == 0:
                        print(f"{label}: processed {i}/{len(files)}", flush=True)
                total += valid
                counts.append((label, valid, len(files)))
                print(f"{label}: {valid}/{len(files)} valid; "
                      f"{len(files)-valid-unreadable} no usable landmarks; "
                      f"{unreadable} unreadable", flush=True)
        if total == 0:
            raise RuntimeError("No usable hand landmarks. Check images and dataset.")
        tmp.replace(args.output)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    attempted = sum(n for _, _, n in counts)
    print(f"TOTAL: {total}/{attempted} valid ({100*total/attempted:.1f}%)")
    print(f"Saved: {args.output.resolve()}")
    for label, valid, n in counts:
        if not n or valid / n < 0.7:
            print(f"WARNING: low landmark yield for {label}: {valid}/{n}")
    if any(valid == 0 for _, valid, _ in counts):
        print("WARNING: some requested classes have no usable samples.")


if __name__ == "__main__":
    main()
