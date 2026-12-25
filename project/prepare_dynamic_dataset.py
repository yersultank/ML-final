"""Turn V2 captured ASL clips into masked, fixed-length sequences."""
import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

LABELS = ("HELLO", "THANK_YOU", "PLEASE", "SORRY", "YES", "NO",
          "HELP", "GOODBYE", "UNKNOWN")
EXCLUDED_LABELS = frozenset({"DOG", "SEE_YOU_LATER"})
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]
POINT_IDS = POSE_IDS + list(range(33, 75))
FEATURE_COUNT = len(POINT_IDS) * 4  # x, y, z, presence


def sequence_features(points, times, width, height, visibility=None, frames=30):
    points = np.asarray(points, dtype=np.float64).copy()
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if points.shape != (len(times), 75, 3) or len(times) < 4:
        raise ValueError("expected at least four frames shaped (T,75,3)")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite and increasing")
    if width <= 0 or height <= 0:
        raise ValueError("invalid image dimensions")
    points[:, :, 1] *= height / width
    valid = np.isfinite(points).all(axis=2) & (np.abs(points).sum(axis=2) > 0)
    if visibility is not None:
        vis = np.asarray(visibility)
        if vis.shape in ((len(times), 75), (len(times), 33)):
            valid[:, :33] &= np.isfinite(vis[:, :33]) & (vis[:, :33] >= 0.3)
    # Reject incomplete hand detections instead of silently training on bad points.
    for begin in (33, 54):
        complete = valid[:, begin:begin+21].all(axis=1)
        valid[:, begin:begin+21] = complete[:, None]

    shoulder_ok = valid[:, 11] & valid[:, 12]
    shoulder_width = np.linalg.norm(points[:, 11, :2] - points[:, 12, :2], axis=1)
    shoulder_ok &= np.isfinite(shoulder_width) & (shoulder_width > 0.015)
    if shoulder_ok.sum() < 3:
        raise ValueError("not enough visible shoulders")
    scale = float(np.median(shoulder_width[shoulder_ok]))
    center = (points[:, 11] + points[:, 12]) / 2
    center = np.stack([np.interp(times, times[shoulder_ok], center[shoulder_ok, j])
                       for j in range(3)], axis=1)
    normalized = (points - center[:, None, :]) / scale
    # Hand z origins differ from pose z; use wrist-relative hand depth.
    for begin in (33, 54):
        normalized[:, begin:begin+21, 2] = (
            points[:, begin:begin+21, 2] - points[:, begin:begin+1, 2]) / scale
    normalized = normalized[:, POINT_IDS]
    valid = valid[:, POINT_IDS]
    normalized[~valid] = 0
    grid = np.linspace(times[0], times[-1], frames)
    # Interpolate only between adjacent observed frames. Preserve missingness.
    right = np.searchsorted(times, grid, side="left").clip(0, len(times)-1)
    left = np.maximum(0, right-1)
    exact = np.isclose(times[right], grid, rtol=0, atol=1e-8)
    left[exact] = right[exact]
    good = valid[left] & valid[right]
    dt = times[right] - times[left]
    alpha = np.divide(grid-times[left], dt, out=np.zeros_like(grid), where=dt>0)
    result = normalized[left] * (1-alpha[:, None, None]) + normalized[right] * alpha[:, None, None]
    result[~good] = 0
    result = np.concatenate([result, good[:, :, None].astype(float)], axis=2)
    return result.reshape(frames, -1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", default=[Path("data_v2")])
    parser.add_argument("--output", type=Path, default=Path("prepared/dynamic_sequences.npz"))
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--classes", nargs="+", default=list(LABELS))
    parser.add_argument("--person-alias", nargs=2, action="append", default=[], metavar=("OLD", "CANONICAL"),
                        help="Map participant IDs in the output only. Repeat for multiple IDs.")
    args = parser.parse_args()
    if args.frames < 4:
        parser.error("--frames must be at least 4")
    if EXCLUDED_LABELS & set(args.classes):
        parser.error("DOG and SEE_YOU_LATER are retired classes")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must name a new .npz file")
    aliases = dict(args.person_alias)
    if len(aliases) != len(args.person_alias) or set(aliases) & set(aliases.values()):
        parser.error("Participant aliases must be unique, direct mappings to canonical IDs")
    if any(not value.strip() for pair in args.person_alias for value in pair):
        parser.error("Participant aliases must be nonempty")
    for root in args.data:
        if not root.is_dir():
            parser.error(f"Capture directory not found: {root}")
    X, y, people, sessions, clips = [], [], [], [], []
    source_people = []
    ignored, rejected = 0, 0
    paths = {path.resolve() for root in args.data for path in root.rglob("*.npz")}
    for path in sorted(paths):
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(data["metadata"].item())
                label = str(meta["label"])
                if label not in args.classes:
                    ignored += 1
                    continue
                person, session = str(meta["person"]), str(meta["session"])
                clip = str(meta.get("clip_id", path.stem))
                f = sequence_features(data["points"], data["times"],
                                      float(meta["width"]), float(meta["height"]),
                                      data["visibility"] if "visibility" in data else None, args.frames)
                # A known sign must contain at least some visible hand frames.
                hand_masks = f.reshape(args.frames, -1, 4)[:, len(POSE_IDS):, 3]
                if label != "UNKNOWN" and not np.any(hand_masks):
                    raise ValueError("no visible hand in resampled sequence")
                if not np.isfinite(f).all():
                    raise ValueError("nonfinite features")
                X.append(f)
                y.append(label)
                source_people.append(person)
                people.append(aliases.get(person, person))
                sessions.append(session)
                clips.append(clip)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as e:
            rejected += 1
            print(f"SKIP {path.name}: {e}")
    if not X:
        raise RuntimeError("No usable dynamic clips. Check directory and messages above.")
    if set(aliases) - set(source_people):
        parser.error("Participant alias not found in usable clips")
    if len(set(clips)) != len(clips):
        parser.error("Duplicate clip IDs in the input")
    provenance = {}
    if aliases:
        provenance = {"source_people": np.array(source_people), "person_aliases": json.dumps(aliases)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        try:
            np.savez_compressed(output, X=np.stack(X), y=np.array(y), people=np.array(people),
                                sessions=np.array(sessions), clips=np.array(clips), **provenance)
        except BaseException:
            output.close()
            args.output.unlink()
            raise
    print(f"X shape: {np.asarray(X).shape}")
    print(f"Used: {len(y)} | Ignored other labels: {ignored} | Rejected: {rejected}")
    for c, n in sorted(Counter(y).items()):
        print(f"{c}: {n}")
    print(f"Participants: {sorted(set(people))}")
    print(f"Sessions: {sorted(set(zip(people, sessions)))}")
    if len(set(people)) < 2:
        print("WARNING: one participant only; no signer-independent evaluation possible.")
    for c in args.classes:
        if c not in y:
            print(f"WARNING: missing class {c}")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
