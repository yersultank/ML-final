"""Audit the original CSV or new sequence files without loading pickle models."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from sequence_features import N_POINTS, resample


def audit_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("Empty CSV")
    print("Rows:", len(rows))
    print("Participants:", Counter(r["person"] for r in rows))
    print("Classes:", Counter(r["label"] for r in rows))
    print("Features:", sum(c.startswith("f") and c[1:].isdigit() for c in reader.fieldnames))
    print("Exact duplicate rows:", len(rows) - len({tuple(r.items()) for r in rows}))
    if len({r["person"] for r in rows}) < 2:
        print("WARNING: unseen-person generalization cannot be measured on this dataset.")


def audit_sequences(root):
    counts = Counter()
    sessions = defaultdict(set)
    by_person = defaultdict(set)
    bad = []
    ids = set()
    for path in sorted(root.glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as f:
                m = json.loads(str(f["metadata"].item()))
                if m["schema"] != 1 or m["clip_id"] in ids:
                    raise ValueError("Repeated clip ID or unsupported schema")
                if m["width"] <= 0 or m["height"] <= 0:
                    raise ValueError("Invalid image size")
                points, visibility, times = f["points"], f["visibility"], f["times"]
                resample(points, visibility, times)
                if len(points) < 10 or points.shape[1:] != (N_POINTS, 3):
                    raise ValueError("Too few frames or wrong shape")
                hands = np.isfinite(points[:,33:54]).all(axis=(1,2)) | np.isfinite(points[:,54:75]).all(axis=(1,2))
                if m["label"] != "UNKNOWN" and hands.mean() < .5:
                    raise ValueError("Too few usable hand frames")
                ids.add(m["clip_id"])
                counts[m["person"], m["label"]] += 1
                sessions[m["person"]].add(m["session"])
                by_person[m["person"]].add(m["label"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            bad.append((path.name, str(e)))
    print("Valid clips:", sum(counts.values()), "| Invalid:", len(bad))
    print("Per participant and label:")
    for k, n in sorted(counts.items()):
        print(*k, n)
    all_labels = set().union(*by_person.values()) if by_person else set()
    for person, labels in sorted(by_person.items()):
        print(person, "sessions:", len(sessions[person]), "missing classes:", sorted(all_labels-labels))
    for file, reason in bad:
        print("INVALID", file, reason)
    if len(by_person) < 4:
        print("WARNING: preferably reserve an additional unseen participant for final testing.")
    if not counts or bad:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    a = p.parse_args()
    if a.path.is_file() and a.path.suffix == ".csv":
        audit_csv(a.path)
    elif a.path.is_dir():
        audit_sequences(a.path)
    else:
        p.error("Provide a CSV or folder of sequence files")
