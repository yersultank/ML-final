"""Score a frozen static checkpoint on an external webcam feature CSV."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_static_dataset import STATIC_FIELDS
from realtime_static import static_display_labels
from run_pilot import save_evaluation, sha256
from static_features import load_static_model, project_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new evaluation directory")

    data = pd.read_csv(args.data, keep_default_na=False)
    if list(data.columns) != STATIC_FIELDS or set(data["source"]) != {"webcam"}:
        parser.error("Expected the webcam collector's landmark CSV schema")
    if (data[["person", "session", "group_id"]] == "").any().any() or data["group_id"].duplicated().any():
        parser.error("Expected participant and session IDs and unique capture IDs")
    features = data[STATIC_FIELDS[6:]].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all() or not (np.linalg.norm(features, axis=1) > 0).all():
        parser.error("Missing or unusable hand features")

    estimator, schema = load_static_model(args.model)
    classes = static_display_labels(estimator, args.model).tolist()
    targets = data["label"].tolist()
    if set(targets) != set(classes):
        parser.error("The holdout must cover exactly the checkpoint vocabulary")
    indices = {label: i for i, label in enumerate(classes)}
    truth = np.array([indices[label] for label in targets])
    predicted = estimator.predict_proba(project_features(features, schema)).argmax(axis=1)
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = save_evaluation(args.output, "test", truth, predicted, classes)
    summary = {
        "protocol": "Top-1 predictions on pre-extracted external webcam landmarks; no threshold tuning",
        "checkpoint": args.model.as_posix(), "checkpoint_sha256": sha256(args.model),
        "dataset_sha256": sha256(args.data), "feature_schema": schema,
        "classes": classes, "samples": len(features), "correct": int(np.count_nonzero(truth == predicted)),
        "participants": data["person"].nunique(), "sessions": len(data[["person", "session"]].drop_duplicates()),
        **metrics,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{summary['correct']}/{summary['samples']} correct | "
          f"Accuracy {metrics['accuracy']:.4%} | Macro F1 {metrics['f1_macro']:.4%}")


if __name__ == "__main__":
    main()
