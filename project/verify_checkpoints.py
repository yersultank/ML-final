"""Replay saved evaluation splits for the local SignBridge checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dynamic_features import extend_features
from dynamic_model import load_dynamic_model
from realtime_static import static_display_labels
from run_pilot import locked_clip_splits, read_dynamic, read_static, sha256
from static_features import load_static_model, project_features
from train_dynamic import scores, write_csv
from train_dynamic_experiments import read_dataset


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def static_predictions(path, features):
    model, schema = load_static_model(path)
    classes = static_display_labels(model, path)
    mapped = dict(zip(model.classes_, classes, strict=True))
    return np.asarray([mapped[label] for label in model.predict(project_features(features, schema))]), schema


def dynamic_predictions(path, features, research=False):
    model = load_dynamic_model(path, allow_research=research)
    evolved = np.stack([extend_features(row, model.schema) for row in features])
    probabilities = model.probabilities(evolved)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError(f"Invalid probabilities from {path}")
    return np.asarray(model.classes)[probabilities.argmax(axis=1)], model.schema


def check_metrics(records, path, family, name, split, prediction, schema, actual, classes, expected):
    indices = {label: i for i, label in enumerate(classes)}
    result = scores([indices[x] for x in actual], [indices[x] for x in prediction], len(classes))
    for key, measured in result.items():
        np.testing.assert_allclose(measured, expected[key], rtol=0, atol=1e-10, err_msg=f"{path} {split} {key}")
    records.append(dict(
        checkpoint=path.as_posix(), sha256=sha256(path), family=family, model=name, split=split,
        feature_schema=schema, samples=len(actual), correct=int(np.count_nonzero(prediction == actual)),
        **result, status="reproduced",
    ))


def replay_historical(records, task, data):
    features, labels, (_, val, test), _ = data
    predictor = static_predictions if task == "static" else dynamic_predictions
    baseline = Path("models") / task
    meta = read_json(baseline / "metadata.json")
    if task == "static":
        path = baseline / "best_static.joblib"
    else:
        path = baseline / "best_dynamic.pt"
    guessed, schema = predictor(path, features[test])
    check_metrics(records, path, f"{task}_baseline", meta["model"], "historical_test",
                  guessed, schema, labels[test], meta["classes"], meta["test_metrics"])

    run = Path(f"experiments/20261225_{task}_pilot_v1")
    classes = read_json(run / "config.json")["classes"]
    metrics = pd.read_csv(run / "validation_metrics.csv")
    selected = read_json(run / "selected_test.json")
    for row in metrics.to_dict("records"):
        path = run / row["arm"] / row["checkpoint"]
        guessed, schema = predictor(path, features[val])
        check_metrics(records, path, f"{task}_pilot", row["model"], "validation",
                      guessed, schema, labels[val], classes, row)
        if row["arm"] == selected["selected"]["arm"]:
            guessed, schema = predictor(path, features[test])
            check_metrics(records, path, f"{task}_pilot", row["model"], "historical_test",
                          guessed, schema, labels[test], classes, selected["historical_holdout"])


def replay_team(records, run):
    config = read_json(run / "metadata.json")
    classes = config["classes"]
    dataset = Path(config["dataset"])
    if sha256(dataset) != config["dataset_sha256"]:
        raise ValueError(f"Dataset fingerprint mismatch for {run}")
    features, labels, people, sessions, clips = read_dataset(dataset, classes)
    positions = {clip: i for i, clip in enumerate(clips)}
    assignments = pd.read_csv(run / "splits.csv", dtype={"clip": str})
    saved_predictions = pd.read_csv(run / "predictions.csv", dtype={"clip": str})
    research = config["research_vocabulary"]
    for fold, rows in assignments.groupby("fold", sort=True):
        for row in rows.itertuples():
            i = positions[row.clip]
            if (row.person, row.session, row.label) != (people[i], sessions[i], labels[i]):
                raise ValueError(f"Split provenance mismatch for {run}")
        held = rows[rows["split"] == "held_out"]
        train = rows[rows["split"] == "train"]
        if rows["clip"].duplicated().any() or set(rows["clip"]) != set(positions) or set(
                train["person"]) & set(held["person"]):
            raise ValueError(f"Leaky or incomplete saved split for {run}")
    for row in pd.read_csv(run / "fold_metrics.csv").to_dict("records"):
        fold = row["fold"]
        name = row["model"]
        fold_dir = run / f"fold_{fold:02d}"
        stem = name.lower().replace(" ", "_")
        path, = fold_dir.glob(f"{stem}.*")
        expected = saved_predictions[(saved_predictions["fold"] == fold) &
                                     (saved_predictions["model"] == name)]
        held = assignments[(assignments["fold"] == fold) & (assignments["split"] == "held_out")]
        if len(expected) != len(held) or set(expected["clip"]) != set(held["clip"]):
            raise ValueError(f"Wrong held-out clips for {path}")
        indices = [positions[c] for c in expected["clip"]]
        guessed, schema = dynamic_predictions(path, features[indices], research)
        np.testing.assert_array_equal(guessed, expected["prediction"].to_numpy(), err_msg=str(path))
        check_metrics(records, path, run.name, name, f"held_out_signer_fold_{fold}",
                      guessed, schema, labels[indices], classes, row)

    refit = run / "refit"
    for path in sorted(refit.glob("*.pt")):
        metadata = read_json(refit / "refit.json")
        # These examples are training data. Check model execution without scoring them.
        probe = features[:4]
        _, schema = dynamic_predictions(path, probe, research)
        records.append(dict(
            checkpoint=path.as_posix(), sha256=sha256(path), family=run.name,
            model=metadata["model"], split="execution_only", feature_schema=schema, samples=len(probe),
            correct="", accuracy="", precision_macro="", recall_macro="", f1_macro="", status="loaded",
        ))


def replay_vocabulary(records, run):
    config = read_json(run / "config.json")
    summary = read_json(run / "summary.json")
    dataset = Path(config["dataset"])
    if sha256(dataset) != config["dataset_sha256"]:
        raise ValueError(f"Dataset fingerprint mismatch for {run}")
    base, labels, people, sessions, clips = read_dataset(dataset, config["classes"])
    _, val, test = locked_clip_splits(run / "splits.csv", labels, people, sessions, clips)
    for arm, held in summary.items():
        classes = held["classes"]
        rows = val[np.isin(labels[val], classes)]
        for row in pd.read_csv(run / arm / "validation_metrics.csv").to_dict("records"):
            stem = row["model"].lower().replace(" ", "_")
            path = run / arm / stem / f"{stem}.pt"
            guessed, schema = dynamic_predictions(path, base[rows], research=True)
            check_metrics(records, path, f"{run.name}_{arm}", row["model"], "validation",
                          guessed, schema, labels[rows], classes, row)
        rows = test[np.isin(labels[test], classes)]
        path = run / arm / held["checkpoint"]
        guessed, schema = dynamic_predictions(path, base[rows], research=True)
        check_metrics(records, path, f"{run.name}_{arm}", held["winner"], "known_signer_clip_test",
                      guessed, schema, labels[rows], classes, held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New local audit directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    records = []
    with threadpool_limits(limits=2):
        replay_historical(records, "static", read_static(Path("prepared/static_landmarks.csv")))
        replay_historical(records, "dynamic", read_dynamic(
            Path("prepared/dynamic_sequences.npz"), Path("models/dynamic/splits.csv")))
        for name in ("team_lopo_09_v1", "team_lopo_25_v1"):
            replay_team(records, Path("experiments") / name)
        for run in sorted(Path("experiments").glob("team_vocab_clip_*")):
            replay_vocabulary(records, run)

    covered = {row["checkpoint"] for row in records}
    inventory = {path.as_posix() for root in (Path("models"), Path("experiments"))
                 for pattern in ("*.pt", "*.joblib") for path in root.rglob(pattern)}
    if covered != inventory:
        raise ValueError(f"Unexpected checkpoint inventory. Unchecked paths: {sorted(inventory - covered)}")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "checkpoint_checks.csv", records)
    summary = {"checkpoints": len(covered), "scored_checks": sum(r["status"] == "reproduced" for r in records),
               "execution_only_checks": sum(r["status"] == "loaded" for r in records),
               "external_webcam_data_used": False}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
