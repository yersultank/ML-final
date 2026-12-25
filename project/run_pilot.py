"""Run fixed-split feature, augmentation and model comparisons on the current data."""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import dynamic_features
import static_features
from dynamic_model import NEURAL_MODELS, TABULAR_MODELS, load_dynamic_model, make_tabular_model
from train_dynamic import GRADIENT_CLIP, OPTIMIZER_SETTINGS, SEED, scores, write_csv
from train_dynamic_experiments import fit_model, fold_features, read_dataset
from train_static import FEATURES, STATIC_MODELS, make_static_models

PILOT_SCHEMAS = {
    "static": (static_features.XYZ_SCHEMA, static_features.XY_SCHEMA),
    "dynamic": (dynamic_features.BASE_SCHEMA, dynamic_features.XY_SCHEMA),
}
THREADS = 2


def read_static(path):
    df = pd.read_csv(path, keep_default_na=False)
    if set(df["source"]) != {"asl_alphabet"} or (df["person"] != "").any():
        raise ValueError("This image-level pilot expects the original, anonymous ASL Alphabet data")
    if (df["path"] == "").any() or df["path"].duplicated().any():
        raise ValueError("Static pilot requires a unique source image path per row")
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="raise")
    df = df.loc[np.isfinite(df[FEATURES].to_numpy()).all(axis=1)]
    conflicts = df.groupby(FEATURES, sort=False)["label"].transform("nunique") > 1
    df = df.loc[~conflicts].drop_duplicates(subset=FEATURES)
    base = df[FEATURES].to_numpy(dtype=np.float32)
    if not len(base) or not np.all(base[:, :3] == 0):
        raise ValueError("Expected nonempty, wrist-centered static landmarks")
    xy = static_features.project_features(base, static_features.XY_SCHEMA)
    if not np.all(xy.any(axis=1)) or len(np.unique(xy.round(6), axis=0)) != len(xy):
        raise ValueError("2D projection has degenerate or duplicate rows. Review before using an image split")
    labels = df["label"].to_numpy(dtype=str)
    if len(set(labels)) < 2 or "" in labels:
        raise ValueError("Expected at least two nonempty classes")
    dev, test = train_test_split(np.arange(len(labels)), test_size=.15, stratify=labels, random_state=SEED)
    train, val = train_test_split(dev, test_size=.15 / .85, stratify=labels[dev], random_state=SEED)
    rows = [{"image": path, "label": label} for path, label in zip(df["path"], labels)]
    return base, labels, (train, val, test), rows


def locked_clip_splits(path, labels, people, sessions, clips):
    """Resolve the saved clip assignments by ID and check complete agreement with the dataset."""
    positions = {clip: i for i, clip in enumerate(clips)}
    groups = {name: [] for name in ("train", "val", "test")}
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            clip = row["clip"]
            if clip in seen or clip not in positions or row["split"] not in groups:
                raise ValueError(f"Duplicate clip, unknown clip, or invalid split in {path}")
            i = positions[clip]
            if (row["label"], row["person"], row["session"]) != (labels[i], people[i], sessions[i]):
                raise ValueError(f"Dataset metadata disagree with {path}")
            groups[row["split"]].append(i)
            seen.add(clip)
    if seen != set(positions) or any(set(labels[group]) != set(labels) for group in groups.values()):
        raise ValueError("Manifest must cover all clips and include every class in each split")
    return tuple(np.asarray(rows, dtype=int) for rows in groups.values())


def read_dynamic(path, manifest):
    base, labels, people, sessions, clips = read_dataset(path)
    if len(set(people)) != 1:
        raise ValueError("This clip-level pilot is for one signer. Use train_dynamic_experiments.py for LOPO")
    splits = locked_clip_splits(manifest, labels, people, sessions, clips)
    rows = [{"clip": c, "person": p, "session": s, "label": y}
            for c, p, s, y in zip(clips, people, sessions, labels)]
    return base, labels, splits, rows


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def parameters(estimator):
    if hasattr(estimator, "named_steps"):
        return {name: model.get_params() for name, model in estimator.named_steps.items()}
    return estimator.get_params()


def fit_static(name, train_x, train_y, options, directory):
    model = make_static_models(SEED, n_jobs=1, max_iter=options.mlp_iterations)[name]
    start = time.perf_counter()
    model.fit(train_x, train_y)
    timing = {"fit_seconds": time.perf_counter() - start, "best_epoch": "", "iterations": ""}
    if name == "MLP":
        losses = model.named_steps["mlpclassifier"].loss_curve_
        write_csv(directory / "history.csv", [{"epoch": i, "train_loss": loss}
                                               for i, loss in enumerate(losses, 1)])
        timing["iterations"] = len(losses)
    joblib.dump({"estimator": model, "feature_schema": options.features}, directory / "model.joblib")
    return model, timing


def save_evaluation(directory, part, truth, predictions, classes):
    identifiers = np.arange(len(classes))
    metrics = scores(truth, predictions, len(classes))
    write_csv(directory / f"{part}_metrics.csv", [{"samples": len(truth), **metrics}])
    matrix = confusion_matrix(truth, predictions, labels=identifiers)
    write_csv(directory / f"{part}_confusion.csv",
              [{"true_label": name, **dict(zip(classes, row))} for name, row in zip(classes, matrix)])
    report = classification_report(truth, predictions, labels=identifiers,
                                   target_names=classes, zero_division=0)
    (directory / f"{part}_report.txt").write_text(report, encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=PILOT_SCHEMAS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, help="Saved baseline dynamic clip assignments")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory under experiments")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mlp-iterations", type=int, default=350)
    args = parser.parse_args()
    if args.output.exists() or min(args.epochs, args.batch_size, args.mlp_iterations) < 1:
        parser.error("Use a new output directory and positive training limits")
    if (args.task == "dynamic") != (args.split_manifest is not None):
        parser.error("--split-manifest is required for the dynamic pilot only")

    is_static = args.task == "static"
    if is_static:
        base, labels, splits, rows = read_static(args.data)
        models = STATIC_MODELS
        definitions = {k: parameters(v) for k, v in
                       make_static_models(SEED, n_jobs=1, max_iter=args.mlp_iterations).items()}
        augmentation = static_features.AUGMENTATION_VERSION
        protocol = "Kaggle image-level replay of the baseline seed and split rule; signer IDs unavailable"
        sources = ("run_pilot.py", "static_features.py", "train_static.py", "prepare_static_dataset.py")
        packages = ("numpy", "pandas", "scikit-learn", "joblib", "threadpoolctl")
        device = None
    else:
        import torch

        torch.set_num_threads(THREADS)
        torch.use_deterministic_algorithms(True)
        device = torch.device("cpu")
        base, labels, splits, rows = read_dynamic(args.data, args.split_manifest)
        models = (*TABULAR_MODELS, *NEURAL_MODELS)
        definitions = {name: parameters(make_tabular_model(name, SEED)) for name in TABULAR_MODELS}
        definitions.update({name: {"optimizer": "AdamW", **OPTIMIZER_SETTINGS, "gradient_clip": GRADIENT_CLIP,
                                   "epochs": args.epochs, "batch_size": args.batch_size,
                                   "early_stopping_patience": 18, "selection": "validation macro F1"}
                            for name in NEURAL_MODELS})
        augmentation = dynamic_features.AUGMENTATION_VERSION
        protocol = "Single-signer, stratified clip pilot using the archived baseline split manifest"
        sources = ("run_pilot.py", "dynamic_features.py", "dynamic_model.py", "train_dynamic.py",
                   "train_dynamic_experiments.py", "prepare_dynamic_dataset.py")
        packages = ("numpy", "scikit-learn", "joblib", "threadpoolctl", "torch")

    classes, y = np.unique(labels, return_inverse=True)
    classes = classes.tolist()
    train, val, test = splits
    sizes = {label: len(indices) for label, indices in zip(("train", "val", "test"), splits)}
    args.output.mkdir(parents=True, exist_ok=False)
    split_file = args.output / "splits.csv"
    write_csv(split_file, [dict(rows[i], split=split) for split, indices in zip(sizes, splits) for i in indices])
    config = {
        "run_id": args.output.name, "task": args.task, "protocol": protocol, "seed": SEED,
        "dataset": str(args.data.resolve()), "dataset_sha256": sha256(args.data),
        "split_manifest_sha256": sha256(split_file), "split_sizes": sizes,
        "baseline_split_sha256": sha256(args.split_manifest) if args.split_manifest else None,
        "classes": classes, "model_parameters": definitions, "device": "cpu", "worker_threads": THREADS,
        "platform": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "python": platform.python_version(), "packages": {p: version(p) for p in packages},
        "source_sha256": {f: sha256(Path(__file__).with_name(f)) for f in sources},
        "augmentation": augmentation, "copies_per_training_sample": [0, 1],
        "feature_schemas": PILOT_SCHEMAS[args.task],
        "selection": "Highest validation macro F1. Ties retain the first arm in run order.",
        "test_note": "Only the selected arm is scored on the previously used historical holdout",
        "history_note": "SVM and Random Forest have no epoch history in these implementations",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{protocol} | {sizes} | {len(classes)} classes", flush=True)

    results = []
    for schema in PILOT_SCHEMAS[args.task]:
        for copies in (0, 1):
            options = SimpleNamespace(features=schema, epochs=args.epochs, batch_size=args.batch_size,
                                      mlp_iterations=args.mlp_iterations)
            if is_static:
                train_base = base[train]
                if copies:
                    aug = static_features.augment_static(train_base, np.random.default_rng(SEED))
                    train_base = np.concatenate((train_base, aug))
                train_x = static_features.project_features(train_base, schema)
                train_y = np.tile(y[train], 1 + copies)
                val_x = static_features.project_features(base[val], schema)
            else:
                train_x, train_y, val_x = fold_features(base, y, train, val, schema, copies, SEED)
            for name in models:
                stem = name.lower().replace(" ", "_")
                arm = f"{schema}/aug_{copies}/{stem}"
                directory = args.output / arm
                directory.mkdir(parents=True)
                print(f"Fit {arm}", flush=True)
                if is_static:
                    model, timing = fit_static(name, train_x, train_y, options, directory)
                    predicted = model.predict(val_x)
                    checkpoint = "model.joblib"
                else:
                    model, timing = fit_model(name, train_x, train_y, classes, options, device, SEED, directory,
                                              validation=(val_x, y[val]))
                    predicted = model.probabilities(val_x).argmax(axis=1)
                    checkpoint = stem + (".pt" if name in NEURAL_MODELS else ".joblib")
                metrics = save_evaluation(directory, "val", y[val], predicted, classes)
                result = {"model": name, "schema": schema, "aug_copies": copies, "arm": arm,
                          "checkpoint": checkpoint, "train_samples": len(train),
                          "augmented_samples": len(train_x) - len(train), "validation_samples": len(val),
                          **metrics, "fit_seconds": timing["fit_seconds"],
                          "best_epoch": timing.get("best_epoch", ""), "iterations": timing.get("iterations", "")}
                results.append(result)
                print(f"Validation macro F1 {metrics['f1_macro']:.4f}", flush=True)
    write_csv(args.output / "validation_metrics.csv", results)

    selected = max(results, key=lambda row: row["f1_macro"])
    directory = args.output / selected["arm"]
    checkpoint = directory / selected["checkpoint"]
    if is_static:
        model, schema = static_features.load_static_model(checkpoint)
        predicted = model.predict(static_features.project_features(base[test], schema))
    else:
        model = load_dynamic_model(checkpoint)
        test_x = np.stack([dynamic_features.extend_features(base[i], model.schema) for i in test])
        predicted = model.probabilities(test_x).argmax(axis=1)
    test_metrics = save_evaluation(directory, "test", y[test], predicted, classes)
    (args.output / "selected_test.json").write_text(json.dumps(
        {"selected": selected, "samples": len(test), "historical_holdout": test_metrics}, indent=2), encoding="utf-8")
    print(f"Selected {selected['arm']} | historical holdout accuracy {test_metrics['accuracy']:.4f} "
          f"| macro F1 {test_metrics['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        main()
