"""Run fixed-configuration dynamic Leave-One-Person-Out comparisons."""
import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from dynamic_features import (AUGMENTATION_VERSION, BASE_SCHEMA, FEATURE_SIZES, FRAMES,
                              augment_base, extend_features, validate_base)
from dynamic_model import (NEURAL_MODELS, RESEARCH_CLASS_SCHEMA, TABULAR_MODELS, DynamicModel,
                           flatten_sequences, make_tabular_model, valid_research_label)
from prepare_dynamic_dataset import LABELS
from sequence_features import SCHEMA_VERSION
from train_dynamic import GRADIENT_CLIP, OPTIMIZER_SETTINGS, SEED, scores, train_one, write_csv


def lopo_folds(labels, people, reserved):
    """Keep all clips from the held-out participant out of each training fold."""
    signers = set(people)
    if any(not person.strip() for person in signers):
        raise ValueError("LOPO requires a participant ID on every sample")
    if not set(reserved) <= signers:
        raise ValueError("Reserved participants must exist in the input")
    dev = np.flatnonzero(~np.isin(people, reserved))
    if len(set(people[dev])) < 2:
        raise ValueError("LOPO needs at least two development participants after reservation")
    vocabulary = set(labels[dev])
    if len(vocabulary) < 2:
        raise ValueError("Need at least two development classes")
    folds = []
    for train, held in LeaveOneGroupOut().split(dev, groups=people[dev]):
        train, held = dev[train], dev[held]
        person = str(people[held[0]])
        missing = vocabulary - set(labels[train])
        if missing:
            raise ValueError(f"Holding out {person} leaves no training examples for {sorted(missing)}")
        folds.append((person, train, held))
    return folds


def fold_features(base, targets, train, held, schema, copies, seed):
    rng = np.random.default_rng(seed)
    original = [extend_features(base[i], schema) for i in train]
    augmented = [extend_features(augment_base(base[i], rng), schema)
                 for _ in range(copies) for i in train]
    held_features = None if held is None else np.stack([extend_features(base[i], schema) for i in held])
    return np.stack(original + augmented), np.tile(targets[train], copies + 1), held_features


def read_dataset(path, allowed_classes=LABELS):
    with np.load(path, allow_pickle=False) as data:
        base = data["X"].astype(np.float32)
        labels, people, sessions, clips = (data[key].astype(str) for key in ("y", "people", "sessions", "clips"))
    if base.ndim != 3 or base.shape[1:] != (FRAMES, FEATURE_SIZES[BASE_SCHEMA]) or not len(base):
        raise ValueError("Expected nonempty (N,30,196) baseline features from prepare_dynamic_dataset.py")
    if any(column.shape != (len(base),) for column in (labels, people, sessions, clips)):
        raise ValueError("Prepared metadata lengths or shapes do not match the feature matrix")
    if any(not value.strip() for column in (people, sessions, clips) for value in column):
        raise ValueError("Empty participant, session or clip ID")
    if len(set(clips)) != len(base):
        raise ValueError("Duplicate clip IDs found")
    if not set(labels) <= set(allowed_classes):
        raise ValueError("Dataset includes labels outside the selected dynamic vocabulary")
    validate_base(base)
    return base, labels, people, sessions, clips


def fit_model(name, features, targets, classes, args, device, seed, fold_dir, validation=None):
    classes = [str(label) for label in classes]  # Keep PyTorch weights-only loading compatible.
    checkpoint = {"architecture": name, "classes": classes, "frames": FRAMES,
                  "input_size": features.shape[-1], "feature_schema": args.features}
    if not set(classes) <= set(LABELS):
        checkpoint["class_schema"] = RESEARCH_CLASS_SCHEMA
    stem = name.lower().replace(" ", "_")
    if name in NEURAL_MODELS:
        import torch

        train = np.arange(len(targets))
        val = None
        if validation is not None:
            val_x, val_y = validation
            val = np.arange(len(targets), len(targets) + len(val_y))
            features = np.concatenate((features, val_x))
            targets = np.concatenate((targets, val_y))
        model, state, result, history = train_one(
            name, features, targets, train, val, len(classes),
            args.epochs, args.batch_size, device, seed)
        timing = {"fit_seconds": result["fit_seconds"]}
        if "best_epoch" in result:
            timing["best_epoch"] = result["best_epoch"]
        torch.save(dict(checkpoint, state_dict=state), fold_dir / f"{stem}.pt")
        write_csv(fold_dir / f"{stem}_history.csv", history)
    else:
        import joblib

        model = make_tabular_model(name, seed)
        start = time.perf_counter()
        model.fit(flatten_sequences(features), targets)
        timing = {"fit_seconds": time.perf_counter() - start}
        joblib.dump(dict(checkpoint, estimator=model), fold_dir / f"{stem}.joblib")
    return DynamicModel(name, classes, args.features, model), timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New run directory, required unless --plan")
    parser.add_argument("--plan", action="store_true", help="Validate data and folds only")
    parser.add_argument("--reserve", nargs="+", default=[], metavar="PERSON",
                        help="Exclude these participants entirely for a future external test")
    parser.add_argument("--models", nargs="+", choices=NEURAL_MODELS + TABULAR_MODELS,
                        default=NEURAL_MODELS + TABULAR_MODELS)
    parser.add_argument("--research-classes", nargs="+", metavar="LABEL",
                        help="Explicit experimental vocabulary. Must match the dataset labels.")
    parser.add_argument("--refit-winner", action="store_true",
                        help="Save a demo checkpoint trained on all development participants after selection")
    parser.add_argument("--features", choices=FEATURE_SIZES, default=BASE_SCHEMA)
    parser.add_argument("--augment", type=int, default=0, metavar="COPIES")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.plan and (args.output is None or args.output.exists()):
        parser.error("--output must name a new directory unless using --plan")
    if args.augment < 0 or min(args.epochs, args.batch_size) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Expected nonnegative copies, positive epochs and batch size, and a 32-bit seed")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicates")
    if args.research_classes and (len(set(args.research_classes)) != len(args.research_classes)
                                  or not all(map(valid_research_label, args.research_classes))):
        parser.error("Use unique uppercase research labels such as MORE and THANK_YOU")
    try:
        base, labels, people, sessions, clips = read_dataset(args.data, args.research_classes or LABELS)
        if args.research_classes and set(labels) != set(args.research_classes):
            raise ValueError("Requested research classes must match the dataset labels")
        folds = lopo_folds(labels, people, args.reserve)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    classes = sorted(set(labels[np.concatenate([held for _, _, held in folds])]))
    targets = np.searchsorted(classes, labels)
    print(f"LOPO vocabulary: {', '.join(classes)} | Reserved: {args.reserve}")
    for person, train, held in folds:
        print(f"Hold out {person}: {len(train)} training, {len(held)} held out; "
              f"missing held-out classes: {sorted(set(classes) - set(labels[held]))}")
    if args.plan:
        return

    device = None
    packages = ["numpy", "scikit-learn", "joblib"]
    if any(name in NEURAL_MODELS for name in args.models):
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable; use --device cpu")
        device = torch.device(args.device)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        packages.append("torch")
    args.output.mkdir(parents=True, exist_ok=False)
    with args.data.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    with np.load(args.data, allow_pickle=False) as source:
        aliases = json.loads(source["person_aliases"].item()) if "person_aliases" in source else {}
    metadata = {
        "protocol": "LOPO development CV; no external test evaluated",
        "macro_labels": "fixed development vocabulary; undefined class metrics use zero",
        "dataset": str(args.data.resolve()), "dataset_sha256": digest,
        "raw_schema": SCHEMA_VERSION, "base_feature_schema": BASE_SCHEMA, "feature_schema": args.features,
        "classes": classes, "reserved": args.reserve, "person_aliases": aliases, "seed": args.seed,
        "models": args.models, "refit_winner": args.refit_winner,
        "research_vocabulary": bool(args.research_classes),
        "augmentation": AUGMENTATION_VERSION if args.augment else None,
        "augmentation_copies_per_training_clip": args.augment, "epochs": args.epochs,
        "batch_size": args.batch_size, "device": args.device, "python": platform.python_version(),
        "platform": platform.platform(), "packages": {name: version(name) for name in packages},
        "neural_fit": {"optimizer": "AdamW", **OPTIMIZER_SETTINGS, "gradient_clip_norm": GRADIENT_CLIP,
                       "loss": "class-weighted cross entropy", "early_stopping": False} if device else None,
        "tabular_fit": {},
    }
    for name in set(args.models) & set(TABULAR_MODELS):
        estimator = make_tabular_model(name, args.seed)
        if name == "SVM":
            metadata["tabular_fit"][name] = {key: step.get_params()
                                             for key, step in estimator.named_steps.items()}
        else:
            metadata["tabular_fit"][name] = estimator.get_params()
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results, manifest, predictions = [], [], []
    class_ids = np.arange(len(classes))
    reserved_rows = np.flatnonzero(np.isin(people, args.reserve))
    for fold, (person, train, held) in enumerate(folds, 1):
        fold_dir = args.output / f"fold_{fold:02d}"
        fold_dir.mkdir()
        # Use the same seed across controlled runs for a given fold.
        seed = (args.seed + fold - 1) % 2**32
        train_x, train_y, held_x = fold_features(base, targets, train, held, args.features, args.augment, seed)
        for split, rows in (("train", train), ("held_out", held), ("reserved", reserved_rows)):
            manifest.extend({"fold": fold, "person": people[i], "session": sessions[i],
                             "clip": clips[i], "label": labels[i], "split": split} for i in rows)
        for name in args.models:
            print(f"Fold {fold}/{len(folds)} | hold out {person} | {name}", flush=True)
            model, timing = fit_model(name, train_x, train_y, classes, args, device, seed, fold_dir)
            predicted = model.probabilities(held_x).argmax(axis=1)
            results.append({"model": name, "fold": fold, "held_out_person": person,
                            "n_train": len(train), "n_augmented": len(train_x) - len(train),
                            "n_held_out": len(held), "seed": seed,
                            **scores(targets[held], predicted, len(classes)), **timing})
            predictions.extend({"fold": fold, "model": name, "person": person, "clip": clips[i],
                                "label": labels[i], "prediction": classes[p]} for i, p in zip(held, predicted))
            stem = name.lower().replace(" ", "_")
            report = classification_report(targets[held], predicted, labels=class_ids,
                                           target_names=classes, zero_division=0)
            matrix = confusion_matrix(targets[held], predicted, labels=class_ids)
            (fold_dir / f"{stem}_report.txt").write_text(report, encoding="utf-8")
            write_csv(fold_dir / f"{stem}_confusion.csv",
                      [{"label": c, **dict(zip(classes, row))} for c, row in zip(classes, matrix)])
    write_csv(args.output / "splits.csv", manifest)
    write_csv(args.output / "fold_metrics.csv", results)
    write_csv(args.output / "predictions.csv", predictions)
    means = [
        {"model": name, "folds": len(folds), **{
            metric: float(np.mean([row[metric] for row in results if row["model"] == name]))
            for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro")
        }} for name in args.models
    ]
    write_csv(args.output / "mean_metrics.csv", means)
    if args.refit_winner:
        winner = max(means, key=lambda row: row["f1_macro"])
        dev = np.flatnonzero(~np.isin(people, args.reserve))
        train_x, train_y, _ = fold_features(base, targets, dev, None, args.features, args.augment, args.seed)
        refit_dir = args.output / "refit"
        refit_dir.mkdir()
        model, timing = fit_model(winner["model"], train_x, train_y, classes, args, device, args.seed, refit_dir)
        summary = {
            "model": model.architecture, "selection": "Highest mean held-out signer macro F1",
            "training_clips": len(dev), "augmented_clips": len(train_x) - len(dev),
            "reserved": args.reserve, "fit_seconds": timing["fit_seconds"],
        }
        (refit_dir / "refit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved development CV artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
