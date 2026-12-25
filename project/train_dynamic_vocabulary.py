"""Compare full and shared vocabularies on matched held-out clips from known signers."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dynamic_features import XY_SCHEMA, extend_features
from dynamic_model import valid_research_label
from run_pilot import save_evaluation, sha256
from train_dynamic import SEED, write_csv
from train_dynamic_experiments import fit_model, read_dataset

MODELS = ("BiGRU", "1D CNN")


def split_signer_clips(labels, people, seed):
    """Reserve validation and test clips within each observed signer/class pair."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for person, label in sorted(set(zip(people, labels))):
        pool = rng.permutation(np.flatnonzero((people == person) & (labels == label)))
        if len(pool) < 3:
            raise ValueError(f"Need three clips for signer {person} and class {label}")
        count = max(1, round(len(pool) * .2))
        val.extend(pool[:count])
        test.extend(pool[count:2 * count])
        train.extend(pool[2 * count:])
    return tuple(np.asarray(sorted(rows), dtype=int) for rows in (train, val, test))


def train_arm(directory, features, labels, classes, splits, options, seed):
    train, val, test = [indices[np.isin(labels[indices], classes)] for indices in splits]
    targets = np.searchsorted(classes, labels)
    results, models = [], {}
    for name in MODELS:
        dest = directory / name.lower().replace(" ", "_")
        dest.mkdir(parents=True)
        print(f"{directory.name}: {name}", flush=True)
        model, timing = fit_model(name, features[train], targets[train], classes, options, "cpu", seed, dest,
                                  validation=(features[val], targets[val]))
        scores = save_evaluation(dest, "validation", targets[val],
                                 model.probabilities(features[val]).argmax(axis=1), classes)
        results.append({"model": name, **scores, **timing})
        models[name] = (model, dest)
    winner = max(results, key=lambda row: row["f1_macro"])["model"]
    model, dest = models[winner]
    predictions = model.probabilities(features[test]).argmax(axis=1)
    metrics = save_evaluation(dest, "test", targets[test], predictions, classes)
    write_csv(directory / "validation_metrics.csv", results)
    write_csv(directory / "test_predictions.csv", [
        {"index": int(i), "label": labels[i], "prediction": classes[p]}
        for i, p in zip(test, predictions)
    ])
    return {"classes": classes, "winner": winner, "checkpoint": f"{dest.name}/{dest.name}.pt",
            "train": len(train), "validation": len(val), "test": len(test), **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as prepared:
        classes = sorted(set(prepared["y"].tolist()))
    if args.epochs < 1 or args.output.exists() or not 0 <= args.seed < 2**32:
        parser.error("Use a positive epoch budget, a 32-bit seed and a fresh output directory")
    if not classes or not all(map(valid_research_label, classes)):
        parser.error("Dataset includes an invalid or retired class")
    base, labels, people, sessions, clips = read_dataset(args.data, classes)
    shared = sorted(set.intersection(*(set(labels[people == p]) for p in np.unique(people))))
    if len(np.unique(people)) < 2 or not 2 <= len(shared) < len(classes):
        parser.error("Expected multiple signers, shared labels and labels recorded by only some signers")
    splits = split_signer_clips(labels, people, args.seed)
    features = np.stack([extend_features(row, XY_SCHEMA) for row in base])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    options = SimpleNamespace(features=XY_SCHEMA, epochs=args.epochs, batch_size=16)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "splits.csv", [
        {"index": int(i), "clip": clips[i], "person": people[i], "session": sessions[i],
         "label": labels[i], "split": split}
        for rows, split in zip(splits, ("train", "val", "test")) for i in rows
    ])
    config = dict(protocol="Clip holdout stratified by signer and class. Signers overlap across splits.",
                  dataset=str(args.data.resolve()), dataset_sha256=sha256(args.data),
                  schema=XY_SCHEMA, epochs=args.epochs, batch_size=options.batch_size, seed=args.seed,
                  models=MODELS, classes=classes, shared_classes=shared, augmentation_copies=0)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {arm: train_arm(args.output / arm, features, labels, vocabulary, splits, options, args.seed)
               for arm, vocabulary in (("shared", shared), ("full", classes))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for arm, row in summary.items():
        print(f"{arm}: {row['winner']} | test accuracy {row['accuracy']:.2%} | macro F1 {row['f1_macro']:.2%}")


if __name__ == "__main__":
    main()
