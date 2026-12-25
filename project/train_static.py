"""Train and compare static ASL classifiers on prepared landmark CSV data."""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    ConfusionMatrixDisplay, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = [f"f{i}" for i in range(63)]
SEED = 42
STATIC_MODELS = ("SVM", "Random Forest", "MLP")


def make_static_models(seed, n_jobs=-1, max_iter=350):
    return {
        "SVM": make_pipeline(StandardScaler(), SVC(
            C=10, kernel="rbf", gamma="scale", class_weight="balanced",
            probability=True, random_state=seed)),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced", n_jobs=n_jobs, random_state=seed),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=max_iter, early_stopping=False,
            n_iter_no_change=20, random_state=seed)),
    }


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0
    )
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(p), "recall_macro": float(r),
            "f1_macro": float(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("prepared/static_landmarks.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/static"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new directory")
    df = pd.read_csv(args.data)
    required = ["label"] + FEATURES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=required).copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="raise")
    df = df[np.isfinite(df[FEATURES].to_numpy()).all(axis=1)]
    # Exact duplicate feature rows must not cross splits. Drop conflicting labels.
    conflicts = df.groupby(FEATURES, sort=False)["label"].transform("nunique") > 1
    df = df.loc[~conflicts].drop_duplicates(subset=FEATURES)
    counts = df["label"].value_counts().sort_index()
    if len(counts) < 2 or counts.min() < 10:
        raise ValueError(f"Need at least two classes and ten valid rows per class:\n{counts}")
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()
    labels = sorted(set(y))
    print(f"Usable examples: {len(y)} | Classes: {len(labels)}")
    print(counts.to_string())
    # Hold out 15% test, use 15% for model selection, 70% for training.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.15 / 0.85, stratify=y_dev, random_state=SEED
    )
    print(f"Train: {len(y_train)} | Validation: {len(y_val)} | Test: {len(y_test)}")
    models = make_static_models(SEED)
    results = []
    for name, model in models.items():
        print(f"\nTraining {name}...", flush=True)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred = model.predict(X_val)
        scores = metrics(y_val, pred)
        start = time.perf_counter()
        for row in X_val[:min(100, len(X_val))]:
            model.predict(row.reshape(1, -1))
        latency = (time.perf_counter() - start) * 1000 / min(100, len(X_val))
        results.append({"model": name, **scores, "fit_seconds": fit_seconds,
                        "predict_ms_per_sample": latency})
        print(f"Validation accuracy: {scores['accuracy']:.4f} | "
              f"Macro F1: {scores['f1_macro']:.4f} | Train: {fit_seconds:.1f}s", flush=True)

    results = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    winner = str(results.iloc[0]["model"])
    model = models[winner]
    # Evaluate the frozen winner once on the held-out test set.
    pred = model.predict(X_test)
    test_scores = metrics(y_test, pred)
    print("\nValidation comparison:")
    print(results.to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    print(f"\nBEST MODEL: {winner} (validation macro F1)")
    print("Held-out test:", json.dumps(test_scores, indent=2))
    report = classification_report(y_test, pred, labels=labels, zero_division=0)
    print(report)

    args.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, args.output / "best_static.joblib")
    results.to_csv(args.output / "validation_metrics.csv", index=False)
    (args.output / "test_report.txt").write_text(report, encoding="utf-8")
    info = {"model": winner, "features": FEATURES, "classes": labels,
            "seed": SEED, "train_size": len(y_train), "validation_size": len(y_val),
            "test_size": len(y_test), "test_metrics": test_scores,
            "split": "stratified image rows after exact feature deduplication; not signer-independent"}
    (args.output / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    cm = confusion_matrix(y_test, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"{winner} - held-out image test")
    fig.tight_layout()
    fig.savefig(args.output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
