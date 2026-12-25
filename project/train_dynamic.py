"""Compare LSTM, GRU, and temporal CNN for isolated ASL clips."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split

SEED = 42
ARCHITECTURES = ("LSTM", "GRU", "1D CNN")
OPTIMIZER_SETTINGS = {"lr": .001, "weight_decay": .0005}
GRADIENT_CLIP = 2.0


def split_clips(y, people, seed=SEED):
    """Never mix signers when at least three complete signers are available."""
    idx = np.arange(len(y))
    signers = sorted(set(people))
    labels = set(y)
    if len(signers) >= 3:
        # Deterministic, disjoint train/validation/test signer groups.
        train = idx[np.isin(people, signers[:-2])]
        val = idx[people == signers[-2]]
        test = idx[people == signers[-1]]
        mode = "signer-disjoint"
    elif len(signers) == 1:
        dev, test = train_test_split(idx, test_size=.20, stratify=y, random_state=seed)
        train, val = train_test_split(dev, test_size=.25, stratify=y[dev], random_state=seed)
        mode = "single-signer pilot, stratified by clip"
    else:
        raise ValueError("For signer-independent comparison, collect at least 3 participants.")
    for name, rows in [("train", train), ("validation", val), ("test", test)]:
        if set(y[rows]) != labels:
            raise ValueError(f"{name} lacks some classes; collect balanced classes per signer.")
    assert len(set(train) | set(val) | set(test)) == len(y)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return train, val, test, mode


def build_model(architecture, input_size, n_classes):
    import torch
    from torch import nn

    class Recurrent(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.project = nn.Sequential(nn.Linear(input_size, 48), nn.LayerNorm(48),
                                         nn.ReLU(), nn.Dropout(.15))
            rnn = nn.LSTM if kind == "LSTM" else nn.GRU
            self.bidirectional = kind == "BiGRU"
            self.rnn = rnn(48, 64, batch_first=True, bidirectional=self.bidirectional)
            self.head = nn.Sequential(nn.Linear(256 if self.bidirectional else 128, 64), nn.ReLU(),
                                      nn.Dropout(.3), nn.Linear(64, n_classes))

        def forward(self, x):
            z, _ = self.rnn(self.project(x))
            if self.bidirectional:
                return self.head(torch.cat((z.mean(dim=1), z.amax(dim=1)), dim=1))
            return self.head(torch.cat((z[:, -1], z.mean(dim=1)), dim=1))

    class TemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(input_size, 64, 5, padding=2),
                nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(.15),
                nn.Conv1d(64, 64, 3, padding=1),
                nn.BatchNorm1d(64), nn.ReLU(),
                nn.Conv1d(64, 96, 3, padding=1), nn.ReLU(),
            )
            self.head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(),
                                      nn.Dropout(.3), nn.Linear(64, n_classes))

        def forward(self, x):
            z = self.net(x.transpose(1, 2))
            return self.head(torch.cat((z.mean(dim=2), z.amax(dim=2)), dim=1))

    if architecture in ("LSTM", "GRU", "BiGRU"):
        return Recurrent(architecture)
    if architecture == "1D CNN":
        return TemporalCNN()
    raise ValueError(f"Unknown architecture: {architecture}")


def scores(y, pred, n_classes):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=np.arange(n_classes), average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f)}


def train_one(name, X, y, train, val, n_classes, epochs, batch_size, device, seed):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(name, X.shape[2], n_classes).to(device)
    xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    train_loader = DataLoader(TensorDataset(xt[train], yt[train]), batch_size=batch_size,
                              shuffle=True, generator=torch.Generator().manual_seed(seed))
    if val is not None:
        val_x = xt[val].to(device)
        val_y = yt[val].to(device)
    counts = np.bincount(y[train], minlength=n_classes)
    weights = len(train) / (n_classes * counts)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), **OPTIMIZER_SETTINGS)
    best_state, best_f1, stale, best_epoch = None, -1.0, 0, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            opt.step()
            train_loss += loss.item() * len(by)
        if val is None:
            history.append({"epoch": epoch, "train_loss": train_loss / len(train)})
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f"Epoch {epoch:3d}: train loss {train_loss / len(train):.3f}", flush=True)
            continue
        model.eval()
        with torch.inference_mode():
            logits = model(val_x)
            val_loss = loss_fn(logits, val_y).item()
            pred = logits.argmax(dim=1).cpu().numpy()
        val_scores = scores(y[val], pred, n_classes)
        history.append({"epoch": epoch, "train_loss": train_loss/len(train),
                        "val_loss": val_loss, "val_f1": val_scores["f1_macro"],
                        "val_accuracy": val_scores["accuracy"]})
        f1 = val_scores["f1_macro"]
        if f1 > best_f1 + 1e-6:
            best_f1 = f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: train loss {train_loss/len(train):.3f} | "
                  f"val acc {val_scores['accuracy']:.3f} | val F1 {f1:.3f}", flush=True)
        if stale >= 18:
            break
    if val is None:
        model.eval()
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return model, state, {"fit_seconds": time.perf_counter() - start}, history
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        pred = model(val_x).argmax(dim=1).cpu().numpy()
    result = {"model": name, **scores(y[val], pred, n_classes),
              "best_epoch": best_epoch, "fit_seconds": time.perf_counter()-start}
    return model, best_state, result, history


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("prepared/dynamic_sequences.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/dynamic"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if args.output.exists():
        parser.error("--output must name a new directory")

    with np.load(args.data, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        labels = data["y"].astype(str)
        people = data["people"].astype(str)
        clips = data["clips"].astype(str)
        sessions = data["sessions"].astype(str)
    if X.ndim != 3 or X.shape[0] != len(labels) or X.shape[1:] != (30, 196):
        raise ValueError("Expected input shape (N, 30, 196) from prepare_dynamic_dataset.py")
    if not np.isfinite(X).all():
        raise ValueError("Dataset has nonfinite features.")
    if not (len(people) == len(clips) == len(sessions) == len(labels)):
        raise ValueError("Metadata length mismatch.")
    if len(set(zip(people, sessions, clips))) != len(clips):
        raise ValueError("Duplicate clip IDs found.")
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) < 2 or np.min(np.bincount(y)) < 10:
        raise ValueError("Need at least two classes, each with 10 or more clips.")
    train, val, test, mode = split_clips(y, people)
    print(f"X: {X.shape} | Classes: {classes.tolist()}")
    print(f"Split mode: {mode}")
    for name, ix in [("Train", train), ("Validation", val), ("Test", test)]:
        print(f"{name}: {len(ix)} | participants: {sorted(set(people[ix]))}")
    if mode.startswith("single"):
        print("WARNING: pilot metrics do not measure generalization to new people.")

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; use --device cpu")
    device = torch.device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=False)
    models, results, histories = {}, [], {}
    for name in ARCHITECTURES:
        print(f"\nTraining {name}...", flush=True)
        model, state, result, history = train_one(name, X, y, train, val, len(classes),
                                                   args.epochs, args.batch_size, device, SEED)
        results.append(result)
        models[name] = (model, state)
        histories[name] = history
        print(f"{name}: Validation Accuracy {result['accuracy']:.4f} | "
              f"Macro F1 {result['f1_macro']:.4f} | best epoch {result['best_epoch']}", flush=True)
    results.sort(key=lambda row: row["f1_macro"], reverse=True)
    winner = results[0]["model"]
    model, state = models[winner]
    print("\nVALIDATION COMPARISON")
    for row in results:
        print(f"{row['model']:8s} | accuracy={row['accuracy']:.4f} | F1={row['f1_macro']:.4f}")
    with torch.inference_mode():
        pred = model(torch.from_numpy(X[test]).to(device)).argmax(dim=1).cpu().numpy()
    test_scores = scores(y[test], pred, len(classes))
    report = classification_report(y[test], pred, labels=np.arange(len(classes)),
                                   target_names=classes.tolist(), zero_division=0)
    print(f"\nBEST MODEL: {winner}")
    print("Held-out clip test:", json.dumps(test_scores, indent=2))
    print(report)

    checkpoint = {"architecture": winner, "state_dict": state,
                  "classes": classes.tolist(), "frames": X.shape[1],
                  "input_size": X.shape[2], "feature_schema": "v2_body_mask_196"}
    torch.save(checkpoint, args.output / "best_dynamic.pt")
    write_csv(args.output / "validation_metrics.csv", results)
    for name, history in histories.items():
        write_csv(args.output / (name.lower().replace(" ", "_") + "_history.csv"), history)
    (args.output / "test_report.txt").write_text(report, encoding="utf-8")
    info = {"model": winner, "classes": classes.tolist(), "split": mode,
            "seed": SEED, "sizes": {"train": len(train), "val": len(val), "test": len(test)},
            "test_metrics": test_scores}
    (args.output / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    split_rows = []
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        split_rows.extend({"clip": clips[i], "person": people[i], "session": sessions[i],
                           "label": labels[i], "split": name} for i in rows)
    write_csv(args.output / "splits.csv", split_rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(confusion_matrix(y[test], pred, labels=np.arange(len(classes))),
                           display_labels=classes).plot(ax=ax, cmap="Blues", xticks_rotation=45,
                                                        values_format="d", colorbar=False)
    ax.set_title(f"{winner} - held-out clip test")
    fig.tight_layout()
    fig.savefig(args.output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
