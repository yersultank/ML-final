"""Shared inference adapter for trusted temporal and flattened V2 checkpoints."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from dynamic_features import FEATURE_SIZES, FRAMES
from prepare_dynamic_dataset import EXCLUDED_LABELS, LABELS
from train_dynamic import ARCHITECTURES, build_model

NEURAL_MODELS = (*ARCHITECTURES, "BiGRU")
TABULAR_MODELS = ("SVM", "Random Forest")
RESEARCH_CLASS_SCHEMA = "explicit_research_v1"


def valid_research_label(label):
    return (isinstance(label, str) and label not in EXCLUDED_LABELS
            and (label in {"J", "Z"} or re.fullmatch(r"[A-Z]{2,}(?:_[A-Z]+)*", label) is not None))


def flatten_sequences(features):
    return features.reshape(len(features), -1)


def make_tabular_model(name, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced", probability=True,
                                                    random_state=seed))
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
    raise ValueError(f"Unknown tabular model: {name}")


@dataclass
class DynamicModel:
    architecture: str
    classes: list
    schema: str
    estimator: object

    def probabilities(self, features):
        if features.ndim != 3 or features.shape[1:] != (FRAMES, FEATURE_SIZES[self.schema]):
            raise ValueError("Input shape does not match checkpoint feature schema")
        if self.architecture in TABULAR_MODELS:
            return self.estimator.predict_proba(flatten_sequences(features))
        import torch

        with torch.inference_mode():
            device = next(self.estimator.parameters()).device
            batch = torch.from_numpy(features).to(device)
            return torch.softmax(self.estimator(batch), dim=1).cpu().numpy()


def load_dynamic_model(path, *, allow_research=False):
    """Load a checkpoint from the project or a trusted experiment output directory."""
    if not path.is_file():
        raise FileNotFoundError(f"Model unavailable: {path}")
    if path.suffix == ".pt":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        allowed = NEURAL_MODELS
    elif path.suffix == ".joblib":
        import joblib

        checkpoint = joblib.load(path)
        allowed = TABULAR_MODELS
    else:
        raise ValueError("Expected a trusted .pt or .joblib checkpoint")
    schema = checkpoint.get("feature_schema")
    size = FEATURE_SIZES.get(schema)
    if size is None or checkpoint.get("frames") != FRAMES or checkpoint.get("input_size") != size:
        raise ValueError("Checkpoint is incompatible with its declared feature schema")
    name = checkpoint["architecture"]
    classes = checkpoint["classes"]
    if not isinstance(classes, (list, tuple)) or len(classes) < 2 or not all(
            isinstance(label, str) for label in classes):
        raise ValueError("Invalid checkpoint class list")
    allowed_classes = set(classes) <= set(LABELS)
    if checkpoint.get("class_schema") == RESEARCH_CLASS_SCHEMA:
        allowed_classes = allow_research and all(valid_research_label(label) for label in classes)
    if name not in allowed or len(set(classes)) != len(classes) or not allowed_classes:
        raise ValueError("Unsupported checkpoint model or vocabulary")
    if name in TABULAR_MODELS:
        model = checkpoint["estimator"]
        if model.n_features_in_ != FRAMES * size or not np.array_equal(model.classes_, np.arange(len(classes))):
            raise ValueError("Tabular checkpoint has incompatible input shape or class ordering")
    else:
        model = build_model(name, size, len(classes))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    return DynamicModel(name, classes, schema, model)
