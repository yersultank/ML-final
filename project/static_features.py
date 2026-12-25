"""Feature projections shared by static pilot training and inference."""
import joblib
import numpy as np

XYZ_SCHEMA = "static_wrist_xyz_63_v1"
XY_SCHEMA = "static_wrist_xy_42_v1"
AUGMENTATION_VERSION = "static_xy_landmark_jitter_v1"
FEATURE_SIZES = {XYZ_SCHEMA: 63, XY_SCHEMA: 42}


def project_features(base, schema):
    if base.shape[-1] != 63 or schema not in FEATURE_SIZES:
        raise ValueError("Expected the 63-feature static base and a known schema")
    if schema == XYZ_SCHEMA:
        return base
    points = base.reshape(*base.shape[:-1], 21, 3)[..., :2]
    # Renormalize without Z so the 2D representation cannot encode depth through scale.
    scale = np.linalg.norm(points, axis=-1).max(axis=-1, keepdims=True)[..., None]
    return np.divide(points, scale, out=np.zeros_like(points), where=scale > 1e-6).reshape(
        *base.shape[:-1], 42)


def augment_static(base, rng):
    """Slight bounded XY landmark jitter without reflection or wrist displacement."""
    points = base.reshape(-1, 21, 3).copy()
    noise = rng.uniform(-.015, .015, size=(*points.shape[:2], 2))
    noise[:, 0] = 0
    points[..., :2] += noise
    scale = np.linalg.norm(points, axis=-1).max(axis=-1)[:, None, None]
    return (points / scale).reshape(base.shape)


def load_static_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"Model unavailable: {path}")
    saved = joblib.load(path)
    if isinstance(saved, dict):
        schema, estimator = saved["feature_schema"], saved["estimator"]
    else:
        schema, estimator = XYZ_SCHEMA, saved
    if schema not in FEATURE_SIZES or estimator.n_features_in_ != FEATURE_SIZES[schema]:
        raise ValueError("Checkpoint is incompatible with its static feature schema")
    return estimator, schema
