"""Versioned ablations on the unchanged V2 body-normalized representation."""
import numpy as np

from prepare_dynamic_dataset import FEATURE_COUNT, POSE_IDS, sequence_features
from sequence_features import clip_arrays

FRAMES = 30
BASE_SCHEMA = "v2_body_mask_196"
XY_SCHEMA = "v2_body_xy_98_v1"
GEOMETRY_SCHEMA = "v2_geometry_v1"
VELOCITY_SCHEMA = "v2_wrist_velocity_v1"
COMBINED_SCHEMA = "v2_geometry_velocity_v1"
AUGMENTATION_VERSION = "v2_masked_spatial_v1"
FEATURE_SIZES = {
    BASE_SCHEMA: FEATURE_COUNT,
    XY_SCHEMA: FEATURE_COUNT // 2,
    GEOMETRY_SCHEMA: FEATURE_COUNT + 2 * 14,
    VELOCITY_SCHEMA: FEATURE_COUNT + 2 * 3,
    COMBINED_SCHEMA: FEATURE_COUNT + 2 * (14 + 3),
}
FIRST_HAND = len(POSE_IDS)
ANGLE_TRIPLETS = np.array([(1, 2, 3), (5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)])
FINGERTIPS = [4, 8, 12, 16, 20]


def base_landmarks(base):
    """View the leading 196 columns as (frame, landmark, x/y/z/presence)."""
    return base[..., :FEATURE_COUNT].reshape(*base.shape[:-1], -1, 4)


def validate_base(base):
    if not np.isfinite(base).all():
        raise ValueError("Nonfinite base features")
    landmarks = base_landmarks(base)
    mask = landmarks[..., 3]
    if not np.all((mask == 0) | (mask == 1)) or np.any(landmarks[..., :3][mask == 0]):
        raise ValueError("Expected binary presence masks and zero coordinates where landmarks are missing")
    hands = mask[..., FIRST_HAND:].reshape(*mask.shape[:-1], 2, 21)
    if np.any(hands != hands[..., :1]):
        raise ValueError("Expected complete-hand validity masks")


def augment_base(base, rng):
    """Perturb observed hand coordinates only, retaining every original validity bit."""
    landmarks = base_landmarks(base.copy())
    for start in (FIRST_HAND, FIRST_HAND + 21):
        hand = landmarks[:, start:start+21]
        valid = hand[:, :, 3] == 1
        offset = rng.uniform(-.04, .04, size=2)
        jitter = rng.uniform(-.005, .005, size=(21, 3))
        jitter[:, :2] += offset
        jitter[0, 2] = 0  # Wrist depth is the local hand origin.
        hand[:, :, :3] += np.where(valid[..., None], jitter, 0)
    return landmarks.reshape(base.shape)


def hand_geometry(xyz, visible):
    """Five joint cosines, five wrist-tip distances, palm normal and its mask."""
    a, b, c = (xyz[:, ANGLE_TRIPLETS[:, i]] for i in range(3))
    u, v = a - b, c - b
    norms = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    angles = np.divide((u * v).sum(axis=-1), norms, out=np.zeros_like(norms), where=norms > 1e-8)
    offsets = xyz[:, FINGERTIPS] - xyz[:, :1]
    distances = np.linalg.norm(offsets, axis=-1)
    normal = np.cross(xyz[:, 5] - xyz[:, 0], xyz[:, 17] - xyz[:, 0])
    scale = np.linalg.norm(normal, axis=-1)
    normal_ok = visible & (scale > 1e-8)
    normal = np.divide(normal, scale[:, None], out=np.zeros_like(normal), where=normal_ok[:, None])
    return np.column_stack((np.clip(angles, -1, 1) * visible[:, None],
                            distances * visible[:, None], normal, normal_ok))


def wrist_velocity(wrist, visible):
    """XY displacement per unit normalized clip phase, with adjacent-frame support."""
    valid = visible[1:] & visible[:-1]
    velocity = np.zeros((len(wrist), 3), dtype=np.float32)
    velocity[1:, :2] = np.diff(wrist[:, :2], axis=0) * (len(wrist) - 1) * valid[:, None]
    velocity[1:, 2] = valid
    return velocity


def extend_features(base, schema):
    if schema not in FEATURE_SIZES or base.shape != (FRAMES, FEATURE_COUNT):
        raise ValueError("Unsupported feature schema or base feature shape")
    if schema == BASE_SCHEMA:
        return base
    landmarks = base_landmarks(base)
    if schema == XY_SCHEMA:
        return landmarks[..., :2].reshape(FRAMES, -1).copy()
    parts = [base]
    for start in (FIRST_HAND, FIRST_HAND + 21):
        hand = landmarks[:, start:start+21]
        visible = hand[:, 0, 3].astype(bool)
        if schema in (GEOMETRY_SCHEMA, COMBINED_SCHEMA):
            parts.append(hand_geometry(hand[:, :, :3], visible))
        if schema in (VELOCITY_SCHEMA, COMBINED_SCHEMA):
            parts.append(wrist_velocity(hand[:, 0, :3], visible))
    return np.concatenate(parts, axis=1).astype(np.float32)


def clip_features(buffer, width, height, schema):
    points, visibility, times = clip_arrays(buffer)
    base = sequence_features(points, times, width, height, visibility, frames=FRAMES)
    return extend_features(base, schema)
