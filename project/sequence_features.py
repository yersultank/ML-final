"""Shared raw landmark representation, independent of camera and ML libraries."""
import numpy as np

SCHEMA_VERSION = 1
N_POINTS = 75  # pose 33; left hand 21; right hand 21
N_FRAMES = 30
POSE = slice(0, 33)
LEFT = slice(33, 54)
RIGHT = slice(54, 75)


def clip_arrays(frames):
    """Convert capture frames to V2 arrays and a clip-relative time origin."""
    if not frames:
        raise ValueError("No samples in clip")
    times, points, visibility = zip(*frames)
    stamps = np.asarray(times, dtype=np.float64)
    return (np.asarray(points, dtype=np.float32), np.asarray(visibility, dtype=np.float32),
            stamps - stamps[0])


def hand_detection_ratio(points):
    left = np.isfinite(points[:, LEFT]).all(axis=(1, 2))
    right = np.isfinite(points[:, RIGHT]).all(axis=(1, 2))
    return float((left | right).mean())


def extract_raw(results):
    """Preserve anatomical left/right, original camera coordinates, visibility."""
    points = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
    vis = np.zeros(N_POINTS, dtype=np.float32)
    for group, sl in ((results.pose_landmarks, POSE),
                      (results.left_hand_landmarks, LEFT),
                      (results.right_hand_landmarks, RIGHT)):
        if group is None or len(group.landmark) != sl.stop - sl.start:
            continue
        for i, lm in enumerate(group.landmark):
            points[sl.start + i] = (lm.x, lm.y, lm.z)
            vis[sl.start + i] = lm.visibility if sl == POSE else 1.
    return points, vis


def resample(points, visibility, times, n_frames=N_FRAMES):
    """Nearest-time resampling preserves missing detections without inventing joints."""
    points = np.asarray(points)
    visibility = np.asarray(visibility)
    times = np.asarray(times, dtype=float)
    if points.shape != (len(times), N_POINTS, 3) or visibility.shape != (len(times), N_POINTS):
        raise ValueError("Invalid landmark shapes")
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be strictly increasing")
    target = np.linspace(times[0], times[-1], n_frames)
    idx = np.searchsorted(times, target).clip(1, len(times)-1)
    idx -= (target - times[idx-1] <= times[idx] - target)
    return points[idx], visibility[idx]


def model_features(points, visibility, width, height):
    """225 coordinates + 75 detection masks + 33 pose visibility = 333.
    Normalize image XY using shoulder center/scale. Hand Z is wrist-relative,
    pose Z is hip-relative in MediaPipe; these are separate reference systems.
    Missing points are set to zero ONLY after creating validity masks.
    """
    p = np.array(points, dtype=np.float32, copy=True)
    if p.shape[-2:] != (N_POINTS, 3) or width <= 0 or height <= 0:
        raise ValueError("Invalid coordinates or image size")
    v = np.asarray(visibility, dtype=np.float32)
    if v.shape != p.shape[:-1]:
        raise ValueError("Invalid visibility shape")
    valid = np.isfinite(p).all(axis=-1)
    # Convert normalized y to width-relative units to correct aspect ratio.
    p[..., 1] *= height / width
    for frame, mask in zip(p.reshape(-1, N_POINTS, 3), valid.reshape(-1, N_POINTS)):
        if mask[11] and mask[12]:
            center = (frame[11, :2] + frame[12, :2]) / 2
            scale = max(float(np.linalg.norm(frame[11, :2]-frame[12, :2])), 0.05)
        else:
            # Fallback keeps geometry but does not claim position invariance.
            detected = frame[mask, :2]
            center = detected.mean(axis=0) if len(detected) else np.zeros(2)
            scale = max(float(np.max(np.linalg.norm(detected-center, axis=1))), .05) if len(detected) else 1.
        frame[:, :2] = (frame[:, :2] - center) / scale
        frame[:, 2] /= scale
        frame[~mask] = 0.
    return np.concatenate([p.reshape(*p.shape[:-2], -1), valid.astype(np.float32),
                           np.nan_to_num(v[..., :33], nan=0.)], axis=-1)
