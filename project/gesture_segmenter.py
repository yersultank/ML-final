"""Find isolated gestures between observed hand-down intervals."""
from dataclasses import dataclass

import numpy as np


SEGMENTER_VERSION = "shoulder_rest_v1"


@dataclass(frozen=True)
class SegmentSettings:
    rest_offset: float = 1.1  # Shoulder widths below the shoulder midpoint.
    rest_seconds: float = 0.35
    start_frames: int = 3
    min_seconds: float = 0.4
    max_seconds: float = 5.0
    min_frames: int = 10
    max_frames: int = 600


class GestureSegmenter:
    """Consume unmirrored V2 frames and emit one bounded clip after confirmed rest."""

    def __init__(self, settings=SegmentSettings()):
        self.settings = settings
        self.reset()

    def reset(self):
        self.line_y = None
        self._last_stamp = None
        self._size = None
        self._wait_for_rest()

    def _wait_for_rest(self, rejection=""):
        self.state = "WAIT FOR REST"
        self.rejection = rejection
        self._frames = []
        self._active_sides = set()
        self._down_since = None
        self._last_up = None

    def _wrist_positions(self, points, visibility, width, height):
        shoulders = points[[11, 12], :2]
        if np.isfinite(shoulders).all() and np.all(visibility[[11, 12]] >= .5):
            span = float(np.linalg.norm((shoulders[0] - shoulders[1]) * [width / height, 1]))
            if span > .02:
                line = min(float(shoulders[:, 1].mean()) + self.settings.rest_offset * span, .97)
                self.line_y = line if self.line_y is None else .9 * self.line_y + .1 * line
                y = {}
                for hand, wrist in ((33, 15), (54, 16)):
                    if visibility[hand] >= .5 and np.isfinite(points[hand]).all():
                        y[hand] = points[hand, 1]
                    elif visibility[wrist] >= .5 and np.isfinite(points[wrist]).all():
                        y[hand] = points[wrist, 1]
                return y
        self.line_y = None
        return {}

    def update(self, stamp, points, visibility, width, height):
        if not np.isfinite(stamp) or width <= 0 or height <= 0:
            raise ValueError("Expected a finite timestamp and positive camera dimensions")
        if self._size != (width, height):
            self.reset()
            self._size = (width, height)
        if self._last_stamp is not None:
            if stamp <= self._last_stamp:
                raise ValueError("Gesture timestamps must be increasing")
            if stamp - self._last_stamp > self.settings.rest_seconds:
                self._wait_for_rest("Capture interrupted; retry")
        self._last_stamp = stamp
        positions = self._wrist_positions(points, visibility, width, height)
        raised = {side for side, y in positions.items() if y < self.line_y}
        lowered = positions.keys() - raised

        if self.state == "WAIT FOR REST":
            if not lowered or raised:
                self._down_since = None
            elif self._down_since is None:
                self._down_since = stamp
            elif stamp - self._down_since >= self.settings.rest_seconds:
                self.state = "READY"
                self.rejection = ""
            return None

        frame = (stamp, points.copy(), visibility.copy())
        if self.state == "READY":
            if not raised:
                self._frames.clear()
                self._active_sides.clear()
                if not positions:
                    self._wait_for_rest()
                return None
            self._frames.append(frame)
            self._active_sides.update(raised)
            self._last_up = len(self._frames)
            if len(self._frames) >= self.settings.start_frames:
                self.state = "RECORDING"
                self._down_since = None
            return None

        self._frames.append(frame)
        if raised:
            self._active_sides.update(raised)
            self._last_up = len(self._frames)
        if stamp - self._frames[0][0] > self.settings.max_seconds or len(self._frames) > self.settings.max_frames:
            self._wait_for_rest("Gesture timed out; lower hands and retry")
        elif not raised and self._active_sides <= lowered:
            if self._down_since is None:
                self._down_since = stamp
            elif stamp - self._down_since >= self.settings.rest_seconds:
                clip = self._frames[:self._last_up]
                if len(clip) < self.settings.min_frames or clip[-1][0] - clip[0][0] < self.settings.min_seconds:
                    self._wait_for_rest("Gesture too short; retry")
                else:
                    self._wait_for_rest()
                    self.state = "READY"  # This clip already completed a full rest interval.
                    return clip
        else:
            self._down_since = None
        return None
