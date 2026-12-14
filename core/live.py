"""Live camera coaching: runs the same pipeline as video files, one frame at a time.

The browser camera (via streamlit-webrtc) delivers frames on a background thread while the
Streamlit script reads the counters on its own thread, so all access goes through a lock.

    LiveCoach      - thread-safe holder used by the UI; creates a LiveSession on the first frame
    LiveSession    - one workout: pose estimator + tracker + exercise FSM + live statistics
    LiveSnapshot   - read-only copy of the current counters for the UI
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Tuple

import cv2
import numpy as np

from core.config import load_config
from core.exercises import create_exercise
from core.models import RepEvent, SessionResult
from core.pipeline import WorkoutPipeline
from core.pose_estimator import PoseEstimator
from core.video_input import VideoSource

# The angle plotted live and used for the rep FSM, per exercise.
PRIMARY_ANGLE = {"Squats": "knee", "Bicep Curls": "elbow"}

# Sessions shorter than this (about 1 s of video) are treated as noise, e.g. the
# one stray frame that can arrive just after the camera is stopped.
MIN_FRAMES_FOR_REPORT = 30

# Live frames are downscaled to this width before pose estimation to keep latency low.
LIVE_MAX_WIDTH = 640


class LiveFrameSource(VideoSource):
    """Metadata-only source for a live stream: frames are pushed in, not pulled."""

    file_path = "live camera"

    def __init__(self) -> None:
        self._fps = 0.0
        self._dims = (0, 0)

    def frames(self) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        return
        yield  # pragma: no cover - makes this a generator

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def dimensions(self) -> Tuple[int, int]:
        return self._dims

    @property
    def frame_count(self) -> int:
        return -1


@dataclass
class LiveSnapshot:
    """Counters the UI shows while the camera is running."""

    exercise: str
    rep_count: int
    rejected: int
    state: str
    feedback: List[str]
    angles: Dict[str, float]
    person_visible: bool
    fps: float
    elapsed_s: float
    frames: int
    angle_history: List[Tuple[float, float]] = field(default_factory=list)  # (time_s, angle)
    last_rep: RepEvent | None = None


class LiveSession:
    """One live workout. Not thread-safe on its own: use it through LiveCoach."""

    def __init__(
        self,
        exercise_name: str,
        config: Dict[str, Any] | None = None,
        side_override: str = "auto",
        mirror: bool = True,
        model_complexity: int = 1,
        clock: Callable[[], float] = time.perf_counter,
        pose_estimator: PoseEstimator | None = None,
    ) -> None:
        self.exercise_name = exercise_name
        self.config = config or load_config()
        self.mirror = mirror
        self._clock = clock
        self._source = LiveFrameSource()
        min_vis = float(self.config.get("visibility", {}).get("min_visibility", 0.5))
        self.pipeline = WorkoutPipeline(
            exercise=create_exercise(exercise_name, config=self.config),
            source=self._source,
            config=self.config,
            pose_estimator=pose_estimator
            or PoseEstimator(
                model_complexity=model_complexity,
                min_detection_confidence=min_vis,
                min_tracking_confidence=min_vis,
            ),
            side_override=side_override,
        )
        self._owns_estimator = pose_estimator is None
        self._t0: float | None = None
        self._frame_idx = 0
        self._last_result = None
        self._recent_times: deque[float] = deque(maxlen=30)
        self._angle_history: deque[Tuple[float, float]] = deque(maxlen=600)
        self._primary = PRIMARY_ANGLE.get(exercise_name, "knee")

    def process(self, bgr: np.ndarray) -> np.ndarray:
        """Analyse one camera frame and return it annotated with the skeleton and HUD."""
        now = self._clock()
        if self._t0 is None:
            self._t0 = now
        timestamp_s = now - self._t0

        if self.mirror:
            bgr = cv2.flip(bgr, 1)
        h, w = bgr.shape[:2]
        if w > LIVE_MAX_WIDTH:
            scale = LIVE_MAX_WIDTH / w
            bgr = cv2.resize(bgr, (LIVE_MAX_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = bgr.shape[:2]
        self._source._dims = (w, h)

        annotated, result = self.pipeline.process_frame(self._frame_idx, timestamp_s, bgr)
        self._frame_idx += 1
        self._last_result = result

        self._recent_times.append(now)
        if len(self._recent_times) >= 2:
            span = self._recent_times[-1] - self._recent_times[0]
            if span > 0:
                self._source._fps = (len(self._recent_times) - 1) / span

        angle = result.angles.get(self._primary)
        if angle is not None and not math.isnan(angle):
            self._angle_history.append((timestamp_s, float(angle)))
        return annotated

    def snapshot(self) -> LiveSnapshot:
        exercise = self.pipeline.exercise
        r = self._last_result
        elapsed = (self._clock() - self._t0) if self._t0 is not None else 0.0
        return LiveSnapshot(
            exercise=self.exercise_name,
            rep_count=exercise.rep_count,
            rejected=exercise.rejected_attempts,
            state=r.state if r else "WAITING",
            feedback=list(r.active_feedback) if r else [],
            angles={k: v for k, v in (r.angles if r else {}).items() if v is not None and not math.isnan(v)},
            person_visible=bool(r and r.mean_visibility > 0),
            fps=round(self._source.fps, 1),
            elapsed_s=elapsed,
            frames=self._frame_idx,
            angle_history=list(self._angle_history),
            last_rep=exercise.reps[-1] if exercise.reps else None,
        )

    def result(self) -> SessionResult:
        if self._source.fps <= 0:
            self._source._fps = 30.0
        return self.pipeline.compute_session_result()

    def close(self) -> None:
        if self._owns_estimator:
            self.pipeline.pose_estimator.close()


SessionFactory = Callable[[], LiveSession]


class LiveCoach:
    """Thread-safe front end shared by the camera thread and the Streamlit script.

    A LiveSession is created lazily on the first frame, so starting the camera
    always begins a fresh workout after finish() or reset().
    """

    def __init__(self, factory: SessionFactory | None = None) -> None:
        self._lock = threading.Lock()
        self._factory = factory
        self._session: LiveSession | None = None
        self.settings_key: Any = None

    def configure(self, factory: SessionFactory, settings_key: Any = None) -> None:
        """Use new settings (exercise, side, ...). Discards the current session."""
        with self._lock:
            self._close_locked()
            self._factory = factory
            self.settings_key = settings_key

    def process(self, bgr: np.ndarray) -> np.ndarray:
        with self._lock:
            if self._session is None:
                if self._factory is None:
                    return bgr
                self._session = self._factory()
            return self._session.process(bgr)

    def snapshot(self) -> LiveSnapshot | None:
        with self._lock:
            return self._session.snapshot() if self._session else None

    def reset(self) -> None:
        """Drop the current workout; the next frame starts a new one."""
        with self._lock:
            self._close_locked()

    def finish(self) -> SessionResult | None:
        """End the current workout and return its report (None if it was too short)."""
        with self._lock:
            session = self._session
            if session is None:
                return None
            result = session.result() if session._frame_idx >= MIN_FRAMES_FOR_REPORT else None
            self._close_locked()
            return result

    def _close_locked(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
