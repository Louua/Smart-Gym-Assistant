"""Base class and FSM abstractions for exercise analysis.

Ensures strict separation of mathematical trajectory assessment from presentation.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
from typing import Dict, List, Any
from core.models import PoseFrame, FrameResult, RepEvent
from core.geometry import select_side

# Number of recent frames used to pick the tracked body side in 'auto' mode (~1 s at 30 FPS).
SIDE_HISTORY_FRAMES = 30


class Exercise(ABC):
    """Abstract base class for all exercise trackers."""

    def __init__(self, name: str, config: Dict[str, Any] | None = None) -> None:
        self.name = name
        self.config = config or {}
        self.reps: List[RepEvent] = []
        self.rejected_attempts: int = 0
        self.current_state: str = "INIT"
        self._rep_start_s: float = 0.0
        self._rep_min_angle: float = 999.0
        self._rep_max_angle: float = -999.0
        self._rep_issues: set[str] = set()
        # The FSM only starts counting once the start position (standing / arm extended)
        # has been observed, so a video that begins mid-movement is not a false reject.
        self._armed: bool = False
        self._side_history: deque[PoseFrame] = deque(maxlen=SIDE_HISTORY_FRAMES)
        self.active_side: str | None = None

    def _resolve_side(self, frame: PoseFrame, side_override: str = "auto") -> str:
        """Pick the tracked side using recent visibility history so it does not flip frame to frame."""
        if frame.keypoints:
            self._side_history.append(frame)
        self.active_side = select_side(frame, side_override, recent_frames=list(self._side_history))
        return self.active_side

    @property
    def rep_count(self) -> int:
        """Count of valid completed repetitions."""
        return sum(1 for r in self.reps if r.valid)

    @abstractmethod
    def update(
        self,
        frame: PoseFrame,
        image_width: int,
        image_height: int,
        side_override: str = "auto",
    ) -> FrameResult:
        """Process a single frame and update the repetition FSM."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset state and counters for a new workout."""
        self.reps.clear()
        self.rejected_attempts = 0
        self.current_state = "INIT"
        self._rep_start_s = 0.0
        self._rep_min_angle = 999.0
        self._rep_max_angle = -999.0
        self._rep_issues.clear()
        self._armed = False
        self._side_history.clear()
        self.active_side = None
