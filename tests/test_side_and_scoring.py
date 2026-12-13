"""Tests for auto side selection stability, session scoring, and overlay text safety."""

from core.exercises.squat import SquatExercise
from core.models import Keypoint, PoseFrame
from core.pipeline import WorkoutPipeline
from core.pose_estimator import _ascii


JOINTS = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
SIDE_POS = {
    "shoulder": (0.50, 0.25), "elbow": (0.50, 0.40), "wrist": (0.50, 0.50),
    "hip": (0.50, 0.55), "knee": (0.50, 0.72), "ankle": (0.50, 0.90),
}


def _frame(idx: int, left_vis: float, right_vis: float) -> PoseFrame:
    kps = {}
    for j in JOINTS:
        x, y = SIDE_POS[j]
        kps[f"left_{j}"] = Keypoint(x, y, left_vis)
        kps[f"right_{j}"] = Keypoint(x + 0.01, y, right_vis)
    return PoseFrame(frame_idx=idx, timestamp_s=idx / 30.0, keypoints=kps)


def test_auto_side_does_not_flip_on_single_noisy_frames():
    squat = SquatExercise()
    sides = []
    for i in range(60):
        # Left is clearly better, but every 5th frame right is momentarily higher.
        frame = _frame(i, 0.55, 0.9) if i % 5 == 4 else _frame(i, 0.9, 0.6)
        squat.update(frame, 640, 480, side_override="auto")
        sides.append(squat.active_side)

    assert set(sides) == {"left"}


def test_manual_side_override_is_respected():
    squat = SquatExercise()
    squat.update(_frame(0, 0.95, 0.5), 640, 480, side_override="right")
    assert squat.active_side == "right"


class _StubSource:
    fps = 30.0
    file_path = "stub.mp4"


class _StubPose:
    def close(self):
        pass


def test_session_without_reps_scores_zero():
    pipeline = WorkoutPipeline(
        exercise=SquatExercise(),
        source=_StubSource(),
        config={},
        pose_estimator=_StubPose(),
    )
    summary = pipeline.compute_session_result().summary

    assert summary["stability"] == 0.0
    assert summary["overall_form"] == 0.0


def test_overlay_text_is_ascii_only():
    text = _ascii("Go lower — squat depth not reached | Knee: 85.0°")
    assert text == "Go lower - squat depth not reached | Knee: 85.0 deg"
    assert text.isascii()
