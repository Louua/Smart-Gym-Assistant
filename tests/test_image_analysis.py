"""Unit tests for single-image exercise analysis."""

from unittest.mock import patch
import numpy as np

from core.image_analysis import analyze_exercise_image
from core.models import Keypoint, PoseFrame


def _make_pose_frame(knee_bent: bool = False, elbow_bent: bool = False) -> PoseFrame:
    """Create a synthetic PoseFrame with 12 core landmarks."""
    hip_y = 0.50 if not knee_bent else 0.62
    knee_x = 0.50 if not knee_bent else 0.58
    wrist_y = 0.45 if not elbow_bent else 0.28
    kps = {
        "left_shoulder": Keypoint(0.48, 0.25, 0.95),
        "right_shoulder": Keypoint(0.52, 0.25, 0.95),
        "left_elbow": Keypoint(0.47, 0.36, 0.95),
        "right_elbow": Keypoint(0.53, 0.36, 0.95),
        "left_wrist": Keypoint(0.47, wrist_y, 0.95),
        "right_wrist": Keypoint(0.53, wrist_y, 0.95),
        "left_hip": Keypoint(0.48, hip_y, 0.95),
        "right_hip": Keypoint(0.52, hip_y, 0.95),
        "left_knee": Keypoint(knee_x, 0.68, 0.95),
        "right_knee": Keypoint(knee_x, 0.68, 0.95),
        "left_ankle": Keypoint(0.48, 0.88, 0.95),
        "right_ankle": Keypoint(0.52, 0.88, 0.95),
    }
    return PoseFrame(frame_idx=0, timestamp_s=0.0, keypoints=kps)


def test_blank_image_returns_not_detected():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = analyze_exercise_image(blank, exercise_hint="Auto-Detect")
    assert result.detected is False
    assert result.detected_exercise == "Unknown"
    assert len(result.explanations) >= 1
    assert len(result.solutions) >= 1


def test_squat_image_analysis_computes_angles_and_feedback():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    pose_frame = _make_pose_frame(knee_bent=True)

    with patch("core.image_analysis.PoseEstimator") as mock_cls:
        instance = mock_cls.return_value
        instance.process_frame.return_value = pose_frame
        instance.draw_skeleton.side_effect = lambda frame, *args, **kwargs: frame

        result = analyze_exercise_image(img, exercise_hint="Squats")

    assert result.detected is True
    assert result.detected_exercise == "Squats"
    assert "knee_angle" in result.angles
    assert "trunk_lean" in result.angles
    assert result.angles["knee_angle"] < 150.0
    assert len(result.explanations) >= 1
    assert len(result.solutions) >= 1


def test_curl_image_analysis_computes_angles_and_feedback():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    pose_frame = _make_pose_frame(elbow_bent=True)

    with patch("core.image_analysis.PoseEstimator") as mock_cls:
        instance = mock_cls.return_value
        instance.process_frame.return_value = pose_frame
        instance.draw_skeleton.side_effect = lambda frame, *args, **kwargs: frame

        result = analyze_exercise_image(img, exercise_hint="Bicep Curls")

    assert result.detected is True
    assert result.detected_exercise == "Bicep Curls"
    assert "elbow_angle" in result.angles
    assert len(result.explanations) >= 1
    assert len(result.solutions) >= 1
