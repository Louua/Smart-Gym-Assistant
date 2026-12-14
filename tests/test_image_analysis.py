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


def _run_autodetect(kps: dict[str, Keypoint]):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    pose_frame = PoseFrame(frame_idx=0, timestamp_s=0.0, keypoints=kps)
    with patch("core.image_analysis.PoseEstimator") as mock_cls:
        instance = mock_cls.return_value
        instance.process_frame.return_value = pose_frame
        instance.draw_skeleton.side_effect = lambda frame, *args, **kwargs: frame
        return analyze_exercise_image(img, exercise_hint="Auto-Detect")


def test_autodetect_squat_with_bent_elbows_still_detects_squats():
    # Simulates a barbell/goblet squat where elbows are bent (< 90°) AND knees/hips are flexed.
    kps = {
        "left_shoulder": Keypoint(0.45, 0.35, 0.95),
        "right_shoulder": Keypoint(0.55, 0.35, 0.95),
        "left_elbow": Keypoint(0.45, 0.45, 0.95),
        "right_elbow": Keypoint(0.55, 0.45, 0.95),
        "left_wrist": Keypoint(0.45, 0.36, 0.95),
        "right_wrist": Keypoint(0.55, 0.36, 0.95),
        "left_hip": Keypoint(0.40, 0.62, 0.95),
        "right_hip": Keypoint(0.42, 0.62, 0.95),
        "left_knee": Keypoint(0.56, 0.65, 0.95),
        "right_knee": Keypoint(0.58, 0.65, 0.95),
        "left_ankle": Keypoint(0.48, 0.88, 0.95),
        "right_ankle": Keypoint(0.50, 0.88, 0.95),
    }
    res = _run_autodetect(kps)
    assert res.detected_exercise == "Squats"


def test_autodetect_front_view_squat_uses_thigh_drop():
    # Front-view squat: 2D knee angle looks wide (~155°), but hips dropped near knee height.
    kps = {
        "left_shoulder": Keypoint(0.44, 0.35, 0.95),
        "right_shoulder": Keypoint(0.56, 0.35, 0.95),
        "left_elbow": Keypoint(0.42, 0.44, 0.95),
        "right_elbow": Keypoint(0.58, 0.44, 0.95),
        "left_wrist": Keypoint(0.46, 0.37, 0.95),
        "right_wrist": Keypoint(0.54, 0.37, 0.95),
        "left_hip": Keypoint(0.46, 0.60, 0.95),
        "right_hip": Keypoint(0.54, 0.60, 0.95),
        "left_knee": Keypoint(0.43, 0.66, 0.95),
        "right_knee": Keypoint(0.57, 0.66, 0.95),
        "left_ankle": Keypoint(0.45, 0.88, 0.95),
        "right_ankle": Keypoint(0.55, 0.88, 0.95),
    }
    res = _run_autodetect(kps)
    assert res.detected_exercise == "Squats"


def test_autodetect_bicep_curl():
    res = _run_autodetect(_make_pose_frame(knee_bent=False, elbow_bent=True).keypoints)
    assert res.detected_exercise == "Bicep Curls"


def test_autodetect_horizontal_pushup_not_misclassified_as_curl():
    # Horizontal torso (trunk_lean ~ 85°) with bent elbows -> should NOT be Bicep Curls.
    kps = {
        "left_shoulder": Keypoint(0.30, 0.60, 0.95),
        "right_shoulder": Keypoint(0.30, 0.60, 0.95),
        "left_elbow": Keypoint(0.30, 0.72, 0.95),
        "right_elbow": Keypoint(0.30, 0.72, 0.95),
        "left_wrist": Keypoint(0.38, 0.82, 0.95),
        "right_wrist": Keypoint(0.38, 0.82, 0.95),
        "left_hip": Keypoint(0.55, 0.62, 0.95),
        "right_hip": Keypoint(0.55, 0.62, 0.95),
        "left_knee": Keypoint(0.72, 0.66, 0.95),
        "right_knee": Keypoint(0.72, 0.66, 0.95),
        "left_ankle": Keypoint(0.88, 0.72, 0.95),
        "right_ankle": Keypoint(0.88, 0.72, 0.95),
    }
    res = _run_autodetect(kps)
    assert res.detected_exercise == "Other / Horizontal Posture"


def test_autodetect_neutral_standing():
    res = _run_autodetect(_make_pose_frame(knee_bent=False, elbow_bent=False).keypoints)
    assert res.detected_exercise == "Standing / Neutral Posture"


def test_autodetect_front_view_squat_with_wide_knee_angle_and_bent_elbows():
    # Even if 2D knee angle looks >= 155° in front view and elbows are bent holding a bar,
    # dropped hips (thigh_vertical_ratio < 0.72) must classify as Squats, not Bicep Curls.
    kps = {
        "left_shoulder": Keypoint(0.44, 0.36, 0.95),
        "right_shoulder": Keypoint(0.56, 0.36, 0.95),
        "left_elbow": Keypoint(0.43, 0.48, 0.95),
        "right_elbow": Keypoint(0.57, 0.48, 0.95),
        "left_wrist": Keypoint(0.44, 0.38, 0.95),
        "right_wrist": Keypoint(0.56, 0.38, 0.95),
        "left_hip": Keypoint(0.46, 0.62, 0.95),
        "right_hip": Keypoint(0.54, 0.62, 0.95),
        "left_knee": Keypoint(0.45, 0.69, 0.95),
        "right_knee": Keypoint(0.55, 0.69, 0.95),
        "left_ankle": Keypoint(0.45, 0.89, 0.95),
        "right_ankle": Keypoint(0.55, 0.89, 0.95),
    }
    res = _run_autodetect(kps)
    assert res.detected_exercise == "Squats"


def test_image_analysis_with_real_skeleton_drawing():
    """Regression: draw_skeleton must accept the arguments analyze_exercise_image passes.

    Only pose inference is mocked; the real drawing code runs (it crashed with a TypeError before).
    """
    from core.pose_estimator import PoseEstimator

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch.object(PoseEstimator, "process_frame", return_value=_make_pose_frame(knee_bent=True)):
        result = analyze_exercise_image(img, exercise_hint="Auto-Detect")

    assert result.detected is True
    assert result.annotated_bgr.shape == img.shape
    assert not np.array_equal(result.annotated_bgr, img), "skeleton overlay should be drawn"


def test_out_of_frame_legs_are_not_reported_as_zero():
    """Low-visibility legs must be omitted, not turned into a fake 0 deg 'deep squat'."""
    from core.pose_estimator import PoseEstimator

    frame = _make_pose_frame()
    for name in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
        kp = frame.keypoints[name]
        frame.keypoints[name] = Keypoint(kp.x, kp.y, 0.05)

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch.object(PoseEstimator, "process_frame", return_value=frame):
        result = analyze_exercise_image(img, exercise_hint="Squats")

    assert "knee_angle" not in result.angles
    assert "elbow_angle" in result.angles
    assert "Legs Not Fully Visible" in result.posture_summary
