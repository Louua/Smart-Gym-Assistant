"""Module: Single-Image Exercise & Posture Analysis.

Analyzes a static uploaded image using MediaPipe Pose (static_image_mode=True)
and Euclidean joint geometry to identify exercise posture, compute angles,
and generate actionable explanations and coaching solutions.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List
import math
import numpy as np

from core.pose_estimator import PoseEstimator
from core.geometry import angle_between, denormalize_point, trunk_inclination, select_side

# Joints below this MediaPipe visibility are treated as not measurable (e.g. out of frame).
MIN_JOINT_VISIBILITY = 0.5


@dataclass
class ImageAnalysisResult:
    """Structured result for single-image exercise analysis."""

    annotated_bgr: np.ndarray
    detected: bool
    side_used: str
    detected_exercise: str
    posture_summary: str
    angles: Dict[str, float] = field(default_factory=dict)
    explanations: List[str] = field(default_factory=list)
    solutions: List[str] = field(default_factory=list)


def analyze_exercise_image(
    bgr_image: np.ndarray,
    exercise_hint: str = "Auto-Detect",
    side_override: str = "auto",
) -> ImageAnalysisResult:
    """Run pose estimation and biomechanical analysis on a single BGR image."""
    h, w = bgr_image.shape[:2]
    estimator = PoseEstimator(static_image_mode=True)
    try:
        pose_frame = estimator.process_frame(bgr_image, frame_idx=0, timestamp_s=0.0)
        if pose_frame.keypoints is None:
            return ImageAnalysisResult(
                annotated_bgr=bgr_image.copy(),
                detected=False,
                side_used="none",
                detected_exercise="Unknown",
                posture_summary="No person was detected clearly in the uploaded image.",
                explanations=[
                    "MediaPipe Pose could not locate full-body landmarks in this frame."
                ],
                solutions=[
                    "Ensure your full body (head to ankles) is visible inside the frame.",
                    "Use bright, even lighting and avoid strong backlighting behind you.",
                    "Try a clear side or 45-degree angle against a plain background.",
                ],
            )

        side = select_side(pose_frame, side_override=side_override)
        kps = pose_frame.keypoints

        def pt(joint: str) -> tuple[float, float] | None:
            """Pixel coordinates of a joint, or None if missing / not confidently visible."""
            kp = kps.get(f"{side}_{joint}")
            if kp is None or kp.visibility < MIN_JOINT_VISIBILITY:
                return None
            return denormalize_point(kp, w, h)

        def safe_angle(fn, *points) -> float:
            if any(p is None for p in points):
                return math.nan
            return fn(*points)

        shoulder = pt("shoulder")
        elbow = pt("elbow")
        wrist = pt("wrist")
        hip = pt("hip")
        knee = pt("knee")
        ankle = pt("ankle")

        raw_angles = {
            "knee_angle": safe_angle(angle_between, hip, knee, ankle),
            "hip_angle": safe_angle(angle_between, shoulder, hip, knee),
            "elbow_angle": safe_angle(angle_between, shoulder, elbow, wrist),
            "trunk_lean": safe_angle(trunk_inclination, shoulder, hip),
        }
        # Only report angles that could actually be measured (no fake 0.0 values).
        angles = {k: round(v, 1) for k, v in raw_angles.items() if not math.isnan(v)}
        knee_a = angles.get("knee_angle")
        hip_a = angles.get("hip_angle")
        elbow_a = angles.get("elbow_angle")
        trunk_a = angles.get("trunk_lean")

        explanations: List[str] = []
        solutions: List[str] = []

        # Determine exercise context
        if exercise_hint in ("Squats", "Bicep Curls"):
            detected_exercise = exercise_hint
        else:
            if knee_a is not None and knee_a < 145.0:
                detected_exercise = "Squats"
            elif knee_a is None and hip_a is not None and hip_a < 130.0:
                # Feet out of frame: a strongly flexed hip still indicates a squat.
                detected_exercise = "Squats"
            elif elbow_a is not None and elbow_a < 135.0:
                detected_exercise = "Bicep Curls"
            else:
                detected_exercise = "Standing / Neutral Posture"

        if detected_exercise == "Squats" and knee_a is None:
            posture_summary = "Squat Detected — Legs Not Fully Visible"
            explanations.append(
                "The hip, knee and ankle on the tracked side are not all clearly visible, "
                "so the knee angle (squat depth) cannot be measured."
            )
            if hip_a is not None:
                explanations.append(f"Hip angle is {hip_a}°, which indicates a squatting posture.")
            solutions.append("Step back so your whole body (head to feet) fits in the frame, ideally in a side view.")
        elif detected_exercise == "Bicep Curls" and elbow_a is None:
            posture_summary = "Arm Not Fully Visible"
            explanations.append(
                "The shoulder, elbow and wrist on the tracked side are not all clearly visible, "
                "so the elbow angle cannot be measured."
            )
            solutions.append("Turn so the working arm faces the camera, or set 'Body Side' to the visible arm.")
        elif detected_exercise == "Squats":
            if knee_a <= 100.0:
                posture_summary = "Bottom / Deep Squat Position Detected"
                explanations.append(
                    f"Knee angle is {knee_a}° (<= 100°), indicating full squat depth."
                )
            elif knee_a < 150.0:
                posture_summary = "Mid-Squat / Descending Position Detected"
                explanations.append(
                    f"Knee angle is {knee_a}° — partial squat depth (target <= 100° for full depth)."
                )
                solutions.append(
                    "Sit your hips back and down slightly further if your knees and ankles feel comfortable."
                )
            elif knee_a < 160.0:
                posture_summary = "Near-Standing / Top of Squat Detected"
                explanations.append(
                    f"Knee angle is {knee_a}° — almost upright (full lockout is >= 160°)."
                )
                solutions.append("Finish each rep by fully extending your hips and knees at the top.")
            else:
                posture_summary = "Standing / Top Squat Position Detected"
                explanations.append(
                    f"Knee angle is {knee_a}° (>= 160°), indicating full upright extension."
                )

            if trunk_a is None:
                pass
            elif trunk_a > 45.0:
                explanations.append(
                    f"Forward trunk lean is {trunk_a}° (> 45° threshold), placing extra load on the lower back."
                )
                solutions.append(
                    "Keep your chest proud, brace your core, and try elevating your heels slightly or widening your stance."
                )
            else:
                explanations.append(
                    f"Torso alignment looks balanced with {trunk_a}° trunk lean (<= 45°)."
                )

        elif detected_exercise == "Bicep Curls":
            if elbow_a <= 50.0:
                posture_summary = "Peak Flexion (Top of Bicep Curl) Detected"
                explanations.append(
                    f"Elbow angle is {elbow_a}° (<= 50°), showing full bicep contraction."
                )
            elif elbow_a < 150.0:
                posture_summary = "Mid-Curl Position Detected"
                explanations.append(
                    f"Elbow angle is {elbow_a}° — mid-range of the curl (peak target <= 50°, full extension >= 150°)."
                )
                solutions.append(
                    "Keep your upper arm pinned to your side and curl smoothly up toward your shoulder without swinging."
                )
            else:
                posture_summary = "Extended Arm (Start/Finish of Curl) Detected"
                explanations.append(
                    f"Elbow angle is {elbow_a}° (>= 150°), indicating full controlled extension."
                )

            if trunk_a is not None and trunk_a > 20.0:
                explanations.append(
                    f"Torso lean is {trunk_a}° — you may be using momentum to lift the weight."
                )
                solutions.append(
                    "Stand tall with ribs stacked over hips (or sit against a bench) and lower the weight slightly if needed."
                )

        else:
            posture_summary = "Neutral Standing / General Exercise Posture"
            measured = ", ".join(
                f"{label} {angles[key]}°"
                for key, label in (("knee_angle", "knee"), ("elbow_angle", "elbow"), ("trunk_lean", "trunk lean"))
                if key in angles
            )
            explanations.append(
                f"Detected upright alignment: {measured}." if measured else "Detected an upright posture."
            )
            solutions.append(
                "Select 'Squats' or 'Bicep Curls' above—or upload a frame mid-movement—for exercise-specific biomechanical coaching."
            )

        if not solutions:
            solutions.append(
                "Form looks solid in this frame! Keep controlled tempo and steady breathing throughout the set."
            )

        annotated = estimator.draw_skeleton(
            bgr_image.copy(),
            pose_frame,
            active_side=side,
            angles=angles,
            state=detected_exercise.upper(),
            rep_count=None,  # a still image has no repetitions
        )

        return ImageAnalysisResult(
            annotated_bgr=annotated,
            detected=True,
            side_used=side,
            detected_exercise=detected_exercise,
            posture_summary=posture_summary,
            angles=angles,
            explanations=explanations,
            solutions=solutions,
        )
    finally:
        estimator.close()
