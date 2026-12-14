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


def _upper_arm_vertical_angle(
    shoulder: tuple[float, float],
    elbow: tuple[float, float],
) -> float:
    """Angle (deg) of the upper arm (shoulder -> elbow) from straight-down vertical."""
    vx = elbow[0] - shoulder[0]
    vy = elbow[1] - shoulder[1]  # positive y is downward in image coordinates
    norm = math.hypot(vx, vy)
    if norm < 1e-7:
        return math.nan
    cos_theta = max(-1.0, min(1.0, vy / norm))
    return math.degrees(math.acos(cos_theta))


def _classify_exercise(
    kps: dict,
    side: str,
    w: int,
    h: int,
    knee_a: float | None,
    hip_a: float | None,
    elbow_a: float | None,
    trunk_a: float | None,
) -> str:
    """Classify the exercise in a static image using multi-joint biomechanical cues."""
    # 1. Horizontal torso (e.g. push-up, plank, bench press) is neither a squat nor a standing curl.
    if trunk_a is not None and trunk_a > 55.0:
        return "Other / Horizontal Posture"

    def get_pt(s: str, joint: str) -> tuple[float, float] | None:
        kp = kps.get(f"{s}_{joint}")
        if kp is None or kp.visibility < MIN_JOINT_VISIBILITY:
            return None
        return denormalize_point(kp, w, h)

    # Check both sides for arm & leg cues so an occluded/straight non-working side doesn't fool us.
    best_curl_elbow = elbow_a
    best_upper_arm_deg: float | None = None
    elbow_below_shoulder = False

    for s in (side, "right" if side == "left" else "left"):
        sh = get_pt(s, "shoulder")
        el = get_pt(s, "elbow")
        wr = get_pt(s, "wrist")
        if sh is not None and el is not None:
            ua_deg = _upper_arm_vertical_angle(sh, el)
            if not math.isnan(ua_deg) and (best_upper_arm_deg is None or ua_deg < best_upper_arm_deg):
                best_upper_arm_deg = ua_deg
            if el[1] > sh[1]:
                elbow_below_shoulder = True
            if wr is not None:
                el_ang = angle_between(sh, el, wr)
                if not math.isnan(el_ang) and (best_curl_elbow is None or el_ang < best_curl_elbow):
                    best_curl_elbow = el_ang

    # Compute thigh-to-shin vertical drop ratio (handles front-view squats where 2D knee angle foreshortens).
    hip_pt = get_pt(side, "hip")
    knee_pt = get_pt(side, "knee")
    ankle_pt = get_pt(side, "ankle")
    thigh_vertical_ratio: float | None = None
    if hip_pt is not None and knee_pt is not None and ankle_pt is not None:
        shin_dy = abs(ankle_pt[1] - knee_pt[1])
        thigh_dy = abs(knee_pt[1] - hip_pt[1])
        if shin_dy > 10.0:
            thigh_vertical_ratio = thigh_dy / shin_dy

    squat_score = 0.0
    curl_score = 0.0

    # --- Squat scoring ---
    if knee_a is not None:
        if knee_a <= 115.0:
            squat_score += 3.0
        elif knee_a < 148.0:
            squat_score += 2.0
        elif knee_a >= 160.0:
            squat_score -= 1.0

    if hip_a is not None:
        if hip_a <= 115.0:
            squat_score += 2.0
        elif hip_a < 145.0:
            squat_score += 1.0

    if thigh_vertical_ratio is not None and thigh_vertical_ratio < 0.70:
        squat_score += 2.0

    if trunk_a is not None and 18.0 <= trunk_a <= 55.0:
        squat_score += 1.0

    # --- Bicep Curl scoring ---
    # A standing bicep curl requires upright lower body; if knees/hips/thighs show a squat, penalize curl_score.
    lower_body_squatting = (
        (knee_a is not None and knee_a < 150.0)
        or (hip_a is not None and hip_a < 145.0)
        or (thigh_vertical_ratio is not None and thigh_vertical_ratio < 0.72)
    )

    if best_curl_elbow is not None and best_curl_elbow < 140.0 and elbow_below_shoulder:
        if best_curl_elbow <= 80.0:
            curl_score += 2.5
        else:
            curl_score += 1.5

        if best_upper_arm_deg is not None and best_upper_arm_deg <= 35.0:
            curl_score += 1.5
        elif best_upper_arm_deg is not None and best_upper_arm_deg > 55.0:
            # Arms held forward/horizontal (e.g. bodyweight squat arms out front) -> not a curl
            curl_score -= 1.5

    if lower_body_squatting:
        curl_score -= 2.5
        squat_score += 1.0
    else:
        if knee_a is not None and knee_a >= 155.0:
            curl_score += 1.0
        if trunk_a is not None and trunk_a <= 20.0:
            curl_score += 0.5

    # In a barbell/goblet squat, elbows are also bent; lower-body flexion must win.
    if squat_score >= 2.0 and squat_score >= curl_score:
        return "Squats"
    if curl_score >= 2.5 and curl_score > squat_score:
        return "Bicep Curls"
    return "Standing / Neutral Posture"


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
            detected_exercise = _classify_exercise(
                kps=kps,
                side=side,
                w=w,
                h=h,
                knee_a=knee_a,
                hip_a=hip_a,
                elbow_a=elbow_a,
                trunk_a=trunk_a,
            )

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

        elif detected_exercise == "Other / Horizontal Posture":
            posture_summary = "Horizontal / Floor Exercise Posture Detected"
            measured = ", ".join(
                f"{label} {angles[key]}°"
                for key, label in (("trunk_lean", "trunk lean"), ("elbow_angle", "elbow"), ("knee_angle", "knee"))
                if key in angles
            )
            explanations.append(
                f"Torso is nearly horizontal ({measured}), which looks like a floor/bench movement (e.g., push-up or plank) rather than a squat or bicep curl."
            )
            solutions.append(
                "Automated form coaching currently supports Squats and Bicep Curls. Upload a squat or bicep curl frame, or select the exercise manually above."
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
