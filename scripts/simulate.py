"""Step-by-step simulations of the Smart Gym Assistant algorithms.

Every simulation calls the real functions in `core/` with synthetic inputs, so the printed numbers
are exactly what the application computes. Output is Markdown, the same tables shown in
docs/HOW_IT_WORKS.md. Change the parameters to experiment:

    python -m scripts.simulate                      # run every simulation
    python -m scripts.simulate --section squat      # just one
    python -m scripts.simulate --section squat --bottom-max 90 --shallow-depth 105
    python -m scripts.simulate --section tracker --alpha 0.8

Sections: geometry, aspect, trunk, tracker, side, squat, curl, scoring, image, plan
Only the `image` section needs MediaPipe installed (it is mocked, but the module is imported).
"""

from __future__ import annotations

import argparse
import math
import random

import numpy as np

from core.config import load_config
from core.exercises.bicep_curl import BicepCurlExercise
from core.exercises.squat import SquatExercise
from core.geometry import angle_between, denormalize_point, select_side, trunk_inclination
from core.models import Keypoint, PoseFrame
from core.recommendations import UserProfile, generate_recommendation_plan
from core.tracker import TemporalTracker

W, H = 1000, 1000  # square "image" so normalized and pixel geometry match in the FSM simulations


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x: float, nd: int = 1) -> str:
    return "NaN" if isinstance(x, float) and math.isnan(x) else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------
# Synthetic pose builders (the same construction the unit tests use)
# ---------------------------------------------------------------------------------------------
def squat_frame(idx: int, t: float, knee_deg: float, trunk_deg: float = 15.0) -> PoseFrame:
    """Right-side profile pose whose hip-knee-ankle angle is exactly `knee_deg`."""
    hip, knee = (0.40, 0.45), (0.40, 0.65)
    rad = math.radians(knee_deg)
    ankle = (knee[0] + 0.2 * math.sin(math.pi - rad), knee[1] + 0.2 * math.cos(math.pi - rad))
    tr = math.radians(trunk_deg)
    shoulder = (hip[0] + 0.25 * math.sin(tr), hip[1] - 0.25 * math.cos(tr))
    kps = {
        "right_shoulder": Keypoint(*shoulder, 0.95),
        "right_hip": Keypoint(*hip, 0.95),
        "right_knee": Keypoint(*knee, 0.95),
        "right_ankle": Keypoint(*ankle, 0.95),
    }
    return PoseFrame(idx, t, kps)


def curl_frame(idx: int, t: float, elbow_deg: float, shoulder_dx: float = 0.0) -> PoseFrame:
    """Right-arm pose whose shoulder-elbow-wrist angle is exactly `elbow_deg`."""
    sh = (0.30 + shoulder_dx, 0.20)
    el = (sh[0], 0.40)
    rad = math.radians(elbow_deg)
    wr = (el[0] + 0.2 * math.sin(math.pi - rad), el[1] + 0.2 * math.cos(math.pi - rad))
    kps = {
        "right_shoulder": Keypoint(*sh, 0.95),
        "right_elbow": Keypoint(*el, 0.95),
        "right_wrist": Keypoint(*wr, 0.95),
        "right_hip": Keypoint(sh[0], 0.70, 0.95),
    }
    return PoseFrame(idx, t, kps)


# ---------------------------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------------------------
def sim_geometry(args) -> None:
    print("### Simulation 1: `angle_between` (knee angle at a mid-squat)\n")
    hip, knee, ankle = (420.0, 300.0), (520.0, 420.0), (430.0, 560.0)
    ux, uy = hip[0] - knee[0], hip[1] - knee[1]
    vx, vy = ankle[0] - knee[0], ankle[1] - knee[1]
    dot = ux * vx + uy * vy
    nu, nv = math.hypot(ux, uy), math.hypot(vx, vy)
    rows = [
        ["Points (pixels)", f"hip={hip}, knee={knee}, ankle={ankle}"],
        ["u = hip − knee", f"({ux:.0f}, {uy:.0f})"],
        ["v = ankle − knee", f"({vx:.0f}, {vy:.0f})"],
        ["u · v", f"{dot:.0f}"],
        ["‖u‖ · ‖v‖", f"{nu:.1f} × {nv:.1f} = {nu * nv:.1f}"],
        ["cos θ", f"{dot / (nu * nv):.4f}"],
        ["θ = arccos(cos θ)", f"**{angle_between(hip, knee, ankle):.1f}°**"],
    ]
    print(table(["Step", "Value"], rows))
    print()


def sim_aspect(args) -> None:
    print("### Simulation 2: why `denormalize_point` matters (16:9 video, 1280×720)\n")
    hip = Keypoint(0.45, 0.40, 1.0)
    knee = Keypoint(0.52, 0.60, 1.0)
    ankle = Keypoint(0.47, 0.82, 1.0)
    naive = angle_between((hip.x, hip.y), (knee.x, knee.y), (ankle.x, ankle.y))
    px = [denormalize_point(k, 1280, 720) for k in (hip, knee, ankle)]
    correct = angle_between(*px)
    print(table(
        ["Computed on", "Knee angle"],
        [["Normalized [0,1] coordinates (wrong)", f"{naive:.1f}°"],
         ["Pixel coordinates (what the app uses)", f"**{correct:.1f}°**"],
         ["Error avoided", f"{abs(naive - correct):.1f}°"]],
    ))
    print()


def sim_trunk(args) -> None:
    print("### Simulation 3: `trunk_inclination` (hip fixed at (500, 500), torso length 200 px)\n")
    rows = []
    for lean in (0, 20, 45, 60, 90):
        r = math.radians(lean)
        shoulder = (500 + 200 * math.sin(r), 500 - 200 * math.cos(r))
        val = trunk_inclination(shoulder, (500, 500))
        flag = "excessive_trunk_lean" if val > 45 else "ok"
        rows.append([f"({shoulder[0]:.0f}, {shoulder[1]:.0f})", f"{val:.1f}°", flag])
    print(table(["Shoulder position", "Trunk inclination", "Squat rule (> 45°)"], rows))
    print()


def sim_tracker(args) -> None:
    print(f"### Simulation 4: `TemporalTracker` (EMA α = {args.alpha}, hold ≤ 3 frames)\n")
    rng = random.Random(7)
    tr = TemporalTracker(alpha=args.alpha, min_visibility=0.5, max_hold_frames=3)
    rows = []
    for i in range(12):
        true_x = 0.50 + 0.01 * i  # knee moving steadily to the right
        noisy = true_x + rng.uniform(-0.03, 0.03)
        vis = 0.2 if i in (6, 7, 8, 9, 10) else 0.9  # occluded for 5 frames
        out = tr.update(PoseFrame(i, i / 30, {"right_knee": Keypoint(noisy, 0.6, vis)}))
        kp = (out.keypoints or {}).get("right_knee")
        if vis >= 0.5:
            status = "smoothed (EMA)"
        elif kp is not None:
            status = "occluded → hold last position"
        else:
            status = "occluded too long → joint dropped"
        rows.append([i, f"{true_x:.3f}", f"{noisy:.3f}", vis,
                     f"{kp.x:.3f}" if kp else "—", f"{kp.visibility:.2f}" if kp else "—", status])
    print(table(["Frame", "True x", "Raw x (noisy)", "Raw vis", "Output x", "Output vis", "What happened"], rows))
    print()


def sim_side(args) -> None:
    print("### Simulation 5: `select_side` with history (the `auto` body-side mode)\n")
    ex = SquatExercise()
    rows = []
    for i in range(8):
        lv, rv = (0.55, 0.92) if i == 4 else (0.90, 0.60)  # frame 4: one noisy frame favours right
        kps = {}
        for j, (x, y) in {"shoulder": (0.5, 0.25), "hip": (0.5, 0.5), "knee": (0.5, 0.7), "ankle": (0.5, 0.9)}.items():
            kps[f"left_{j}"] = Keypoint(x, y, lv)
            kps[f"right_{j}"] = Keypoint(x + 0.01, y, rv)
        f = PoseFrame(i, i / 30, kps)
        single = select_side(f, "auto")
        ex.update(f, W, H, "auto")
        rows.append([i, lv, rv, single, f"**{ex.active_side}**"])
    print(table(["Frame", "Left vis", "Right vis", "Single-frame choice", "With 30-frame history (used)"], rows))
    print()


def _run_fsm(ex, frames, key):
    rows, prev_state, prev_reps = [], ex.current_state, 0
    for f in frames:
        res = ex.update(f, W, H, "right")
        event = ""
        if not ex._armed:
            event = "waiting for start position"
        if res.state != prev_state:
            event = f"{prev_state} → {res.state}"
        if len(ex.reps) > prev_reps:
            r = ex.reps[-1]
            event += f" · **{'VALID REP' if r.valid else 'REJECTED: ' + ', '.join(r.issues)}**"
            prev_reps = len(ex.reps)
        if event or f.frame_idx % 4 == 0:
            rows.append([f.frame_idx, f"{res.angles[key]:.0f}°", res.state, res.rep_count, ex.rejected_attempts,
                         event, "; ".join(res.active_feedback)])
        prev_state = res.state
    return rows


def sim_squat(args) -> None:
    cfg = load_config()
    cfg["squat"]["bottom_max"] = args.bottom_max
    ex = SquatExercise(cfg)
    seq = [148, 152, 165, 172]                                                     # clip starts bent
    seq += list(np.linspace(172, 85, 9)) + list(np.linspace(85, 170, 9))           # full rep
    seq += list(np.linspace(170, args.shallow_depth, 6)) + list(np.linspace(args.shallow_depth, 170, 6))  # shallow
    seq += list(np.linspace(170, 88, 8)) + list(np.linspace(88, 170, 8))           # rep with lean
    frames = []
    for i, a in enumerate(seq):
        lean = 55.0 if 36 <= i <= 43 else 15.0
        frames.append(squat_frame(i, i / 10, float(a), trunk_deg=lean))
    print(f"### Simulation 6: Squat FSM (bottom ≤ {args.bottom_max}°, shallow attempt to "
          f"{args.shallow_depth}°, trunk lean 55° during rep 3)\n")
    print(table(["Frame", "Knee", "State", "Valid reps", "Rejected", "Event", "Live feedback"],
                _run_fsm(ex, frames, "knee")))
    print("\nRep log:\n")
    print(table(["#", "Valid", "Time (s)", "Min knee", "Max knee", "Issues"],
                [[r.rep_index, r.valid, f"{r.start_s:.1f}–{r.end_s:.1f}", f"{r.min_angle:.0f}°",
                  f"{r.max_angle:.0f}°", ", ".join(r.issues) or "—"] for r in ex.reps]))
    print()
    return ex


def sim_curl(args) -> None:
    ex = BicepCurlExercise(load_config())
    seq = [130, 155]
    seq += list(np.linspace(160, 40, 8)) + list(np.linspace(40, 160, 8))   # clean rep
    seq += list(np.linspace(160, 80, 6)) + list(np.linspace(80, 160, 6))   # half curl
    swing = list(np.linspace(160, 40, 8)) + list(np.linspace(40, 160, 8))  # rep with shoulder swing
    seq += swing
    frames = []
    for i, a in enumerate(seq):
        dx = 0.06 if i >= len(seq) - len(swing) + 5 and i < len(seq) - 3 else 0.0
        frames.append(curl_frame(i, i / 10, float(a), shoulder_dx=dx))
    print("### Simulation 7: Bicep Curl FSM (clean rep, half curl, rep with shoulder swing)\n")
    print(table(["Frame", "Elbow", "State", "Valid reps", "Rejected", "Event", "Live feedback"],
                _run_fsm(ex, frames, "elbow")))
    print("\nRep log:\n")
    print(table(["#", "Valid", "Min elbow", "Max elbow", "Issues"],
                [[r.rep_index, r.valid, f"{r.min_angle:.0f}°", f"{r.max_angle:.0f}°", ", ".join(r.issues) or "—"]
                 for r in ex.reps]))
    print()


def sim_scoring(args) -> None:
    from core.pipeline import WorkoutPipeline

    class _Src:
        fps, file_path = 30.0, "simulation"

    class _Pose:
        def close(self):
            pass

    quiet = argparse.Namespace(**{**vars(args)})
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        ex = sim_squat(quiet)
    p = WorkoutPipeline(ex, _Src(), load_config(), pose_estimator=_Pose())
    s = p.compute_session_result().summary
    valid = [r for r in ex.reps if r.valid]
    depths = [r.min_angle for r in valid]
    exts = [r.max_angle for r in valid]
    roms = [r.max_angle - r.min_angle for r in valid]
    issues = sum(len(r.issues) for r in valid)
    print("### Simulation 8: session scores for the squat set from Simulation 6\n")
    print(table(["Score", "Formula", "Inputs", "Result"], [
        ["Form consistency", "100 − 5 × mean(std(depth), std(extension))",
         f"std depth {np.std(depths):.1f}°, std ext {np.std(exts):.1f}°", s["form_consistency"]],
        ["Range of motion", "mean ROM / 60° × 100 (capped at 100)", f"mean ROM {np.mean(roms):.1f}°", s["range_of_motion"]],
        ["Stability", "100 − 10 × (issues in valid reps + 2 × rejected)",
         f"{issues} issue(s), {ex.rejected_attempts} rejected", s["stability"]],
        ["**Overall form**", "0.3·consistency + 0.4·ROM + 0.3·stability", "weights from config", f"**{s['overall_form']}**"],
    ]))
    print()


def sim_image(args) -> None:
    from unittest.mock import patch
    from core.image_analysis import analyze_exercise_image
    from core.pose_estimator import PoseEstimator

    def pose(knee=None, elbow=170.0, legs_visible=True, torso_lean=None):
        """Right-side profile: shin tilts forward, thigh goes back, torso leans to balance."""
        knee = knee or 175.0
        ankle = (0.45, 0.90)
        phi = math.radians((180.0 - knee) / 2.0)                 # shin tilt from vertical
        kn = (ankle[0] + 0.2 * math.sin(phi), ankle[1] - 0.2 * math.cos(phi))
        theta = math.radians(180.0 - knee) - phi                   # thigh tilt from vertical, backwards
        hip = (kn[0] - 0.2 * math.sin(theta), kn[1] - 0.2 * math.cos(theta))
        lean = math.radians(torso_lean if torso_lean is not None else (180.0 - knee) * 0.35)
        sh = (hip[0] + 0.25 * math.sin(lean), hip[1] - 0.25 * math.cos(lean))
        el = (sh[0], sh[1] + 0.15)
        r = math.radians(elbow)
        wr = (el[0] + 0.13 * math.sin(math.pi - r), el[1] + 0.13 * math.cos(math.pi - r))
        leg_vis = 0.95 if legs_visible else 0.1
        kps = {}
        for side in ("left", "right"):
            v = 0.95 if side == "right" else 0.3
            kps.update({f"{side}_shoulder": Keypoint(*sh, v), f"{side}_elbow": Keypoint(*el, v),
                        f"{side}_wrist": Keypoint(*wr, v), f"{side}_hip": Keypoint(*hip, v),
                        f"{side}_knee": Keypoint(*kn, min(v, leg_vis)), f"{side}_ankle": Keypoint(*ankle, min(v, leg_vis))})
        return PoseFrame(0, 0.0, kps)

    cases = [
        ("Deep squat photo", pose(knee=90)),
        ("Half squat photo", pose(knee=125)),
        ("Deep squat, chest dropped", pose(knee=90, torso_lean=55)),
        ("Curl at the top", pose(elbow=40)),
        ("Curl mid-way", pose(elbow=100)),
        ("Standing upright", pose()),
        ("Feet cut off, hint = Squats", pose(knee=90, legs_visible=False)),
    ]
    rows = []
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    for label, pf in cases:
        hint = "Squats" if "hint" in label else "Auto-Detect"
        with patch.object(PoseEstimator, "process_frame", return_value=pf):
            res = analyze_exercise_image(img, hint)
        ang = ", ".join(f"{k.replace('_angle', '').replace('_', ' ')} {v}°" for k, v in res.angles.items())
        rows.append([label, ang, res.detected_exercise, res.posture_summary, res.solutions[0][:70] + "…"])
    print("### Simulation 9: single-image analysis decisions (pose inference mocked)\n")
    print(table(["Scenario", "Measured angles", "Detected", "Summary", "First coaching tip"], rows))
    print()


def sim_plan(args) -> None:
    print("### Simulation 10: recommendation engine for three profiles\n")
    profiles = [
        ("Beginner, bodyweight, knee-friendly", UserProfile(85, 170, "Female", "Improving Fitness", "Beginner", 3, 30,
                                                           "Bodyweight Only", ["knee_friendly"])),
        ("Intermediate, dumbbells, strength", UserProfile(75, 180, "Male", "Building Strength", "Intermediate", 4, 45,
                                                          "Dumbbells & Bands", [])),
        ("Advanced, full gym, endurance, back-friendly", UserProfile(68, 165, "Prefer not to say", "Increasing Endurance",
                                                                     "Advanced", 2, 60, "Full Gym", ["back_friendly"])),
    ]
    rows = []
    for label, p in profiles:
        plan = generate_recommendation_plan(p)
        d1 = plan.weekly_schedule[0]
        rows.append([label, len(plan.weekly_schedule), d1.focus,
                     "<br>".join(f"{e.name} — {e.sets}×{e.reps_or_duration}, rest {e.rest_s}s" for e in d1.exercises)])
    print(table(["Profile", "Days", "Day 1 focus", "Day 1 exercises"], rows))
    print()


SECTIONS = {
    "geometry": sim_geometry, "aspect": sim_aspect, "trunk": sim_trunk, "tracker": sim_tracker,
    "side": sim_side, "squat": sim_squat, "curl": sim_curl, "scoring": sim_scoring,
    "image": sim_image, "plan": sim_plan,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", choices=list(SECTIONS), help="run only one simulation")
    ap.add_argument("--alpha", type=float, default=0.4, help="EMA smoothing factor for the tracker simulation")
    ap.add_argument("--bottom-max", type=float, default=100.0, help="squat depth threshold (degrees)")
    ap.add_argument("--shallow-depth", type=float, default=125.0, help="lowest knee angle of the shallow squat")
    args = ap.parse_args()
    for name, fn in SECTIONS.items():
        if args.section in (None, name):
            fn(args)


if __name__ == "__main__":
    main()
