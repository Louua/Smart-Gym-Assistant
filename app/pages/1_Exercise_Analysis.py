"""Section 1: Exercise Analysis — Image & Video Biomechanical Analysis."""

from __future__ import annotations
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
while _root.parent != _root and not (_root / "core").exists():
    _root = _root.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import json
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app.components.sidebar import render_sidebar
from app.components.session_report import render_session_report
from app.components.theme import render_page_header
from core.config import load_config
from core.exercises import create_exercise
from core.image_analysis import analyze_exercise_image
from core.pipeline import WorkoutPipeline
from core.video_input import FileVideoSource, VideoOpenError

st.set_page_config(
    page_title="Exercise Analysis — Smart Gym Assistant",
    page_icon="🔬",
    layout="wide",
)
render_sidebar()

render_page_header(
    badge="Section 1 • Computer Vision Analysis",
    title="🔬 Exercise Analysis",
    subtitle=(
        "Upload an exercise image or workout video file (or pick a sample clip) "
        "to inspect joint angles, repetition form, and actionable coaching solutions."
    ),
    pills=["🖼️ Image Posture Check", "🎬 Video Rep Tracking", "📈 Plotly Analytics"],
)

cfg = load_config()

# --- Input & Configuration ---
with st.container(border=True):
    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 2, 2])
    with col_cfg1:
        input_mode = st.radio(
            "Input Type:",
            ["Upload Image (PNG/JPG)", "Upload Video File (MP4/AVI/MOV)", "Sample Video"],
            horizontal=False,
        )
    with col_cfg2:
        exercise_choice = st.radio(
            "Exercise Type:",
            ["Squats", "Bicep Curls"],
            horizontal=True,
            index=0 if st.session_state.get("active_exercise") != "Bicep Curls" else 1,
        )
        st.session_state["active_exercise"] = exercise_choice
    with col_cfg3:
        side_override = st.selectbox(
            "Body Side:",
            ["auto", "left", "right"],
            help="'auto' selects the side with stronger landmark visibility.",
        )

st.page_link(
    "pages/3_Live_Workout.py",
    label="Want real-time coaching from your camera? Open the Live Workout Coach",
    icon="📹",
)

st.divider()

# =====================================================================
# MODE A: IMAGE ANALYSIS
# =====================================================================
if input_mode == "Upload Image (PNG/JPG)":
    uploaded_img = st.file_uploader(
        "Upload an exercise image:",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a clear full-body or upper-body photo of your exercise posture.",
    )

    if uploaded_img is not None:
        file_bytes = np.asarray(bytearray(uploaded_img.getvalue()), dtype=np.uint8)
        bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if bgr_img is None:
            st.error("Could not decode the uploaded image. Please try another PNG or JPG file.")
        else:
            with st.spinner("Analyzing posture and joint geometry..."):
                result = analyze_exercise_image(
                    bgr_img,
                    exercise_hint=exercise_choice,
                    side_override=side_override,
                )

            col_orig, col_ann = st.columns(2, gap="medium")
            with col_orig:
                st.markdown("#### Original Image")
                st.image(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB), width="stretch")
            with col_ann:
                st.markdown("#### Skeletal & Angle Overlay")
                st.image(cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")

            st.divider()
            st.subheader("Analysis & Coaching Feedback")

            if result.detected:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Detected Exercise", result.detected_exercise)
                def _fmt_angle(key: str) -> str:
                    val = result.angles.get(key)
                    return f"{val}°" if val is not None else "—"

                m2.metric("Knee Angle", _fmt_angle("knee_angle"))
                m3.metric("Elbow Angle", _fmt_angle("elbow_angle"))
                m4.metric("Trunk Lean", _fmt_angle("trunk_lean"))

                st.info(f"**Posture Summary ({result.side_used} side):** {result.posture_summary}")
            else:
                st.warning(result.posture_summary)

            col_exp, col_sol = st.columns(2, gap="large")
            with col_exp:
                st.markdown("#### 📋 What We Observed")
                for exp in result.explanations:
                    st.markdown(f"- {exp}")
            with col_sol:
                st.markdown("#### 💡 Recommended Solutions & Cues")
                for sol in result.solutions:
                    st.markdown(f"- {sol}")

# =====================================================================
# MODE B: VIDEO FILE / SAMPLE VIDEO ANALYSIS
# =====================================================================
else:
    video_path = None
    uploaded_vid = None
    uploaded_tmp_path = None

    if input_mode == "Upload Video File (MP4/AVI/MOV)":
        uploaded_vid = st.file_uploader(
            "Upload a workout video:",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if uploaded_vid is not None:
            st.success(f"Loaded video: {uploaded_vid.name} ({uploaded_vid.size / (1024 * 1024):.1f} MB)")

    elif input_mode == "Sample Video":
        sample_dir = Path("data/videos")
        sample_dir.mkdir(parents=True, exist_ok=True)
        available = sorted(list(sample_dir.glob("*.mp4")) + list(sample_dir.glob("*.avi")))
        st.caption(
            "Tip: put your own recordings (`.mp4` / `.avi`) in `data/videos/` to list them here. "
            "The generated stick-figure demos only exercise the UI: MediaPipe does not detect "
            "a stick figure as a person, so they always report 0 reps."
        )
        if not available:
            st.warning("No sample videos found in `data/videos/`.")
            if st.button("Generate Synthetic Demo Videos"):
                with st.spinner("Generating demo videos..."):
                    from scripts.generate_demo_video import generate_squat_video, generate_curl_video
                    generate_squat_video("data/videos/demo_squat.mp4", num_reps=3, include_shallow=True)
                    generate_curl_video("data/videos/demo_curl.mp4", num_reps=3, include_incomplete=True)
                    st.rerun()
        else:
            names = [v.name for v in available]
            default_idx = 0
            if exercise_choice == "Squats" and "demo_squat.mp4" in names:
                default_idx = names.index("demo_squat.mp4")
            elif exercise_choice == "Bicep Curls" and "demo_curl.mp4" in names:
                default_idx = names.index("demo_curl.mp4")
            chosen = st.selectbox("Select Sample Video:", names, index=default_idx)
            video_path = str(sample_dir / chosen)

    ready_to_run = (video_path is not None) or (uploaded_vid is not None)
    run_btn = st.button(
        "▶️ Start Exercise Analysis",
        type="primary",
        disabled=not ready_to_run,
    )

    if run_btn:
        if uploaded_vid is not None:
            suffix = Path(uploaded_vid.name).suffix.lower() or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
                tfile.write(uploaded_vid.getvalue())
            video_path = tfile.name
            uploaded_tmp_path = video_path

        try:
            source = FileVideoSource(video_path)
        except VideoOpenError as exc:
            if uploaded_tmp_path is not None:
                Path(uploaded_tmp_path).unlink(missing_ok=True)
            st.error(f"Could not open video source: {exc}")
            st.stop()

        exercise = create_exercise(exercise_choice, config=cfg)
        pipeline = WorkoutPipeline(
            exercise=exercise,
            source=source,
            config=cfg,
            side_override=side_override,
        )

        col_vid, col_tel = st.columns([7, 3], gap="medium")
        with col_vid:
            video_placeholder = st.empty()
            progress_bar = st.progress(0.0)
        with col_tel:
            st.markdown("### 📊 Live Telemetry")
            rep_kpi = st.empty()
            state_kpi = st.empty()
            feedback_box = st.empty()

        total_frames = source.frame_count if source.frame_count > 0 else 1
        processed_frames = 0

        try:
            for annotated_bgr, frame_res in pipeline.run():
                processed_frames += 1
                rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", width="stretch")

                rep_kpi.metric(
                    "Valid Repetitions",
                    frame_res.rep_count,
                    delta=f"-{exercise.rejected_attempts} rejected" if exercise.rejected_attempts else None,
                    delta_color="inverse",
                )
                state_kpi.info(f"**FSM State:** `{frame_res.state}`")
                if frame_res.active_feedback:
                    feedback_box.warning("\n".join(f"• {msg}" for msg in frame_res.active_feedback))
                else:
                    feedback_box.success("Form looks clean!")

                if total_frames > 1:
                    progress_bar.progress(min(1.0, (frame_res.frame_idx + 1) / total_frames))
        finally:
            source.release()
            if uploaded_tmp_path is not None:
                Path(uploaded_tmp_path).unlink(missing_ok=True)
            session_result = pipeline.compute_session_result()
            st.session_state["session_result"] = session_result
            st.session_state["runtime_config"] = cfg
        if processed_frames == 0:
            st.warning("No readable video frames were found in this file. Please try another MP4/AVI/MOV clip.")

    # --- Post-Session Analytics & Explanations ---
    session_result = st.session_state.get("session_result")
    if session_result is not None and session_result.exercise != exercise_choice:
        st.info(
            f"Showing nothing for **{exercise_choice}** yet — the last analysis was for "
            f"**{session_result.exercise}**. Run an analysis to see new results."
        )
        session_result = None
    if session_result is not None:
        st.divider()
        st.subheader("📈 Session Analytics, Explanations & Export")
        render_session_report(session_result, cfg, key_prefix="video")
