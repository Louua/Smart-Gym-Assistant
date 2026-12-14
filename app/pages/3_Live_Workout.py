"""Live Workout Coach — real-time rep counting and form feedback from the browser camera."""

from __future__ import annotations
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
while _root.parent != _root and not (_root / "core").exists():
    _root = _root.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import functools
import logging
import time

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from app.components.session_report import render_session_report
from app.components.sidebar import render_sidebar
from app.components.theme import render_page_header
from core.config import load_config
from core.feedback import get_feedback_message
from core.live import PRIMARY_ANGLE, LiveCoach, LiveSession, LiveSnapshot

logger = logging.getLogger(__name__)

# How often the stats panel refreshes while the camera runs (seconds).
STATS_REFRESH_S = 0.25
CHART_REFRESH_S = 1.0
CHART_WINDOW_S = 15.0

st.set_page_config(
    page_title="Live Workout — Smart Gym Assistant",
    page_icon="📹",
    layout="wide",
)
render_sidebar()

render_page_header(
    badge="Real-Time Camera • WebRTC Coach",
    title="📹 Live Workout Coach",
    subtitle=(
        "Train in front of your browser camera for real-time skeleton tracking, rep counting, "
        "and instant form coaching. Press Stop to view your full session report."
    ),
    pills=["📷 Live Browser Camera", "🔢 Real-Time Rep Counter", "⚡ Instant Form Cues"],
)

cfg = load_config()

# --- Settings -------------------------------------------------------------
s1, s2, s3, s4 = st.columns([2, 1.3, 1.2, 1.5])
with s1:
    exercise_choice = st.radio(
        "Exercise:",
        ["Squats", "Bicep Curls"],
        horizontal=True,
        index=0 if st.session_state.get("active_exercise") != "Bicep Curls" else 1,
    )
    st.session_state["active_exercise"] = exercise_choice
with s2:
    side_override = st.selectbox("Body side:", ["auto", "left", "right"])
with s3:
    target_reps = int(st.number_input("Target reps:", min_value=1, max_value=100, value=10))
with s4:
    mirror = st.toggle("Mirror view", value=True, help="Show the camera like a mirror.")
    fast_mode = st.toggle(
        "Fast mode",
        value=False,
        help="Lighter pose model: smoother on slow computers, slightly less precise.",
    )

coach: LiveCoach = st.session_state.setdefault("live_coach", LiveCoach())
settings_key = (exercise_choice, side_override, mirror, fast_mode)
if coach.settings_key != settings_key:
    coach.configure(
        functools.partial(
            LiveSession,
            exercise_choice,
            cfg,
            side_override,
            mirror,
            0 if fast_mode else 1,
        ),
        settings_key=settings_key,
    )
    st.session_state["live_celebrated"] = False


def _video_callback(frame: av.VideoFrame) -> av.VideoFrame:
    """Runs on the WebRTC worker thread for every camera frame."""
    img = frame.to_ndarray(format="bgr24")
    try:
        out = coach.process(img)
    except Exception:  # keep the stream alive if one frame fails
        logger.exception("Live frame processing failed")
        out = img
    return av.VideoFrame.from_ndarray(out, format="bgr24")


# --- Camera + live stats ----------------------------------------------------
col_video, col_stats = st.columns([3, 2], gap="large")

with col_video:
    ctx = webrtc_streamer(
        key="live-workout",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=_video_callback,
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
            "audio": False,
        },
        async_processing=True,
    )
    st.caption(
        "📐 **Setup:** camera at waist/chest height, **side or 45° view**, whole body in frame "
        "(for curls: at least your arm and shoulder), good light. Start in the standing / "
        "arm-extended position — counting begins once the app sees it. "
        "Changing a setting above starts a new workout."
    )

with col_stats:
    st.markdown("### 📊 Live Stats")
    reps_ph = st.empty()
    progress_ph = st.empty()
    state_ph = st.empty()
    feedback_ph = st.empty()
    last_rep_ph = st.empty()
    chart_ph = st.empty()
    if st.button("🔄 Restart counter", help="Start counting again from zero without stopping the camera."):
        coach.reset()
        st.session_state["live_celebrated"] = False


def _render_stats(snap: LiveSnapshot | None, with_chart: bool) -> None:
    if snap is None:
        reps_ph.metric("Valid reps", 0)
        progress_ph.progress(0.0, text=f"0 / {target_reps} reps")
        state_ph.info("Press **START** under the video to begin a workout.")
        feedback_ph.empty()
        last_rep_ph.empty()
        return

    reps_ph.metric(
        "Valid reps",
        snap.rep_count,
        delta=f"-{snap.rejected} rejected" if snap.rejected else None,
        delta_color="inverse",
    )
    progress_ph.progress(
        min(1.0, snap.rep_count / target_reps),
        text=f"{snap.rep_count} / {target_reps} reps",
    )

    angle_name = PRIMARY_ANGLE.get(snap.exercise, "knee")
    angle = snap.angles.get(angle_name)
    angle_txt = f"{angle:.0f}°" if angle is not None else "—"
    state_ph.info(
        f"**State:** `{snap.state}` · **{angle_name.title()}:** {angle_txt} · "
        f"⏱ {int(snap.elapsed_s // 60)}:{int(snap.elapsed_s % 60):02d} · {snap.fps:.0f} FPS"
    )

    if not snap.person_visible:
        feedback_ph.warning("🙈 I can't see you — step back so your body is in frame.")
    elif snap.feedback:
        feedback_ph.warning("\n".join(f"• {msg}" for msg in snap.feedback))
    else:
        feedback_ph.success("✅ Form looks clean!")

    rep = snap.last_rep
    if rep is not None:
        if rep.valid:
            note = f" — tip: {get_feedback_message(rep.issues[0])}" if rep.issues else ""
            last_rep_ph.success(
                f"Last rep ✅ counted ({rep.min_angle:.0f}° → {rep.max_angle:.0f}°){note}"
            )
        else:
            why = "; ".join(get_feedback_message(code) for code in rep.issues) or "incomplete movement"
            last_rep_ph.error(f"Last attempt ❌ not counted — {why}")
    else:
        last_rep_ph.empty()

    if with_chart and snap.angle_history:
        t_end = snap.angle_history[-1][0]
        recent = [(t, a) for t, a in snap.angle_history if t >= t_end - CHART_WINDOW_S]
        df = pd.DataFrame(recent, columns=["Time (s)", f"{angle_name.title()} angle (°)"]).set_index("Time (s)")
        chart_ph.line_chart(df, height=200)


if ctx.state.playing:
    last_chart = 0.0
    while ctx.state.playing:
        snap = coach.snapshot()
        now = time.monotonic()
        draw_chart = now - last_chart >= CHART_REFRESH_S
        if draw_chart:
            last_chart = now
        _render_stats(snap, with_chart=draw_chart)
        if (
            snap is not None
            and snap.rep_count >= target_reps
            and not st.session_state.get("live_celebrated")
        ):
            st.session_state["live_celebrated"] = True
            st.balloons()
            st.toast(f"🎉 Target reached: {snap.rep_count} reps!")
        time.sleep(STATS_REFRESH_S)
else:
    # The camera was stopped (or never started): turn the finished workout into a report.
    finished = coach.finish()
    if finished is not None:
        st.session_state["live_result"] = finished
        st.session_state["session_result"] = finished
        st.session_state["live_celebrated"] = False
        st.rerun()  # refresh the sidebar's "Last Analysis" with this workout
    _render_stats(None, with_chart=False)

# --- Report of the last live workout ---------------------------------------
live_result = st.session_state.get("live_result")
if live_result is not None and not ctx.state.playing:
    st.divider()
    st.subheader(f"📈 Last Live Workout Report — {live_result.exercise}")
    render_session_report(live_result, cfg, key_prefix="live")
    st.page_link(
        "pages/2_Fitness_Recommendations.py",
        label="Next: get a personalised weekly plan",
        icon="🧭",
    )
