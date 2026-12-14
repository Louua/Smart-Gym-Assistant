"""Smart Gym Assistant - Streamlit Entry Point (Home Page)."""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
while _root.parent != _root and not (_root / "core").exists():
    _root = _root.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import streamlit as st
from app.components.sidebar import render_sidebar
from app.components.theme import render_page_header

st.set_page_config(
    page_title="Smart Gym Assistant — Exercise Analysis & Fitness Coach",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_sidebar()

render_page_header(
    badge="Computer Engineering • Visual Tracking 2026–2027",
    title="🏋️ Smart Gym Assistant",
    subtitle=(
        "Explainable Computer Vision exercise analysis, real-time camera rep coaching, "
        "and safety-first personalized fitness planning."
    ),
    pills=[
        "🎯 12 Core Body Landmarks",
        "⚡ 35+ FPS on CPU",
        "📐 Pure Biomechanical FSM",
        "🛡️ Safety & Accessibility First",
    ],
)

st.markdown("### Choose a Section")
col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.markdown("### 🔬 1. Exercise Analysis")
        st.markdown(
            """
            Upload an **exercise image** (`.png`, `.jpg`) or **workout video file** (`.mp4`, `.avi`, `.mov`),
            or test with a demo clip.

            - **Pose & Angle Detection:** Extracts 12 biomechanical landmarks via MediaPipe Pose.
            - **Form Explanations & Solutions:** Diagnoses squat depth, trunk lean, elbow flexion, and repetition quality.
            - **Analytics & Export:** Interactive Plotly trajectories, quality radar charts, and CSV/JSON export.
            """
        )
        if st.button("Open Exercise Analysis →", type="primary", use_container_width=True):
            st.switch_page("pages/1_Exercise_Analysis.py")

with col2:
    with st.container(border=True):
        st.markdown("### 🧭 2. Personalized Fitness Recommendations")
        st.markdown(
            """
            Enter your **weight, height, gender, fitness goal, experience level, and accessibility preferences**
            to generate a structured weekly exercise plan.

            - **Goal-Adapted:** Tailored for *Improving Fitness*, *Building Strength*, *Increasing Endurance*, or *Staying Active*.
            - **Safety & Accessibility First:** Joint-friendly modifications, coaching cues, and warm-up/cool-down routines.
            - **Health-Focused:** Prioritizes sustainable movement and overall wellbeing—never weight or appearance targets.
            """
        )
        if st.button("Open Fitness Recommendations →", type="primary", use_container_width=True):
            st.switch_page("pages/2_Fitness_Recommendations.py")

st.markdown("")
with st.container(border=True):
    col_live_txt, col_live_btn = st.columns([3, 1], gap="large", vertical_alignment="center")
    with col_live_txt:
        st.markdown("### 📹 Live Workout Coach")
        st.markdown(
            "Train in front of your **browser camera** and get **real-time rep counting and form coaching**: "
            "live skeleton overlay, instant feedback, a rep goal, and a full session report when you stop."
        )
    with col_live_btn:
        if st.button("Start Live Workout →", type="primary", use_container_width=True):
            st.switch_page("pages/3_Live_Workout.py")

st.info(
    "**Camera Setup Tip:** For the most accurate Exercise Analysis, position your camera at waist/chest height "
    "in a clear **side (90°) or 45° view** with your full body visible and even lighting."
)
st.caption("Authors: Loua Ben Afia & Abir Rouag • Supervisor: Dr. Rihab Laajili, Polytechnic Institute")
