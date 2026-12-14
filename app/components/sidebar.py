"""Global sidebar navigation and session status display."""

from __future__ import annotations
import streamlit as st
from app.components.theme import inject_custom_css


def render_sidebar() -> None:
    """Render unified navigation and status sidebar."""
    inject_custom_css()
    with st.sidebar:
        st.markdown("### 🏋️ **Smart Gym Assistant**")
        st.caption("Computer Vision & Health-First Coaching")
        st.divider()

        st.markdown("#### 🧭 **Navigation**")
        st.page_link("Home.py", label="Home", icon="🏠")
        st.page_link("pages/1_Exercise_Analysis.py", label="1. Exercise Analysis", icon="🔬")
        st.page_link("pages/2_Fitness_Recommendations.py", label="2. Fitness Recommendations", icon="🧭")
        st.page_link("pages/3_Live_Workout.py", label="Live Workout Coach", icon="📹")

        st.divider()

        # Session state overview
        session_result = st.session_state.get("session_result")
        active_exercise = st.session_state.get("active_exercise", "Squats")

        st.markdown("#### 📊 **Last Analysis**")
        st.write(f"**Exercise:** `{active_exercise}`")

        if session_result is not None:
            valid_count = len([r for r in session_result.reps if r.valid])
            st.success(f"Session complete: **{valid_count} reps**")
            st.caption(f"Rejected: {session_result.rejected_attempts}")
            st.caption(f"Score: {session_result.summary.get('overall_form', 0.0):.1f}%")
        else:
            st.info("No completed session yet")

        st.divider()
        st.caption("Polytechnic Institute • 2026-2027")
        st.caption("Loua Ben Afia & Abir Rouag")
