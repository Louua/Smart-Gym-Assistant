"""Post-session report shared by the video analysis and live workout pages."""

from __future__ import annotations
from typing import Any, Dict

import pandas as pd
import streamlit as st

from app.components.charts import (
    create_angle_trajectory_chart,
    create_radar_score_chart,
    create_gauge_chart,
)
from core.models import SessionResult


def render_session_report(session_result: SessionResult, cfg: Dict[str, Any], key_prefix: str = "report") -> None:
    """Score tiles, gauge/radar charts, angle trajectory, per-rep table and CSV/JSON export."""
    reps = session_result.reps
    valid_reps = [r for r in reps if r.valid]
    summary = session_result.summary
    overall_score = summary.get("overall_form", 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Valid Repetitions", len(valid_reps))
    k2.metric("Rejected Attempts", session_result.rejected_attempts)
    k3.metric("Overall Form Score", f"{overall_score:.1f}%")
    k4.metric("Throughput", f"{summary.get('effective_fps', 0.0):.1f} FPS")

    c_gauge, c_radar = st.columns(2)
    with c_gauge:
        st.plotly_chart(
            create_gauge_chart(overall_score, "Overall Form Quality"),
            width="stretch",
            key=f"{key_prefix}_gauge",
        )
    with c_radar:
        st.plotly_chart(create_radar_score_chart(summary), width="stretch", key=f"{key_prefix}_radar")

    thresholds = cfg.get("squat" if "squat" in session_result.exercise.lower() else "bicep_curl", {})
    fig_traj = create_angle_trajectory_chart(
        frames=session_result.frames,
        reps=reps,
        exercise_name=session_result.exercise,
        thresholds=thresholds,
    )
    st.plotly_chart(fig_traj, width="stretch", key=f"{key_prefix}_traj")

    if not reps:
        return

    rep_rows = [
        {
            "Rep": r.rep_index,
            "Valid": r.valid,
            "Duration (s)": round(r.end_s - r.start_s, 2),
            "Min Angle (°)": round(r.min_angle, 1),
            "Max Angle (°)": round(r.max_angle, 1),
            "ROM (°)": round(r.max_angle - r.min_angle, 1),
            "Issues / Coaching Cues": "; ".join(r.issues) if r.issues else "None",
        }
        for r in reps
    ]
    df_reps = pd.DataFrame(rep_rows)
    st.dataframe(df_reps, width="stretch")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Reps CSV",
            data=df_reps.to_csv(index=False).encode("utf-8"),
            file_name="exercise_reps.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
        )
    with dl2:
        st.download_button(
            "⬇️ Download Session JSON",
            data=session_result.to_json(indent=2).encode("utf-8"),
            file_name="exercise_session.json",
            mime="application/json",
            key=f"{key_prefix}_json",
        )
