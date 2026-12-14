"""Shared visual theme, CSS styling, and reusable header components."""

from __future__ import annotations
import streamlit as st


def inject_custom_css() -> None:
    """Inject cohesive dark-athletic styling across all Streamlit pages."""
    st.markdown(
        """
        <style>
        /* Page padding & typography */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Hero & Header cards */
        .sga-hero {
            background: linear-gradient(135deg, rgba(0, 230, 118, 0.10) 0%, rgba(0, 229, 255, 0.08) 100%);
            border: 1px solid rgba(0, 230, 118, 0.25);
            border-radius: 16px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
        }
        .sga-badge {
            display: inline-block;
            background: rgba(0, 230, 118, 0.15);
            color: #00E676;
            border: 1px solid rgba(0, 230, 118, 0.35);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
        }
        .sga-hero h1 {
            margin: 0.15rem 0 0.4rem 0;
            font-size: 2.15rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .sga-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 1.02rem;
            line-height: 1.5;
        }
        .sga-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1rem;
        }
        .sga-pill {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            padding: 0.28rem 0.8rem;
            font-size: 0.82rem;
            color: #E2E8F0;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background-color: #131C31;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }

        /* Primary buttons & rounded containers */
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 14px;
            border-color: rgba(148, 163, 184, 0.18);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(badge: str, title: str, subtitle: str, pills: list[str] | None = None) -> None:
    """Render a consistent styled hero header at the top of a page."""
    inject_custom_css()
    pills_html = ""
    if pills:
        pills_html = '<div class="sga-pill-row">' + "".join(
            f'<span class="sga-pill">{p}</span>' for p in pills
        ) + "</div>"
    st.markdown(
        f"""
        <div class="sga-hero">
            <span class="sga-badge">{badge}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
