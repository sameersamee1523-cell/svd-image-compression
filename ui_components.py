"""
ui_components.py
----------------
Custom CSS design system (Light & Dark themes) and reusable UI card helpers
for the SVD Image Compression Streamlit dashboard.
"""

from __future__ import annotations

import streamlit as st


def inject_theme_css(dark: bool) -> None:
    """Apply a clean, modern Light or Dark theme across Streamlit widgets and custom cards."""
    if dark:
        bg_main = "#0B1120"
        bg_sidebar = "#0F172A"
        bg_card = "#162033"
        bg_card_alt = "#1E293B"
        border = "#2A3852"
        text_primary = "#F1F5F9"
        text_muted = "#94A3B8"
        accent = "#60A5FA"
        accent_2 = "#2DD4BF"
        badge_bg = "rgba(96, 165, 250, 0.16)"
        badge_text = "#93C5FD"
        hero_grad = "linear-gradient(135deg, #1E3A8A 0%, #0F766E 100%)"
    else:
        bg_main = "#F4F6FB"
        bg_sidebar = "#FFFFFF"
        bg_card = "#FFFFFF"
        bg_card_alt = "#F8FAFC"
        border = "#E2E8F0"
        text_primary = "#0F172A"
        text_muted = "#475569"
        accent = "#2563EB"
        accent_2 = "#0D9488"
        badge_bg = "rgba(37, 99, 235, 0.10)"
        badge_text = "#1D4ED8"
        hero_grad = "linear-gradient(135deg, #1E40AF 0%, #0F766E 100%)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        .stApp {{
            background-color: {bg_main};
            color: {text_primary};
        }}

        [data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border};
        }}

        [data-testid="stSidebar"] * {{
            color: {text_primary};
        }}

        h1, h2, h3, h4, p, li, label, span {{
            color: {text_primary};
        }}

        header[data-testid="stHeader"] {{
            background-color: transparent !important;
        }}

        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-top: 5rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1280px;
        }}

        /* Keep sidebar brand clear of the top collapse button */
        [data-testid="stSidebarUserContent"] {{
            padding-top: 1.5rem !important;
        }}

        /* Ensure Streamlit toolbar icons stay visible in both themes */
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: {text_primary} !important;
            fill: {text_primary} !important;
        }}

        /* Hero Banner */
        .svd-hero {{
            background: {hero_grad};
            border-radius: 16px;
            padding: 1.6rem 1.9rem;
            margin-top: 0.5rem;
            margin-bottom: 1.35rem;
            color: #FFFFFF;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
        }}
        .svd-hero-tag {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #FFFFFF !important;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }}
        .svd-hero h1 {{
            color: #FFFFFF !important;
            font-size: 1.75rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }}
        .svd-hero p {{
            color: rgba(241, 245, 249, 0.92) !important;
            font-size: 0.96rem;
            margin: 0;
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {text_muted} !important;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.48rem;
            font-weight: 800;
            color: {text_primary} !important;
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.8rem;
            color: {text_muted} !important;
            margin-top: 0.3rem;
        }}

        /* Info / Content Cards */
        .info-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }}
        .info-card h3, .info-card h4 {{
            margin-top: 0;
            color: {text_primary} !important;
        }}
        .info-card p, .info-card li {{
            color: {text_muted} !important;
            font-size: 0.93rem;
            line-height: 1.55;
        }}

        /* Pill Badge */
        .svd-badge {{
            display: inline-block;
            background: {badge_bg};
            color: {badge_text} !important;
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 600;
        }}

        /* Formula Card */
        .formula-box {{
            background: {bg_card_alt};
            border-left: 4px solid {accent};
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin: 0.75rem 0;
            color: {text_primary} !important;
        }}

        /* Sidebar Brand */
        .sidebar-brand {{
            background: {hero_grad};
            padding: 0.9rem 1rem;
            border-radius: 12px;
            margin-bottom: 0.9rem;
        }}
        [data-testid="stSidebar"] .sidebar-brand h3,
        [data-testid="stSidebar"] .sidebar-brand p {{
            color: #FFFFFF !important;
        }}
        .sidebar-brand h3 {{
            color: #FFFFFF !important;
            margin: 0;
            font-size: 1.05rem;
            font-weight: 700;
        }}
        .sidebar-brand p {{
            color: rgba(255,255,255,0.88) !important;
            margin: 0.2rem 0 0 0;
            font-size: 0.78rem;
        }}

        /* Subtle accent rule */
        .section-title {{
            font-size: 1.12rem;
            font-weight: 700;
            margin: 1.1rem 0 0.55rem 0;
            padding-left: 0.65rem;
            border-left: 4px solid {accent_2};
            color: {text_primary} !important;
        }}

        /* Style buttons cleanly */
        div.stButton > button {{
            border-radius: 10px;
            border: 1px solid {border};
            background-color: {bg_card};
            color: {text_primary};
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        div.stButton > button:hover {{
            border-color: {accent};
            color: {accent};
        }}

        div.stDownloadButton > button {{
            border-radius: 10px;
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, tag: str = "") -> None:
    tag_html = f'<div class="svd-hero-tag">{tag}</div>' if tag else ""
    html = (
        f'<div class="svd-hero">'
        f'{tag_html}'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)
