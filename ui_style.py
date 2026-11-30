"""
Visual style of the Streamlit app: palette, fonts, CSS, chart theme and small HTML components.
Colours match .streamlit/config.toml.
"""

import html

import altair as alt
import streamlit as st

INK = "#1E2A32"
MUTED = "#6B7680"
GREEN = "#1F4E46"
TERRACOTTA = "#C2703D"
PAPER = "#F6F3EE"
CARD = "#FFFFFF"
LINE = "#E4DED4"
PALETTE = [GREEN, TERRACOTTA, "#7A9E8E", "#D9A86C", "#3E6E8E", "#A3553A", "#9DB4AB", "#8C7B6B"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, input, select, textarea, button {{
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}}
h1, h2, h3, h4 {{ font-family: 'Fraunces', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
h3 {{ font-size: 1.15rem !important; font-weight: 600 !important; }}

/* Hide default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}

/* Hero */
.hero {{
    background: linear-gradient(120deg, {GREEN} 0%, #2B6359 60%, #3C7468 100%);
    border-radius: 18px; padding: 30px 36px 26px; color: #F6F3EE; margin-bottom: 18px;
    position: relative; overflow: hidden;
}}
.hero::after {{
    content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
    border-radius: 50%; background: rgba(194, 112, 61, 0.22);
}}
.hero .eyebrow {{ text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; opacity: .8; font-weight: 600; }}
.hero h1 {{ color: #FFFFFF !important; font-size: 2.1rem; margin: 6px 0 6px; padding: 0; line-height: 1.15; }}
.hero p {{ margin: 0; opacity: .88; font-size: .98rem; max-width: 760px; }}
.hero .stats {{ display: flex; gap: 28px; margin-top: 20px; flex-wrap: wrap; position: relative; z-index: 1; }}
.hero .stat b {{ display: block; font-family: 'Fraunces', serif; font-size: 1.45rem; font-weight: 600; color: #FFFFFF; }}
.hero .stat span {{ font-size: .78rem; opacity: .8; }}

/* Tabs as a quiet segmented bar */
.stTabs [role="tablist"] {{
    gap: 4px; background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; padding: 4px;
    border-bottom: 1px solid {LINE} !important; box-shadow: none;
}}
.stTabs [role="tab"] {{
    height: 40px; padding: 0 18px !important; border-radius: 9px; color: {MUTED}; font-weight: 500;
    border: none !important;
}}
.stTabs [role="tab"] p {{ font-size: .92rem; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {PAPER}; color: {GREEN} !important; }}
.stTabs [role="tab"][aria-selected="true"] p {{ font-weight: 600; color: {GREEN}; }}
.stTabs [role="tablist"] > div:not([role="tab"]) {{ display: none; }}   /* underline indicator */
.stTabs [role="tabpanel"] {{ padding-top: 22px; }}

/* Panels: containers created with key="panel_..." look like white cards */
[class*="st-key-panel"] {{ background: {CARD}; border-color: {LINE} !important; border-radius: 14px; padding: 18px 20px 6px !important; }}

/* Primary button */
.stButton > button[kind="primary"] {{
    background: {TERRACOTTA}; border: none; border-radius: 10px; padding: .6rem 1.4rem; font-weight: 600;
}}
.stButton > button[kind="primary"]:hover {{ background: #A85E31; }}

/* Inputs */
[data-baseweb="select"] > div, [data-baseweb="input"] > div {{ border-radius: 9px !important; border-color: {LINE} !important; }}
label p {{ color: {MUTED} !important; font-size: .84rem !important; font-weight: 500; }}

/* Result / KPI cards */
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 8px 0 6px; }}
.card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 18px 20px; }}
.card.accent {{ border-top: 4px solid {TERRACOTTA}; }}
.card.main {{ border-top: 4px solid {GREEN}; }}
.card .k {{ color: {MUTED}; font-size: .8rem; font-weight: 500; text-transform: uppercase; letter-spacing: .06em; }}
.card .v {{ font-family: 'Fraunces', serif; font-size: 1.9rem; font-weight: 600; color: {INK}; margin: 4px 0 2px; }}
.card .s {{ color: {MUTED}; font-size: .82rem; }}

.note {{ background: #EFE9DF; border-left: 3px solid {TERRACOTTA}; border-radius: 8px;
         padding: 10px 14px; color: {INK}; font-size: .88rem; margin-bottom: 14px; }}
.section-title {{ font-family: 'Fraunces', serif; font-size: 1.25rem; font-weight: 600; color: {INK}; margin: 18px 0 6px; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
[data-testid="stImage"] img {{ border-radius: 12px; border: 1px solid {LINE}; background: #fff; }}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
    alt.themes.register("estate", _altair_theme)
    alt.themes.enable("estate")


def _altair_theme():
    font = "Inter, sans-serif"
    return {"config": {
        "background": "transparent",
        "font": font,
        "view": {"stroke": None},
        "range": {"category": PALETTE},
        "axis": {"labelColor": MUTED, "titleColor": MUTED, "titleFontWeight": 500, "labelFontSize": 12,
                 "titleFontSize": 12, "gridColor": LINE, "domainColor": LINE, "tickColor": LINE},
        "axisY": {"grid": False},
        "legend": {"labelColor": MUTED, "titleColor": MUTED, "orient": "top"},
        "bar": {"cornerRadiusEnd": 4},
    }}


def hero(eyebrow: str, title: str, text: str, stats: list[tuple[str, str]]):
    items = "".join(f'<div class="stat"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>' for v, k in stats)
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div>'
                f'<h1>{html.escape(title)}</h1><p>{html.escape(text)}</p>'
                f'<div class="stats">{items}</div></div>', unsafe_allow_html=True)


def cards(items: list[tuple[str, str, str, str]]):
    """items: (label, value, sub-text, style) with style '', 'main' or 'accent'."""
    body = "".join(f'<div class="card {cls}"><div class="k">{html.escape(k)}</div>'
                   f'<div class="v">{html.escape(v)}</div><div class="s">{html.escape(s)}</div></div>'
                   for k, v, s, cls in items)
    st.markdown(f'<div class="cards">{body}</div>', unsafe_allow_html=True)


def note(markdown_text: str):
    # Allow **bold** in notes
    import re
    safe = html.escape(markdown_text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"`(.+?)`", r"<code>\1</code>", safe)
    st.markdown(f'<div class="note">{safe}</div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
