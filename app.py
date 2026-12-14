"""
app.py  (v2 — upgraded)
Streamlit UI with three new features:
    1. PDF resume upload (pypdf)
    2. Pretrained semantic similarity score (FastEmbed ONNX)
    3. Batch mode — 1 resume vs multiple JDs
"""

import gc
import html

import streamlit as st

from resume_screener.analyzer import ResumeAnalyzer
from resume_screener.bulk import build_ranked_csv, check_upload_limits, rank_batch_results, rank_results
from resume_screener.config import (
    FALLBACK_KEYWORD_WEIGHT,
    FALLBACK_SKILL_WEIGHT,
    FALLBACK_TFIDF_WEIGHT,
    GEMINI_API_KEY,
    KEYWORD_WEIGHT,
    MAX_BATCH_JDS,
    MAX_TEXT_CHARS,
    MAX_UPLOAD_MB,
    SEMANTIC_WEIGHT,
    SKILL_WEIGHT,
    TFIDF_WEIGHT,
)
from resume_screener.embeddings import get_available_memory_mb
from resume_screener.logger import get_logger
from resume_screener.pdf_parser import PDFParseError, PDFParser
from resume_screener.suggestions import suggestions_for_analysis
from resume_screener.text_utils import clean_jd_text
from resume_screener.ui_helpers import (
    build_analysis_notices,
    build_batch_card_html,
    build_evidence_table_html,
    build_leaderboard_html,
    build_missing_skills_html,
)
from resume_screener.visualizer import plot_batch_chart, plot_score_breakdown, plot_skill_chart


logger = get_logger("app")
STRONG_SCORE_CUTOFF = 65
MODERATE_SCORE_CUTOFF = 40


def _limit_text(text: str, label: str) -> str:
    if len(text) > MAX_TEXT_CHARS:
        st.warning(f"{label} exceeded {MAX_TEXT_CHARS:,} characters and was truncated.")
        return text[:MAX_TEXT_CHARS]
    return text


def _clean_jd_widget_state(key: str) -> None:
    """Normalize pasted or extracted JD text before Streamlit redraws the widget."""
    current = st.session_state.get(key, "")
    cleaned = clean_jd_text(current)
    if cleaned != current:
        st.session_state[key] = cleaned


def _normalize_jd_widget_state(key: str) -> None:
    """Clean an already-populated JD widget state before it is rendered."""
    if key in st.session_state:
        st.session_state[key] = clean_jd_text(st.session_state[key])


def _read_pdf(uploaded_file, label: str) -> tuple[str, int]:
    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"{label} must be no larger than {MAX_UPLOAD_MB} MB.")
        return "", 0
    try:
        text, page_count = PDFParser().parse(uploaded_file.getvalue())
    except PDFParseError as error:
        st.error(str(error))
        return "", 0
    return _limit_text(text, label), page_count


def _render_match_group(title: str, pairs: list[dict], empty_message: str) -> None:
    status_class = title.lower().replace(" ", "-")
    st.markdown(f'<div class="evidence-heading result-reveal reveal-delay-3 {status_class}">{html.escape(title)} <span style="color:var(--text-3);font-size:.7rem;font-weight:600;">{len(pairs)} found</span></div>', unsafe_allow_html=True)
    if not pairs:
        st.caption(empty_message)
        return

    def render_table(rows: list[dict]) -> None:
        st.markdown(build_evidence_table_html(title, rows), unsafe_allow_html=True)

    render_table(pairs[:8])

    if len(pairs) > 8:
        with st.expander(f"Show {len(pairs) - 8} more {title.lower()} matches"):
            render_table(pairs[8:])


def _render_bulk_leaderboard(rows: list[dict]) -> None:
    st.markdown(build_leaderboard_html(rows), unsafe_allow_html=True)

st.set_page_config(page_title="AI Resume Screener v2", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Newsreader:wght@400;500&display=swap');
:root {
    --bg:#08070d; --surface:#100b1b; --surface-2:#130c20; --line:#2a2140; --line-soft:#1e1830;
    --text:#f7f3ff; --text-2:#b8acc8; --text-3:#8f849e; --accent:#a855f7; --accent-2:#e879f9;
    --strong:#6ee7b7; --partial:#fbbf24; --gap:#f472b6;
    --r-sm:4px; --r-md:8px; --r-lg:12px;
    --font-display:"Newsreader",Georgia,"Times New Roman",serif;
    --font-mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Consolas,monospace;
    --accent-a08:rgba(168,85,247,.08); --accent-a16:rgba(168,85,247,.16);
    --accent-a24:rgba(168,85,247,.24); --accent-a36:rgba(168,85,247,.36);
    --accent-a50:rgba(168,85,247,.50);
}
.stApp {
    background:var(--bg);
    color: var(--text);
}
.block-container { position:relative; z-index:1; max-width:1380px; padding-top:2.15rem; padding-bottom:3.4rem; }
h1,h2,h3,h4 { color:var(--text); font-family:var(--font-display); font-weight:500; letter-spacing:0; }
h2 { font-size:clamp(1.45rem, 2.5vw, 2.15rem)!important; }
hr { border-color:var(--accent-a16)!important; }
@keyframes resultRingReveal { from { opacity:0; transform:scale(.82); } to { opacity:1; transform:scale(1); } }
@keyframes spinnerSweep { from { background-position:200% 0; } to { background-position:-200% 0; } }
@keyframes resultReveal { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
.app-hero { position:relative; overflow:hidden; margin:0 0 1.25rem; padding:1.18rem 1.55rem 1.05rem; border:1px solid var(--line); border-radius:var(--r-lg); background:var(--surface); animation:heroRise .7s ease both; }
.app-kicker { color:var(--accent-2); font:700 .68rem/1.2 var(--font-mono); letter-spacing:.16em; text-transform:uppercase; margin-bottom:.65rem; }
.app-title { margin:0!important; font-size:clamp(1.8rem, 4vw, 3rem)!important; font-family:var(--font-display)!important; font-weight:500!important; letter-spacing:0!important; }
.app-title span { color:var(--accent-2);  }
.app-subtitle { color:#aaa2ba; font-size:.9rem; line-height:1.7; margin:.5rem 0 0; max-width:880px; }
@keyframes heroRise { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
.section-kicker { color:#c084fc; font:700 .64rem/1.2 var(--font-mono); letter-spacing:.16em; text-transform:uppercase; margin:1.4rem 0 .35rem; }
.dashboard-heading { color:var(--text); font-family:var(--font-display); font-size:1.25rem; font-weight:500; letter-spacing:0; margin:.05rem 0 .35rem; }
.dashboard-copy { color:var(--text-3); font-size:.82rem; line-height:1.6; margin:0 0 1rem; }
.input-label { color:var(--accent-2); font:700 .68rem/1.2 var(--font-mono); letter-spacing:.14em; margin:.25rem 0 .55rem; }
.input-hint { color:var(--text-3); font-size:.72rem; line-height:1.5; margin:-.3rem 0 .7rem; }
.result-profile { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:1.25rem; margin:.4rem 0 1.1rem; padding:1.25rem; border:1px solid var(--accent-a36); border-radius:var(--r-lg); background:linear-gradient(110deg, rgba(39,18,63,.78), rgba(17,11,28,.84)); }
.result-profile.tier-strong { --tier-color:var(--strong); }
.result-profile.tier-moderate { --tier-color:var(--partial); }
.result-profile.tier-weak { --tier-color:var(--gap); }
.result-profile-main, .result-ledger { min-width:0; }
.result-profile-kicker { color:var(--accent-2); font:700 .64rem/1.2 var(--font-mono); letter-spacing:.12em; text-transform:uppercase; }
.result-overall-row { display:flex; align-items:flex-end; gap:.85rem; margin:.7rem 0 1.1rem; min-width:0; }
.result-overall { font-family:var(--font-display); font-size:clamp(64px,5.5vw,80px); font-weight:500; line-height:.9; letter-spacing:0; white-space:nowrap; }
.result-tier-stack { display:grid; gap:.25rem; min-width:0; padding-bottom:.15rem; }
.result-tier { font:700 .72rem/1.2 var(--font-mono); text-transform:uppercase; }
.result-match-label { color:var(--text-3); font:500 .62rem/1.35 var(--font-mono); }
.result-scale { width:100%; min-width:0; }
.result-scale-track { position:relative; height:4px; background:var(--line-soft); border-radius:var(--r-sm); }
.result-scale-fill { position:absolute; inset:0 auto 0 0; background:var(--tier-color); border-radius:inherit; }
.result-scale-tick { position:absolute; top:-4px; width:1px; height:12px; background:var(--text-3); }
.result-scale-marker { position:absolute; top:50%; width:10px; height:10px; border:2px solid var(--bg); border-radius:50%; background:var(--tier-color); transform:translate(-50%,-50%); }
.result-scale-labels { position:relative; height:1.2rem; margin-top:.45rem; color:var(--text-3); font:500 .58rem/1 var(--font-mono); }
.result-scale-labels span { position:absolute; transform:translateX(-50%); }
.result-scale-label-0 { left:0; transform:none!important; }
.result-scale-label-100 { right:0; transform:none!important; }
.result-caption { color:var(--text-3); font-size:.68rem; line-height:1.55; margin:.6rem 0 0; }
.result-ledger { display:grid; align-content:start; gap:.65rem; }
.result-ledger-row { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:.35rem .75rem; padding:.65rem 0; border-top:1px solid var(--line-soft); }
.result-ledger-copy { min-width:0; }
.result-ledger-label { color:var(--text); font-family:var(--font-display); font-size:.9rem; font-weight:500; letter-spacing:0; overflow-wrap:anywhere; }
.result-ledger-description { color:var(--text-3); font:500 .58rem/1.35 var(--font-mono); margin-top:.18rem; }
.result-ledger-value { color:var(--text); font:500 .72rem/1.2 var(--font-mono); white-space:nowrap; }
.result-ledger-bar { grid-column:1/-1; height:3px; overflow:hidden; background:var(--line-soft); border-radius:var(--r-sm); }
.result-ledger-bar span { display:block; height:100%; border-radius:inherit; }
.sidebar-brand { padding:.2rem 0 1rem; border-bottom:1px solid var(--accent-a16); margin-bottom:1rem; }
.sidebar-brand-kicker { color:#c084fc; font:700 .6rem/1.2 var(--font-mono); letter-spacing:.14em; text-transform:uppercase; }
.sidebar-brand-title { color:var(--text); font-size:1.12rem; font-weight:800; margin-top:.35rem; }
.sidebar-brand-title span { color:var(--accent-2); }
.sidebar-section-label { color:var(--text-3); font:700 .62rem/1.2 var(--font-mono); letter-spacing:.13em; text-transform:uppercase; margin:.85rem 0 .45rem; }
.stRadio > div { display:flex!important; gap:0!important; overflow:hidden; border:1px solid var(--line); border-radius:var(--r-md); }
.stRadio > label { border:0!important; padding:0!important; background:transparent!important; color:var(--text-2)!important; font-size:.72rem!important; }
.stRadio label { border:0!important; border-right:1px solid var(--line)!important; border-radius:0!important; padding:.45rem .65rem!important; background:var(--surface)!important; color:var(--text-2)!important; transition:border-color .2s ease, background .2s ease; }
.stRadio label:last-child { border-right:0!important; }
.stRadio label span, .stRadio label p { color:var(--text-2)!important; }
.stRadio label:hover { border-color:var(--line)!important; background:var(--surface-2)!important; }
.stRadio label:has(input:checked) { background:var(--accent-a16)!important; color:var(--text)!important; }
[data-testid="stSlider"] [role="slider"] { background:var(--accent)!important; border-color:var(--accent-2)!important;  }
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child > div { background:var(--accent)!important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child > div > div { background:var(--accent)!important; border-color:var(--accent-2)!important; }
.stSlider [data-testid="stMarkdownContainer"] { color:#c084fc!important; }
.stRadio [data-baseweb="radio"] [aria-checked="true"] > div:first-child { background:var(--accent)!important; border-color:var(--accent-2)!important; }
.stRadio [data-baseweb="radio"] [aria-checked="true"] svg { fill:var(--accent)!important; color:var(--accent)!important; }
.empty-state { margin:1.35rem 0; padding:1.55rem 1.25rem; text-align:center; border:1px dashed var(--accent-a36); border-radius:var(--r-lg); background:rgba(16,11,27,.45); }
.empty-state-icon { width:12px; height:12px; margin:0 auto; border-radius:50%; background:var(--accent-2);  }
.empty-state-title { color:var(--text); font-size:1.05rem; font-weight:750; margin:.55rem 0 .3rem; }
.empty-state-copy { color:var(--text-3); font-size:.8rem; line-height:1.6; max-width:560px; margin:0 auto; }
.analysis-status { display:inline-flex; align-items:center; gap:.4rem; margin-top:.65rem; padding:.35rem .65rem; border:1px solid var(--accent-a24); border-radius:999px; color:var(--text-2); font:600 .65rem/1.2 var(--font-mono); }
.analysis-status::before { content:""; width:6px; height:6px; border-radius:50%; background:var(--strong);  }
.workflow-strip { display:flex; align-items:center; flex-wrap:wrap; gap:.55rem; overflow-x:auto; margin:0 0 1.25rem; padding:.65rem 0; border-top:1px solid var(--line-soft); border-bottom:1px solid var(--line-soft); background:transparent; }
.workflow-step { display:flex; align-items:center; gap:.42rem; color:var(--text-2); font:500 .65rem/1.2 var(--font-mono); white-space:nowrap; }
.workflow-step strong { width:auto; height:auto; border-radius:0; color:var(--accent); background:none; font-weight:500; }
.workflow-arrow { color:var(--text-3); font-size:.75rem; }
.evidence-heading { display:flex; align-items:center; gap:.55rem; margin:1rem 0 .5rem; color:var(--text); font-size:.85rem; font-weight:750; }
.evidence-heading::before { content:""; width:5px; height:18px; border-radius:999px; background:var(--accent);  }
.evidence-heading.partial::before { background:var(--partial);  }
.evidence-heading.gaps::before { background:var(--gap);  }
.stFileUploader section { min-height:108px; display:grid; place-items:center; }
.stFileUploader section small { color:var(--text-3)!important; }
.brand-footer { margin-top:2.5rem; padding:1.1rem 0 .2rem; border-top:1px solid var(--accent-a16); display:flex; align-items:center; justify-content:space-between; gap:1rem; color:var(--text-3); font-size:.68rem; }
.brand-footer strong { color:#c084fc; font-weight:750; }
.brand-footer a { color:var(--accent-2); text-decoration:none; margin-left:.8rem; }
.brand-footer a:hover { text-decoration:underline; }
.dashboard-divider { height:1px; margin:1.5rem 0; background:linear-gradient(90deg, transparent, var(--accent-a50), transparent); }
.result-reveal { animation:resultReveal .5s ease-out both; }
.reveal-delay-1 { animation-delay:0ms; }
.reveal-delay-2 { animation-delay:100ms; }
.reveal-delay-3 { animation-delay:200ms; }
.reveal-delay-4 { animation-delay:300ms; }
.reveal-delay-5 { animation-delay:400ms; }
.skill-panel .tag-matched, .skill-panel .tag-missing { animation:resultReveal .45s ease-out both; }
.skill-panel .tag-matched:nth-child(2), .skill-panel .tag-missing:nth-child(2) { animation-delay:80ms; }
.skill-panel .tag-matched:nth-child(3), .skill-panel .tag-missing:nth-child(3) { animation-delay:160ms; }
.skill-panel .tag-matched:nth-child(4), .skill-panel .tag-missing:nth-child(4) { animation-delay:240ms; }
.skill-panel .tag-matched:nth-child(5), .skill-panel .tag-missing:nth-child(5) { animation-delay:320ms; }
.insight-note { padding:.75rem .9rem; border-left:2px solid var(--accent); border-radius:0 var(--r-md) var(--r-md) 0; background:var(--accent-a08); color:var(--text-2); font-size:.78rem; line-height:1.6; }
.skill-panel { min-height:86px; padding:.9rem; border:1px solid var(--accent-a16); border-radius:var(--r-lg); background:rgba(16,11,27,.55); }
.skill-panel-title { color:var(--text); font-size:.78rem; font-weight:750; margin-bottom:.45rem; }
.streamlit-expanderHeader { font-weight:650!important; }
.stMarkdown, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color:var(--text); }
.score-box {
    background:var(--surface); border:1px solid var(--line); border-radius:var(--r-lg); padding:1.1rem; text-align:center; margin-bottom:.8rem;
    min-height:108px; display:flex; flex-direction:column; justify-content:center;
}
.score-number { font-family:var(--font-display); font-size:2.2rem; font-weight:500; letter-spacing:0; color:var(--accent-2);  }
.score-label  { font-family:var(--font-mono); font-size:.7rem; color:var(--text-2); letter-spacing:.1em; text-transform:uppercase; }
.score-sub    { font-family:var(--font-mono); font-size:.7rem; color:var(--text-3); margin-top:2px; }
.verdict-box  { border-radius:var(--r-lg); padding:.75rem 1.1rem; font-size:.88rem; font-weight:600; margin-bottom:1rem;  }
.tag-matched  { background:rgba(74,222,170,.10); border:1px solid rgba(74,222,170,.35); color:var(--strong);
                border-radius:999px; padding:3px 11px; font-family:var(--font-mono); font-size:.76rem; display:inline-block; margin:3px; }
.tag-missing  { background:rgba(244,114,182,.10); border:1px solid rgba(244,114,182,.36); color:#f9a8d4;
                border-radius:999px; padding:3px 11px; font-family:var(--font-mono); font-size:.76rem; display:inline-block; margin:3px; }
.optional-note { display:block; margin-top:.35rem; color:var(--text-3); font:500 .72rem/1.35 var(--font-mono); }
.tag-semantic  { background:var(--accent-a16); border:1px solid var(--accent-a50); color:#d8b4fe;
                border-radius:999px; padding:3px 11px; font-family:var(--font-mono); font-size:.76rem; display:inline-block; margin:3px; }
.batch-row { display:grid; gap:.65rem; min-width:0; margin-bottom:.8rem; padding:1rem; border:1px solid var(--line); border-radius:var(--r-lg); background:var(--surface); }
.batch-row-main { display:grid; grid-template-columns:auto minmax(0,1fr) auto auto; gap:.75rem; align-items:baseline; min-width:0; }
.batch-rank { color:var(--text-3); font-family:var(--font-display); font-size:1.35rem; font-weight:500; letter-spacing:0; }
.batch-title { color:var(--text); font-family:var(--font-display); font-size:1rem; font-weight:500; letter-spacing:0; overflow-wrap:anywhere; }
.batch-overall { font:500 .88rem/1 var(--font-mono); white-space:nowrap; }
.batch-verdict { font:500 .62rem/1.2 var(--font-mono); text-transform:uppercase; white-space:nowrap; }
.batch-scale { min-width:0; }
.batch-scale-track { position:relative; height:4px; background:var(--line-soft); border-radius:var(--r-sm); }
.batch-scale-fill { position:absolute; inset:0 auto 0 0; border-radius:inherit; }
.batch-scale-tick { position:absolute; top:-4px; width:1px; height:12px; background:var(--text-3); }
.batch-scale-marker { position:absolute; top:50%; width:10px; height:10px; border:2px solid var(--bg); border-radius:50%; transform:translate(-50%,-50%); }
.batch-scale-labels { position:relative; height:1.2rem; margin-top:.45rem; color:var(--text-3); font:500 .58rem/1 var(--font-mono); }
.batch-scale-labels span { position:absolute; transform:translateX(-50%); }
.batch-scale-label-0 { left:0; transform:none!important; }
.batch-scale-label-100 { right:0; transform:none!important; }
.batch-metrics { display:flex; flex-wrap:wrap; gap:.35rem .8rem; color:var(--text-3); font:500 .62rem/1.35 var(--font-mono); }
.batch-metrics b { color:var(--text-2); font-weight:500; }
.batch-optional { color:var(--text-3); font:500 .62rem/1.35 var(--font-mono); }
.stTextArea textarea, .stTextInput input, [data-baseweb="input"] input { background:var(--surface)!important; color:var(--text)!important; border:1px solid var(--line)!important; border-radius:var(--r-md)!important; font-size:.85rem!important; transition:border-color .2s ease, box-shadow .2s ease; }
.stTextArea [data-baseweb="base-input"], .stTextInput [data-baseweb="base-input"], [data-baseweb="input"] { background:var(--surface)!important; border-color:var(--line)!important; }
.stTextArea textarea::placeholder, .stTextInput input::placeholder { color:var(--text-2)!important; opacity:1!important; }
.stTextArea textarea:focus, .stTextInput input:focus { border-color:var(--accent)!important; box-shadow:0 0 0 1px var(--accent)!important; }
.stButton>button, .stDownloadButton>button { background:var(--surface)!important; color:var(--text)!important; border:1px solid var(--line)!important; border-radius:var(--r-md)!important; padding:.62rem 1.5rem!important; font-weight:750!important; font-size:.95rem!important; width:100%!important; margin:.15rem 0!important; transition:border-color .2s ease, background .2s ease, filter .2s ease; }
.stButton>button[kind="primary"] { background:var(--accent)!important; color:#fff!important; border-color:var(--accent)!important; }
.stButton>button[kind="primary"]:hover { background:var(--accent-2)!important; border-color:var(--accent-2)!important; }
.stButton>button:hover, .stDownloadButton>button:hover { border-color:var(--accent)!important; filter:brightness(1.08); }
.stButton>button:active, .stDownloadButton>button:active { filter:brightness(.96); }
.stTabs [data-baseweb="tab-list"] { background:transparent; border:0; border-bottom:1px solid var(--line); border-radius:0; padding:0!important; gap:.25rem!important; overflow-x:auto; flex-wrap:nowrap; }
.stTabs [data-baseweb="tab"] { color:var(--text-2); background:transparent!important; border:0; border-bottom:2px solid transparent; border-radius:0!important; padding:.64rem 1.05rem!important; margin:0!important; white-space:nowrap; font-family:var(--font-mono); transition:color .2s ease, border-color .2s ease; }
.stTabs [data-baseweb="tab"]:hover { color:var(--text); background:transparent!important; }
.stTabs [data-baseweb="tab"]:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
.stTabs [aria-selected="true"] { background:transparent!important; color:var(--text)!important; border-bottom-color:var(--accent)!important; }
div[data-testid="stExpander"] { background:rgba(16,11,27,.66); border:1px solid var(--accent-a24)!important; border-radius:var(--r-lg)!important; overflow:hidden; }
div[data-testid="stExpander"] summary:hover { color:var(--accent-2)!important; }
.stFileUploader { background:rgba(16,11,27,.7)!important; border:1px dashed var(--accent-a50)!important; border-radius:var(--r-lg)!important; transition:border-color .2s ease, background .2s ease; }
.stFileUploader:hover { border-color:var(--accent)!important; background:rgba(30,16,48,.78)!important; }
[data-testid="stSidebar"] { width:300px!important; background:var(--bg)!important; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div { width:300px!important; }
[data-testid="stSidebar"] hr { margin:.85rem 0; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:var(--text-2); }
[data-testid="stSidebar"] table { border:1px solid var(--line)!important; }
[data-testid="stSidebar"] th { color:var(--text-2)!important; background:var(--surface-2)!important; border-bottom:1px solid var(--line)!important; font-family:var(--font-mono); font-size:.68rem; }
[data-testid="stSidebar"] td { color:var(--text-2)!important; border-color:var(--line-soft)!important; font-family:var(--font-mono); font-size:.68rem; }
[data-testid="stSidebar"] tr:hover td { background:var(--surface-2)!important; }
[data-testid="stDataFrame"] { border:1px solid var(--accent-a24); border-radius:var(--r-lg); overflow:hidden;  }
[data-testid="stDataFrame"] ::-webkit-scrollbar-corner, [data-testid="stDataFrame"]::-webkit-scrollbar-corner { background:transparent!important; }
.evidence-list { display:grid; gap:.65rem; min-width:0; }
.evidence-row { display:grid; grid-template-columns:minmax(0,1fr); gap:.65rem; min-width:0; padding:.9rem 1rem; border:1px solid var(--line-soft); border-radius:var(--r-md); background:rgba(12,8,20,.58); }
.evidence-row-main { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:.75rem; align-items:start; min-width:0; }
.evidence-requirement { color:var(--text); font-family:var(--font-display); font-size:1rem; font-weight:500; letter-spacing:0; line-height:1.35; overflow-wrap:anywhere; }
.evidence-status { display:flex; align-items:center; gap:.35rem; font:700 .66rem/1.2 var(--font-mono); white-space:nowrap; }
.evidence-skill-gate { color:var(--text-3); font:500 .55rem/1 var(--font-mono); text-transform:uppercase; }
.evidence-scale { position:relative; min-width:0; }
.evidence-scale-track { position:relative; height:4px; background:var(--line-soft); border-radius:var(--r-sm); }
.evidence-scale-tick { position:absolute; top:-4px; width:1px; height:12px; background:var(--text-3); }
.evidence-scale-marker { position:absolute; top:50%; width:10px; height:10px; border:2px solid var(--bg); border-radius:50%; transform:translate(-50%,-50%); }
.evidence-scale-marker-strong { background:var(--strong); }
.evidence-scale-marker-partial { background:var(--partial); }
.evidence-scale-marker-gap { background:var(--gap); }
.evidence-scale-marker-accent { background:var(--accent); }
.evidence-scale-labels { position:relative; height:1.2rem; margin-top:.45rem; color:var(--text-3); font:500 .58rem/1 var(--font-mono); }
.evidence-scale-labels span { position:absolute; transform:translateX(-50%); }
.evidence-scale-label-0 { left:0; transform:none!important; }
.evidence-scale-label-1 { right:0; transform:none!important; }
.evidence-detail { display:grid; gap:.25rem; min-width:0; color:var(--text-3); font:500 .58rem/1.35 var(--font-mono); overflow-wrap:anywhere; }
.evidence-section { color:var(--text-2); }
.evidence-best, .evidence-note { min-width:0; }
.leaderboard-list { display:grid; gap:.65rem; min-width:0; }
.leaderboard-row { display:grid; gap:.65rem; min-width:0; padding:.9rem 1rem; border:1px solid var(--line-soft); border-radius:var(--r-md); background:var(--surface); }
.leaderboard-row-main { display:grid; grid-template-columns:auto minmax(0,1fr) auto auto; gap:.75rem; align-items:baseline; min-width:0; }
.leaderboard-rank { color:var(--text-3); font-family:var(--font-display); font-size:1.35rem; font-weight:500; letter-spacing:0; white-space:nowrap; }
.leaderboard-name { color:var(--text); font-family:var(--font-display); font-size:1rem; font-weight:500; letter-spacing:0; min-width:0; overflow-wrap:anywhere; }
.leaderboard-score { font:500 .88rem/1 var(--font-mono); white-space:nowrap; }
.leaderboard-tier { font:500 .62rem/1.2 var(--font-mono); text-transform:uppercase; white-space:nowrap; }
.leaderboard-scale { min-width:0; }
.leaderboard-scale-track { position:relative; height:4px; background:var(--line-soft); border-radius:var(--r-sm); }
.leaderboard-scale-fill { position:absolute; inset:0 auto 0 0; border-radius:inherit; }
.leaderboard-scale-tick { position:absolute; top:-4px; width:1px; height:12px; background:var(--text-3); }
.leaderboard-scale-marker { position:absolute; top:50%; width:10px; height:10px; border:2px solid var(--bg); border-radius:50%; transform:translate(-50%,-50%); }
.leaderboard-scale-labels { position:relative; height:1.2rem; margin-top:.45rem; color:var(--text-3); font:500 .58rem/1 var(--font-mono); }
.leaderboard-scale-labels span { position:absolute; transform:translateX(-50%); }
.leaderboard-scale-label-0 { left:0; transform:none!important; }
.leaderboard-scale-label-100 { right:0; transform:none!important; }
.leaderboard-ledger { display:flex; flex-wrap:wrap; gap:.35rem .8rem; color:var(--text-3); font:500 .62rem/1.35 var(--font-mono); }
.leaderboard-ledger b { color:var(--text-2); font-weight:500; }
.leaderboard-missing { min-width:0; }
.leaderboard-chip { display:inline-block; margin:2px 3px 2px 0; padding:3px 7px; border:1px solid var(--line); border-radius:999px; color:var(--text-2); background:var(--surface-2); font:500 .66rem/1.2 var(--font-mono); white-space:nowrap; }
.leaderboard-chip.missing { color:var(--gap); border-color:var(--line); background:var(--surface-2); }
.leaderboard-chip.optional { color:var(--text-3); border-color:var(--line); background:var(--surface-2); }
.suggestion-bullet { display:flex; gap:.25rem; align-items:baseline; margin:.35rem 0; color:var(--text-2); font-size:.78rem; font-weight:400; line-height:1.5; }
.suggestion-bullet::before { content:"•"; color:var(--text-3); margin-right:.25rem; }
.suggestion-name { color:var(--text); font-weight:600; }
.suggestion-copy { font-weight:400; }
[data-testid="stPlotlyChart"] { border:1px solid var(--accent-a16); border-radius:var(--r-lg); padding:.35rem; background:rgba(12,8,20,.58); animation:resultReveal .5s ease-out 300ms both; }
[data-testid="stPlotlyChart"] [data-testid="stElementToolbar"], [data-testid="stPlotlyChart"] [data-testid="stElementToolbarButton"] { display:none!important; }
.stAlert { border-radius:var(--r-lg)!important; border:1px solid var(--accent-a24)!important; background:rgba(25,15,40,.76)!important; }
.stSpinner { color:var(--text-2)!important; }
div[data-testid="stSpinner"] { display:flex!important; align-items:center; gap:.65rem; color:var(--text-2)!important; }
div[data-testid="stSpinner"] svg { display:none!important; }
div[data-testid="stSpinner"]::before { content:""; width:110px; height:2px; flex:0 0 110px; border-radius:999px; background:linear-gradient(90deg, transparent, var(--accent) 35%, var(--accent-2) 50%, transparent 65%); background-size:200% 100%; animation:spinnerSweep 1.15s linear infinite;  }
.stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:var(--text-2)!important; }
.input-meta { display:flex; justify-content:space-between; gap:.75rem; margin:.45rem .2rem .15rem; color:var(--text-3); font:600 .62rem/1.2 var(--font-mono); letter-spacing:.03em; }
.input-meta strong { color:#c084fc; font-weight:700; }
.stApp [data-testid="stToolbar"] { display:none!important; }
.stApp header[data-testid="stHeader"], .stApp [data-testid="stHeader"] { background:rgba(7,7,13,.96)!important; }
.stApp [data-testid="stDecoration"] { background:linear-gradient(90deg, #7c3aed, var(--accent), var(--accent-2))!important; }
.stTextArea { padding:.25rem; border:1px solid var(--line); border-radius:var(--r-md); background:var(--surface);  }
.stTextArea:focus-within { border-color:var(--accent);  }
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration:.01ms!important; animation-iteration-count:1!important; transition-duration:.01ms!important; scroll-behavior:auto!important; }
    div[data-testid="stSpinner"]::before, .result-reveal, .skill-panel .tag-matched, .skill-panel .tag-missing { animation:none!important; }
    .result-reveal, .skill-panel .tag-matched, .skill-panel .tag-missing { opacity:1!important; transform:none!important; }
    div[data-testid="stSpinner"]::before { background:var(--accent); }
}
@media (max-width: 900px) {
    .result-profile { grid-template-columns:minmax(0,1fr); }
    .evidence-row-main { grid-template-columns:minmax(0,1fr); }
    .evidence-status { white-space:normal; }
    .batch-row-main { grid-template-columns:auto minmax(0,1fr); }
    .batch-overall, .batch-verdict { grid-column:2; }
    .leaderboard-row-main { grid-template-columns:auto minmax(0,1fr); }
    .leaderboard-score, .leaderboard-tier { grid-column:2; }
}
@media (max-width: 768px) {
    .block-container { padding:1.3rem 1rem 3rem; }
    .app-hero { padding:1.2rem 1rem 1rem; }
    .workflow-strip { align-items:flex-start; flex-direction:column; gap:.45rem; }
    .workflow-arrow { display:none; }
    .brand-footer { align-items:flex-start; flex-direction:column; }
    .brand-footer a { margin-left:0; margin-right:.8rem; }
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand"><div class="sidebar-brand-kicker">Applied AI / Utility</div><div class="sidebar-brand-title">Resume <span>Screener</span></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-label">Configuration</div>', unsafe_allow_html=True)
    st.text_input(
        "Gemini API key (optional, free)", type="password", key="gemini_api_key"
    )
    st.caption(
        "If a key is provided, a short structured summary (missing skills, partial requirement text "
        "with brief evidence snippets, gap requirement text, and keyword score) is sent to Gemini. "
        "The full resume and job description are not sent."
    )
    st.markdown("---")
    st.markdown('<div class="sidebar-section-label">Scoring model</div>', unsafe_allow_html=True)
    st.markdown(f"""
| Method | Weight |
|---|---|
| Semantic coverage | {SEMANTIC_WEIGHT:.0%} |
| Technical skill coverage | {SKILL_WEIGHT:.0%} |
| Keyword match | {KEYWORD_WEIGHT:.1%} |
| TF-IDF similarity | {TFIDF_WEIGHT:.1%} |
    """)
    st.caption(
        "Fallback when embeddings are disabled or unavailable: "
        f"Skill coverage {FALLBACK_SKILL_WEIGHT:.0%} + keyword {FALLBACK_KEYWORD_WEIGHT:.0%} "
        f"+ TF-IDF {FALLBACK_TFIDF_WEIGHT:.0%}."
    )
    st.markdown("---")
    st.markdown('<div class="sidebar-section-label">Capabilities</div>', unsafe_allow_html=True)
    st.markdown("- Semantic embeddings and evidence tables\n- PDF resume upload\n- Optional Gemini suggestions\n- Batch mode (1 vs many)")
    st.markdown("---")
    st.markdown("<p style='color:var(--text-3);font-size:.78rem;'>Python · Scikit-learn · FastEmbed ONNX · pypdf · Gemini (optional) · Streamlit</p>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<section class="app-hero">
  <div class="app-kicker">&gt; Applied AI / Resume Intelligence</div>
  <h1 class="app-title">AI Resume <span>Screener</span> <small style="font-size:.42em;color:var(--text-2);letter-spacing:0;vertical-align:middle;">v2</small></h1>
  <p class="app-subtitle">Compare resumes with job descriptions using semantic evidence, technical skill coverage, evidence-based scoring, and practical improvement guidance.</p>
  <div class="analysis-status">Model loads on first analysis</div>
</section>
""", unsafe_allow_html=True)
st.divider()
st.markdown('''
<div class="workflow-strip">
  <div class="workflow-step"><strong>1</strong> Prepare inputs</div>
  <span class="workflow-arrow">→</span>
  <div class="workflow-step"><strong>2</strong> Analyze match</div>
  <span class="workflow-arrow">→</span>
  <div class="workflow-step"><strong>3</strong> Improve evidence</div>
</div>
''', unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Single Analysis", "Batch Mode", "Bulk Resumes"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Analysis
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:

    st.markdown('<div class="section-kicker">Analysis workspace</div><div class="dashboard-heading">Match a candidate to a role</div><p class="dashboard-copy">Add the resume and job description below. The screener combines semantic evidence, skills, keywords, and TF-IDF into an evidence-based match profile.</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # ── Resume input (text OR PDF) ────────────────────────────────────────────
    with col1:
        st.markdown('<div class="input-label">RESUME INPUT</div><div class="input-hint">Paste resume text or upload a selectable-text PDF.</div>', unsafe_allow_html=True)
        resume_input_mode = st.radio("INPUT METHOD", ["Paste text", "Upload PDF"], horizontal=True, key="r_mode")

        resume_text = ""
        if resume_input_mode == "Upload PDF":
            pdf_file = st.file_uploader(f"Upload resume PDF (max {MAX_UPLOAD_MB} MB)", type=["pdf"], key="resume_pdf")
            if pdf_file:
                resume_text, pages = _read_pdf(pdf_file, "Resume")
                if resume_text:
                    st.success(f"✅ Extracted {len(resume_text.split())} words from {pages} page(s)")
                    with st.expander("Preview extracted text"):
                        st.text(resume_text[:800] + ("..." if len(resume_text) > 800 else ""))
        else:
            resume_text = st.text_area("", height=280,
                placeholder="Paste your resume text here...", key="resume_ta",
                label_visibility="collapsed")
            resume_text = _limit_text(resume_text, "Resume")
        st.markdown(f'<div class="input-meta"><span><strong>{len(resume_text.split())}</strong> words</span><span>{len(resume_text):,} characters</span></div>', unsafe_allow_html=True)

    # ── JD input ──────────────────────────────────────────────────────────────
    with col2:
        st.markdown('<div class="input-label">TARGET ROLE</div><div class="input-hint">Paste the role requirements you want to evaluate against.</div>', unsafe_allow_html=True)
        _normalize_jd_widget_state("jd_ta")
        jd_text = st.text_area("", height=280,
            placeholder="Paste the job description here...", key="jd_ta",
            label_visibility="collapsed", on_change=_clean_jd_widget_state,
            args=("jd_ta",))
        jd_text = _limit_text(clean_jd_text(jd_text), "Job description")
        st.markdown(f'<div class="input-meta"><span><strong>{len(jd_text.split())}</strong> words</span><span>{len(jd_text):,} characters</span></div>', unsafe_allow_html=True)

    analyze_btn = st.button("Run Match Analysis", key="analyze_single", type="primary", use_container_width=True)
    st.caption("First run after idle can take 1-2 minutes while the model loads. Click once and wait.")

    if not analyze_btn:
        st.markdown('<div class="empty-state"><div class="empty-state-icon"></div><div class="empty-state-title">Your match workspace is ready</div><p class="empty-state-copy">Add a resume and a target job description above to generate semantic evidence, skill coverage, score breakdowns, and an actionable improvement plan.</p></div>', unsafe_allow_html=True)

    # ── Results ───────────────────────────────────────────────────────────────
    if analyze_btn:
        if not resume_text.strip() or not jd_text.strip():
            st.error("Please provide both resume and job description.")
        else:
            with st.spinner("Running semantic, TF-IDF, and keyword analysis..."):
                analyzer = ResumeAnalyzer()
                results  = analyzer.analyze(resume_text, jd_text)

            heading_notice, evidence_notice = build_analysis_notices(results)
            if heading_notice:
                st.info(heading_notice)
            if evidence_notice:
                st.warning(evidence_notice)

            st.divider()
            st.markdown('<div class="section-kicker">Match intelligence</div><div class="dashboard-heading">Resume-to-role fit</div><p class="dashboard-copy">A weighted view of how strongly the resume supports this job description.</p>', unsafe_allow_html=True)

            tfidf_pct   = int(results["tfidf_score"]   * 100)
            kw_pct      = int(results["keyword_score"] * 100)
            semantic_pct = int(results["semantic_score"] * 100)
            skill_pct = int(results["skill_coverage"] * 100)
            overall_pct = int(results["overall_score"] * 100)

            def sc(p):
                if p >= STRONG_SCORE_CUTOFF: return "var(--strong)"
                if p >= MODERATE_SCORE_CUTOFF: return "var(--partial)"
                return "var(--gap)"

            if overall_pct >= STRONG_SCORE_CUTOFF:
                match_label = "Strong role alignment"
                tier_word = "Strong"
                tier_class = "tier-strong"
                tier_color = "var(--strong)"
            elif overall_pct >= MODERATE_SCORE_CUTOFF:
                match_label = "Moderate role alignment"
                tier_word = "Moderate"
                tier_class = "tier-moderate"
                tier_color = "var(--partial)"
            else:
                match_label = "Role alignment needs work"
                tier_word = "Weak"
                tier_class = "tier-weak"
                tier_color = "var(--gap)"

            evidence_status = (
                "Evidence profile generated"
                if len(results["strong_matches"]) + len(results["partial_matches"]) >= 1
                else "No resume evidence matched"
            )
            st.markdown(f"""<section class='result-profile {tier_class} result-reveal'>
                <div class='result-profile-main'>
                    <div class='result-profile-kicker'>MATCH PROFILE · HEURISTIC</div>
                    <div class='result-overall-row'>
                        <div class='result-overall' style='color:{tier_color}'>{overall_pct}%</div>
                        <div class='result-tier-stack'>
                            <div class='result-tier' style='color:{tier_color}'>{tier_word}</div>
                            <div class='result-match-label'>{match_label}</div>
                        </div>
                    </div>
                    <div class='result-scale' aria-label='Overall score scale from 0 to 100'>
                        <div class='result-scale-track'>
                            <span class='result-scale-fill' style='width:{overall_pct}%'></span>
                            <span class='result-scale-tick result-scale-tick-40' style='left:40%'></span>
                            <span class='result-scale-tick result-scale-tick-65' style='left:65%'></span>
                            <span class='result-scale-marker' style='left:{overall_pct}%'></span>
                        </div>
                        <div class='result-scale-labels'>
                            <span class='result-scale-label-0'>0</span>
                            <span class='result-scale-label-40' style='left:40%'>40</span>
                            <span class='result-scale-label-65' style='left:65%'>65</span>
                            <span class='result-scale-label-100'>100</span>
                        </div>
                    </div>
                    <div class='result-caption'>Heuristic match score, not a probability or a hiring decision. Strong/Moderate/Weak are fixed cutoffs ({STRONG_SCORE_CUTOFF} / {MODERATE_SCORE_CUTOFF}), not validated.</div>
                    <div class='analysis-status'>{evidence_status}</div>
                </div>
                <div class='result-ledger'>
                    <div class='result-ledger-row'>
                        <div class='result-ledger-copy'><div class='result-ledger-label'>TF-IDF similarity</div><div class='result-ledger-description'>term importance</div></div>
                        <div class='result-ledger-value'>{tfidf_pct}%</div>
                        <div class='result-ledger-bar'><span style='width:{tfidf_pct}%;background:{sc(tfidf_pct)}'></span></div>
                    </div>
                    <div class='result-ledger-row'>
                        <div class='result-ledger-copy'><div class='result-ledger-label'>Keyword match</div><div class='result-ledger-description'>keyword overlap</div></div>
                        <div class='result-ledger-value'>{kw_pct}%</div>
                        <div class='result-ledger-bar'><span style='width:{kw_pct}%;background:{sc(kw_pct)}'></span></div>
                    </div>
                    <div class='result-ledger-row'>
                        <div class='result-ledger-copy'><div class='result-ledger-label'>Semantic coverage</div><div class='result-ledger-description'>requirement-level match</div></div>
                        <div class='result-ledger-value'>{semantic_pct}%</div>
                        <div class='result-ledger-bar'><span style='width:{semantic_pct}%;background:{sc(semantic_pct)}'></span></div>
                    </div>
                    <div class='result-ledger-row'>
                        <div class='result-ledger-copy'><div class='result-ledger-label'>Skill coverage</div><div class='result-ledger-description'>technical skills present</div></div>
                        <div class='result-ledger-value'>{skill_pct}%</div>
                        <div class='result-ledger-bar'><span style='width:{skill_pct}%;background:{sc(skill_pct)}'></span></div>
                    </div>
                </div>
            </section>""", unsafe_allow_html=True)

            if not results["embeddings_used"]:
                st.info(results["embedding_message"])

            st.markdown('<div class="section-kicker result-reveal reveal-delay-3">Evidence layer</div><div class="dashboard-heading result-reveal reveal-delay-3">Why this score</div><p class="dashboard-copy result-reveal reveal-delay-3">Trace the strongest evidence, partial matches, and gaps behind the result.</p>', unsafe_allow_html=True)
            if results["embeddings_used"]:
                _render_match_group("Strong", results["strong_matches"], "No strong matches.")
                _render_match_group("Partial", results["partial_matches"], "No partial matches.")
                _render_match_group("Gaps", results["gaps"], "No gaps detected.")
                if results["general_expectations"]:
                    with st.expander("General expectations (not scored as gaps)"):
                        tips = (
                            "Add a brief example that shows how you meet this expectation.",
                            "Mention one relevant action and its outcome.",
                            "Give a concise example from a project or role.",
                        )
                        for index, item in enumerate(results["general_expectations"]):
                            st.markdown(
                                f"- **{html.escape(item['requirement'])}**: "
                                f"{tips[index % len(tips)]}"
                            )
            else:
                st.info("Requirement-level evidence is unavailable in fallback mode.")

            if results["ignored_lines"]:
                with st.expander(f"Ignored lines ({len(results['ignored_lines'])})"):
                    for ignored in results["ignored_lines"]:
                        st.text(f"{ignored['line']} · {ignored['reason']}")

            # Charts
            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(
                    plot_score_breakdown(tfidf_pct, kw_pct, semantic_pct, overall_pct),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            with ch2:
                st.plotly_chart(
                    plot_skill_chart(results["matched_skills"], results["missing_skills"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

            # Skill gap
            st.markdown('<div class="section-kicker result-reveal reveal-delay-4">Capability map</div><div class="dashboard-heading result-reveal reveal-delay-4">Skill gap analysis</div><p class="dashboard-copy result-reveal reveal-delay-4">See which technical skills are already supported and which ones need stronger evidence.</p>', unsafe_allow_html=True)
            st.caption("Alternatives written as 'A or B' / 'A/B' count as covered if any one is present.")
            sk1, sk2 = st.columns(2)
            with sk1:
                tags = " ".join([f"<span class='tag-matched'>{html.escape(s)}</span>" for s in results["matched_skills"]])
                matched_content = tags or "<span class='tag-missing'>None detected</span>"
                st.markdown(f'<div class="skill-panel result-reveal reveal-delay-5"><div class="skill-panel-title">Matched skills</div>{matched_content}</div>', unsafe_allow_html=True)
            with sk2:
                missing_content = build_missing_skills_html(
                    results["missing_skills"],
                    results.get("optional_missing_skills"),
                )
                st.markdown(f'<div class="skill-panel result-reveal reveal-delay-5"><div class="skill-panel-title">Missing skills</div>{missing_content}</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-kicker">Action plan</div><div class="dashboard-heading">Improvement suggestions</div><p class="dashboard-copy">Turn the detected gaps into concrete resume improvements.</p>', unsafe_allow_html=True)
            with st.spinner("Preparing improvement suggestions..."):
                suggestion_data, suggestion_notice, suggestion_source = suggestions_for_analysis(
                    results, st.session_state.get("gemini_api_key") or GEMINI_API_KEY
                )
            st.caption(f"Suggestions: {suggestion_source}")
            if suggestion_notice:
                st.info(suggestion_notice)
            section_titles = {
                "missing_skills": "Missing Skills",
                "partial_matches": "Partial Matches",
                "gaps": "Gaps",
                "ats_tips": "ATS Tips",
            }
            for section, items in suggestion_data.items():
                if not items:
                    continue
                title = section_titles.get(section, section.replace("_", " ").title())
                title = " ".join(
                    word.upper() if word.upper() in {"ATS", "API", "SQL", "AWS"} else word
                    for word in title.split()
                )
                st.markdown(f"**{html.escape(title)}**")
                for index, item in enumerate(items):
                    if section == "missing_skills":
                        name = html.escape(item["skill"])
                        copy = f": {html.escape(item['tip'])}"
                    elif section == "partial_matches":
                        verbs = ("strengthen", "clarify", "make more specific")
                        name = html.escape(item["requirement"].rstrip("."))
                        copy = (
                            f"; {verbs[index % len(verbs)]} “{html.escape(item['evidence'])}” "
                            f"by adding {html.escape(item['suggestion'])}"
                        )
                    elif section == "gaps":
                        name = html.escape(item["requirement"].strip().rstrip("."))
                        copy = f": {html.escape(item['suggestion'])}"
                    else:
                        name = ""
                        copy = html.escape(item)
                    st.markdown(
                        '<div class="suggestion-bullet">'
                        f'<span class="suggestion-name">{name}</span>'
                        f'<span class="suggestion-copy">{copy}</span></div>',
                        unsafe_allow_html=True,
                    )

            # Raw data
            with st.expander("Raw scores & token stats"):
                st.json({
                    "tfidf_score":        round(results["tfidf_score"], 4),
                    "keyword_score":      round(results["keyword_score"], 4),
                    "semantic_score":     round(results["semantic_score"], 4),
                    "skill_coverage":     round(results["skill_coverage"], 4),
                    "overall_score":      round(results["overall_score"], 4),
                    "resume_tokens":      results["resume_token_count"],
                    "filtered_jd_tokens": results["jd_token_count"],
                    "raw_jd_tokens":      results["raw_jd_token_count"],
                    "filtered_requirements": results["requirement_count"],
                    "ignored_lines":      len(results["ignored_lines"]),
                    "raw_match_scores":   results["raw_match_scores"],
                    "matched_skills":     len(results["matched_skills"]),
                    "missing_skills":     len(results["missing_skills"]),
                    "required_technical_skills": results["required_technical_skills"],
                    "missing_technical_skills": results["missing_technical_skills"],
                    "embeddings_used":    results["embeddings_used"],
                    "scoring_mode":       results["scoring_mode"],
                })


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Mode (1 resume vs multiple JDs)
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Batch Mode — Compare Your Resume Against Multiple Jobs")
    st.markdown("<p style='color:#a89bb8;font-size:.85rem;'>Paste or upload your resume once, then add multiple job descriptions to rank which roles suit you best.</p>", unsafe_allow_html=True)

    # Resume input
    st.markdown("**Your Resume (used for all comparisons)**")
    batch_resume_mode = st.radio("Input method", ["Paste text", "Upload PDF"], horizontal=True, key="b_mode")

    batch_resume = ""
    if batch_resume_mode == "Upload PDF":
        b_pdf = st.file_uploader(f"Upload resume PDF (max {MAX_UPLOAD_MB} MB)", type=["pdf"], key="batch_pdf")
        if b_pdf:
            batch_resume, pages = _read_pdf(b_pdf, "Resume")
            if batch_resume:
                st.success(f"✅ {len(batch_resume.split())} words extracted from {pages} page(s)")
    else:
        batch_resume = st.text_area("", height=180,
            placeholder="Paste your resume text here...", key="batch_resume_ta",
            label_visibility="collapsed")
        batch_resume = _limit_text(batch_resume, "Resume")

    st.markdown("---")

    # JD inputs
    st.markdown("**Job Descriptions (add up to 6)**")
    num_jds = st.slider("Number of job descriptions", min_value=2,
                        max_value=MAX_BATCH_JDS, value=min(3, MAX_BATCH_JDS))

    jd_entries = []
    for i in range(num_jds):
        with st.expander(f"Job {i+1}", expanded=(i < 2)):
            title = st.text_input("Job title / company", key=f"jd_title_{i}",
                                  placeholder="e.g. ML Engineer @ Google")
            _normalize_jd_widget_state(f"jd_text_{i}")
            text  = st.text_area("Job description", height=150, key=f"jd_text_{i}",
                                  placeholder="Paste job description here...",
                                  label_visibility="collapsed", on_change=_clean_jd_widget_state,
                                  args=(f"jd_text_{i}",))
            text = _limit_text(clean_jd_text(text), f"Job {i + 1} description")
            jd_entries.append({"title": title or f"Job {i+1}", "text": text})

    batch_btn = st.button("Rank Job Matches", key="batch_run", type="primary", use_container_width=True)
    st.caption("First run after idle can take 1-2 minutes while the model loads. Click once and wait.")

    if batch_btn:
        filled = [(e["title"], e["text"]) for e in jd_entries if e["text"].strip()]
        if not batch_resume.strip():
            st.error("Please provide your resume first.")
        elif len(filled) < 2:
            st.error("Please fill in at least 2 job descriptions.")
        else:
            batch_results = []
            analyzer = ResumeAnalyzer()

            progress = st.progress(0, text="Analyzing...")
            for idx, (title, jd_text) in enumerate(filled):
                with st.spinner(f"Analyzing: {title}..."):
                    r = analyzer.analyze(batch_resume, jd_text)
                    batch_results.append({
                        "title":   title,
                        "overall": int(r["overall_score"] * 100),
                        "_overall_score": r["overall_score"],
                        "tfidf":   int(r["tfidf_score"]   * 100),
                        "kw":      int(r["keyword_score"] * 100),
                        "semantic": int(r["semantic_score"] * 100),
                        "_semantic_score": r["semantic_score"],
                        "skill_coverage": int(r["skill_coverage"] * 100),
                        "_skill_coverage_score": r["skill_coverage"],
                        "matched": len(r["matched_skills"]),
                        "missing": len(r["missing_skills"]),
                        "matched_list": r["matched_skills"],
                        "missing_list": r["missing_skills"],
                        "optional_missing_skills": r["optional_missing_skills"],
                    })
                progress.progress((idx + 1) / len(filled), text=f"Analyzed {idx+1}/{len(filled)}")

            progress.empty()

            # Sort by precise score, then skill coverage, then semantic coverage.
            batch_results = rank_batch_results(batch_results)

            st.divider()
            st.markdown("### Ranking — Best Matched Roles")

            # Bar chart
            st.plotly_chart(
                plot_batch_chart(batch_results),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            # Detailed cards
            for rank, br in enumerate(batch_results):
                st.markdown(
                    build_batch_card_html(
                        br,
                        rank + 1,
                        STRONG_SCORE_CUTOFF,
                        MODERATE_SCORE_CUTOFF,
                    ),
                    unsafe_allow_html=True,
                )

                with st.expander(f"Skills for {br['title']}", expanded=False):
                    st.markdown("**Matched Skills**")
                    matched_tags = " ".join(
                        f"<span class='tag-matched'>{html.escape(str(skill))}</span>"
                        for skill in br["matched_list"]
                    )
                    st.markdown(matched_tags or "<span class='tag-missing'>None</span>", unsafe_allow_html=True)
                    st.markdown("**Missing Skills**")
                    missing_tags = " ".join(
                        f"<span class='tag-missing'>{html.escape(str(skill))}</span>"
                        for skill in br["missing_list"]
                    )
                    st.markdown(missing_tags or "<span class='tag-matched'>All covered!</span>", unsafe_allow_html=True)

            # Best match deep-dive
            best = batch_results[0]
            st.markdown(f"### Best Match Deep-Dive: {best['title']}")
            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("**Matched Skills**")
                tags = " ".join([f"<span class='tag-matched'>{html.escape(s)}</span>" for s in best["matched_list"]])
                st.markdown(tags or "<span class='tag-missing'>None</span>", unsafe_allow_html=True)
            with bc2:
                st.markdown("**Missing Skills**")
                st.markdown(
                    build_missing_skills_html(
                        best["missing_list"],
                        best.get("optional_missing_skills"),
                    ),
                    unsafe_allow_html=True,
                )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Bulk Resumes (many resumes vs one JD)
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Bulk Resumes - Compare Multiple Resumes Against One Job")
    _normalize_jd_widget_state("bulk_jd_ta")
    bulk_jd_text = st.text_area(
        "Job description",
        height=220,
        key="bulk_jd_ta",
        placeholder="Paste the job description here...",
        label_visibility="collapsed",
        on_change=_clean_jd_widget_state,
        args=("bulk_jd_ta",),
    )
    bulk_jd_text = _limit_text(clean_jd_text(bulk_jd_text), "Job description")
    bulk_files = st.file_uploader(
        "Resume PDFs (up to 10 files, 5 MB each)",
        type=["pdf"],
        accept_multiple_files=True,
        key="bulk_resume_pdfs",
    )

    upload_indices, upload_messages = check_upload_limits(
        [(file.name, file.size) for file in bulk_files]
    )
    for upload_message in upload_messages:
        st.warning(html.escape(upload_message))

    bulk_signature = (
        bulk_jd_text,
        tuple((file.name, file.size) for file in bulk_files),
    )
    if st.session_state.get("bulk_signature") != bulk_signature:
        st.session_state.pop("bulk_results", None)

    bulk_run = st.button("Analyze Resume Set", key="bulk_analyze", type="primary", use_container_width=True)
    st.caption("First run after idle can take 1-2 minutes while the model loads. Click once and wait.")
    if bulk_run:
        st.session_state.pop("bulk_results", None)
        if not bulk_jd_text.strip():
            st.error("Please provide a job description.")
        elif not bulk_files:
            st.error("Please upload at least one resume PDF.")
        elif not upload_indices:
            st.error("No uploaded resumes passed the file-size limit.")
        else:
            with st.spinner(
                f"Running semantic, TF-IDF, and keyword analysis on {len(upload_indices)} resumes..."
            ):
                analyzer = ResumeAnalyzer()
                prepared_jd = analyzer.prepare_job_description(
                    bulk_jd_text,
                    precompute_embeddings=True,
                )
                rows = []
                details = {}
                progress = st.progress(0, text="Analyzing resumes one at a time...")

                for processed_index, file_index in enumerate(upload_indices, start=1):
                    uploaded_file = bulk_files[file_index]
                    file_name = uploaded_file.name
                    escaped_name = html.escape(file_name)
                    analysis = None
                    resume_text = ""
                    try:
                        memory_mb = get_available_memory_mb()
                        logger.info(
                            "Available memory before bulk resume %s: %s",
                            file_name,
                            f"{memory_mb:.1f} MB" if memory_mb is not None else "unknown",
                        )
                        resume_text, _ = _read_pdf(uploaded_file, f"Resume {escaped_name}")
                        if resume_text:
                            analysis = analyzer.analyze(
                                resume_text,
                                bulk_jd_text,
                                prepared_job_description=prepared_jd,
                            )
                            row = {
                                "_detail_id": file_index,
                                "file_name": file_name,
                                "overall_pct": round(analysis["overall_score"] * 100),
                                "_overall_score": analysis["overall_score"],
                                "semantic_pct": round(analysis["semantic_score"] * 100),
                                "_semantic_score": analysis["semantic_score"],
                                "skill_coverage_pct": round(analysis["skill_coverage"] * 100),
                                "_skill_coverage_score": analysis["skill_coverage"],
                                "strong_count": len(analysis["strong_matches"]),
                                "partial_count": len(analysis["partial_matches"]),
                                "gaps_count": len(analysis["gaps"]),
                                "top_missing_skills": ", ".join(analysis["missing_skills"][:3]),
                                "optional_missing_skills": analysis["optional_missing_skills"],
                                "mode": "semantic" if analysis["embeddings_used"] else "fallback",
                            }
                            rows.append(row)
                            details[file_index] = {
                                "mode": row["mode"],
                                "embedding_message": analysis["embedding_message"],
                                "strong_matches": analysis["strong_matches"],
                                "partial_matches": analysis["partial_matches"],
                                "gaps": analysis["gaps"],
                            }
                    except Exception:
                        logger.exception("Bulk resume analysis failed for %s", file_name)
                        st.error(f"Could not process {escaped_name}; the other resumes will continue.")
                    finally:
                        memory_mb = get_available_memory_mb()
                        logger.info(
                            "Available memory after bulk resume %s: %s",
                            file_name,
                            f"{memory_mb:.1f} MB" if memory_mb is not None else "unknown",
                        )
                        del analysis, resume_text, uploaded_file
                        gc.collect()
                        progress.progress(
                            processed_index / len(upload_indices),
                            text=f"Processed {processed_index} of {len(upload_indices)} files",
                        )

                progress.empty()
                ranked_rows = rank_results(rows)
                details_by_rank = {}
                for row in ranked_rows:
                    details_by_rank[row["rank"]] = details.pop(row.pop("_detail_id"))
                st.session_state["bulk_signature"] = bulk_signature
                st.session_state["bulk_results"] = {
                    "rows": ranked_rows,
                    "details": details_by_rank,
                }
                del prepared_jd, analyzer, bulk_files
                gc.collect()

    bulk_results = st.session_state.get("bulk_results")
    if bulk_results and bulk_results.get("rows"):
        ranked_rows = bulk_results["rows"]
        _render_bulk_leaderboard(ranked_rows)
        st.download_button(
            "Download ranked results (CSV)",
            data=build_ranked_csv(ranked_rows),
            file_name="bulk_resume_results.csv",
            mime="text/csv",
        )
        selected_rank = st.selectbox(
            "Resume evidence details",
            options=[row["rank"] for row in ranked_rows],
            format_func=lambda rank: (
                f"{rank}. "
                f"{next(row['file_name'] for row in ranked_rows if row['rank'] == rank)}"
            ),
        )
        selected_row = next(row for row in ranked_rows if row["rank"] == selected_rank)
        selected_details = bulk_results["details"][selected_rank]
        st.markdown(f"### Evidence: {html.escape(selected_row['file_name'])}")
        if selected_details["mode"] == "fallback":
            st.info(selected_details["embedding_message"] or "Requirement evidence is unavailable in fallback mode.")
        else:
            _render_match_group("Strong", selected_details["strong_matches"], "No strong matches.")
            _render_match_group("Partial", selected_details["partial_matches"], "No partial matches.")
            _render_match_group("Gaps", selected_details["gaps"], "No gaps detected.")
    elif bulk_results:
        st.info("No resumes could be analyzed. Review the file messages above and try again.")

st.markdown('''
<footer class="brand-footer">
  <div><strong>AI Resume Screener</strong> · built by Ashutosh Gupta</div>
  <div><a href="https://github.com/ashutosh8950/ai-resume-screener" target="_blank" rel="noopener noreferrer">GitHub</a><a href="https://www.linkedin.com/in/im-ashutosh-gupta/" target="_blank" rel="noopener noreferrer">LinkedIn</a></div>
</footer>
''', unsafe_allow_html=True)
