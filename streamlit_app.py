"""Credit Risk Model Drift Monitoring — Streamlit Dashboard.

Tabs (dynamic based on available results):
1. Overview — KPI cards, alert timeline, default rate (SBA)
2. Drift Analysis — Score PSI, feature PSI heatmap (SBA)
3. Model Performance — AUC over time by strategy (SBA)
4. Strategy Comparison — side-by-side table, retrain events (SBA)
5. Freddie Mac — Full mortgage drift replay and strategy results
6. UCI Benchmark — synthetic drift benchmark results
7. About — methodology, datasets, decisions
"""

from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from drift.charts import (
    add_alert_bands,
    add_event_annotations,
    alert_color,
    readable_name,
)
from drift.config import (
    ALERT_AMBER_SCORE_PSI,
    ALERT_GREEN_SCORE_PSI,
    BRAND,
    CHART_PALETTE,
    INK,
    PSI_COLOUR_CAP,
    REPORTS_DIR,
)

st.set_page_config(
    page_title="Credit Risk Drift Monitor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ─────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Global overrides */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Hide default Streamlit elements for cleaner look */
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}

/* Main container spacing */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 1200px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] .stMarkdown li {
    color: #e2e8f0 !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: transparent;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    height: 48px;
    padding: 0 24px;
    background-color: transparent;
    border: none;
    border-radius: 8px 8px 0 0;
    font-weight: 500;
    font-size: 0.9rem;
    color: #64748b;
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #1e40af;
    background-color: #eff6ff;
}
.stTabs [aria-selected="true"] {
    background-color: #eff6ff !important;
    color: #1e40af !important;
    font-weight: 600 !important;
    border-bottom: 3px solid #1e40af !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}
.stTabs [data-baseweb="tab-border"] {
    display: none;
}

/* KPI card container */
.kpi-card {
    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 20px 16px;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.03);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative;
    overflow: hidden;
    min-height: 110px;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #1e40af, #3b82f6, #60a5fa);
    border-radius: 16px 16px 0 0;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.08), 0 8px 24px rgba(0,0,0,0.06);
    border-color: #bfdbfe;
}
.kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-value-compact {
    font-size: 1.05rem !important;
    line-height: 1.35;
}
.kpi-value {
    font-size: 1.3rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.3;
    margin-bottom: 4px;
    white-space: nowrap;
}
.kpi-delta {
    font-size: 0.72rem;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 12px;
    display: inline-block;
    white-space: nowrap;
}
.kpi-delta.positive {
    color: #15803d;
    background: #f0fdf4;
}
.kpi-delta.negative {
    color: #dc2626;
    background: #fef2f2;
}
.kpi-delta.neutral {
    color: #64748b;
    background: #f1f5f9;
}

/* Accent KPI cards */
.kpi-card.accent-red::before {
    background: linear-gradient(90deg, #dc2626, #ef4444, #f87171);
}
.kpi-card.accent-green::before {
    background: linear-gradient(90deg, #15803d, #22c55e, #4ade80);
}
.kpi-card.accent-amber::before {
    background: linear-gradient(90deg, #d97706, #f59e0b, #fbbf24);
}

/* Section headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 32px 0 16px 0;
    padding-bottom: 12px;
    border-bottom: 2px solid #e2e8f0;
}
.section-header h3 {
    font-size: 1.15rem;
    font-weight: 600;
    color: #0f172a;
    margin: 0;
}
.section-header .section-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
    background: #eff6ff;
}
.section-caption {
    font-size: 0.85rem;
    color: #64748b;
    margin: -8px 0 20px 0;
    line-height: 1.5;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
}

/* Alert badge */
.alert-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.alert-green { background: #dcfce7; color: #15803d; }
.alert-amber { background: #fef3c7; color: #92400e; }
.alert-red { background: #fee2e2; color: #991b1b; }

/* Summary cards */
.summary-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 20px;
}

/* One line caption directly under a chart */
.chart-note {
    font-size: 0.82rem;
    line-height: 1.6;
    color: #64748b;
    padding: 2px 4px 0 4px;
    margin: -8px 0 18px 0;
}

/* Explanatory note under a table or chart */
.note-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #1e40af;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 16px 0 4px 0;
    font-size: 0.86rem;
    line-height: 1.65;
    color: #475569;
}
.note-card strong {
    color: #0f172a;
    font-weight: 600;
}

/* Metric highlight */
.metric-highlight {
    background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
    border: 1px solid #bfdbfe;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
}

/* Divider override */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, #cbd5e1, transparent);
    margin: 32px 0;
}

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #1e40af 100%);
    border-radius: 20px;
    padding: 32px 36px;
    margin-bottom: 28px;
    color: white;
    position: relative;
    overflow: hidden;
}
.hero-header::after {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 1.6rem;
    font-weight: 700;
    margin-bottom: 6px;
    position: relative;
    z-index: 1;
}
.hero-subtitle {
    font-size: 0.9rem;
    color: #93c5fd;
    font-weight: 400;
    position: relative;
    z-index: 1;
}

/* About page. These are real Streamlit containers, keyed so they can be
   styled: writing a bare opening <div> into st.markdown gets closed
   immediately, which draws an empty card and leaves the content outside it. */
.st-key-about_block_1, .st-key-about_block_2, .st-key-about_block_3,
.st-key-about_block_4, .st-key-about_block_5 {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 20px;
}
.st-key-about_block_1 h4, .st-key-about_block_2 h4, .st-key-about_block_3 h4,
.st-key-about_block_4 h4, .st-key-about_block_5 h4 {
    color: #1e40af;
    font-weight: 600;
    margin-bottom: 12px;
}

/* Animated fade-in */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}
.stTabs [data-baseweb="tab-panel"] {
    animation: fadeInUp 0.4s ease-out;
}

/* Plotly chart container */
div[data-testid="stPlotlyChart"] {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 8px;
    background: white;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}

/* Expander styling */
div[data-testid="stExpander"] {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 12px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ── Load data ───────────────────────────────────────────────────────────────


@st.cache_data
def _read_report(name: str, fingerprint: tuple[float, int]) -> dict:
    """Parse one report. `fingerprint` is part of the cache key, not used here.

    Without it these loaders take no arguments, so the cache has nothing to
    key on and keeps returning the first result it ever produced. That matters
    on deploy: the host reruns the script in the same process when it pulls new
    code, so a new app would go on showing the old numbers until someone
    restarted it by hand. Passing the file's timestamp and size in makes a
    changed report a different cache entry, and it is picked up on its own.
    """
    path = REPORTS_DIR / name
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def load_report(name: str) -> dict:
    """Load a report from reports/, re-reading it whenever the file changes."""
    path = REPORTS_DIR / name
    if not path.exists():
        return {}
    stat = path.stat()
    return _read_report(name, (stat.st_mtime, stat.st_size))


def load_drift_results() -> dict:
    return load_report("sba_drift_replay.json")


def load_strategy_results() -> dict:
    return load_report("sba_strategy_comparison.json")


def load_uci_results() -> dict:
    return load_report("uci_drift_benchmark.json")


def load_freddie_drift_results() -> dict:
    return load_report("freddie_drift_replay.json")


def load_freddie_strategy_results() -> dict:
    return load_report("freddie_strategy_comparison.json")


drift_data = load_drift_results()
strategy_data = load_strategy_results()
uci_data = load_uci_results()
freddie_drift_data = load_freddie_drift_results()
freddie_strategy_data = load_freddie_strategy_results()

has_sba = bool(drift_data and strategy_data)
has_uci = bool(uci_data)
has_freddie = bool(freddie_drift_data and freddie_strategy_data)

if not has_sba and not has_uci and not has_freddie:
    st.error(
        "No results found. Run the pipeline first:\n\n"
        "```\npython -m drift.run_pipeline\n```"
    )
    st.stop()

if has_sba:
    periods = drift_data["periods"]
    strats = {s["name"]: s for s in strategy_data["strategies"]}
else:
    periods = []
    strats = {}

uci_periods = uci_data["periods"] if has_uci else []


# ── Plotly theme ───────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    font=dict(family="Inter, -apple-system, sans-serif", size=13, color="#334155"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=60, r=24, t=48, b=56),
    title_font=dict(size=15, color="#0f172a", family="Inter, sans-serif"),
    title_x=0.0,
    title_xanchor="left",
    legend=dict(
        font=dict(size=12, color="#475569"),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#e2e8f0",
        borderwidth=1,
    ),
    xaxis=dict(
        gridcolor="#f1f5f9",
        linecolor="#cbd5e1",
        linewidth=1,
        tickfont=dict(size=11, color="#64748b"),
        title_font=dict(size=12, color="#475569"),
    ),
    yaxis=dict(
        gridcolor="#f1f5f9",
        linecolor="#cbd5e1",
        linewidth=1,
        tickfont=dict(size=11, color="#64748b"),
        title_font=dict(size=12, color="#475569"),
    ),
    hoverlabel=dict(
        bgcolor="white",
        bordercolor="#e2e8f0",
        font=dict(size=12, color="#0f172a", family="Inter, sans-serif"),
    ),
)


# ── Helpers ─────────────────────────────────────────────────────────────────


def kpi_card(
    label: str, value: str, delta: str = "", delta_color: str = "neutral",
    accent: str = "", compact: bool = False,
):
    """A headline card. `compact` shrinks the value for text that is words
    rather than a number, so it still fits the box on a narrow screen."""
    accent_class = f"accent-{accent}" if accent else ""
    value_class = "kpi-value kpi-value-compact" if compact else "kpi-value"
    delta_html = ""
    if delta:
        delta_html = f'<div class="kpi-delta {delta_color}">{delta}</div>'
    html = (
        f'<div class="kpi-card {accent_class}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{value_class}">{value}</div>'
        f'{delta_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def alert_mix_text(n_green: int, n_amber: int, n_red: int) -> str:
    """Alert counts written out, rather than 8G / 1A / 14R."""
    return f"{n_green} Green · {n_amber} Amber · {n_red} Red"


def section_header(title: str, icon: str = "", caption: str = ""):
    icon_html = f'<div class="section-icon">{icon}</div>' if icon else ""
    st.markdown(
        f'<div class="section-header">{icon_html}<h3>{title}</h3></div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def make_plotly_chart(fig: go.Figure, height: int = 450, title: str = ""):
    layout = dict(PLOTLY_LAYOUT)
    # A chart that asked for more room than the shared template gives, for event
    # labels above the plot, a legend below it, or a label near the right edge,
    # keeps the larger margin.
    margin = dict(layout["margin"])
    for side in ("t", "b", "r"):
        asked = getattr(fig.layout.margin, side)
        if asked is not None and asked > margin[side]:
            margin[side] = asked
    layout["margin"] = margin
    fig.update_layout(**layout, height=height)
    if title:
        fig.update_layout(title_text=title)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


AUTHOR_NAME = "Vamshidhar Singh"
AUTHOR_GITHUB = "https://github.com/vamshidharsingh"
AUTHOR_LINKEDIN = "https://www.linkedin.com/in/vamshidhars1/"


strat_labels = {
    "never": "Never Retrain",
    "scheduled": "Scheduled (Yearly)",
    "drift_triggered": "Triggered by Drift",
}

strat_colors = {
    "never": CHART_PALETTE["never_retrain"],
    "scheduled": CHART_PALETTE["scheduled"],
    "drift_triggered": CHART_PALETTE["drift_triggered"],
}


def build_heatmap_data(period_list):
    all_feature_names = set()
    for p in period_list:
        for d in p.get("top_drifting", []):
            all_feature_names.add(d["name"])
    feature_names = sorted(all_feature_names)
    if not feature_names:
        return None, None, None
    heatmap_z = []
    for feat in feature_names:
        row = []
        for p in period_list:
            val = 0
            for d in p.get("top_drifting", []):
                if d["name"] == feat:
                    val = d["psi"]
                    break
            row.append(val)
        heatmap_z.append(row)
    return heatmap_z, feature_names, period_list


HEATMAP_CAPTION = (
    "The five features that moved most in each period, so a feature appears here if it "
    "was in the top five at least once. Pale means it was not among them that period. "
    f"Colour stops at PSI {PSI_COLOUR_CAP:.0f}; above that the old and new distributions "
    "barely overlap and the exact number carries no extra meaning. Hover for the value."
)


def render_heatmap(heatmap_z, feature_names, period_list, x_label_fn, x_title, title):
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_z,
        x=[x_label_fn(p) for p in period_list],
        y=[readable_name(f) for f in feature_names],
        zmin=0,
        zmax=PSI_COLOUR_CAP,
        colorscale=[
            [0.00, "#f0f9ff"],
            [0.10, "#bae6fd"],
            [0.25, "#fde68a"],
            [0.60, "#fb923c"],
            [1.00, "#dc2626"],
        ],
        hovertemplate="Feature: %{y}<br>Period: %{x}<br>PSI: %{z:.3f}<extra></extra>",
        colorbar=dict(
            title=dict(text="PSI", font=dict(size=12)),
            thickness=14,
            len=0.9,
            tickfont=dict(size=10),
            tickvals=[0, 0.10, 0.25, 0.50, PSI_COLOUR_CAP],
            ticktext=["0", "0.10", "0.25", "0.50", f"{PSI_COLOUR_CAP:.0f}+"],
        ),
    ))
    fig.update_layout(
        height=max(300, len(feature_names) * 38),
        margin=dict(l=180, r=20, t=48, b=56),
        xaxis_title=x_title,
    )
    make_plotly_chart(fig, title=title)


def render_alert_timeline(period_list, x_title="Fiscal Year", height: int = 190):
    years = [p["period"] for p in period_list]
    alerts = [p["overall_alert"] for p in period_list]
    fig = go.Figure()
    for alert_level in ["green", "amber", "red"]:
        mask_x = [y for y, a in zip(years, alerts, strict=False) if a == alert_level]
        mask_y = [1] * len(mask_x)
        fig.add_trace(go.Bar(
            x=mask_x, y=mask_y,
            name=alert_level.title(),
            marker_color=alert_color(alert_level),
            marker_line=dict(width=0),
            hovertemplate="%{x}: " + alert_level.title() + "<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack",
        showlegend=True,
        yaxis=dict(visible=False),
        xaxis_title=x_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    make_plotly_chart(fig, height, title="Alert Timeline")


def render_strategy_auc(strat_dict, x_title="Fiscal Year"):
    fig = go.Figure()
    for sname in ["never", "scheduled", "drift_triggered"]:
        s = strat_dict[sname]
        per_years = [p["period"] for p in s["periods"]]
        per_aucs = [p["auc"] for p in s["periods"]]
        # The three policies sit exactly on top of one another for long stretches,
        # so each is drawn so the ones beneath it stay visible: a thick plain
        # underlay for the baseline, a normal line for the schedule, and a dashed
        # line on top for the trigger.
        style = {
            "never": dict(width=5, dash="solid", marker=5),
            "scheduled": dict(width=2.5, dash="solid", marker=6),
            "drift_triggered": dict(width=2, dash="dash", marker=5),
        }[sname]
        fig.add_trace(go.Scatter(
            x=per_years,
            y=per_aucs,
            mode="lines+markers",
            name=strat_labels[sname],
            line=dict(color=strat_colors[sname], width=style["width"], dash=style["dash"]),
            marker=dict(size=style["marker"]),
            hovertemplate=f"{strat_labels[sname]}<br>%{{x}}<br>AUC: %{{y:.4f}}<extra></extra>",
        ))
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title="AUC-ROC",
        yaxis_range=[0.5, 1.0],
        # Below the axis: the event labels occupy the space above the plot.
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    add_event_annotations(fig)
    fig.update_layout(margin_b=96)
    make_plotly_chart(fig, 480, title="Model AUC by Retraining Strategy")

    st.markdown(
        f'<div class="chart-note">{_strategy_auc_note(strat_dict)}</div>',
        unsafe_allow_html=True,
    )


def _strategy_auc_note(strat_dict) -> str:
    """Explain which of the three lines overlap, so an overlap is not read as a bug."""
    def series(name):
        return {p["period"]: p["auc"] for p in strat_dict[name]["periods"]}

    never, sched, trig = series("never"), series("scheduled"), series("drift_triggered")
    head = (
        "Each line is the AUC the sitting champion scored on that year's loans, "
        "under one retraining policy. Higher is better. "
    )

    if trig == never:
        return head + (
            "Triggered by Drift lies exactly on top of Never Retrain because no period "
            "raised a red alert, so it never retrained at all. The gap to Scheduled is "
            "what the alert rule costs on this dataset."
        )
    if trig == sched:
        return head + (
            "Triggered by Drift lies exactly on top of Scheduled because every period "
            "raised a red alert, so the trigger fired every year and the two policies "
            "became the same thing."
        )

    split = next((y for y in sorted(never) if trig[y] != never[y]), None)
    events = strat_dict["drift_triggered"].get("retrain_events", [])
    first_promoted = next((e["period"] for e in events if e["promoted"]), None)

    if split and first_promoted:
        tail = (
            f"Triggered by Drift sits on top of Never Retrain while the alerts are "
            f"green, promotes its first new model in {first_promoted}, and so scores "
            f"differently from {split} onward, converging on Scheduled. "
        )
    elif split:
        tail = (
            f"Triggered by Drift sits on top of Never Retrain until {split}, then "
            "retrains and converges on Scheduled. "
        )
    else:
        tail = ""

    return head + tail + (
        "Where two lines overlap they are genuinely identical, not hidden."
    )


def render_retrain_events(strat_dict):
    for sname in ["scheduled", "drift_triggered"]:
        s = strat_dict[sname]
        events = s.get("retrain_events", [])
        if not events:
            continue
        promoted = sum(1 for e in events if e["promoted"])
        with st.expander(f"**{strat_labels[sname]}** : {len(events)} attempts, {promoted} promoted", expanded=False):
            event_rows = []
            for e in events:
                status = "Promoted" if e["promoted"] else "Kept champion"
                event_rows.append({
                    "Period": e.get("period", ""),
                    "Training": f"{e['training_years'][0]} to {e['training_years'][-1]}",
                    "Compare": e.get("comparison_year", ""),
                    "Champion AUC": f"{e['champion_auc']:.4f}",
                    "Challenger AUC": f"{e['challenger_auc']:.4f}",
                    "AUC Diff": f"{e['auc_diff']:+.4f}",
                    "95% CI": f"[{e['ci_lo']:+.4f}, {e['ci_hi']:+.4f}]",
                    "Result": status,
                })
            st.dataframe(event_rows, use_container_width=True, hide_index=True)


def render_comparison_table(comparison, strategies=None):
    """Summary table. With `strategies` it also names the model each one ended on.

    That column is the answer to the obvious question about this table: two
    rows showing the same final AUC look like a mistake until you can see they
    finished on the same model.
    """
    by_name = {s["name"]: s for s in (strategies or [])}
    comp_rows = []
    for sname in ["never", "scheduled", "drift_triggered"]:
        c = comparison[sname]
        row = {
            "Strategy": strat_labels.get(sname, sname),
            "Retrains": c["n_retrains"],
            "Attempts": c["n_attempts"],
            "Mean Mon. AUC": f"{c['mean_monitoring_auc']:.4f}",
            "Mean Final AUC": f"{c['final_mean_auc']:.4f}",
        }
        s = by_name.get(sname)
        if s and s.get("final_eval"):
            row["Final Model"] = champion_label(s["final_eval"][0].get("champion", ""))
        comp_rows.append(row)
    st.dataframe(comp_rows, use_container_width=True, hide_index=True)


def render_tie_note():
    """Explain any strategies that finish on the same number, from the data."""
    bits = []
    for label, data in (("SBA 7(a)", strategy_data),
                        ("Freddie Mac", freddie_strategy_data if has_freddie else None)):
        if not data:
            continue
        S = {s["name"]: s for s in data["strategies"]}
        sched, trig = S.get("scheduled"), S.get("drift_triggered")
        if not sched or not trig:
            continue
        champ_s = sched["final_eval"][0].get("champion")
        champ_t = trig["final_eval"][0].get("champion")
        if champ_s != champ_t:
            continue
        c = data["comparison"]
        bits.append(
            f"On <strong>{label}</strong> both end on {champ_label_plain(champ_s)}, "
            f"so the final evaluation scores one model twice and returns one number. "
            f"Triggered by Drift got there from {c['drift_triggered']['n_retrains']} "
            f"promotions against Scheduled's {c['scheduled']['n_retrains']}."
        )
    if not bits:
        return ""
    return (
        '<div class="note-card"><strong>Why Scheduled and Triggered by Drift share a '
        "final AUC.</strong> They are not two models that happen to score the same. "
        "Once drift turns red it mostly stays red, so the trigger fires in nearly "
        "every year the schedule does and promotes the same challengers, converging "
        "on the same champion. " + " ".join(bits) +
        " The difference between the two policies is therefore cost, not accuracy: "
        "the same destination, reached with fewer retraining runs.</div>"
    )


def champ_label_plain(name: str) -> str:
    if name and name.startswith("gbm_FY"):
        return "<code>" + name + "</code>"
    return "the original baseline"


def champion_label(name: str) -> str:
    """One naming scheme for models, whether they came from the baseline run or a retrain.

    The pipeline names the baseline after its algorithm and retrained models after
    their training years, which reads as two different things in the same column.
    """
    if not name:
        return "Unknown"
    if name.startswith("gbm_FY"):
        years = name.removeprefix("gbm_FY").replace("-", " to ")
        return f"Retrained on {years}"
    return "Original baseline"


def add_held_out_psi(fig, held_out, prefix=""):
    """Append the held-back periods to a Score PSI chart, clearly marked.

    Measuring drift on them is unsupervised, so it does not spend the hold-out:
    no model is chosen and no retrain is triggered from these years. It does
    put the most recent vintages on the chart, which is where a reader looks
    first.
    """
    if not held_out:
        return 0.0

    xs = [p["period"] for p in held_out]
    ys = [p["score_psi"] for p in held_out]
    fig.add_trace(go.Scatter(
        x=xs, y=ys,
        mode="lines+markers",
        name="Held back for final evaluation",
        line=dict(color=CHART_PALETTE["highlight"], width=2.5, dash="dot"),
        marker=dict(size=7, symbol="diamond", line=dict(width=1, color="white")),
        hovertemplate=f"{prefix}%{{x}}<br>PSI: %{{y:.4f}}<br>held out<extra></extra>",
    ))
    fig.add_vrect(
        x0=xs[0] - 0.5, x1=xs[-1] + 0.5,
        fillcolor=CHART_PALETTE["highlight"], opacity=0.05, line_width=0,
        annotation_text="held back", annotation_position="top right",
        annotation=dict(font=dict(size=10, color=CHART_PALETTE["highlight"])),
    )
    # Enough bottom room for the axis title and the legend to sit clear of
    # each other; the callers raise the chart height to match.
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="top", y=-0.30, xanchor="center", x=0.5,
            font=dict(size=11),
        ),
        margin_b=150,
    )
    return max(ys)


CALIBRATION_CAPTION = (
    "Two different questions. AUC asks whether the model puts riskier borrowers "
    "above safer ones. Calibration asks whether a predicted 5% actually defaults "
    "5% of the time. A model can keep its ranking and still have its probabilities "
    "drift badly, and a lender that prices or provisions off those numbers cares "
    "about both."
)


def render_calibration_chart(period_list, x_title="Fiscal Year", period_prefix="FY"):
    """Predicted against actual default rate, period by period."""
    pts = [p for p in period_list if p.get("predicted_default_rate_pct") is not None]
    if not pts:
        return

    x = [p["period"] for p in pts]
    predicted = [p["predicted_default_rate_pct"] for p in pts]
    actual = [p["default_rate_pct"] for p in pts]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=actual, mode="lines+markers", name="Actual default rate",
        line=dict(color=INK, width=3),
        marker=dict(size=7, line=dict(width=1, color="white")),
        hovertemplate="%{x}<br>Actual: %{y:.2f}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=predicted, mode="lines+markers", name="Predicted by the model",
        # A clearly different hue, not just a different dash: at this size two
        # near-navy lines are indistinguishable.
        line=dict(color=CHART_PALETTE["challenger"], width=2.5, dash="dash"),
        marker=dict(size=6),
        hovertemplate="%{x}<br>Predicted: %{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title="Default Rate (%)",
        legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5),
    )
    add_event_annotations(fig)
    fig.update_layout(margin_b=120)
    make_plotly_chart(fig, 420, title="Predicted vs Actual Default Rate")

    gaps = [p["predicted_default_rate_pct"] - p["default_rate_pct"] for p in pts]
    worst = max(pts, key=lambda p: abs(
        p["predicted_default_rate_pct"] - p["default_rate_pct"]))
    worst_gap = worst["predicted_default_rate_pct"] - worst["default_rate_pct"]
    direction = "overstating" if worst_gap > 0 else "understating"
    st.markdown(
        f'<div class="chart-note">The dashed line is what the model expected, the '
        f'solid line is what happened. Above the solid line it is overstating risk, '
        f'below it understating. The widest gap is {abs(worst_gap):.2f} points at '
        f'{period_prefix}{worst["period"]}, where it predicted '
        f'{worst["predicted_default_rate_pct"]:.1f}% against an actual '
        f'{worst["default_rate_pct"]:.1f}% — {direction} risk by a wide margin while '
        f'its AUC that period was still {worst["auc"]:.4f}. Mean gap across the window '
        f'is {sum(gaps)/len(gaps):+.2f} points.</div>',
        unsafe_allow_html=True,
    )


PERIOD_DETAIL_CAPTION = (
    "One row per period. The alert comes from the Score PSI column alone; "
    "features drifted and AUC drop are shown for context and do not change it. "
    "Gini is 2 x AUC - 1 and KS is the widest gap between the score "
    "distributions of defaulters and non-defaulters, both measures of how well "
    "the model separates the two. Brier is the mean squared error of its "
    "probabilities, where lower is better. Predicted against Default Rate shows "
    "whether those probabilities are set at the right level."
)


def render_period_detail(
    period_list, period_label="Fiscal Year", count_label="Loans", extra=None,
):
    """Per-period table: the alert, plus the two measures that do not set it."""
    rows = []
    for p in period_list:
        row = {period_label: p["period"]}
        if extra:
            row.update(extra(p))
        auc = p.get("auc")
        drop = p.get("auc_drop")
        pred = p.get("predicted_default_rate_pct")
        row.update({
            count_label: f"{p['n_samples']:,}",
            "Default Rate": f"{p['default_rate_pct']:.1f}%",
            "Predicted": f"{pred:.1f}%" if pred is not None else "N/A",
            "Score PSI": f"{p['score_psi']:.4f}",
            "Alert": p["overall_alert"].upper(),
            "Features Drifted": p.get("n_features_red", 0),
            "AUC": f"{auc:.4f}" if auc is not None else "N/A",
            # Unsigned: a leading "+" on a column named Drop reads as an increase.
            "AUC Drop": f"{drop:.4f}" if drop is not None else "N/A",
            "Gini": f"{p['gini']:.4f}" if p.get("gini") is not None else "N/A",
            "KS": f"{p['ks']:.4f}" if p.get("ks") is not None else "N/A",
            "Brier": f"{p['brier']:.5f}" if p.get("brier") is not None else "N/A",
        })
        rows.append(row)
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_final_eval(strat_dict):
    for sname in ["never", "scheduled", "drift_triggered"]:
        s = strat_dict[sname]
        with st.expander(f"**{strat_labels.get(sname, sname)}**", expanded=sname == "drift_triggered"):
            eval_rows = []
            for p in s.get("final_eval", []):
                eval_rows.append({
                    "Period": p.get("period", ""),
                    "Loans": f"{p['n_samples']:,}",
                    "Default Rate": f"{p['default_rate_pct']:.1f}%",
                    "AUC": f"{p['auc']:.4f}" if p["auc"] else "N/A",
                    "Champion": champion_label(p.get("champion", "")),
                })
            st.dataframe(eval_rows, use_container_width=True, hide_index=True)


# ── Sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Credit Risk Drift Monitor")
    st.markdown(
        f'<div style="font-size:0.8rem; color:#93c5fd; margin:-10px 0 2px 0;">'
        f"by {AUTHOR_NAME}</div>"
        f'<div style="font-size:0.75rem; margin-bottom:4px;">'
        f'<a href="{AUTHOR_GITHUB}" target="_blank" '
        f'style="color:#64748b; text-decoration:none;">GitHub</a>'
        f'<span style="color:#475569;"> · </span>'
        f'<a href="{AUTHOR_LINKEDIN}" target="_blank" '
        f'style="color:#64748b; text-decoration:none;">LinkedIn</a></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    datasets_available = []
    if has_sba:
        datasets_available.append("SBA 7(a)")
    if has_freddie:
        datasets_available.append("Freddie Mac")
    if has_uci:
        datasets_available.append("UCI Credit Card")

    st.markdown(f"**Datasets loaded:** {len(datasets_available)}")
    for ds in datasets_available:
        st.markdown(f"- {ds}")

    st.markdown("---")
    st.markdown("**Alert Thresholds**")
    st.markdown(
        "Each period's alert comes from one measure: how far the model's own "
        "score distribution has moved from the reference years (Score PSI)."
    )
    st.markdown(
        f"- Green: PSI below {ALERT_GREEN_SCORE_PSI}\n"
        f"- Amber: {ALERT_GREEN_SCORE_PSI} to {ALERT_AMBER_SCORE_PSI}\n"
        f"- Red: PSI above {ALERT_AMBER_SCORE_PSI}"
    )



# ── Tabs ────────────────────────────────────────────────────────────────────

tab_names = ["Overview", "Drift Analysis", "Model Performance", "Strategy Comparison"]
if has_freddie:
    tab_names.append("Freddie Mac")
if has_uci:
    tab_names.append("UCI Benchmark")
tab_names.append("About")

tabs = st.tabs(tab_names)
tab_idx = 0

# ============================================================================
# TAB 1 — Overview
# ============================================================================


def render_overview(cfg):
    """Headline view for one dataset. Both real books render through this."""
    pl = cfg["periods"]
    pre = cfg["prefix"]
    n_periods = len(pl)
    n_red = sum(1 for p in pl if p["overall_alert"] == "red")
    n_amber = sum(1 for p in pl if p["overall_alert"] == "amber")
    n_green = sum(1 for p in pl if p["overall_alert"] == "green")
    total_loans = sum(p["n_samples"] for p in pl)
    avg_def_rate = np.mean([p["default_rate_pct"] for p in pl])
    baseline_auc = pl[0]["auc"] if pl else 0
    latest_auc = pl[-1]["auc"] if pl else 0

    st.markdown(
        '<div class="hero-header">'
        f'<div class="hero-title">{cfg["title"]}</div>'
        '<div class="hero-subtitle">'
        f"{pre}{pl[0]['period']} to {pre}{pl[-1]['period']} monitored against the "
        f"{cfg['reference']} baseline · {total_loans:,} loans scored across these "
        f"{n_periods} {cfg['period_word']} · {cfg['span']}"
        "</div></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Periods", str(n_periods))
    with c2:
        kpi_card(
            "Alerts",
            alert_mix_text(n_green, n_amber, n_red),
            f"{n_red} of {n_periods} periods red",
            "negative" if n_red else "neutral",
            accent="red" if n_red else "green",
            compact=True,
        )
    with c3:
        kpi_card("Loans Scored", f"{total_loans:,}")

    c4, c5, c6 = st.columns(3)
    with c4:
        kpi_card("Avg Default", f"{avg_def_rate:.1f}%", "", "neutral", accent="amber")
    with c5:
        kpi_card("Baseline AUC", f"{baseline_auc:.4f}", "at deployment", "neutral")
    with c6:
        auc_change = latest_auc - baseline_auc if baseline_auc and latest_auc else 0
        kpi_card(
            "Latest AUC", f"{latest_auc:.4f}", f"{auc_change:+.4f}",
            "positive" if auc_change >= 0 else "negative",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([2, 1])

    with col_left:
        render_alert_timeline(pl, x_title=cfg["x_title"])

    with col_right:
        first_red = next((p["period"] for p in pl if p["overall_alert"] == "red"), None)
        green_run = 0
        for p_ in pl:
            if p_["overall_alert"] != "green":
                break
            green_run += 1

        if first_red is None:
            alert_story = (
                "The model's score distribution stays inside the green band in every "
                "monitoring period, so no period is flagged."
            )
        else:
            first_break = pl[green_run]
            turn = (
                f"crosses into amber in {pre}{first_break['period']} and turns red in "
                f"{pre}{first_red}"
                if first_break["overall_alert"] == "amber"
                else f"turns red in {pre}{first_red}"
            )
            alert_story = (
                f"The model's score distribution held inside the green band for the "
                f"first {green_run} {cfg['period_word']}, against the "
                f"{cfg['reference']} reference. It {turn}, then never comes back. "
                f"{cfg['narrative']}"
            )

        st.markdown(
            '<div class="summary-card">'
            "<h4 style='margin:0 0 12px 0; font-size:1rem; color:#0f172a;'>Alert Summary</h4>"
            "<div style='display:flex; gap:8px; flex-wrap:wrap;'>"
            f'<span class="alert-badge alert-green">Green: {n_green}</span>'
            f'<span class="alert-badge alert-amber">Amber: {n_amber}</span>'
            f'<span class="alert-badge alert-red">Red: {n_red}</span>'
            "</div>"
            "<div style='margin-top:16px; font-size:0.85rem; color:#64748b;'>"
            f"{alert_story}"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    section_header("Default Rate Over Time", "", cfg["default_caption"])

    fig_def = go.Figure()
    fig_def.add_trace(go.Bar(
        x=[p["period"] for p in pl],
        y=[p["default_rate_pct"] for p in pl],
        marker_color=BRAND,
        marker_line=dict(width=0),
        hovertemplate=(
            f"{pre}%{{x}}<br>Default rate: %{{y:.1f}}%"
            "<br>Loans: %{customdata:,}<extra></extra>"
        ),
        customdata=[p["n_samples"] for p in pl],
    ))
    fig_def.update_layout(xaxis_title=cfg["x_title"], yaxis_title="Default Rate (%)")
    add_event_annotations(fig_def)
    make_plotly_chart(fig_def, 360, title=f"Default Rate by {cfg['x_title']}")

    st.markdown(f'<div class="chart-note">{cfg["default_note"]}</div>',
                unsafe_allow_html=True)


OVERVIEW_DATASETS = {}
if has_sba:
    OVERVIEW_DATASETS["SBA 7(a) small business"] = {
        "title": "SBA 7(a) Loan Portfolio Drift Monitoring",
        "periods": periods,
        "prefix": "FY",
        "x_title": "Fiscal Year",
        "period_word": "years",
        "reference": "FY1991 to 1995",
        "span": "drawn from FY1991 to FY2021",
        "narrative": "The housing boom, the 2007 to 2009 crisis and the tighter "
                     "lending that followed all sit inside that run.",
        "default_caption": "Percentage of loans charged off within 5 years, by fiscal "
                           "year of approval",
        "default_note": "Monitoring years only. The three held back years are lower "
                        "again, and FY2020 and FY2021 lowest of all: see the note "
                        "under Final Evaluation on the Strategy Comparison tab.",
    }
if has_freddie:
    OVERVIEW_DATASETS["Freddie Mac mortgages"] = {
        "title": "Freddie Mac SFLLD Mortgage Drift Monitoring",
        "periods": freddie_drift_data["periods"],
        "prefix": "",
        "x_title": "Origination Year",
        "period_word": "vintages",
        "reference": "1999 to 2003",
        "span": "24-month outcome window · default is 90+ days past due",
        "narrative": "The crisis reshapes the book from the 2009 vintage onward.",
        "default_caption": "Percentage of loans 90+ days past due or exiting with a "
                           "credit related zero balance within 24 months, by "
                           "origination year",
        "default_note": "Monitoring vintages only. The 2021 to 2023 vintages are held "
                        "back for final evaluation and are scored once, at the end.",
    }

with tabs[tab_idx]:
    tab_idx += 1
    if not OVERVIEW_DATASETS:
        st.info("No dataset processed yet. Run a pipeline to see Overview results.")
    else:
        names = list(OVERVIEW_DATASETS)
        chosen = names[0]
        if len(names) > 1:
            chosen = st.radio(
                "Dataset", names, horizontal=True, label_visibility="collapsed",
                key="overview_dataset",
            )
        render_overview(OVERVIEW_DATASETS[chosen])

# ============================================================================
# TAB 2 — Drift Analysis
# ============================================================================
with tabs[tab_idx]:
    tab_idx += 1
    if has_sba:
        st.markdown(
            '<div class="hero-header">'
            '<div class="hero-title">Drift Analysis</div>'
            '<div class="hero-subtitle">PSI and statistical tests comparing each monitoring period to the FY1991 to 1995 reference distribution</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        section_header("Score PSI Over Time", "", "Population Stability Index of model score distribution vs reference")

        years = [p["period"] for p in periods]
        score_psis = [p["score_psi"] for p in periods]
        fig_psi = go.Figure()
        fig_psi.add_trace(go.Scatter(
            x=years,
            y=score_psis,
            mode="lines+markers",
            name="Score PSI",
            line=dict(color=BRAND, width=2.5),
            marker=dict(size=7, line=dict(width=1, color="white")),
            hovertemplate="FY%{x}<br>PSI: %{y:.4f}<extra></extra>",
            fill="tozeroy",
            fillcolor="rgba(30,64,175,0.06)",
        ))
        sba_held = drift_data.get("held_out_periods", [])
        held_max = add_held_out_psi(fig_psi, sba_held, prefix="FY")
        max_psi = max(max(score_psis), held_max) * 1.1
        add_alert_bands(fig_psi, ALERT_GREEN_SCORE_PSI, ALERT_AMBER_SCORE_PSI, max_psi)
        fig_psi.update_layout(
            xaxis_title="Fiscal Year",
            yaxis_title="Population Stability Index",
        )
        add_event_annotations(fig_psi)
        make_plotly_chart(fig_psi, 480 if sba_held else 400, title="Score PSI with Alert Bands")

        section_header("Top Feature Drift by Period", "", HEATMAP_CAPTION)

        heatmap_z, feature_names, _ = build_heatmap_data(periods)
        if heatmap_z:
            render_heatmap(
                heatmap_z, feature_names, periods,
                lambda p: f"FY{p['period']}", "Fiscal Year",
                "Feature PSI Heatmap",
            )

        section_header(
            "Baseline Model AUC Over Time", "",
            f"How the original FY1991 to 1995 model holds up. The dashed line is its "
            f"AUC on FY{periods[0]['period']}, the first year it had never seen, so "
            f"every drop is measured against performance at deployment rather than "
            f"against its own training years.",
        )

        aucs = [p["auc"] for p in periods]
        baseline_auc = periods[0]["auc"] if periods else 0
        fig_auc_base = go.Figure()
        fig_auc_base.add_trace(go.Scatter(
            x=years,
            y=aucs,
            mode="lines+markers",
            name="Baseline GBM",
            line=dict(color=CHART_PALETTE["red"], width=2.5),
            marker=dict(size=7, line=dict(width=1, color="white")),
            hovertemplate="FY%{x}<br>AUC: %{y:.4f}<extra></extra>",
        ))
        fig_auc_base.add_hline(
            y=baseline_auc,
            line=dict(color=CHART_PALETTE["reference"], width=1.5, dash="dash"),
            annotation_text=(
                f"AUC at deployment, FY{periods[0]['period']} ({baseline_auc:.3f})"
            ),
            annotation_position="top left",
        )
        fig_auc_base.update_layout(
            xaxis_title="Fiscal Year",
            yaxis_title="AUC-ROC",
            yaxis_range=[0.5, 1.0],
        )
        add_event_annotations(fig_auc_base)
        make_plotly_chart(fig_auc_base, 400, title="Baseline Model AUC Degradation")

        section_header("Calibration Over Time", "", CALIBRATION_CAPTION)
        render_calibration_chart(periods, x_title="Fiscal Year")

        section_header("Period Detail", "", PERIOD_DETAIL_CAPTION)
        render_period_detail(periods, period_label="Fiscal Year")
    else:
        st.info("SBA data not yet processed. Run the pipeline to see Drift Analysis.")

# ============================================================================
# TAB 3 — Model Performance
# ============================================================================
with tabs[tab_idx]:
    tab_idx += 1
    if has_sba:
        st.markdown(
            '<div class="hero-header">'
            '<div class="hero-title">Model Performance by Strategy — SBA 7(a)</div>'
            '<div class="hero-subtitle">AUC over time under three retraining strategies: never retrain, scheduled yearly, and triggered by drift alerts. The Freddie Mac equivalent is on the Freddie Mac tab.</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        render_strategy_auc(strats, x_title="Fiscal Year")

        section_header("Retrain Events", "", "Champion/challenger comparison with bootstrap confidence intervals")
        render_retrain_events(strats)
    else:
        st.info("SBA data not yet processed. Run the pipeline to see Model Performance.")

# ============================================================================
# TAB 4 — Strategy Comparison
# ============================================================================
with tabs[tab_idx]:
    tab_idx += 1
    if has_sba:
        st.markdown(
            '<div class="hero-header">'
            '<div class="hero-title">Strategy Comparison</div>'
            '<div class="hero-subtitle">Both datasets, across monitoring and the held back evaluation periods</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        section_header("SBA 7(a) small business")
        comparison = strategy_data.get("comparison", {})
        render_comparison_table(comparison, strategy_data.get("strategies"))

        if has_freddie:
            st.markdown("<br>", unsafe_allow_html=True)
            section_header("Freddie Mac mortgages")
            render_comparison_table(
                freddie_strategy_data.get("comparison", {}),
                freddie_strategy_data.get("strategies"),
            )

        st.markdown(render_tie_note(), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        section_header("Final Evaluation (FY2019 to 2021)", "", "Scored exactly once with each strategy's final champion model, never used to choose anything")
        render_final_eval(strats)

        st.markdown(
            '<div class="note-card">'
            "<strong>Why FY2020 and FY2021 default less.</strong> Both years are "
            "complete: the five year outcome window runs from the end of the fiscal "
            "year, so FY2021 closed on 30 September 2026, the date of this data "
            "extract. The share of loans with a known outcome is normal for both "
            "(86.2% and 86.9%, against 87.3% for FY2015), so the low rate is not "
            "missing data. Under the CARES Act the SBA paid six months of principal "
            "and interest on 7(a) loans, which kept many borrowers current through "
            "the pandemic. The years are kept in so the results still cover it."
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        section_header("AUC Lift from Retraining", "", "Difference in AUC between the scheduled retrained model and the original at each monitoring period")

        never_aucs = {p["period"]: p["auc"] for p in strats["never"]["periods"]}
        sched_aucs = {p["period"]: p["auc"] for p in strats["scheduled"]["periods"]}
        lift_years = sorted(never_aucs.keys())
        lift_vals = []
        for yr in lift_years:
            na = never_aucs.get(yr)
            sa = sched_aucs.get(yr)
            if na is not None and sa is not None:
                lift_vals.append(sa - na)
            else:
                lift_vals.append(0)

        fig_lift = go.Figure()
        fig_lift.add_trace(go.Bar(
            x=lift_years,
            y=lift_vals,
            marker_color=[
                CHART_PALETTE["scheduled"] if v > 0 else CHART_PALETTE["red"]
                for v in lift_vals
            ],
            marker_line=dict(width=0),
            hovertemplate="FY%{x}<br>AUC lift: %{y:+.4f}<extra></extra>",
        ))
        fig_lift.add_hline(y=0, line=dict(color=INK, width=1))
        fig_lift.update_layout(
            xaxis_title="Fiscal Year",
            yaxis_title="AUC Lift (Scheduled vs Never)",
        )
        make_plotly_chart(fig_lift, 350, title="AUC Lift: Scheduled vs Never Retrain")
    else:
        st.info("SBA data not yet processed. Run the pipeline to see Strategy Comparison.")

# ============================================================================
# TAB 5 — Freddie Mac (conditional)
# ============================================================================
if has_freddie:
    with tabs[tab_idx]:
        tab_idx += 1

        fm_periods = freddie_drift_data["periods"]
        fm_strats = {s["name"]: s for s in freddie_strategy_data["strategies"]}
        fm_comparison = freddie_strategy_data.get("comparison", {})

        fm_n_periods = len(fm_periods)
        fm_total_loans_header = sum(p["n_samples"] for p in fm_periods)

        st.markdown(
            '<div class="hero-header">'
            '<div class="hero-title">Freddie Mac SFLLD Mortgage Drift Monitoring</div>'
            '<div class="hero-subtitle">'
            f"{fm_periods[0]['period']} to {fm_periods[-1]['period']} monitored · "
            f"{fm_total_loans_header:,} loans scored across these {fm_n_periods} "
            "vintages · 24-month outcome window · default is 90+ days past due"
            "</div></div>",
            unsafe_allow_html=True,
        )

        # KPI row
        fm_n_green = sum(1 for p in fm_periods if p["overall_alert"] == "green")
        fm_n_amber = sum(1 for p in fm_periods if p["overall_alert"] == "amber")
        fm_n_red = sum(1 for p in fm_periods if p["overall_alert"] == "red")
        fm_total_loans = sum(p["n_samples"] for p in fm_periods)
        fm_avg_def = np.mean([p["default_rate_pct"] for p in fm_periods])
        fm_base_auc = fm_periods[0]["auc"] if fm_periods else 0
        fm_worst_auc = min(p["auc"] for p in fm_periods if p["auc"] is not None)

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Periods", str(fm_n_periods))
        with c2:
            if fm_n_red:
                fm_alert_note = f"{fm_n_red} of {fm_n_periods} periods red"
                fm_alert_tone = "negative"
            else:
                fm_alert_note = f"score drift stayed green in all {fm_n_periods}"
                fm_alert_tone = "neutral"
            kpi_card(
                "Alerts",
                alert_mix_text(fm_n_green, fm_n_amber, fm_n_red),
                fm_alert_note, fm_alert_tone, compact=True,
            )
        with c3:
            kpi_card("Loans Scored", f"{fm_total_loans:,}")

        c4, c5, c6 = st.columns(3)
        with c4:
            kpi_card("Avg Default", f"{fm_avg_def:.1f}%", "", "neutral", accent="amber")
        with c5:
            kpi_card("Baseline AUC", f"{fm_base_auc:.4f}", "at deployment", "neutral")
        with c6:
            # Same card as the Overview shows, so the two tabs agree. The worst
            # year is called out under the AUC chart instead of competing here.
            fm_latest_auc = fm_periods[-1]["auc"] if fm_periods else 0
            fm_change = fm_latest_auc - fm_base_auc if fm_base_auc and fm_latest_auc else 0
            kpi_card(
                "Latest AUC", f"{fm_latest_auc:.4f}", f"{fm_change:+.4f}",
                "positive" if fm_change >= 0 else "negative",
            )

        if not fm_n_red and not fm_n_amber:
            fm_peak_psi = max(p["score_psi"] for p in fm_periods)
            fm_peak_year = max(fm_periods, key=lambda p: p["score_psi"])["period"]
            st.markdown(
                '<div class="note-card">'
                "<strong>Green every year, and the model still got worse.</strong> "
                f"Score PSI peaks at just {fm_peak_psi:.4f} in {fm_peak_year}, far below "
                "the 0.10 amber line, so no period is flagged. Yet default rates swing "
                f"from {min(p['default_rate_pct'] for p in fm_periods):.2f}% to "
                f"{max(p['default_rate_pct'] for p in fm_periods):.2f}% and AUC falls from "
                f"{fm_base_auc:.4f} to {fm_worst_auc:.4f}. The model keeps ranking "
                "borrowers in much the same order, so the shape of its output barely "
                "moves even as the population behind it changes. This is the honest "
                "limit of watching the score alone: on this book it would have reported "
                "nothing wrong for 17 years. The feature view below is where the drift "
                "actually shows."
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        col_left, col_right = st.columns(2)

        with col_left:
            render_alert_timeline(fm_periods, x_title="Origination Year", height=230)

        with col_right:
            # No section header here: the left column has none either, and the chart
            # titles already name both. A header on one side only pushes this chart
            # down and the two stop lining up.
            fig_fm_def = go.Figure()
            fig_fm_def.add_trace(go.Bar(
                x=[p["period"] for p in fm_periods],
                y=[p["default_rate_pct"] for p in fm_periods],
                marker_color=BRAND,
                marker_line=dict(width=0),
                hovertemplate="%{x}<br>Default rate: %{y:.1f}%<br>Loans: %{customdata:,}<extra></extra>",
                customdata=[p["n_samples"] for p in fm_periods],
            ))
            fig_fm_def.update_layout(
                xaxis_title="Origination Year",
                yaxis_title="Default Rate (%)",
            )
            make_plotly_chart(fig_fm_def, 230, title="Default Rate by Origination Year")

        section_header("Score PSI Over Time", "", "Population Stability Index of model scores vs reference distribution")

        fm_years = [p["period"] for p in fm_periods]
        fm_score_psis = [p["score_psi"] for p in fm_periods]
        fig_fm_psi = go.Figure()
        fig_fm_psi.add_trace(go.Scatter(
            x=fm_years,
            y=fm_score_psis,
            mode="lines+markers",
            name="Score PSI",
            line=dict(color=BRAND, width=2.5),
            marker=dict(size=7, line=dict(width=1, color="white")),
            hovertemplate="%{x}<br>PSI: %{y:.4f}<extra></extra>",
            fill="tozeroy",
            fillcolor="rgba(30,64,175,0.06)",
        ))
        fm_held = freddie_drift_data.get("held_out_periods", [])
        fm_held_max = add_held_out_psi(fig_fm_psi, fm_held)
        max_fm_psi = max(max(fm_score_psis), fm_held_max) * 1.1
        add_alert_bands(fig_fm_psi, ALERT_GREEN_SCORE_PSI, ALERT_AMBER_SCORE_PSI, max_fm_psi)
        fig_fm_psi.update_layout(
            xaxis_title="Origination Year",
            yaxis_title="Population Stability Index",
        )
        add_event_annotations(fig_fm_psi)
        make_plotly_chart(fig_fm_psi, 480 if fm_held else 400, title="Score PSI with Alert Bands")

        section_header("Top Feature Drift by Period", "", HEATMAP_CAPTION)
        fm_z, fm_feats, _ = build_heatmap_data(fm_periods)
        if fm_z:
            render_heatmap(
                fm_z, fm_feats, fm_periods,
                lambda p: str(p["period"]), "Origination Year",
                "Feature PSI Heatmap",
            )

        section_header("Calibration Over Time", "", CALIBRATION_CAPTION)
        render_calibration_chart(fm_periods, x_title="Origination Year", period_prefix="")

        section_header("Period Detail", "", PERIOD_DETAIL_CAPTION)
        render_period_detail(fm_periods, period_label="Origination Year")

        render_strategy_auc(fm_strats, x_title="Origination Year")

        section_header("Strategy Comparison")
        render_comparison_table(fm_comparison, freddie_strategy_data.get("strategies"))

        st.markdown("<br>", unsafe_allow_html=True)

        section_header("Retrain Events")
        render_retrain_events(fm_strats)

        section_header("Final Evaluation", "", "Scored once with each strategy's final champion model")
        render_final_eval(fm_strats)

# ============================================================================
# TAB 6 — UCI Benchmark (conditional)
# ============================================================================
if has_uci:
    with tabs[tab_idx]:
        tab_idx += 1

        st.markdown(
            '<div class="hero-header">'
            '<div class="hero-title">UCI Credit Card Synthetic Drift Benchmark</div>'
            '<div class="hero-subtitle">'
            "30,000 Taiwan credit card clients · 12,000 of them (40%) form the "
            "reference · 20 simulated periods of 600 drawn from the remaining "
            "18,000, with progressive feature shifts"
            "</div></div>",
            unsafe_allow_html=True,
        )

        n_uci = uci_data["n_reference"] + uci_data["n_pool"]
        base_auc = uci_data["baseline_auc"]
        cv_auc = uci_data["baseline_cv_auc"]
        worst_auc = min(p["auc"] for p in uci_periods if p["auc"] is not None)
        final_auc = uci_periods[-1]["auc"] if uci_periods else 0

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Total Clients", f"{n_uci:,}")
        with c2:
            kpi_card(
                "Baseline AUC", f"{base_auc:.4f}", "5-fold cross-validated",
                "neutral", accent="green",
            )
        with c3:
            kpi_card("Worst AUC", f"{worst_auc:.4f}", f"{worst_auc - base_auc:+.4f}", "negative", accent="red")

        c4, c5, c6 = st.columns(3)
        with c4:
            kpi_card("Recovery AUC", f"{final_auc:.4f}", f"{final_auc - worst_auc:+.4f}", "positive", accent="green")
        with c5:
            n_uci_red = sum(1 for p in uci_periods if p["overall_alert"] == "red")
            n_uci_amber = sum(1 for p in uci_periods if p["overall_alert"] == "amber")
            n_uci_green = sum(1 for p in uci_periods if p["overall_alert"] == "green")
            kpi_card(
                "Alerts",
                alert_mix_text(n_uci_green, n_uci_amber, n_uci_red),
                f"{n_uci_red} of {len(uci_periods)} periods red",
                "negative", accent="red", compact=True,
            )
        with c6:
            kpi_card("Drift Phases", "4", "Simulated progression", "neutral")

        st.markdown("<br>", unsafe_allow_html=True)

        section_header("Score PSI Across Drift Phases", "", "Simulated drift progresses through mild, moderate, severe, and recovery phases")

        uci_ids = [p["period"] for p in uci_periods]
        uci_psis = [p["score_psi"] for p in uci_periods]
        uci_phases = [p["phase"] for p in uci_periods]

        # Deliberately not green / amber / red. Those three mean alert level
        # everywhere else in this app, and a Mild bar drawn green while its PSI
        # sits in the red band says two contradictory things at once. This is a
        # light-to-dark ramp for injected intensity, with a separate hue for
        # the recovery phase because it is a different kind of period.
        phase_colors = {
            "mild": "#bfdbfe",
            "moderate": "#60a5fa",
            "severe": "#1d4ed8",
            "recovery": "#7c3aed",
        }

        fig_uci_psi = go.Figure()
        for phase in ["mild", "moderate", "severe", "recovery"]:
            mask_x = [x for x, ph in zip(uci_ids, uci_phases, strict=False) if ph == phase]
            mask_y = [y for y, ph in zip(uci_psis, uci_phases, strict=False) if ph == phase]
            fig_uci_psi.add_trace(go.Bar(
                x=mask_x,
                y=mask_y,
                name=phase.title(),
                marker_color=phase_colors[phase],
                marker_line=dict(width=0),
                hovertemplate=f"{phase.title()}<br>Period %{{x}}<br>PSI: %{{y:.4f}}<extra></extra>",
            ))

        max_uci_psi = max(uci_psis) * 1.1
        add_alert_bands(fig_uci_psi, ALERT_GREEN_SCORE_PSI, ALERT_AMBER_SCORE_PSI, max_uci_psi)
        fig_uci_psi.update_layout(
            barmode="group",
            xaxis_title="Simulated Period",
            yaxis_title="Population Stability Index",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        make_plotly_chart(fig_uci_psi, 400, title="Score PSI by Drift Phase")

        section_header("Model AUC Degradation and Recovery")

        uci_aucs = [p["auc"] for p in uci_periods]
        fig_uci_auc = go.Figure()
        fig_uci_auc.add_trace(go.Scatter(
            x=uci_ids,
            y=uci_aucs,
            mode="lines+markers",
            name="Baseline GBM",
            line=dict(color=BRAND, width=2.5),
            marker=dict(
                size=9,
                color=[phase_colors.get(ph, BRAND) for ph in uci_phases],
                line=dict(width=1.5, color="white"),
            ),
            hovertemplate="Period %{x}<br>AUC: %{y:.4f}<extra></extra>",
        ))
        fig_uci_auc.add_hline(
            y=base_auc,
            line=dict(color=CHART_PALETTE["reference"], width=1.5, dash="dash"),
            annotation_text=f"Cross-validated baseline AUC ({base_auc:.3f})",
            annotation_position="top left",
        )
        fig_uci_auc.update_layout(
            xaxis_title="Simulated Period",
            yaxis_title="AUC-ROC",
            yaxis_range=[0.4, 0.9],
        )
        # Same palette as the phase bars above, and deliberately not the alert
        # colours: a band labelled Mild drawn in green would read as "healthy"
        # rather than "mild injected drift".
        for x0, x1, phase in (
            (0.5, 5.5, "mild"), (5.5, 10.5, "moderate"),
            (10.5, 15.5, "severe"), (15.5, 20.5, "recovery"),
        ):
            fig_uci_auc.add_vrect(
                x0=x0, x1=x1, fillcolor=phase_colors[phase], opacity=0.07,
                line_width=0,
                annotation_text=phase.title(), annotation_position="top left",
                annotation_font=dict(size=11, color=phase_colors[phase]),
            )
        make_plotly_chart(fig_uci_auc, 400, title="AUC Across Drift Phases")

        section_header("Top Feature Drift by Period", "", HEATMAP_CAPTION)
        uci_z, uci_feats, _ = build_heatmap_data(uci_periods)
        if uci_z:
            render_heatmap(
                uci_z, uci_feats, uci_periods,
                lambda p: f"P{p['period']}", "Simulated Period",
                "Feature PSI Heatmap",
            )

        section_header("Calibration Over Time", "", CALIBRATION_CAPTION)
        render_calibration_chart(uci_periods, x_title="Simulated Period", period_prefix="P")

        section_header("Period Detail", "", PERIOD_DETAIL_CAPTION)
        render_period_detail(
            uci_periods,
            period_label="Period",
            count_label="Clients",
            extra=lambda p: {
                "Phase": p["phase"].title(),
                "Drift Intensity": f"{p['drift_intensity']:.2f}",
            },
        )

# ============================================================================
# TAB — About
# ============================================================================
with tabs[tab_idx]:
    st.markdown(
        '<div class="hero-header">'
        '<div class="hero-title">About This Dashboard</div>'
        '<div class="hero-subtitle">Methodology, design decisions, and dataset documentation</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="about_block_1"):
        st.markdown("""#### Methodology

We trained a probability of default model on the earliest years of real lending
data, then replayed it through decades of new loans to see how it holds up over
time. The pipeline works in four stages.

First, raw loan records are loaded and default labels are derived using time aware
outcome windows so that only loans with a full observation period count. Second,
numeric and categorical features are engineered and baseline models (Logistic
Regression and Gradient Boosting) are trained with time ordered cross validation.
Third, the baseline is scored against each subsequent year, and drift is measured
with PSI, KS, and chi square tests. Each period gets a green, amber, or red alert
from one of those measures: how far the model's own score distribution has moved
from the reference years. Individual feature drift and any drop in accuracy are
reported beside it, but they do not set the alert. Fourth, three retraining
strategies are compared using champion/challenger testing backed by bootstrap
confidence intervals.
""")

    col1, col2 = st.columns(2)

    with col1, st.container(key="about_block_2"):
        st.markdown("""#### Retraining Strategies

| Strategy | Rule |
|----------|------|
| **Never Retrain** | Keep the original baseline model |
| **Scheduled** | Retrain yearly using a 3 year rolling window |
| **Triggered by Drift** | Retrain only when the drift alert is red |

A challenger model is promoted only when it clears two bars on a comparison
year: it beats the sitting champion by at least 0.005 AUC, and the 200 round
bootstrap interval for that gain stays above zero. An edge that could be noise
is not enough.
""")

    with col2, st.container(key="about_block_3"):
        st.markdown("""#### Design Principles

The model only sees data that would have been available at each point in time,
with no future information leaking in. Final evaluation years are scored once
and were never used to pick models or tune anything. Seeds, thresholds, and
splits are all fixed so results are fully reproducible. Raw data stays out of
the repository; only code and aggregated outputs are committed.

One measure sets each period's alert, the Score PSI, so a colour on this
dashboard always means the same thing:

| Level | Score PSI | Meaning |
|-------|-----------|---------|
| Green | Below 0.10 | Scores look like the reference years |
| Amber | 0.10 to 0.25 | Noticeable shift, worth watching |
| Red | Above 0.25 | Large shift, the model is scoring a different population |
""")

    with st.container(key="about_block_4"):
        st.markdown("""#### Datasets

| Dataset | Records | Scored in monitoring | Time Span | Outcome Window | Use |
|---------|---------|----------------------|-----------|----------------|-----|
| **SBA 7(a) FOIA** | 1,667,271 in usable years, 1,461,925 labelled | 1,193,031 | FY1991 to 2021 | 5 years | Primary: real world drift replay |
| **Freddie Mac SFLLD** | 1,250,000 (50,000 per vintage) | 850,000 | 1999 to 2023 | 24 months | Mortgage drift replay |
| **UCI Credit Card** | 30,000, of which 12,000 are the reference | 12,000 across 20 periods of 600 | Single snapshot | N/A | Benchmark: synthetic drift test |

Records counts every loan in the usable years. Scored in monitoring counts the
ones the replay actually graded, which excludes the reference years the model
trained on and the final evaluation years held back to the end.

**Every year shown has a closed outcome window.** The SBA extract is dated
30 September 2026 and the window is 5 years, so FY2021 closed on exactly that
date and FY2022 would not close until September 2027, which is why the data
stops at FY2021. Freddie Mac performance data runs to June 2026 against a
24 month window, so the 2023 vintages closed in December 2025 and 2024 would
need December 2026. No year in this dashboard has a partial outcome window,
so no default rate here is understated by loans that have not had time to go
bad.
""")

    if has_freddie:
        with st.container(key="about_block_5"):
            st.markdown("""#### Freddie Mac Findings

The Freddie Mac dataset covers 25 years of mortgage originations (1999 to 2023),
with 50,000 sample loans per vintage year. A loan counts as defaulted if it goes
90 or more days past due, or if it exits with a credit related zero balance code,
within 24 months of origination.

Default rates reached 6.2% for 2007 vintages during the financial crisis and 4.6%
for 2019 vintages, and AUC slid from 0.8054 in 2004 to 0.6819 in 2019.

Score drift stays green from 2004 to 2008, turns red in 2009 and peaks at 1.4482
on 2020 vintages. The alert mix is 5 green, 1 amber, 11 red.

This dataset reaches the same conclusion about retraining policy as SBA does, by
a different route. Triggering on alerts made 11 retrain attempts against the
yearly schedule's 14, promoted 8 against 9, and finished on the same champion
model with the same 0.7777 on the untouched 2021 to 2023 years, against 0.7654
for never retraining. Two real datasets with very different drift agreeing is
what makes the recommendation worth stating.

Retraining is worth less here than on SBA, 0.0123 of AUC rather than 0.17. The
24-month outcome window means a model is only two years stale when it retrains,
against six years for SBA, and the mortgage book had no equivalent of SBA's
FY2009 reporting change.
""")

    st.markdown("---")
    st.markdown(
        '<div style="text-align:center; padding: 24px 0 4px 0;">'
        '<div style="font-size:1rem; font-weight:600; color:#0f172a; margin-bottom:6px;">'
        "Credit Risk Model Drift Monitoring</div>"
        f'<div style="font-size:0.95rem; color:#1e40af; font-weight:600; '
        f'margin-bottom:6px;">Built by {AUTHOR_NAME}</div>'
        '<div style="font-size:0.82rem; color:#64748b; margin-bottom:4px;">'
        "Data sources: SBA 7(a) FOIA, Freddie Mac SFLLD, UCI Credit Card</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    footer_col1, footer_col2, footer_col3 = st.columns([1, 1, 1])
    with footer_col2:
        st.markdown(
            f'[GitHub]({AUTHOR_GITHUB}) · [LinkedIn]({AUTHOR_LINKEDIN})'
        )
