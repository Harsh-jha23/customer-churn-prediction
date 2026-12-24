r"""Professional Streamlit dashboard for churn scoring and retention analytics.

Run from the project root with::

    $env:PYTHONPATH = "src"
    .\.venv\Scripts\streamlit.exe run src/churn_prediction/dashboard.py

The dashboard uses the same leakage-safe pipeline as the API and training code.
Predictions are for prioritization only: the selected XGBoost probabilities are
not calibrated yet, so the dashboard keeps the fixed 0.50 decision threshold and
surfaces risk bands alongside the raw probability.
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction.config import (
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_MODEL_PATH,
    ID_COLUMN,
    MODEL_PATH_ENV_VAR,
    TARGET_COLUMN,
)
from churn_prediction.data import clean_telco_churn, load_raw_data
from churn_prediction.explain import (
    compute_shap_explanation,
    explain_customer,
    global_feature_importance,
)
from churn_prediction.features import FEATURE_COLUMNS, split_train_test
from churn_prediction.predict import (
    CHURN_LABEL_COLUMN,
    CHURN_PROBABILITY_COLUMN,
    load_model,
    predict_churn,
)
from churn_prediction.storage import (
    RISK_ORDER,
    PredictionStore,
    PredictionStoreError,
    add_risk_columns,
    classify_risk,
    resolve_database_url,
)

RISK_COLORS = {
    "Low": "#059669",
    "Moderate": "#D97706",
    "High": "#EA580C",
    "Critical": "#DC2626",
}
RISK_DESCRIPTIONS = {
    "Low": "Low churn risk",
    "Moderate": "Moderate churn risk",
    "High": "High churn risk",
    "Critical": "Critical churn risk",
}
TENURE_BIN_EDGES = (-1, 6, 12, 24, 48, 72)
TENURE_BIN_LABELS = ("0-6", "7-12", "13-24", "25-48", "49-72")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
CHART_ACCENT = "#4F46E5"
CHART_MUTED = "#64748B"
CHART_GRID = "#E2E8F0"


@st.cache_resource(show_spinner=False)
def load_prediction_store(database_url: str) -> PredictionStore:
    """Create and cache the PostgreSQL prediction store for dashboard sessions."""
    return PredictionStore(database_url)


def _get_prediction_store() -> PredictionStore:
    """Return the cached prediction store configured from DATABASE_URL."""
    return load_prediction_store(resolve_database_url())


@st.cache_data(show_spinner="Scoring customer portfolio…")
def load_scored_customers(model_path: str) -> pd.DataFrame:
    """Score the full cleaned portfolio once and cache the result."""
    df = clean_telco_churn(load_raw_data())
    model = load_model(Path(model_path))
    predictions = predict_churn(model, df.loc[:, list(FEATURE_COLUMNS)])
    scored = df.copy()
    scored["churn_probability"] = predictions[CHURN_PROBABILITY_COLUMN].to_numpy()
    scored["risk_category"] = scored["churn_probability"].map(classify_risk)
    scored["predicted_churn"] = predictions[CHURN_LABEL_COLUMN].to_numpy()
    scored["is_churn"] = scored[TARGET_COLUMN].eq("Yes")
    return scored


@st.cache_resource(show_spinner=False)
def load_model_resource(model_path: str) -> object:
    """Load and cache the fitted pipeline used by the scoring pages."""
    return load_model(Path(model_path))


@st.cache_data(show_spinner="Computing SHAP feature importance…")
def load_feature_importance(model_path: str, sample_size: int = 300) -> pd.DataFrame:
    """Compute grouped SHAP importance on a deterministic test-set sample."""
    df = clean_telco_churn(load_raw_data())
    _, x_test, _, _ = split_train_test(df)
    sample = x_test.sample(n=min(sample_size, len(x_test)), random_state=42)
    model = load_model(Path(model_path))
    explanation = compute_shap_explanation(model, sample)
    return global_feature_importance(explanation)


def _model_label(model: object) -> str:
    steps = getattr(model, "named_steps", None)
    if isinstance(steps, dict) and "model" in steps:
        return f"Pipeline({type(steps['model']).__name__})"
    return type(model).__name__


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #0F172A;
            --muted: #64748B;
            --surface: #FFFFFF;
            --canvas: #F6F8FC;
            --line: #E2E8F0;
            --accent: #4F46E5;
            --accent-soft: #EEF2FF;
            --positive: #059669;
            --warning: #D97706;
            --danger: #DC2626;
        }
        html, body, [class*="css"] {
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .stApp {
            background: var(--canvas);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1220 0%, #111C31 100%);
            border-right: 1px solid #1E293B;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 0.6rem;
            padding: 0.2rem 0.35rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(148, 163, 184, 0.12);
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.25rem 0 1.25rem 0;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 2.6rem;
            height: 2.6rem;
            border-radius: 0.8rem;
            background: linear-gradient(135deg, #6366F1, #8B5CF6);
            color: white;
            font-weight: 800;
            letter-spacing: -0.04em;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.35);
        }
        .brand-title {
            color: #F8FAFC;
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .brand-sub {
            color: #94A3B8;
            font-size: 0.74rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .sidebar-label {
            color: #94A3B8;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin: 1rem 0 0.35rem 0;
        }
        .model-card {
            border: 1px solid #273449;
            border-radius: 0.8rem;
            background: rgba(30, 41, 59, 0.65);
            padding: 0.85rem 0.9rem;
            margin-top: 0.35rem;
        }
        .status-dot {
            display: inline-block;
            width: 0.5rem;
            height: 0.5rem;
            border-radius: 50%;
            margin-right: 0.4rem;
            background: #34D399;
        }
        .status-dot.bad {
            background: #F87171;
        }
        .model-name {
            color: #F8FAFC;
            font-weight: 700;
            font-size: 0.86rem;
        }
        .model-meta {
            color: #94A3B8;
            font-size: 0.76rem;
            line-height: 1.6;
        }
        .hero {
            border: 1px solid var(--line);
            border-radius: 1.1rem;
            background:
                radial-gradient(circle at 92% 12%, rgba(99, 102, 241, 0.16), transparent 32%),
                linear-gradient(135deg, #FFFFFF 0%, #F8FAFF 100%);
            padding: 1.4rem 1.6rem 1.25rem 1.6rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.04);
        }
        .eyebrow {
            color: var(--accent);
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            color: var(--ink);
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.035em;
            line-height: 1.2;
        }
        .hero-sub {
            color: var(--muted);
            font-size: 0.92rem;
            max-width: 900px;
            margin-top: 0.4rem;
            line-height: 1.55;
        }
        .kpi-card {
            border: 1px solid var(--line);
            border-radius: 0.9rem;
            background: var(--surface);
            padding: 1rem 1.05rem;
            min-height: 7.3rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.035);
        }
        .kpi-card.accent { border-top: 3px solid var(--accent); }
        .kpi-card.positive { border-top: 3px solid var(--positive); }
        .kpi-card.warning { border-top: 3px solid var(--warning); }
        .kpi-card.danger { border-top: 3px solid var(--danger); }
        .kpi-label {
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .kpi-value {
            color: var(--ink);
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-top: 0.35rem;
        }
        .kpi-detail {
            color: var(--muted);
            font-size: 0.76rem;
            margin-top: 0.2rem;
            line-height: 1.35;
        }
        .section-title {
            color: var(--ink);
            font-size: 1.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 1.3rem 0 0.15rem 0;
        }
        .section-sub {
            color: var(--muted);
            font-size: 0.82rem;
            margin-bottom: 0.65rem;
        }
        .result-card {
            border: 1px solid var(--line);
            border-radius: 1rem;
            background:
                radial-gradient(circle at 90% 15%, rgba(79, 70, 229, 0.12), transparent 35%),
                #FFFFFF;
            padding: 1.25rem 1.35rem;
            margin: 0.5rem 0 1rem 0;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.05);
        }
        .result-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .result-probability {
            color: var(--ink);
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.06em;
            line-height: 1;
            margin-top: 0.35rem;
        }
        .result-meta {
            color: var(--muted);
            font-size: 0.82rem;
            margin-top: 0.55rem;
            line-height: 1.55;
        }
        .risk-pill {
            display: inline-block;
            border-radius: 999px;
            padding: 0.35rem 0.75rem;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            white-space: nowrap;
        }
        .probability-track {
            height: 0.55rem;
            border-radius: 999px;
            background: #EEF2F7;
            margin-top: 1rem;
            overflow: hidden;
        }
        .probability-fill {
            height: 100%;
            border-radius: 999px;
        }
        .empty-state {
            border: 1px dashed #CBD5E1;
            border-radius: 0.9rem;
            background: rgba(255, 255, 255, 0.65);
            padding: 1.2rem 1.3rem;
            color: var(--muted);
            font-size: 0.86rem;
        }
        .footer-note {
            color: #94A3B8;
            font-size: 0.72rem;
            line-height: 1.6;
            border-top: 1px solid var(--line);
            margin-top: 2rem;
            padding-top: 0.9rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: #EEF2F7;
            padding: 0.28rem;
            border-radius: 0.75rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 0.55rem;
            padding: 0.45rem 0.9rem;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            background: #FFFFFF;
            color: var(--accent);
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 0.75rem;
            overflow: hidden;
        }
        @media (max-width: 800px) {
            .block-container { padding-top: 1.2rem; }
            .hero-title { font-size: 1.4rem; }
            .result-probability { font-size: 2rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{html.escape(eyebrow)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <div class="hero-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(
    model: object,
    model_path: Path,
    scored: pd.DataFrame,
) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-mark">CI</div>
                <div>
                    <div class="brand-title">Churn Intelligence</div>
                    <div class="brand-sub">Retention analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Workspace",
            ("Overview", "Score customers", "Feature importance", "Prediction history"),
            label_visibility="collapsed",
        )
        st.markdown('<div class="sidebar-label">Model</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="model-card">
                <div class="model-name"><span class="status-dot"></span>{html.escape(_model_label(model))}</div>
                <div class="model-meta">
                    Threshold: {DEFAULT_DECISION_THRESHOLD:.2f}<br/>
                    Features: {len(FEATURE_COLUMNS)}<br/>
                    Artifact: {html.escape(model_path.name)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-label">Portfolio</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="model-card">
                <div class="model-name">{len(scored):,} customers</div>
                <div class="model-meta">
                    Actual churn: {scored[TARGET_COLUMN].eq("Yes").mean():.1%}<br/>
                    High / critical: {scored["risk_category"].isin(["High", "Critical"]).mean():.1%}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="footer-note">Probabilities are uncalibrated and intended '
            "for prioritization. Validate thresholds before operational use.</div>",
            unsafe_allow_html=True,
        )
    return page


def _kpi_card(label: str, value: str, detail: str, tone: str = "accent") -> None:
    st.markdown(
        f"""
        <div class="kpi-card {html.escape(tone)}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-detail">{html.escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _base_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelColor="#475569",
            titleColor="#334155",
            gridColor=CHART_GRID,
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
        )
        .configure_legend(labelColor="#475569", titleColor="#334155")
    )


def _risk_donut(scored: pd.DataFrame) -> alt.Chart:
    counts = (
        scored["risk_category"]
        .value_counts()
        .reindex(list(RISK_ORDER), fill_value=0)
        .rename_axis("risk_category")
        .reset_index(name="customers")
    )
    return _base_chart(
        alt.Chart(counts)
        .mark_arc(innerRadius=62, outerRadius=104, cornerRadius=4)
        .encode(
            theta=alt.Theta("customers:Q", title="Customers"),
            color=alt.Color(
                "risk_category:N",
                scale=alt.Scale(domain=list(RISK_ORDER), range=list(RISK_COLORS.values())),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("risk_category:N", title="Risk"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
            ],
        )
        .properties(height=290, title="Predicted risk distribution")
    )


def _churn_rate_by(scored: pd.DataFrame, column: str, title: str) -> alt.Chart:
    data = (
        scored.assign(is_churn=scored[TARGET_COLUMN].eq("Yes"))
        .groupby(column, as_index=False)
        .agg(customers=("customerID", "count"), churn_rate=("is_churn", "mean"))
    )
    data["churn_rate"] = data["churn_rate"] * 100
    base = alt.Chart(data).encode(
        x=alt.X(f"{column}:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("churn_rate:Q", title="Actual churn rate (%)"),
    )
    bars = base.mark_bar(cornerRadius=5, color=CHART_ACCENT).encode(
        tooltip=[
            alt.Tooltip(f"{column}:N", title=column),
            alt.Tooltip("customers:Q", title="Customers", format=","),
            alt.Tooltip("churn_rate:Q", title="Churn rate", format=".1f"),
        ]
    )
    labels = base.mark_text(dy=-8, color="#475569", fontSize=11).encode(
        text=alt.Text("churn_rate:Q", format=".1f")
    )
    return _base_chart((bars + labels).properties(height=290, title=title))


def _contract_risk_chart(scored: pd.DataFrame) -> alt.Chart:
    data = scored.groupby(["Contract", "risk_category"]).size().reset_index(name="customers")
    totals = data.groupby("Contract")["customers"].transform("sum")
    data["share"] = data["customers"] / totals * 100
    return _base_chart(
        alt.Chart(data)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("Contract:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="Share of customers (%)", stack="normalize"),
            color=alt.Color(
                "risk_category:N",
                scale=alt.Scale(domain=list(RISK_ORDER), range=list(RISK_COLORS.values())),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            order=alt.Order("risk_category:N", sort="ascending"),
            tooltip=[
                alt.Tooltip("Contract:N", title="Contract"),
                alt.Tooltip("risk_category:N", title="Risk"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
                alt.Tooltip("share:Q", title="Share", format=".1f"),
            ],
        )
        .properties(height=290, title="Risk mix by contract")
    )


def _tenure_chart(scored: pd.DataFrame) -> alt.Chart:
    data = scored.copy()
    data["tenure_band"] = pd.cut(
        data["tenure"],
        bins=TENURE_BIN_EDGES,
        labels=TENURE_BIN_LABELS,
        include_lowest=True,
    )
    summary = data.groupby("tenure_band", observed=True, as_index=False).agg(
        predicted_risk=("churn_probability", "mean"),
        actual_churn=("is_churn", "mean"),
    )
    summary["predicted_risk"] *= 100
    summary["actual_churn"] *= 100
    long = summary.melt(
        id_vars="tenure_band",
        value_vars=("predicted_risk", "actual_churn"),
        var_name="measure",
        value_name="rate",
    )
    long["measure"] = long["measure"].map(
        {"predicted_risk": "Mean predicted risk", "actual_churn": "Actual churn"}
    )
    return _base_chart(
        alt.Chart(long)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("tenure_band:N", title="Tenure (months)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Rate (%)"),
            color=alt.Color(
                "measure:N",
                scale=alt.Scale(
                    domain=["Mean predicted risk", "Actual churn"],
                    range=[CHART_ACCENT, "#94A3B8"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("tenure_band:N", title="Tenure"),
                alt.Tooltip("measure:N", title="Measure"),
                alt.Tooltip("rate:Q", title="Rate", format=".1f"),
            ],
        )
        .properties(height=290, title="Risk profile by tenure")
    )


def _render_overview(scored: pd.DataFrame) -> None:
    _render_header(
        "Portfolio overview",
        "Retention risk at a glance",
        "Explore predicted churn risk, actual customer outcomes, and the segments "
        "that deserve retention attention. Filters apply to every metric and chart below.",
    )

    with st.container(border=True):
        filter_columns = st.columns([1.5, 1.5, 1.4, 1.1])
        contracts = filter_columns[0].multiselect(
            "Contract",
            sorted(scored["Contract"].unique()),
            placeholder="All contracts",
        )
        internet_services = filter_columns[1].multiselect(
            "Internet service",
            sorted(scored["InternetService"].unique()),
            placeholder="All services",
        )
        risks = filter_columns[2].multiselect(
            "Predicted risk",
            list(RISK_ORDER),
            placeholder="All risk bands",
        )
        tenure_min = filter_columns[3].slider(
            "Minimum tenure",
            min_value=0,
            max_value=int(scored["tenure"].max()),
            value=0,
            step=1,
        )

    filtered = scored
    if contracts:
        filtered = filtered[filtered["Contract"].isin(contracts)]
    if internet_services:
        filtered = filtered[filtered["InternetService"].isin(internet_services)]
    if risks:
        filtered = filtered[filtered["risk_category"].isin(risks)]
    filtered = filtered[filtered["tenure"] >= tenure_min]

    if filtered.empty:
        st.warning("No customers match the selected filters. Broaden the filters to continue.")
        return

    actual_churn = filtered[TARGET_COLUMN].eq("Yes").mean() * 100
    high_risk = filtered["risk_category"].isin(["High", "Critical"])
    revenue_at_risk = filtered.loc[high_risk, "MonthlyCharges"].sum()
    kpi_columns = st.columns(4)
    with kpi_columns[0]:
        _kpi_card("Customers in view", f"{len(filtered):,}", "Filtered portfolio")
    with kpi_columns[1]:
        _kpi_card(
            "Actual churn rate", f"{actual_churn:.1f}%", "Observed in the dataset", "positive"
        )
    with kpi_columns[2]:
        _kpi_card(
            "High / critical risk",
            f"{high_risk.mean():.1%}",
            f"{int(high_risk.sum()):,} customers",
            "danger",
        )
    with kpi_columns[3]:
        _kpi_card(
            "Monthly revenue at risk",
            f"${revenue_at_risk:,.0f}",
            "Charges from high / critical customers",
            "warning",
        )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.altair_chart(_risk_donut(filtered), width="stretch")
    with chart_columns[1]:
        st.altair_chart(
            _churn_rate_by(filtered, "Contract", "Actual churn by contract"),
            width="stretch",
        )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.altair_chart(_contract_risk_chart(filtered), width="stretch")
    with chart_columns[1]:
        st.altair_chart(_tenure_chart(filtered), width="stretch")

    st.markdown('<div class="section-title">Highest-risk customers</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Ranked by predicted churn probability. '
        "Actual outcomes are shown for reference only.</div>",
        unsafe_allow_html=True,
    )
    top_risk = filtered.sort_values("churn_probability", ascending=False).head(12).copy()
    top_risk["risk_score"] = top_risk["churn_probability"] * 100
    display = top_risk[
        [
            "customerID",
            "Contract",
            "InternetService",
            "tenure",
            "MonthlyCharges",
            "risk_score",
            "risk_category",
            "Churn",
        ]
    ].rename(
        columns={
            "customerID": "Customer",
            "Contract": "Contract",
            "InternetService": "Internet",
            "tenure": "Tenure",
            "MonthlyCharges": "Monthly charges",
            "risk_score": "Risk score",
            "risk_category": "Risk band",
            "Churn": "Actual churn",
        }
    )
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "Risk score": st.column_config.ProgressColumn(
                "Risk score",
                help="Predicted churn probability",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            "Monthly charges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
        },
    )
    st.download_button(
        "Download filtered portfolio",
        data=_frame_to_csv_bytes(filtered),
        file_name="churn_scored_portfolio.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def _customer_form() -> tuple[bool, dict[str, Any]]:
    with st.form("single_customer_form", border=False):
        identity_columns = st.columns([1.2, 1.2, 1.2])
        customer_id = identity_columns[0].text_input(
            "Customer ID (optional)", value="CUST-1001", max_chars=64
        )
        gender = identity_columns[1].selectbox("Gender", ("Female", "Male"))
        senior = identity_columns[2].selectbox("Senior citizen", ("No", "Yes"))

        st.markdown("##### Account profile")
        profile_columns = st.columns(4)
        partner = profile_columns[0].selectbox("Partner", ("Yes", "No"))
        dependents = profile_columns[1].selectbox("Dependents", ("Yes", "No"))
        tenure = profile_columns[2].slider("Tenure (months)", 0, 120, 12)
        phone_service = profile_columns[3].selectbox("Phone service", ("Yes", "No"))

        service_columns = st.columns(3)
        multiple_lines = service_columns[0].selectbox(
            "Multiple lines", ("No", "Yes", "No phone service")
        )
        internet_service = service_columns[1].selectbox(
            "Internet service", ("DSL", "Fiber optic", "No")
        )
        contract = service_columns[2].selectbox(
            "Contract", ("Month-to-month", "One year", "Two year")
        )

        addon_columns = st.columns(3)
        online_security = addon_columns[0].selectbox(
            "Online security", ("No", "Yes", "No internet service")
        )
        online_backup = addon_columns[1].selectbox(
            "Online backup", ("No", "Yes", "No internet service")
        )
        device_protection = addon_columns[2].selectbox(
            "Device protection", ("No", "Yes", "No internet service")
        )

        support_columns = st.columns(3)
        tech_support = support_columns[0].selectbox(
            "Tech support", ("No", "Yes", "No internet service")
        )
        streaming_tv = support_columns[1].selectbox(
            "Streaming TV", ("No", "Yes", "No internet service")
        )
        streaming_movies = support_columns[2].selectbox(
            "Streaming movies", ("No", "Yes", "No internet service")
        )

        st.markdown("##### Billing")
        billing_columns = st.columns(4)
        paperless_billing = billing_columns[0].selectbox("Paperless billing", ("Yes", "No"))
        payment_method = billing_columns[1].selectbox(
            "Payment method",
            (
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ),
        )
        monthly_charges = billing_columns[2].number_input(
            "Monthly charges", min_value=0.0, max_value=1000.0, value=70.5, step=0.5
        )
        total_charges = billing_columns[3].number_input(
            "Total charges", min_value=0.0, max_value=1_000_000.0, value=845.0, step=1.0
        )

        submitted = st.form_submit_button(
            "Score customer",
            type="primary",
            width="stretch",
            icon=":material/bolt:",
        )

    payload = {
        "customerID": customer_id.strip() or None,
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }
    return submitted, payload


def _risk_badge(risk: str) -> str:
    color = RISK_COLORS.get(risk, CHART_MUTED)
    background = f"{color}18"
    return (
        f'<span class="risk-pill" style="color:{color}; background:{background}; '
        f'border:1px solid {color}33">{html.escape(RISK_DESCRIPTIONS.get(risk, risk))}</span>'
    )


def _render_prediction_result(result: dict[str, Any]) -> None:
    prediction = result["prediction"]
    customer = result["customer"]
    contributions = result["contributions"]
    probability = float(prediction[CHURN_PROBABILITY_COLUMN].iloc[0])
    risk = str(prediction["risk_category"].iloc[0])
    label = str(prediction[CHURN_LABEL_COLUMN].iloc[0])
    color = RISK_COLORS.get(risk, CHART_MUTED)
    customer_id = customer.get("customerID") or "Anonymous customer"

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-top">
                <div>
                    <div class="eyebrow">Predicted churn probability</div>
                    <div class="result-probability">{probability:.1%}</div>
                    <div class="result-meta">
                        Customer <strong>{html.escape(str(customer_id))}</strong><br/>
                        Prediction: <strong>{html.escape(label)}</strong> ·
                        Decision threshold: {DEFAULT_DECISION_THRESHOLD:.2f}
                    </div>
                </div>
                <div>{_risk_badge(risk)}</div>
            </div>
            <div class="probability-track">
                <div class="probability-fill" style="width:{probability * 100:.1f}%; background:{color};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(3)
    with metric_columns[0]:
        _kpi_card("Risk band", risk, "Based on predicted probability", "danger")
    with metric_columns[1]:
        _kpi_card(
            "Decision",
            "Churn" if label == "Yes" else "Retain",
            f"At threshold {DEFAULT_DECISION_THRESHOLD:.2f}",
            "warning" if label == "Yes" else "positive",
        )
    with metric_columns[2]:
        _kpi_card(
            "Top driver",
            str(contributions.iloc[0]["feature"]),
            "Largest absolute SHAP contribution",
            "accent",
        )

    st.markdown('<div class="section-title">Why this score?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Local SHAP contributions in log-odds. Positive values '
        "push churn risk up; negative values pull it down.</div>",
        unsafe_allow_html=True,
    )
    contribution_chart_data = contributions.head(10).copy()
    contribution_chart_data["direction"] = np.where(
        contribution_chart_data["shap_value"] >= 0,
        "Increases churn risk",
        "Reduces churn risk",
    )
    chart = (
        alt.Chart(contribution_chart_data)
        .mark_bar(cornerRadius=4)
        .encode(
            y=alt.Y(
                "feature:N",
                sort=alt.EncodingSortField(field="abs_shap_value", order="descending"),
                title=None,
            ),
            x=alt.X("shap_value:Q", title="SHAP contribution (log-odds)"),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Increases churn risk", "Reduces churn risk"],
                    range=["#DC2626", "#059669"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("value:N", title="Value"),
                alt.Tooltip("shap_value:Q", title="SHAP", format=".4f"),
            ],
        )
        .properties(height=330)
    )
    st.altair_chart(_base_chart(chart), width="stretch")
    with st.expander("View contribution details"):
        display = contributions[["feature", "value", "shap_value", "direction"]].copy()
        display["value"] = display["value"].astype(str)
        display = display.rename(
            columns={
                "feature": "Feature",
                "value": "Value",
                "shap_value": "SHAP contribution",
                "direction": "Direction",
            }
        )
        st.dataframe(display, width="stretch", hide_index=True)


def _render_single_tab(model: object) -> None:
    st.markdown('<div class="section-title">Score a customer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Enter the customer profile to generate a churn '
        "probability, risk band, and local explanation.</div>",
        unsafe_allow_html=True,
    )
    submitted, payload = _customer_form()

    if submitted:
        customer = pd.DataFrame([payload])
        try:
            prediction = add_risk_columns(predict_churn(model, customer))
            explanation = explain_customer(model, customer)
            st.session_state["single_prediction"] = {
                "prediction": prediction,
                "customer": payload,
                "contributions": explanation["contributions"],
            }
            try:
                _get_prediction_store().save_predictions(
                    prediction,
                    source="Single customer",
                    customer_details=customer,
                    mode="single",
                    endpoint="dashboard:single",
                    model_name=_model_label(model),
                )
            except (PredictionStoreError, ValueError, TypeError) as exc:
                st.warning(f"Prediction scored, but history could not be saved: {exc}")
        except (ValueError, TypeError, RuntimeError) as exc:
            st.error(f"Could not score this customer: {exc}")

    result = st.session_state.get("single_prediction")
    if result is None:
        st.markdown(
            '<div class="empty-state">Complete the profile above and select '
            "<strong>Score customer</strong> to see the prediction and explanation.</div>",
            unsafe_allow_html=True,
        )
        return

    _render_prediction_result(result)
    if st.button("Clear result", icon=":material/close:"):
        st.session_state.pop("single_prediction", None)
        st.rerun()


def _batch_template(scored: pd.DataFrame) -> bytes:
    columns = [ID_COLUMN, *FEATURE_COLUMNS]
    return _frame_to_csv_bytes(scored.head(2).loc[:, columns])


def _render_batch_tab(model: object, scored: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Score a customer batch</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Upload a CSV with the 19 raw Telco feature columns '
        "and an optional <code>customerID</code>. Download the template to see the expected schema.</div>",
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download CSV template",
        data=_batch_template(scored),
        file_name="churn_batch_template.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    uploaded = st.file_uploader("Upload customer CSV", type=("csv",), accept_multiple_files=False)
    if uploaded is None:
        st.markdown(
            '<div class="empty-state">Upload a CSV to preview and score a batch. '
            "Maximum batch size: 5,000 customers.</div>",
            unsafe_allow_html=True,
        )
        return

    try:
        customer_frame = pd.read_csv(
            uploaded,
            dtype={ID_COLUMN: str},
            nrows=5001,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return
    if customer_frame.empty:
        st.error("The uploaded CSV contains no customer rows.")
        return
    if len(customer_frame) > 5000:
        st.error("Batch size is limited to 5,000 customers in the dashboard.")
        return
    missing = [column for column in FEATURE_COLUMNS if column not in customer_frame.columns]
    if missing:
        st.error(f"Missing required feature columns: {missing}")
        return

    st.caption(f"Preview · {len(customer_frame):,} rows")
    st.dataframe(customer_frame.head(8), width="stretch", hide_index=True)

    if st.button(
        "Score batch",
        type="primary",
        icon=":material/bolt:",
        key="score_batch_button",
    ):
        scoring_frame = customer_frame.copy()
        if ID_COLUMN not in scoring_frame.columns:
            scoring_frame[ID_COLUMN] = [f"row-{index + 1}" for index in range(len(scoring_frame))]
        try:
            predictions = add_risk_columns(predict_churn(model, scoring_frame))
            result = scoring_frame.copy()
            result["churn_probability"] = predictions[CHURN_PROBABILITY_COLUMN].to_numpy()
            result["risk_category"] = predictions["risk_category"].to_numpy()
            result["churn_label"] = predictions[CHURN_LABEL_COLUMN].to_numpy()
            st.session_state["batch_prediction"] = result
            try:
                _get_prediction_store().save_predictions(
                    predictions,
                    source="Batch upload",
                    customer_details=scoring_frame,
                    mode="batch",
                    endpoint="dashboard:batch",
                    model_name=_model_label(model),
                )
            except (PredictionStoreError, ValueError, TypeError) as exc:
                st.warning(f"Batch scored, but history could not be saved: {exc}")
        except (ValueError, TypeError, RuntimeError) as exc:
            st.error(f"Could not score this batch: {exc}")

    result = st.session_state.get("batch_prediction")
    if result is None:
        return

    st.markdown('<div class="section-title">Batch results</div>', unsafe_allow_html=True)
    high_risk = result["risk_category"].isin(["High", "Critical"])
    kpi_columns = st.columns(3)
    with kpi_columns[0]:
        _kpi_card("Customers scored", f"{len(result):,}", "Rows in the uploaded batch")
    with kpi_columns[1]:
        _kpi_card(
            "Mean risk",
            f"{result['churn_probability'].mean():.1%}",
            "Average churn probability",
            "warning",
        )
    with kpi_columns[2]:
        _kpi_card(
            "High / critical",
            f"{int(high_risk.sum()):,}",
            f"{high_risk.mean():.1%} of the batch",
            "danger",
        )
    display = result[
        [
            ID_COLUMN,
            "Contract",
            "tenure",
            "MonthlyCharges",
            "churn_probability",
            "risk_category",
            "churn_label",
        ]
    ].copy()
    display["risk_score"] = display["churn_probability"] * 100
    display = display.rename(
        columns={
            ID_COLUMN: "Customer",
            "Contract": "Contract",
            "tenure": "Tenure",
            "MonthlyCharges": "Monthly charges",
            "risk_category": "Risk band",
            "churn_label": "Prediction",
        }
    )
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "Risk score": st.column_config.ProgressColumn(
                "Risk score", min_value=0, max_value=100, format="%.1f%%"
            ),
            "Monthly charges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
        },
    )
    st.download_button(
        "Download scored batch",
        data=_frame_to_csv_bytes(result),
        file_name="churn_batch_scored.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    if st.button("Clear batch results", icon=":material/close:"):
        st.session_state.pop("batch_prediction", None)
        st.rerun()


def _render_scoring(model: object, scored: pd.DataFrame) -> None:
    _render_header(
        "Customer scoring",
        "Score one customer or a whole portfolio",
        "Use the selected churn pipeline for individual decisions or batch triage. "
        "Every score includes a risk band; single-customer scores also include local SHAP drivers.",
    )
    single_tab, batch_tab = st.tabs(("Single customer", "Batch upload"))
    with single_tab:
        _render_single_tab(model)
    with batch_tab:
        _render_batch_tab(model, scored)


def _render_feature_importance(model_path: Path) -> None:
    _render_header(
        "Model explainability",
        "What drives churn risk?",
        "Grouped SHAP importance on a deterministic sample of the held-out test set. "
        "Values are mean absolute log-odds contributions, so larger bars indicate stronger influence.",
    )
    importance = load_feature_importance(str(model_path))
    chart_data = importance.head(15).sort_values("mean_abs_shap")
    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadius=4, color=CHART_ACCENT)
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X("mean_abs_shap:Q", title="Mean |SHAP value| (log-odds)"),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP|", format=".4f"),
                alt.Tooltip("mean_signed_shap:Q", title="Mean signed SHAP", format=".4f"),
            ],
        )
        .properties(height=430)
    )
    st.altair_chart(_base_chart(chart), width="stretch")

    st.markdown('<div class="section-title">Feature importance table</div>', unsafe_allow_html=True)
    st.dataframe(
        importance.rename(
            columns={
                "feature": "Feature",
                "mean_abs_shap": "Mean |SHAP|",
                "mean_signed_shap": "Mean signed SHAP",
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Mean |SHAP|": st.column_config.NumberColumn(format="%.4f"),
            "Mean signed SHAP": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    with st.expander("How to read SHAP values"):
        st.markdown(
            """
            SHAP values explain the model's output, not causality. A positive value
            increases predicted churn log-odds for that customer; a negative value
            decreases it. One-hot encoded categories are grouped back to their
            original 19 features, so the bars answer questions such as "how much
            does contract type move risk?" rather than "which dummy column matters?".

            Because XGBoost was trained with `scale_pos_weight`, the probabilities
            are useful for ranking but are not calibrated. Threshold selection and
            calibration are separate follow-up work.
            """
        )
    beeswarm_path = PROJECT_ROOT / "docs" / "figures" / "10_shap_beeswarm.png"
    if beeswarm_path.is_file():
        st.markdown(
            '<div class="section-title">Direction and magnitude</div>', unsafe_allow_html=True
        )
        st.image(
            str(beeswarm_path),
            caption="SHAP beeswarm from the held-out test set. Color reflects feature value; "
            "position reflects impact on churn log-odds.",
            width="stretch",
        )


def _escape_csv_formula(value: object) -> object:
    """Prefix spreadsheet formula-like strings to prevent CSV injection."""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def _frame_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to CSV bytes with formula injection protection."""
    safe = frame.copy()
    for column in safe.columns:
        if safe[column].dtype == object or pd.api.types.is_string_dtype(safe[column]):
            safe[column] = safe[column].map(_escape_csv_formula)
    return safe.to_csv(index=False).encode("utf-8")


def _filter_history_by_customer(history: pd.DataFrame, search: str) -> pd.DataFrame:
    """Filter history rows by a literal, case-insensitive customer ID search."""
    query = search.strip()
    if not query:
        return history
    mask = (
        history["customerID"]
        .astype(str)
        .str.contains(
            query,
            case=False,
            na=False,
            regex=False,
        )
    )
    return history[mask]


def _history_date_filter(history: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    valid = history["timestamp"].dropna()
    minimum = valid.min()
    maximum = valid.max()
    if pd.isna(minimum) or pd.isna(maximum):
        today = pd.Timestamp.now(tz="UTC").normalize()
        return today, today
    return minimum.normalize(), maximum.normalize()


def _render_history() -> None:
    _render_header(
        "Audit trail",
        "Prediction history",
        "Every dashboard score is persisted to PostgreSQL so retention teams can revisit "
        "priorities, compare batches, and export decisions with full request lineage.",
    )
    try:
        store = _get_prediction_store()
        history = store.load_history()
    except (PredictionStoreError, ValueError) as exc:
        st.error(f"Could not load prediction history: {exc}")
        return

    if history.empty:
        st.markdown(
            '<div class="empty-state">No predictions have been saved yet. Score a customer '
            "or upload a batch, then return here to review the history.</div>",
            unsafe_allow_html=True,
        )
        return

    min_date, max_date = _history_date_filter(history)
    filter_columns = st.columns([1.1, 1.1, 1.4, 1.4, 1.6])
    start_date = filter_columns[0].date_input(
        "From",
        value=min_date.date(),
        min_value=min_date.date(),
        max_value=max_date.date(),
    )
    end_date = filter_columns[1].date_input(
        "To",
        value=max_date.date(),
        min_value=min_date.date(),
        max_value=max_date.date(),
    )
    risk_filter = filter_columns[2].multiselect(
        "Risk band", list(RISK_ORDER), placeholder="All risk bands"
    )
    source_filter = filter_columns[3].multiselect(
        "Source", sorted(history["source"].dropna().unique()), placeholder="All sources"
    )
    search = filter_columns[4].text_input("Search customer ID", placeholder="e.g. CUST-1001")

    start = pd.Timestamp(start_date, tz="UTC")
    end = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
    filtered = history[(history["timestamp"] >= start) & (history["timestamp"] < end)]
    if risk_filter:
        filtered = filtered[filtered["risk_category"].isin(risk_filter)]
    if source_filter:
        filtered = filtered[filtered["source"].isin(source_filter)]
    filtered = _filter_history_by_customer(filtered, search)

    if filtered.empty:
        st.warning("No history rows match the selected filters.")
    else:
        high_risk = filtered["risk_category"].isin(["High", "Critical"])
        kpi_columns = st.columns(4)
        with kpi_columns[0]:
            _kpi_card("Predictions", f"{len(filtered):,}", "Matching history rows")
        with kpi_columns[1]:
            _kpi_card(
                "Mean probability",
                f"{filtered['churn_probability'].mean():.1%}",
                "Across matching rows",
                "warning",
            )
        with kpi_columns[2]:
            _kpi_card(
                "High / critical",
                f"{int(high_risk.sum()):,}",
                f"{high_risk.mean():.1%} of matching rows",
                "danger",
            )
        with kpi_columns[3]:
            _kpi_card(
                "Latest score",
                str(filtered["timestamp"].max().strftime("%d %b %H:%M")),
                "Most recent matching prediction",
                "accent",
            )

        daily = filtered.copy()
        daily["date"] = daily["timestamp"].dt.floor("D")
        daily_counts = (
            daily.groupby(["date", "risk_category"], as_index=False)
            .size()
            .rename(columns={"size": "predictions"})
        )
        history_chart = (
            alt.Chart(daily_counts)
            .mark_bar(cornerRadius=3)
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("predictions:Q", title="Predictions"),
                color=alt.Color(
                    "risk_category:N",
                    scale=alt.Scale(domain=list(RISK_ORDER), range=list(RISK_COLORS.values())),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("risk_category:N", title="Risk"),
                    alt.Tooltip("predictions:Q", title="Predictions"),
                ],
            )
            .properties(height=260, title="Prediction volume by day")
        )
        st.altair_chart(_base_chart(history_chart), width="stretch")

        table = filtered.sort_values("timestamp", ascending=False).copy()
        table["timestamp"] = table["timestamp"].dt.strftime("%Y-%m-%d %H:%M UTC")
        table["risk_score"] = table["churn_probability"] * 100
        table = table[
            [
                "timestamp",
                "customerID",
                "source",
                "risk_score",
                "risk_category",
                "churn_label",
                "contract",
                "tenure",
                "monthly_charges",
            ]
        ].rename(
            columns={
                "timestamp": "Timestamp",
                "customerID": "Customer",
                "source": "Source",
                "risk_score": "Risk score",
                "risk_category": "Risk band",
                "churn_label": "Prediction",
                "contract": "Contract",
                "tenure": "Tenure",
                "monthly_charges": "Monthly charges",
            }
        )
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "Risk score": st.column_config.ProgressColumn(
                    "Risk score", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Monthly charges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
            },
        )
        st.download_button(
            "Download filtered history",
            data=_frame_to_csv_bytes(table),
            file_name="churn_prediction_history.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    with st.expander("History maintenance"):
        st.caption(f"Database: {store.display_url} · Backend: {store.backend}")
        confirm = st.checkbox(
            "I understand this permanently deletes all stored prediction history.",
            key="confirm_clear_history",
        )
        if st.button(
            "Clear prediction history",
            disabled=not confirm,
            icon=":material/delete:",
            key="clear_history_button",
        ):
            try:
                deleted = store.clear_history()
            except PredictionStoreError as exc:
                st.error(f"Could not delete history: {exc}")
            else:
                st.success(f"Prediction history cleared ({deleted:,} rows removed).")
                st.rerun()


def main() -> None:
    """Render the Streamlit dashboard."""
    st.set_page_config(
        page_title="Churn Intelligence",
        page_icon="📉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()
    model_path = Path(os.environ.get(MODEL_PATH_ENV_VAR, str(DEFAULT_MODEL_PATH))).expanduser()

    try:
        scored = load_scored_customers(str(model_path))
        model = load_model_resource(str(model_path))
    except Exception as exc:  # noqa: BLE001 - surface any startup problem in the UI
        _render_header(
            "Setup required",
            "Churn Intelligence is not ready",
            "The dashboard could not load the selected model or the IBM Telco dataset.",
        )
        st.error(str(exc))
        st.info(
            "Train the model with `python -m churn_prediction.train` and ensure the raw "
            "dataset exists at `data/raw/Telco-Customer-Churn.csv`."
        )
        st.stop()

    page = _render_sidebar(model, model_path, scored)
    if page == "Overview":
        _render_overview(scored)
    elif page == "Score customers":
        _render_scoring(model, scored)
    elif page == "Feature importance":
        _render_feature_importance(model_path)
    else:
        _render_history()

    st.markdown(
        '<div class="footer-note">Churn Intelligence · IBM Telco Customer Churn · '
        "Selected XGBoost pipeline · Probabilities are uncalibrated and intended for "
        "retention prioritization, not automated adverse decisions.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
