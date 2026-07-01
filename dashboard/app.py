from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Social Commerce Growth Intelligence Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


DATA_DIR = Path("data/processed")
if not DATA_DIR.exists():
    DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

PALETTE = {
    "background_main": "#F8FAFC",
    "background_soft": "#EEF2FF",
    "surface": "rgba(255, 255, 255, 0.82)",
    "surface_solid": "#FFFFFF",
    "border": "#E2E8F0",
    "border_soft": "rgba(148, 163, 184, 0.24)",
    "primary_indigo": "#4F46E5",
    "primary_purple": "#7C3AED",
    "accent_cyan": "#06B6D4",
    "accent_blue": "#2563EB",
    "success": "#16A34A",
    "warning": "#EAB308",
    "danger": "#DC2626",
    "soft_pink": "#EC4899",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#94A3B8",
    "neutral": "#94A3B8",
}

PREMIUM_SCALE = [
    PALETTE["primary_indigo"],
    PALETTE["primary_purple"],
    PALETTE["soft_pink"],
    PALETTE["accent_cyan"],
]

DATASET_SCHEMAS = {
    "dashboard_funnel_summary.csv": ["stage", "count", "rate_vs_previous", "overall_rate"],
    "dashboard_daily_trends.csv": ["date", "view", "addtocart", "transaction"],
    "dashboard_top_products.csv": ["itemid", "views", "add_to_carts", "transactions", "conversion_rate"],
    "dashboard_top_categories.csv": ["categoryid", "views", "add_to_carts", "transactions", "conversion_rate"],
    "dashboard_recommendation_metrics.csv": [
        "model",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "coverage_at_k",
        "diversity_at_k",
    ],
    "dashboard_uplift_summary.csv": [
        "segment",
        "n_treatment",
        "n_control",
        "conv_treatment",
        "conv_control",
        "absolute_lift",
        "relative_lift",
        "p_value",
        "ci_lower",
        "ci_upper",
    ],
    "dashboard_risk_summary.csv": [
        "itemid",
        "sellerid",
        "total_reviews",
        "flagged_reviews",
        "avg_toxicity_score",
        "violation_rate",
        "risk_category",
    ],
    "dashboard_flagged_comments_sample.csv": ["comment_text", "toxicity_score"],
}

DATA_LOAD_LOG = {}


st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

html {
    scroll-behavior: smooth;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(79, 70, 229, 0.10), transparent 28%),
        radial-gradient(circle at 100% 0%, rgba(6, 182, 212, 0.12), transparent 24%),
        linear-gradient(180deg, #F8FAFC 0%, #F2F6FF 44%, #F8FAFC 100%);
    color: #0F172A;
}

.block-container {
    padding-top: 1.15rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1rem;
    top: 0.75rem;
}

#MainMenu, footer, section[data-testid="stSidebar"] {
    display: none;
}

[data-testid="collapsedControl"] {
    display: none;
}

.hero-panel {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(135deg, rgba(255,255,255,0.88), rgba(255,255,255,0.76)),
        linear-gradient(135deg, rgba(79, 70, 229, 0.08), rgba(6, 182, 212, 0.05));
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 30px;
    padding: 1.75rem 1.8rem;
    box-shadow: 0 24px 50px rgba(15, 23, 42, 0.08);
    margin-bottom: 1.1rem;
}

.hero-panel::before {
    content: "";
    position: absolute;
    inset: auto -10% -40% auto;
    width: 320px;
    height: 320px;
    background: radial-gradient(circle, rgba(79, 70, 229, 0.13), transparent 65%);
    pointer-events: none;
}

.hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.45rem 0.8rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.18);
    color: #475569;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.95rem;
}

.hero-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.7fr) minmax(300px, 0.9fr);
    gap: 1.15rem;
    align-items: start;
}

.hero-title {
    font-size: 3.15rem;
    font-weight: 800;
    letter-spacing: -0.055em;
    line-height: 0.98;
    background: linear-gradient(90deg, #2563EB 0%, #7C3AED 55%, #EC4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.7rem;
}

.hero-subtitle {
    color: #475569;
    font-size: 1.03rem;
    line-height: 1.72;
    max-width: 760px;
}

.hero-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 1.15rem;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.6rem 0.9rem;
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    color: #334155;
    font-size: 0.88rem;
    font-weight: 600;
}

.hero-side {
    background: rgba(255, 255, 255, 0.84);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 24px;
    padding: 1.15rem;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.5);
}

.hero-side-title {
    color: #64748B;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.95rem;
}

.hero-side-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
}

.hero-stat {
    background: rgba(248, 250, 252, 0.92);
    border: 1px solid rgba(226, 232, 240, 0.92);
    border-radius: 18px;
    padding: 0.9rem 0.95rem;
}

.hero-stat-label {
    color: #64748B;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}

.hero-stat-value {
    color: #0F172A;
    font-size: 1.05rem;
    font-weight: 800;
    line-height: 1.3;
}

.hero-stat-caption {
    color: #94A3B8;
    font-size: 0.78rem;
    margin-top: 0.3rem;
}

.data-health {
    background: rgba(255, 255, 255, 0.74);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 22px;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.05);
}

.data-health-title {
    color: #0F172A;
    font-size: 0.98rem;
    font-weight: 750;
    margin-bottom: 0.85rem;
}

.data-health-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.7rem 0.9rem;
}

.data-health-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    padding: 0.72rem 0.8rem;
    border-radius: 16px;
    background: rgba(248, 250, 252, 0.88);
    border: 1px solid rgba(226, 232, 240, 0.88);
}

.data-health-name {
    color: #334155;
    font-size: 0.84rem;
    font-weight: 600;
    line-height: 1.35;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 88px;
    padding: 0.36rem 0.62rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.status-ready {
    background: rgba(22, 163, 74, 0.11);
    color: #166534;
}

.status-missing {
    background: rgba(148, 163, 184, 0.14);
    color: #475569;
}

.status-schema-issue {
    background: rgba(234, 179, 8, 0.14);
    color: #92400E;
}

.status-read-error {
    background: rgba(220, 38, 38, 0.11);
    color: #991B1B;
}

.metric-card {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #E2E8F0;
    border-radius: 24px;
    padding: 1.15rem 1.25rem 1.2rem;
    box-shadow: 0 14px 32px rgba(15, 23, 42, 0.06);
    min-height: 138px;
}

.metric-top {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.55rem;
}

.metric-dot {
    width: 11px;
    height: 11px;
    border-radius: 999px;
    flex-shrink: 0;
}

.metric-label {
    color: #64748B;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.metric-value {
    color: #0F172A;
    font-size: 2.18rem;
    font-weight: 800;
    letter-spacing: -0.03em;
}

.metric-caption {
    color: #8CA0BC;
    font-size: 0.84rem;
    margin-top: 0.45rem;
    line-height: 1.45;
}

.insight-panel {
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.08), rgba(6, 182, 212, 0.05));
    border: 1px solid rgba(79, 70, 229, 0.16);
    border-radius: 24px;
    padding: 1.2rem 1.25rem;
    color: #334155;
    box-shadow: 0 14px 28px rgba(15, 23, 42, 0.06);
    margin-top: 1.1rem;
}

.insight-title {
    font-size: 1rem;
    font-weight: 750;
    color: #1E293B;
    margin-bottom: 0.45rem;
}

.insight-body {
    color: #475569;
    font-size: 0.95rem;
    line-height: 1.65;
}

.section-title {
    color: #0F172A;
    font-size: 1.18rem;
    font-weight: 750;
    letter-spacing: -0.02em;
    margin: 1.1rem 0 0.75rem 0;
}

.mini-label {
    color: #64748B;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}

.mini-value {
    color: #0F172A;
    font-size: 1.02rem;
    font-weight: 700;
    line-height: 1.4;
}

.empty-state {
    background: rgba(255, 255, 255, 0.88);
    border: 1px dashed #CBD5E1;
    border-radius: 22px;
    padding: 1.4rem;
    color: #64748B;
    text-align: center;
}

.empty-title {
    font-size: 1rem;
    font-weight: 700;
    color: #334155;
    margin-bottom: 0.4rem;
}

.chart-shell {
    background: rgba(255, 255, 255, 0.76);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 24px;
    padding: 1rem 1rem 0.25rem 1rem;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.05);
}

div[data-testid="stTabs"] {
    margin-top: 1rem;
}

div[data-baseweb="tab-list"] {
    gap: 0.55rem;
    flex-wrap: wrap;
    background: rgba(255, 255, 255, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 22px;
    padding: 0.42rem;
    box-shadow: 0 10px 22px rgba(15, 23, 42, 0.04);
}

div[data-testid="stTabs"] button {
    border-radius: 16px;
    color: #64748B;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 0.65rem 1rem;
    transition: all 0.2s ease;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(90deg, rgba(79, 70, 229, 0.14), rgba(6, 182, 212, 0.11));
    color: #1E293B;
    box-shadow: inset 0 0 0 1px rgba(79, 70, 229, 0.06);
}

div[data-testid="stPlotlyChart"] {
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 26px;
    padding: 0.85rem 0.9rem 0.25rem;
    box-shadow: 0 16px 34px rgba(15, 23, 42, 0.05);
}

div[data-testid="stPlotlyChart"] > div {
    border-radius: 18px;
}

div[data-testid="stDataFrame"] {
    border-radius: 22px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
    background: rgba(255, 255, 255, 0.92);
    box-shadow: 0 14px 30px rgba(15, 23, 42, 0.05);
}

div[data-testid="stExpander"] {
    border: none;
    background: transparent;
}

div[data-testid="stExpander"] details {
    background: rgba(255, 255, 255, 0.74);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 22px;
    padding: 0.2rem 0.35rem;
}

div[data-testid="stExpander"] summary {
    color: #334155;
    font-weight: 700;
}

hr {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 1.5rem 0;
}

@media (max-width: 1100px) {
    .hero-grid,
    .hero-side-grid,
    .data-health-grid {
        grid-template-columns: 1fr;
    }

    .hero-title {
        font-size: 2.5rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


def validate_columns(df, required_columns):
    if df is None:
        return False, list(required_columns or [])
    if not required_columns:
        return True, []
    missing_columns = [column for column in required_columns if column not in df.columns]
    return len(missing_columns) == 0, missing_columns


def load_csv(filename, required_columns=None):
    path = DATA_DIR / filename
    info = {
        "path": path,
        "exists": path.exists(),
        "loaded": False,
        "error": None,
        "valid_schema": False,
        "missing_columns": [],
    }

    if not path.exists():
        DATA_LOAD_LOG[filename] = info
        return None

    try:
        df = pd.read_csv(path)
        info["loaded"] = True
    except Exception as exc:
        info["error"] = str(exc)
        DATA_LOAD_LOG[filename] = info
        return None

    is_valid, missing_columns = validate_columns(df, required_columns)
    info["valid_schema"] = is_valid
    info["missing_columns"] = missing_columns
    DATA_LOAD_LOG[filename] = info
    return df.copy()


def format_number(value):
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    absolute_value = abs(value)
    if absolute_value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if absolute_value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if absolute_value >= 1_000:
        return f"{value / 1_000:.1f}K"
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def format_percent(value, decimals=2):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.{decimals}f}%"


def format_decimal(value, decimals=4):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{decimals}f}"


def safe_ratio(numerator, denominator):
    if denominator is None or pd.isna(denominator) or float(denominator) == 0:
        return np.nan
    if numerator is None or pd.isna(numerator):
        return np.nan
    return float(numerator) / float(denominator)


def metric_card(label, value, caption="", accent=None):
    accent = accent or PALETTE["primary_indigo"]
    return f"""
    <div class="metric-card">
        <div class="metric-top">
            <div class="metric-dot" style="background:{accent};"></div>
            <div class="metric-label">{label}</div>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """


def show_missing_data_card(title, message):
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-title">{title}</div>
            <div>{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_panel(title, body):
    st.markdown(
        f"""
        <div class="insight-panel">
            <div class="insight-title">{title}</div>
            <div class="insight-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig, height=390):
    fig.update_layout(
        height=height,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["text_secondary"], family="Inter, sans-serif"),
        margin=dict(l=18, r=18, t=22, b=18),
        bargap=0.32,
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.94)",
            bordercolor="rgba(15, 23, 42, 0.94)",
            font=dict(color="#F8FAFC", family="Inter, sans-serif"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title=None,
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
        showline=False,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
        ticksuffix="",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
        showline=False,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    return fig


def normalize_text(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().lower().replace("_", " ").replace("-", " ")


def coerce_numeric_columns(df, columns):
    frame = df.copy()
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def prettify_stage_label(stage_name):
    normalized = normalize_text(stage_name)
    if "view" in normalized:
        return "View"
    if "cart" in normalized:
        return "Add to Cart"
    if "transaction" in normalized or "purchase" in normalized or "order" in normalized:
        return "Transaction"
    return str(stage_name).replace("_", " ").title() if stage_name else "Unknown Stage"


def canonical_model_name(model_name):
    normalized = normalize_text(model_name)
    if "popular" in normalized:
        return "Popularity Baseline"
    if "item" in normalized and ("collab" in normalized or "to item" in normalized):
        return "Item-to-Item Collaborative Filtering"
    return str(model_name).strip().title() if model_name else "Unknown Model"


def canonical_risk_category(category_name):
    normalized = normalize_text(category_name)
    if "high" in normalized:
        return "High Risk"
    if "medium" in normalized:
        return "Medium Risk"
    if "low" in normalized:
        return "Low Risk"
    return "Unknown"


def schema_message(filename):
    info = DATA_LOAD_LOG.get(filename, {})
    missing_columns = info.get("missing_columns") or []
    if missing_columns:
        return (
            "Data tersedia, tetapi kolom belum sesuai dengan schema dashboard. "
            f"Kolom yang belum tersedia: {', '.join(missing_columns)}."
        )
    return "Data tersedia, tetapi kolom belum sesuai dengan schema dashboard."


def load_status_label(filename):
    info = DATA_LOAD_LOG.get(filename, {})
    if not info.get("exists"):
        return "Missing"
    if info.get("error"):
        return "Read Error"
    if info.get("valid_schema"):
        return "Ready"
    return "Schema Issue"


def status_css_class(status_label):
    return {
        "Ready": "status-ready",
        "Missing": "status-missing",
        "Schema Issue": "status-schema-issue",
        "Read Error": "status-read-error",
    }.get(status_label, "status-missing")


def pretty_dataset_name(filename):
    label = filename.replace("dashboard_", "").replace(".csv", "").replace("_", " ")
    return label.title()


def build_data_health_panel():
    rows = []
    for filename in DATASET_SCHEMAS:
        status_label = load_status_label(filename)
        rows.append(
            f"""
            <div class="data-health-row">
                <div class="data-health-name">{pretty_dataset_name(filename)}</div>
                <div class="status-badge {status_css_class(status_label)}">{status_label}</div>
            </div>
            """
        )
    return f"""
    <div class="data-health">
        <div class="data-health-title">Data Health Monitor</div>
        <div class="data-health-grid">
            {''.join(rows)}
        </div>
    </div>
    """


def get_stage_total(funnel_df, keywords):
    if funnel_df is None or funnel_df.empty:
        return np.nan
    stage_mask = funnel_df["stage_normalized"].apply(lambda value: any(keyword in value for keyword in keywords))
    return pd.to_numeric(funnel_df.loc[stage_mask, "count"], errors="coerce").sum()


def render_plot_container_start(title):
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)


def render_plot_container_end():
    return None


def render_funnel_tab(funnel_df, daily_df):
    funnel_ready, _ = validate_columns(funnel_df, DATASET_SCHEMAS["dashboard_funnel_summary.csv"])
    daily_ready, _ = validate_columns(daily_df, DATASET_SCHEMAS["dashboard_daily_trends.csv"])

    views = carts = transactions = conversion_rate = np.nan
    biggest_drop_stage = None
    biggest_drop_rate = np.nan

    if funnel_ready and funnel_df is not None and not funnel_df.empty:
        funnel = coerce_numeric_columns(funnel_df.copy(), ["count", "rate_vs_previous", "overall_rate"])
        funnel["stage"] = funnel["stage"].fillna("Unknown Stage").astype(str)
        funnel["stage_normalized"] = funnel["stage"].map(normalize_text)

        views = get_stage_total(funnel, ["view"])
        carts = get_stage_total(funnel, ["cart"])
        transactions = get_stage_total(funnel, ["transaction", "purchase", "order"])
        conversion_rate = safe_ratio(transactions, views)

        drops = funnel.loc[funnel["rate_vs_previous"].notna()].copy()
        drops = drops[drops["rate_vs_previous"] < 0.9999]
        if not drops.empty:
            biggest_drop_row = drops.sort_values("rate_vs_previous", ascending=True).iloc[0]
            biggest_drop_stage = prettify_stage_label(biggest_drop_row["stage"])
            biggest_drop_rate = biggest_drop_row["rate_vs_previous"]

    metric_specs = [
        ("Total Views", format_number(views), "Observed product detail traffic volume.", PALETTE["accent_blue"]),
        ("Add to Carts", format_number(carts), "Users showing stronger purchase intent.", PALETTE["accent_cyan"]),
        ("Transactions", format_number(transactions), "Completed purchases captured by the funnel.", PALETTE["soft_pink"]),
        (
            "Overall Conversion",
            format_percent(conversion_rate),
            "View-to-transaction conversion efficiency.",
            PALETTE["primary_purple"],
        ),
    ]

    metric_columns = st.columns(4)
    for column, spec in zip(metric_columns, metric_specs):
        with column:
            st.markdown(metric_card(*spec), unsafe_allow_html=True)

    if not funnel_ready:
        if funnel_df is None:
            show_missing_data_card(
                "Funnel summary belum tersedia",
                "File `dashboard_funnel_summary.csv` belum ditemukan di `data/processed/`.",
            )
        elif funnel_df.empty:
            show_missing_data_card(
                "Funnel summary kosong",
                "File funnel tersedia, tetapi belum berisi ringkasan yang bisa divisualisasikan.",
            )
        else:
            show_missing_data_card("Schema funnel belum lengkap", schema_message("dashboard_funnel_summary.csv"))

    left_col, right_col = st.columns(2)

    with left_col:
        render_plot_container_start("Conversion Funnel")
        if funnel_ready and funnel_df is not None and not funnel_df.empty:
            funnel_chart_df = coerce_numeric_columns(funnel_df.copy(), ["count", "rate_vs_previous", "overall_rate"])
            funnel_chart_df["stage"] = funnel_chart_df["stage"].fillna("Unknown Stage").astype(str)
            funnel_chart_df["stage_display"] = funnel_chart_df["stage"].map(prettify_stage_label)

            funnel_palette = [
                PALETTE["primary_indigo"],
                PALETTE["primary_purple"],
                PALETTE["soft_pink"],
                PALETTE["accent_cyan"],
            ]
            funnel_colors = [funnel_palette[index % len(funnel_palette)] for index in range(len(funnel_chart_df))]

            funnel_figure = go.Figure(
                go.Funnel(
                    y=funnel_chart_df["stage_display"],
                    x=funnel_chart_df["count"],
                    textinfo="value+percent initial+percent previous",
                    marker=dict(color=funnel_colors),
                    connector=dict(fillcolor="rgba(124, 58, 237, 0.18)", line=dict(color="rgba(124, 58, 237, 0.20)")),
                )
            )
            apply_plotly_theme(funnel_figure, height=400)
            funnel_figure.update_xaxes(showgrid=False)
            funnel_figure.update_yaxes(showgrid=False)
            st.plotly_chart(funnel_figure, use_container_width=True)
        else:
            show_missing_data_card(
                "Funnel chart belum bisa ditampilkan",
                "Generate ringkasan funnel untuk melihat penurunan antar stage dan total konversi.",
            )
        render_plot_container_end()

    with right_col:
        render_plot_container_start("Daily Traffic Trends")
        if daily_ready and daily_df is not None and not daily_df.empty:
            daily = coerce_numeric_columns(daily_df.copy(), ["view", "addtocart", "transaction"])
            daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
            daily = daily.dropna(subset=["date"]).copy()

            if daily.empty:
                show_missing_data_card(
                    "Daily trend kosong",
                    "Tanggal belum berhasil diparsing atau belum ada data aktivitas harian.",
                )
            else:
                daily_long = daily.melt(
                    id_vars="date",
                    value_vars=["view", "addtocart", "transaction"],
                    var_name="event_type",
                    value_name="count",
                )
                label_map = {
                    "view": "Views",
                    "addtocart": "Add to Cart",
                    "transaction": "Transactions",
                }
                color_map = {
                    "Views": PALETTE["accent_blue"],
                    "Add to Cart": PALETTE["accent_cyan"],
                    "Transactions": PALETTE["soft_pink"],
                }
                daily_long["event_type"] = daily_long["event_type"].map(label_map)

                daily_figure = px.line(
                    daily_long,
                    x="date",
                    y="count",
                    color="event_type",
                    markers=True,
                    color_discrete_map=color_map,
                    labels={"date": "Date", "count": "Events", "event_type": "Metric"},
                )
                apply_plotly_theme(daily_figure, height=400)
                daily_figure.update_layout(hovermode="x unified")
                daily_figure.update_traces(line=dict(width=3), marker=dict(size=6))
                st.plotly_chart(daily_figure, use_container_width=True)
        else:
            message = (
                "File `dashboard_daily_trends.csv` belum tersedia di `data/processed/`."
                if daily_df is None
                else (
                    "File daily trends tersedia, tetapi belum ada data yang bisa ditampilkan."
                    if daily_df.empty
                    else schema_message("dashboard_daily_trends.csv")
                )
            )
            show_missing_data_card("Daily trends belum siap", message)
        render_plot_container_end()

    if funnel_ready and funnel_df is not None and not funnel_df.empty:
        drop_text = (
            f"Drop terbesar terjadi sebelum stage <strong>{biggest_drop_stage}</strong> dengan retention hanya "
            f"<strong>{format_percent(biggest_drop_rate)}</strong> dari stage sebelumnya."
            if biggest_drop_stage and not pd.isna(biggest_drop_rate)
            else "Retensi antar stage belum cukup lengkap untuk mengidentifikasi bottleneck terbesar."
        )
        view_to_cart_rate = safe_ratio(carts, views)
        bottleneck_text = (
            "Bottleneck utama kemungkinan berada pada transisi dari traffic menjadi add-to-cart, sehingga optimasi "
            "product detail page, harga, promo, rekomendasi, dan trust signal perlu diprioritaskan."
            if not pd.isna(view_to_cart_rate) and view_to_cart_rate < 0.05
            else "Funnel menunjukkan ada ruang optimasi lintas stage, khususnya pada kualitas intent dan friksi checkout."
        )
        render_insight_panel(
            "Executive Funnel Insight",
            (
                f"{drop_text}<br><br>{bottleneck_text}<br><br>"
                "Traffic yang besar belum otomatis menjadi purchase. Dashboard ini membantu memisahkan apakah problem "
                "utama ada pada discovery, product consideration, atau purchase confidence."
            ),
        )
    else:
        render_insight_panel(
            "Executive Funnel Insight",
            "Ringkasan funnel belum siap. Setelah file summary tersedia, panel ini akan otomatis menyoroti kebocoran "
            "terbesar dan implikasi bisnis di sepanjang customer journey."
        )


def render_product_category_tab(products_df, categories_df):
    categories_ready, _ = validate_columns(categories_df, DATASET_SCHEMAS["dashboard_top_categories.csv"])
    products_ready, _ = validate_columns(products_df, DATASET_SCHEMAS["dashboard_top_products.csv"])

    left_col, right_col = st.columns(2)

    with left_col:
        render_plot_container_start("Top Categories by Views")
        if categories_ready and categories_df is not None and not categories_df.empty:
            categories = coerce_numeric_columns(
                categories_df.copy(),
                ["views", "add_to_carts", "transactions", "conversion_rate"],
            )
            categories["categoryid"] = categories["categoryid"].fillna("Unknown").astype(str)
            top_categories = categories.sort_values("views", ascending=False).head(10).copy()
            top_categories = top_categories.sort_values("views", ascending=True)

            category_figure = px.bar(
                top_categories,
                x="views",
                y="categoryid",
                orientation="h",
                color="conversion_rate",
                color_continuous_scale=PREMIUM_SCALE,
                custom_data=["add_to_carts", "transactions", "conversion_rate"],
                labels={"views": "Views", "categoryid": "Category ID", "conversion_rate": "Conversion Rate"},
            )
            category_figure.update_traces(
                hovertemplate=(
                    "Category %{y}<br>"
                    "Views: %{x:,}<br>"
                    "Add to Carts: %{customdata[0]:,.0f}<br>"
                    "Transactions: %{customdata[1]:,.0f}<br>"
                    "Conversion Rate: %{customdata[2]:.2%}<extra></extra>"
                )
            )
            apply_plotly_theme(category_figure, height=410)
            category_figure.update_yaxes(
                type="category",
                categoryorder="array",
                categoryarray=top_categories["categoryid"].tolist(),
            )
            st.plotly_chart(category_figure, use_container_width=True)
        else:
            message = (
                "File `dashboard_top_categories.csv` belum tersedia."
                if categories_df is None
                else (
                    "Top category summary tersedia, tetapi masih kosong."
                    if categories_df.empty
                    else schema_message("dashboard_top_categories.csv")
                )
            )
            show_missing_data_card("Category performance belum siap", message)
        render_plot_container_end()

    with right_col:
        render_plot_container_start("Top Products by Transactions")
        if products_ready and products_df is not None and not products_df.empty:
            products = coerce_numeric_columns(
                products_df.copy(),
                ["views", "add_to_carts", "transactions", "conversion_rate"],
            )
            products["itemid"] = products["itemid"].fillna("Unknown").astype(str)
            top_products = products.sort_values(["transactions", "views"], ascending=[False, False]).head(10).copy()
            top_products = top_products.sort_values("transactions", ascending=True)

            product_figure = px.bar(
                top_products,
                x="transactions",
                y="itemid",
                orientation="h",
                color="conversion_rate",
                color_continuous_scale=PREMIUM_SCALE,
                custom_data=["views", "add_to_carts", "transactions", "conversion_rate"],
                labels={"transactions": "Transactions", "itemid": "Item ID", "conversion_rate": "Conversion Rate"},
            )
            product_figure.update_traces(
                hovertemplate=(
                    "Item %{y}<br>"
                    "Views: %{customdata[0]:,.0f}<br>"
                    "Add to Carts: %{customdata[1]:,.0f}<br>"
                    "Transactions: %{customdata[2]:,.0f}<br>"
                    "Conversion Rate: %{customdata[3]:.2%}<extra></extra>"
                )
            )
            apply_plotly_theme(product_figure, height=410)
            product_figure.update_yaxes(
                type="category",
                categoryorder="array",
                categoryarray=top_products["itemid"].tolist(),
            )
            st.plotly_chart(product_figure, use_container_width=True)
        else:
            message = (
                "File `dashboard_top_products.csv` belum tersedia."
                if products_df is None
                else (
                    "Top product summary tersedia, tetapi masih kosong."
                    if products_df.empty
                    else schema_message("dashboard_top_products.csv")
                )
            )
            show_missing_data_card("Product performance belum siap", message)
        render_plot_container_end()

    st.markdown("<div class='section-title'>Top Product Catalog Detail</div>", unsafe_allow_html=True)
    if products_ready and products_df is not None and not products_df.empty:
        product_table = coerce_numeric_columns(
            products_df.copy(),
            ["views", "add_to_carts", "transactions", "conversion_rate"],
        )
        product_table = product_table.sort_values(["transactions", "views"], ascending=[False, False]).head(20).copy()
        product_table["itemid"] = product_table["itemid"].astype(str)
        styled_table = product_table[["itemid", "views", "add_to_carts", "transactions", "conversion_rate"]].style.format(
            {
                "views": "{:,.0f}",
                "add_to_carts": "{:,.0f}",
                "transactions": "{:,.0f}",
                "conversion_rate": "{:.2%}",
            }
        )
        st.dataframe(styled_table, use_container_width=True)
    else:
        show_missing_data_card(
            "Product catalog detail belum tersedia",
            "Tabel produk akan muncul otomatis setelah summary top products berhasil dimuat.",
        )


def render_recommendation_tab(recommendation_df):
    recommendation_ready, _ = validate_columns(
        recommendation_df, DATASET_SCHEMAS["dashboard_recommendation_metrics.csv"]
    )

    left_col, right_col = st.columns(2)
    collaborative_metrics = {}
    popularity_metrics = {}

    if recommendation_ready and recommendation_df is not None and not recommendation_df.empty:
        recommendations = coerce_numeric_columns(
            recommendation_df.copy(),
            ["precision_at_k", "recall_at_k", "ndcg_at_k", "coverage_at_k", "diversity_at_k"],
        )
        recommendations["model_display"] = recommendations["model"].map(canonical_model_name)

        collaborative_row = recommendations[
            recommendations["model_display"] == "Item-to-Item Collaborative Filtering"
        ]
        popularity_row = recommendations[recommendations["model_display"] == "Popularity Baseline"]
        if not collaborative_row.empty:
            collaborative_metrics = collaborative_row.iloc[0].to_dict()
        if not popularity_row.empty:
            popularity_metrics = popularity_row.iloc[0].to_dict()

        with left_col:
            render_plot_container_start("Accuracy Metrics Comparison")
            accuracy_long = recommendations.melt(
                id_vars="model_display",
                value_vars=["precision_at_k", "recall_at_k", "ndcg_at_k"],
                var_name="metric",
                value_name="value",
            )
            accuracy_long["metric"] = accuracy_long["metric"].map(
                {
                    "precision_at_k": "Precision@10",
                    "recall_at_k": "Recall@10",
                    "ndcg_at_k": "NDCG@10",
                }
            )
            accuracy_figure = px.bar(
                accuracy_long,
                x="metric",
                y="value",
                color="model_display",
                barmode="group",
                color_discrete_map={
                    "Popularity Baseline": PALETTE["accent_blue"],
                    "Item-to-Item Collaborative Filtering": PALETTE["primary_purple"],
                },
                labels={"metric": "Metric", "value": "Score", "model_display": "Model"},
            )
            accuracy_figure.update_yaxes(tickformat=".2%")
            apply_plotly_theme(accuracy_figure, height=410)
            st.plotly_chart(accuracy_figure, use_container_width=True)
            render_plot_container_end()

        with right_col:
            render_plot_container_start("Model Health Metrics")
            health_long = recommendations.melt(
                id_vars="model_display",
                value_vars=["coverage_at_k", "diversity_at_k"],
                var_name="metric",
                value_name="value",
            )
            health_long["metric"] = health_long["metric"].map(
                {
                    "coverage_at_k": "Catalog Coverage",
                    "diversity_at_k": "Category Diversity",
                }
            )
            health_figure = px.bar(
                health_long,
                x="metric",
                y="value",
                color="model_display",
                barmode="group",
                color_discrete_map={
                    "Popularity Baseline": PALETTE["accent_cyan"],
                    "Item-to-Item Collaborative Filtering": PALETTE["soft_pink"],
                },
                labels={"metric": "Metric", "value": "Score", "model_display": "Model"},
            )
            apply_plotly_theme(health_figure, height=410)
            st.plotly_chart(health_figure, use_container_width=True)
            render_plot_container_end()

        precision_edge = ""
        if collaborative_metrics and popularity_metrics:
            if collaborative_metrics.get("precision_at_k", np.nan) > popularity_metrics.get("precision_at_k", np.nan):
                precision_edge = (
                    "Saat ini Item-to-Item Collaborative Filtering memberikan akurasi intent yang lebih tinggi "
                    "dibanding popularity baseline, sehingga cocok sebagai mesin rekomendasi utama untuk warm-start users."
                )
            else:
                precision_edge = (
                    "Popularity baseline masih kompetitif pada precision, sehingga hybrid fallback tetap penting "
                    "untuk menjaga performa ketika sinyal personalisasi masih tipis."
                )

        render_insight_panel(
            "Recommendation Strategy Insight",
            (
                "Item-to-Item Collaborative Filtering paling relevan untuk warm-start users karena memanfaatkan "
                "riwayat interaksi yang sudah ada. Popularity baseline tetap penting sebagai fallback untuk cold-start "
                "users atau user baru yang belum memiliki behavior history.<br><br>"
                f"{precision_edge or 'Pantau trade-off antara akurasi dan sebaran katalog agar personalisasi tidak terlalu sempit.'}<br><br>"
                "Jika collaborative filtering unggul pada Precision atau NDCG tetapi coverage rendah, strategi hybrid "
                "perlu dipakai agar discovery produk, exposure seller long-tail, dan pengalaman browsing tetap sehat."
            ),
        )
    else:
        with left_col:
            render_plot_container_start("Accuracy Metrics Comparison")
            show_missing_data_card(
                "Recommendation metrics belum siap",
                (
                    "File `dashboard_recommendation_metrics.csv` belum tersedia."
                    if recommendation_df is None
                    else (
                        "Recommendation metrics tersedia, tetapi belum ada baris evaluasi yang bisa ditampilkan."
                        if recommendation_df.empty
                        else schema_message("dashboard_recommendation_metrics.csv")
                    )
                ),
            )
            render_plot_container_end()
        with right_col:
            render_plot_container_start("Model Health Metrics")
            show_missing_data_card(
                "Model health belum siap",
                "Coverage dan diversity akan muncul setelah summary evaluasi rekomendasi tersedia.",
            )
            render_plot_container_end()
        render_insight_panel(
            "Recommendation Strategy Insight",
            "Setelah summary evaluasi model tersedia, panel ini akan membantu membandingkan baseline populer versus "
            "personalized collaborative filtering untuk skenario warm-start dan cold-start."
        )


def render_uplift_tab(uplift_df):
    uplift_ready, _ = validate_columns(uplift_df, DATASET_SCHEMAS["dashboard_uplift_summary.csv"])

    treatment_rate = control_rate = absolute_lift = p_value = np.nan
    p_value_label = "Overall P-Value"
    segment_df = None

    if uplift_ready and uplift_df is not None and not uplift_df.empty:
        uplift = coerce_numeric_columns(
            uplift_df.copy(),
            [
                "n_treatment",
                "n_control",
                "conv_treatment",
                "conv_control",
                "absolute_lift",
                "relative_lift",
                "p_value",
                "ci_lower",
                "ci_upper",
            ],
        )
        uplift["segment"] = uplift["segment"].fillna("Unknown Segment").astype(str)
        uplift["segment_normalized"] = uplift["segment"].map(normalize_text)

        overall_rows = uplift[uplift["segment_normalized"] == "overall"].copy()
        segment_df = uplift[uplift["segment_normalized"] != "overall"].copy()
        calculation_df = segment_df.copy() if not segment_df.empty else overall_rows.copy()

        treatment_conversions = (calculation_df["conv_treatment"] * calculation_df["n_treatment"]).sum()
        control_conversions = (calculation_df["conv_control"] * calculation_df["n_control"]).sum()
        weighted_treatment_rate = safe_ratio(treatment_conversions, calculation_df["n_treatment"].sum())
        weighted_control_rate = safe_ratio(control_conversions, calculation_df["n_control"].sum())

        if not overall_rows.empty:
            overall_row = overall_rows.iloc[0]
            treatment_rate = overall_row["conv_treatment"]
            control_rate = overall_row["conv_control"]
            absolute_lift = overall_row["absolute_lift"]
            p_value = overall_row["p_value"]
        else:
            treatment_rate = weighted_treatment_rate
            control_rate = weighted_control_rate
            absolute_lift = safe_ratio(treatment_conversions, calculation_df["n_treatment"].sum()) - safe_ratio(
                control_conversions, calculation_df["n_control"].sum()
            )
            if calculation_df["p_value"].notna().any():
                best_segment = calculation_df.sort_values("p_value", ascending=True).iloc[0]
                p_value = best_segment["p_value"]
                p_value_label = "Best Segment P-Value"

    metric_specs = [
        (
            "Treatment Conversion Rate",
            format_percent(treatment_rate, 3),
            "Observed conversion from users who received the treatment.",
            PALETTE["accent_blue"],
        ),
        (
            "Control Conversion Rate",
            format_percent(control_rate, 3),
            "Baseline conversion from the holdout population.",
            PALETTE["accent_cyan"],
        ),
        (
            "Absolute Lift",
            format_percent(absolute_lift, 3),
            "Incremental lift between treatment and control.",
            PALETTE["soft_pink"],
        ),
        (
            p_value_label,
            format_decimal(p_value, 4),
            "Interpret statistically before reallocating budget.",
            PALETTE["primary_purple"],
        ),
    ]

    metric_columns = st.columns(4)
    for column, spec in zip(metric_columns, metric_specs):
        with column:
            st.markdown(metric_card(*spec), unsafe_allow_html=True)

    if not uplift_ready:
        if uplift_df is None:
            show_missing_data_card(
                "Uplift summary belum tersedia",
                "File `dashboard_uplift_summary.csv` belum ditemukan di `data/processed/`.",
            )
        elif uplift_df.empty:
            show_missing_data_card(
                "Uplift summary kosong",
                "Ringkasan eksperimen tersedia, tetapi belum ada segmen yang bisa dianalisis.",
            )
        else:
            show_missing_data_card("Schema uplift belum lengkap", schema_message("dashboard_uplift_summary.csv"))

    left_col, right_col = st.columns(2)

    with left_col:
        render_plot_container_start("Treatment vs Control by Segment")
        if segment_df is not None and not segment_df.empty:
            uplift_long = segment_df.melt(
                id_vars="segment",
                value_vars=["conv_treatment", "conv_control"],
                var_name="group",
                value_name="conversion_rate",
            )
            uplift_long["group"] = uplift_long["group"].map(
                {"conv_treatment": "Treatment", "conv_control": "Control"}
            )

            uplift_figure = px.bar(
                uplift_long,
                x="segment",
                y="conversion_rate",
                color="group",
                barmode="group",
                color_discrete_map={
                    "Treatment": PALETTE["primary_purple"],
                    "Control": PALETTE["accent_cyan"],
                },
                labels={"segment": "Segment", "conversion_rate": "Conversion Rate", "group": "Group"},
            )
            uplift_figure.update_yaxes(tickformat=".2%")
            apply_plotly_theme(uplift_figure, height=410)
            st.plotly_chart(uplift_figure, use_container_width=True)
        else:
            show_missing_data_card(
                "Segment conversion comparison belum siap",
                "Tambahkan baris segment-level agar comparison chart treatment versus control dapat ditampilkan.",
            )
        render_plot_container_end()

    with right_col:
        render_plot_container_start("Absolute Lift with 95% Confidence Interval")
        if segment_df is not None and not segment_df.empty:
            lift_frame = segment_df.copy()
            lift_frame["error_plus"] = lift_frame["ci_upper"] - lift_frame["absolute_lift"]
            lift_frame["error_minus"] = lift_frame["absolute_lift"] - lift_frame["ci_lower"]
            lift_frame["bar_color"] = np.where(
                lift_frame["absolute_lift"] >= 0,
                PALETTE["success"],
                PALETTE["danger"],
            )

            lift_figure = go.Figure(
                go.Bar(
                    x=lift_frame["segment"],
                    y=lift_frame["absolute_lift"],
                    marker_color=lift_frame["bar_color"],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=lift_frame["error_plus"],
                        arrayminus=lift_frame["error_minus"],
                        color="rgba(71, 85, 105, 0.85)",
                        thickness=1.4,
                        width=5,
                    ),
                    hovertemplate=(
                        "Segment %{x}<br>"
                        "Absolute Lift: %{y:.2%}<br>"
                        "CI Lower: %{customdata[0]:.2%}<br>"
                        "CI Upper: %{customdata[1]:.2%}<extra></extra>"
                    ),
                    customdata=lift_frame[["ci_lower", "ci_upper"]],
                )
            )
            lift_figure.add_hline(
                y=0,
                line_dash="dash",
                line_color="rgba(71, 85, 105, 0.65)",
                line_width=1.5,
            )
            apply_plotly_theme(lift_figure, height=410)
            lift_figure.update_yaxes(tickformat=".2%")
            st.plotly_chart(lift_figure, use_container_width=True)
        else:
            show_missing_data_card(
                "Confidence interval chart belum siap",
                "Segment-level uplift dengan confidence interval diperlukan untuk membaca signifikansi.",
            )
        render_plot_container_end()

    if segment_df is not None and not segment_df.empty:
        significant_positive = segment_df[
            (segment_df["absolute_lift"] > 0) & ((segment_df["p_value"] < 0.05) | (segment_df["ci_lower"] > 0))
        ]
        significant_segments = ", ".join(significant_positive["segment"].astype(str).tolist())
        low_value_underperforming = segment_df[
            segment_df["segment"].map(normalize_text).str.contains("low", na=False)
            & ((segment_df["p_value"] >= 0.05) | (segment_df["absolute_lift"] <= 0))
        ]
        priority_text = (
            f"Segmen dengan uplift positif dan cukup meyakinkan saat ini adalah <strong>{significant_segments}</strong>. "
            "Fokuskan budget promosi ke segmen Medium atau High Value jika pola ini konsisten."
            if significant_segments
            else "Belum ada segmen yang benar-benar kuat secara statistik, sehingga budget promosi perlu dijaga lebih selektif."
        )
        low_value_text = (
            "Segmen Low Value terlihat kurang efisien, sehingga diskon massal sebaiknya dikurangi untuk menghindari subsidi "
            "kepada user yang kemungkinan tetap akan membeli tanpa promo."
            if not low_value_underperforming.empty
            else "Pantau segmen bernilai rendah agar insentif tidak menggerus margin tanpa incremental conversion yang nyata."
        )
        render_insight_panel(
            "Uplift Experimentation Insight",
            (
                f"{priority_text}<br><br>{low_value_text}<br><br>"
                "Uplift modeling membantu tim growth mengalokasikan promosi secara lebih presisi, sehingga insentif hanya "
                "diberikan kepada user yang benar-benar incremental terhadap ROI kampanye."
            ),
        )
    else:
        render_insight_panel(
            "Uplift Experimentation Insight",
            "Setelah segment-level uplift tersedia, panel ini akan membantu memutuskan segmen mana yang pantas diberi "
            "promo dan segmen mana yang sebaiknya dihindari agar subsidi tidak boros."
        )


def render_trust_safety_tab(risk_df, flagged_comments_df):
    risk_ready, _ = validate_columns(risk_df, DATASET_SCHEMAS["dashboard_risk_summary.csv"])
    comments_ready, _ = validate_columns(
        flagged_comments_df, DATASET_SCHEMAS["dashboard_flagged_comments_sample.csv"]
    )

    total_reviews = flagged_reviews = violation_rate = high_risk_products = np.nan

    if risk_ready and risk_df is not None and not risk_df.empty:
        risk = coerce_numeric_columns(
            risk_df.copy(),
            ["total_reviews", "flagged_reviews", "avg_toxicity_score", "violation_rate"],
        )
        risk["risk_category"] = risk["risk_category"].map(canonical_risk_category)
        total_reviews = risk["total_reviews"].sum()
        flagged_reviews = risk["flagged_reviews"].sum()
        violation_rate = safe_ratio(flagged_reviews, total_reviews)
        high_risk_products = (risk["risk_category"] == "High Risk").sum()

    metric_specs = [
        (
            "Total Ulasan Diaudit",
            format_number(total_reviews),
            "Seluruh review yang dipindai untuk moderasi.",
            PALETTE["accent_blue"],
        ),
        (
            "Jumlah Ulasan Toxic",
            format_number(flagged_reviews),
            "Review yang terindikasi toxic atau melanggar kebijakan.",
            PALETTE["danger"],
        ),
        (
            "Platform Violation Rate",
            format_percent(violation_rate),
            "Rasio flagged reviews terhadap total review yang diaudit.",
            PALETTE["warning"],
        ),
        (
            "High Risk Products",
            format_number(high_risk_products),
            "Produk yang perlu prioritas investigasi moderator.",
            PALETTE["soft_pink"],
        ),
    ]

    metric_columns = st.columns(4)
    for column, spec in zip(metric_columns, metric_specs):
        with column:
            st.markdown(metric_card(*spec), unsafe_allow_html=True)

    if not risk_ready:
        if risk_df is None:
            show_missing_data_card(
                "Risk summary belum tersedia",
                "File `dashboard_risk_summary.csv` belum ditemukan di `data/processed/`.",
            )
        elif risk_df.empty:
            show_missing_data_card(
                "Risk summary kosong",
                "Ringkasan risiko tersedia, tetapi belum ada produk yang bisa dinilai.",
            )
        else:
            show_missing_data_card("Schema risk summary belum lengkap", schema_message("dashboard_risk_summary.csv"))

    left_col, right_col = st.columns(2)

    with left_col:
        render_plot_container_start("Risk Category Distribution")
        if risk_ready and risk_df is not None and not risk_df.empty:
            risk_distribution = risk.copy()
            risk_distribution["risk_category"] = risk_distribution["risk_category"].map(canonical_risk_category)
            category_counts = (
                risk_distribution["risk_category"].value_counts(dropna=False).rename_axis("risk_category").reset_index(name="product_count")
            )
            category_counts["bar_color"] = category_counts["risk_category"].map(
                {
                    "Low Risk": PALETTE["success"],
                    "Medium Risk": PALETTE["warning"],
                    "High Risk": PALETTE["danger"],
                    "Unknown": PALETTE["neutral"],
                }
            )
            distribution_figure = go.Figure(
                go.Bar(
                    x=category_counts["risk_category"],
                    y=category_counts["product_count"],
                    marker_color=category_counts["bar_color"],
                    text=category_counts["product_count"],
                    textposition="outside",
                    hovertemplate="Risk Category: %{x}<br>Products: %{y:,.0f}<extra></extra>",
                )
            )
            apply_plotly_theme(distribution_figure, height=400)
            distribution_figure.update_xaxes(type="category")
            st.plotly_chart(distribution_figure, use_container_width=True)
        else:
            show_missing_data_card(
                "Risk distribution belum siap",
                "Distribusi kategori risiko akan muncul setelah summary produk dimuat.",
            )
        render_plot_container_end()

    with right_col:
        render_plot_container_start("Top Products by Violation Rate")
        if risk_ready and risk_df is not None and not risk_df.empty:
            top_risk = risk.copy()
            top_risk["itemid"] = top_risk["itemid"].fillna("Unknown").astype(str)
            top_risk["sellerid"] = top_risk["sellerid"].fillna("Unknown").astype(str)
            top_risk = top_risk.sort_values("violation_rate", ascending=False).head(10).copy()
            top_risk = top_risk.sort_values("violation_rate", ascending=True)
            top_risk["bar_color"] = top_risk["risk_category"].map(
                {
                    "Low Risk": PALETTE["success"],
                    "Medium Risk": PALETTE["warning"],
                    "High Risk": PALETTE["danger"],
                    "Unknown": PALETTE["neutral"],
                }
            )
            top_risk_figure = go.Figure(
                go.Bar(
                    x=top_risk["violation_rate"],
                    y=top_risk["itemid"],
                    orientation="h",
                    marker_color=top_risk["bar_color"],
                    customdata=top_risk[
                        ["sellerid", "total_reviews", "flagged_reviews", "avg_toxicity_score", "risk_category"]
                    ],
                    hovertemplate=(
                        "Item %{y}<br>"
                        "Violation Rate: %{x:.2%}<br>"
                        "Seller ID: %{customdata[0]}<br>"
                        "Total Reviews: %{customdata[1]:,.0f}<br>"
                        "Flagged Reviews: %{customdata[2]:,.0f}<br>"
                        "Avg Toxicity Score: %{customdata[3]:.3f}<br>"
                        "Risk Category: %{customdata[4]}<extra></extra>"
                    ),
                )
            )
            apply_plotly_theme(top_risk_figure, height=400)
            top_risk_figure.update_xaxes(tickformat=".0%")
            top_risk_figure.update_yaxes(
                type="category",
                categoryorder="array",
                categoryarray=top_risk["itemid"].tolist(),
            )
            st.plotly_chart(top_risk_figure, use_container_width=True)
        else:
            show_missing_data_card(
                "Top risk products belum siap",
                "Ranking violation rate akan tersedia setelah ringkasan risk scoring tersedia.",
            )
        render_plot_container_end()

    st.markdown("<div class='section-title'>Operational Auditing Panel</div>", unsafe_allow_html=True)
    st.caption(
        "Sampel komentar toxic berikut berasal dari model NLP Logistic Regression dengan skor probabilitas 0-1. "
        "Tabel ini membantu moderator memprioritaskan review dan pemblokiran konten."
    )
    if comments_ready and flagged_comments_df is not None and not flagged_comments_df.empty:
        comments = coerce_numeric_columns(flagged_comments_df.copy(), ["toxicity_score"])
        comments = comments.sort_values("toxicity_score", ascending=False).copy()
        styled_comments = comments[["comment_text", "toxicity_score"]].style.format({"toxicity_score": "{:.4f}"})
        st.dataframe(styled_comments, use_container_width=True)
    else:
        message = (
            "File `dashboard_flagged_comments_sample.csv` belum tersedia."
            if flagged_comments_df is None
            else (
                "Sampel komentar tersedia, tetapi belum ada baris untuk diaudit."
                if flagged_comments_df.empty
                else schema_message("dashboard_flagged_comments_sample.csv")
            )
        )
        show_missing_data_card("Flagged comments sample belum siap", message)

    st.markdown("<div class='section-title'>Product Risk Table</div>", unsafe_allow_html=True)
    if risk_ready and risk_df is not None and not risk_df.empty:
        risk_table = risk.copy()
        risk_table["itemid"] = risk_table["itemid"].astype(str)
        risk_table["sellerid"] = risk_table["sellerid"].astype(str)
        risk_table = risk_table.sort_values("violation_rate", ascending=False).copy()
        styled_risk_table = risk_table[
            [
                "itemid",
                "sellerid",
                "total_reviews",
                "flagged_reviews",
                "avg_toxicity_score",
                "violation_rate",
                "risk_category",
            ]
        ].style.format(
            {
                "total_reviews": "{:,.0f}",
                "flagged_reviews": "{:,.0f}",
                "avg_toxicity_score": "{:.3f}",
                "violation_rate": "{:.2%}",
            }
        )
        st.dataframe(styled_risk_table, use_container_width=True)
    else:
        show_missing_data_card(
            "Risk table belum tersedia",
            "Status risiko produk marketplace akan muncul di sini setelah summary trust and safety tersedia.",
        )

    if risk_ready and risk_df is not None and not risk_df.empty:
        render_insight_panel(
            "Trust & Safety Monitoring Insight",
            (
                "Produk dengan violation rate tertinggi perlu diprioritaskan untuk audit manual, terutama jika disertai "
                "avg toxicity score yang konsisten tinggi. Pemisahan Low, Medium, dan High Risk membantu moderator "
                "menentukan SLA investigasi dengan lebih cepat.<br><br>"
                "Jika jumlah High Risk Products naik, platform perlu mengecek kualitas seller onboarding, kebijakan "
                "review moderation, dan potensi abuse pada katalog yang sedang viral."
            ),
        )
    else:
        render_insight_panel(
            "Trust & Safety Monitoring Insight",
            "Setelah risk summary tersedia, panel ini akan menyoroti prioritas moderasi dan area operasional yang "
            "berpotensi meningkatkan violation rate."
        )


# Load all dashboard summary datasets once at startup.
df_funnel = load_csv("dashboard_funnel_summary.csv", DATASET_SCHEMAS["dashboard_funnel_summary.csv"])
df_daily = load_csv("dashboard_daily_trends.csv", DATASET_SCHEMAS["dashboard_daily_trends.csv"])
df_products = load_csv("dashboard_top_products.csv", DATASET_SCHEMAS["dashboard_top_products.csv"])
df_categories = load_csv("dashboard_top_categories.csv", DATASET_SCHEMAS["dashboard_top_categories.csv"])
df_recommendations = load_csv(
    "dashboard_recommendation_metrics.csv", DATASET_SCHEMAS["dashboard_recommendation_metrics.csv"]
)
df_uplift = load_csv("dashboard_uplift_summary.csv", DATASET_SCHEMAS["dashboard_uplift_summary.csv"])
df_risk = load_csv("dashboard_risk_summary.csv", DATASET_SCHEMAS["dashboard_risk_summary.csv"])
df_flagged = load_csv(
    "dashboard_flagged_comments_sample.csv",
    DATASET_SCHEMAS["dashboard_flagged_comments_sample.csv"],
)


loaded_count = sum(1 for info in DATA_LOAD_LOG.values() if info.get("loaded"))
schema_ready_count = sum(1 for info in DATA_LOAD_LOG.values() if info.get("valid_schema"))
refresh_time = pd.Timestamp.now().strftime("%d %b %Y %H:%M")

st.markdown(
    f"""
    <div class="hero-panel">
        <div class="hero-grid">
            <div>
                <div class="hero-kicker">Growth Intelligence MVP</div>
                <div class="hero-title">Social Commerce Growth Intelligence Platform</div>
                <div class="hero-subtitle">
                    Premium dashboard for funnel analytics, product growth, personalization performance,
                    campaign uplift, and trust &amp; safety intelligence with a cleaner executive view.
                </div>
                <div class="hero-meta">
                    <div class="hero-pill">Data source: {DATA_DIR.as_posix()}</div>
                    <div class="hero-pill">Loaded: {loaded_count}/{len(DATASET_SCHEMAS)} summaries</div>
                    <div class="hero-pill">Schema ready: {schema_ready_count}/{len(DATASET_SCHEMAS)}</div>
                </div>
            </div>
            <div class="hero-side">
                <div class="hero-side-title">Runtime Snapshot</div>
                <div class="hero-side-grid">
                    <div class="hero-stat">
                        <div class="hero-stat-label">Loaded Files</div>
                        <div class="hero-stat-value">{loaded_count} / {len(DATASET_SCHEMAS)}</div>
                        <div class="hero-stat-caption">CSV summaries successfully read</div>
                    </div>
                    <div class="hero-stat">
                        <div class="hero-stat-label">Schema Ready</div>
                        <div class="hero-stat-value">{schema_ready_count} / {len(DATASET_SCHEMAS)}</div>
                        <div class="hero-stat-caption">Datasets aligned to dashboard schema</div>
                    </div>
                    <div class="hero-stat">
                        <div class="hero-stat-label">Last Refresh</div>
                        <div class="hero-stat-value">{refresh_time}</div>
                        <div class="hero-stat-caption">Live runtime timestamp</div>
                    </div>
                    <div class="hero-stat">
                        <div class="hero-stat-label">Coverage</div>
                        <div class="hero-stat-value">5 Business Domains</div>
                        <div class="hero-stat-caption">Funnel, catalog, recsys, uplift, risk</div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "Funnel & Traffic Overview",
        "Product & Category Performance",
        "Personalized Recommendations",
        "Uplift Campaign & Experimentation",
        "Trust & Safety Risk Monitoring",
    ]
)

with tabs[0]:
    render_funnel_tab(df_funnel, df_daily)

with tabs[1]:
    render_product_category_tab(df_products, df_categories)

with tabs[2]:
    render_recommendation_tab(df_recommendations)

with tabs[3]:
    render_uplift_tab(df_uplift)

with tabs[4]:
    render_trust_safety_tab(df_risk, df_flagged)
