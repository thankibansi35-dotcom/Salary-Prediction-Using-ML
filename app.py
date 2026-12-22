"""Interactive Streamlit UI for Salary Prediction (INR Edition)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ml

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "salary_data.csv"
DEFAULT_USD_TO_INR = 92.40

# Cohesive palette matching the elevated light Indigo + Emerald theme
PALETTE = ["#4f46e5", "#059669", "#0891b2", "#d97706", "#e11d48", "#7c3aed"]
ACCENT_EMERALD = "#059669"
ACCENT_CYAN = "#0891b2"
ACCENT_VIOLET = "#4f46e5"

st.set_page_config(
    page_title="Salary Predictor (INR)",
    page_icon="₹",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Currency & Formatting Helpers
# ---------------------------------------------------------------------------
def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a numeric value using the Indian numbering system (e.g., ₹83,16,000)."""
    sign = "-" if amount < 0 else ""
    value = abs(float(amount))
    if decimals > 0:
        s = f"{value:.{decimals}f}"
        int_part, dec_part = s.split(".")
        suffix = f".{dec_part}"
    else:
        int_part = str(int(round(value)))
        suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        grouped = ",".join(reversed(groups)) + "," + last3

    return f"{sign}₹{grouped}{suffix}"


def format_inr_short(amount: float) -> str:
    """Compact Indian currency format (Cr / L / K)."""
    sign = "-" if amount < 0 else ""
    value = abs(float(amount))
    if value >= 1e7:
        return f"{sign}₹{value / 1e7:.2f} Cr"
    if value >= 1e5:
        return f"{sign}₹{value / 1e5:.2f} L"
    if value >= 1e3:
        return f"{sign}₹{value / 1e3:.1f} K"
    return f"{sign}₹{value:,.0f}"


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    """Apply consistent elevated light theme styling to all Plotly figures."""
    layout_kwargs: dict = dict(
        height=height,
        font=dict(family="Plus Jakarta Sans, Inter, system-ui, sans-serif", color="#334155", size=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        margin=dict(l=64, r=32, t=56 if title else 28, b=64, pad=6),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#4f46e5",
            font=dict(color="#f8fafc", size=12),
        ),
        xaxis=dict(
            automargin=True,
            title_standoff=14,
            gridcolor="#e2e8f0",
            zerolinecolor="#cbd5e1",
            linecolor="#cbd5e1",
            tickfont=dict(color="#334155", size=11.5),
            title_font=dict(color="#0f172a", size=12.5),
        ),
        yaxis=dict(
            automargin=True,
            title_standoff=14,
            gridcolor="#e2e8f0",
            zerolinecolor="#cbd5e1",
            linecolor="#cbd5e1",
            tickfont=dict(color="#334155", size=11.5),
            title_font=dict(color="#0f172a", size=12.5),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            borderwidth=0,
            font=dict(color="#334155"),
        ),
        colorway=PALETTE,
    )
    if title is not None:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=15, color="#0f172a"),
            x=0.02,
            y=0.96,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def inject_theme_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        /* Soft pearl light canvas with airy ambient tint */
        .stApp {
            background:
                radial-gradient(ellipse 75% 42% at 10% -6%, rgba(79, 70, 229, 0.08), transparent 60%),
                radial-gradient(ellipse 65% 38% at 92% 0%, rgba(5, 150, 105, 0.08), transparent 55%),
                #f4f7fb;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }

        /* Elevated white sidebar with crisp shadow */
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid rgba(15, 23, 42, 0.06);
            box-shadow: 8px 0 28px -12px rgba(15, 23, 42, 0.12);
        }
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #0f172a;
            letter-spacing: -0.015em;
        }

        /* Hero Banner with soft layered shadow */
        .hero-card {
            position: relative;
            overflow: hidden;
            border-radius: 20px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.25rem;
            background: linear-gradient(125deg, #ffffff 0%, #f5f7ff 58%, #eefbf6 100%);
            border: 1px solid rgba(15, 23, 42, 0.07);
            box-shadow:
                0 18px 40px -16px rgba(15, 23, 42, 0.14),
                0 4px 12px -4px rgba(15, 23, 42, 0.06);
        }
        .hero-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #4f46e5 0%, #0891b2 52%, #059669 100%);
        }
        .hero-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0;
            color: #0f172a;
        }
        .hero-subtitle {
            margin: 0.35rem 0 0 0;
            color: #475569;
            font-size: 0.96rem;
            line-height: 1.48;
        }
        .rate-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.45rem 0.95rem;
            border-radius: 999px;
            background: #ffffff;
            border: 1px solid rgba(79, 70, 229, 0.22);
            color: #4338ca;
            font-size: 0.83rem;
            font-weight: 700;
            white-space: nowrap;
            box-shadow: 0 6px 18px -6px rgba(79, 70, 229, 0.22);
        }

        /* Floating pill tabs */
        div[data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.06);
            padding: 0.38rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow:
                0 10px 26px -12px rgba(15, 23, 42, 0.12),
                0 2px 6px -2px rgba(15, 23, 42, 0.05);
        }
        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.52rem 1.1rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
            background: transparent !important;
            border: none !important;
            transition: all 0.2s ease;
        }
        button[data-baseweb="tab"]:hover {
            color: #0f172a !important;
            background: #f1f5f9 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #ffffff !important;
            background: linear-gradient(135deg, #4f46e5 0%, #059669 100%) !important;
            box-shadow: 0 8px 20px -6px rgba(79, 70, 229, 0.45);
        }
        div[data-baseweb="tab-highlight"],
        div[data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Elevated white KPI metric cards */
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.06);
            border-radius: 16px;
            padding: 1rem 1.2rem;
            box-shadow:
                0 12px 28px -12px rgba(15, 23, 42, 0.12),
                0 3px 8px -3px rgba(15, 23, 42, 0.05);
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(79, 70, 229, 0.25);
            box-shadow:
                0 18px 34px -14px rgba(15, 23, 42, 0.16),
                0 6px 14px -4px rgba(79, 70, 229, 0.10);
        }
        div[data-testid="stMetricLabel"] {
            color: #64748b !important;
            font-weight: 700;
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        div[data-testid="stMetricValue"] {
            color: #0f172a !important;
            font-weight: 800;
            letter-spacing: -0.025em;
        }

        /* Prediction Hero Card */
        .prediction-card {
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(5, 150, 105, 0.22);
            border-radius: 20px;
            padding: 1.6rem 1.8rem;
            background: linear-gradient(135deg, #ffffff 0%, #f0fdf8 55%, #eef2ff 100%);
            box-shadow:
                0 20px 44px -16px rgba(15, 23, 42, 0.16),
                0 6px 16px -6px rgba(5, 150, 105, 0.14);
            margin-bottom: 1.05rem;
        }
        .prediction-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #059669 0%, #0891b2 50%, #4f46e5 100%);
        }
        .prediction-label {
            font-size: 0.77rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #047857;
            margin-bottom: 0.3rem;
        }
        .prediction-value {
            font-size: 2.7rem;
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.03em;
            color: #0f172a;
            margin: 0.1rem 0 0.25rem 0;
        }
        .prediction-lakh {
            font-size: 1.02rem;
            font-weight: 700;
            color: #4f46e5;
            margin-bottom: 0.45rem;
        }
        .prediction-sub {
            font-size: 0.92rem;
            color: #475569;
            line-height: 1.55;
        }
        .pill-row {
            margin-top: 0.85rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .pill {
            display: inline-block;
            padding: 0.28rem 0.76rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(15, 23, 42, 0.10);
            background-color: #ffffff;
            color: #334155;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
        }
        .pill-green {
            border-color: rgba(5, 150, 105, 0.30);
            background-color: #ecfdf5;
            color: #047857;
        }
        .pill-purple {
            border-color: rgba(79, 70, 229, 0.28);
            background-color: #eef2ff;
            color: #4338ca;
        }

        /* Role / Seniority chips */
        .role-chip {
            display: inline-block;
            padding: 0.28rem 0.72rem;
            border-radius: 9px;
            font-size: 0.80rem;
            font-weight: 600;
            background: #ffffff;
            border: 1px solid rgba(79, 70, 229, 0.22);
            color: #4338ca;
            margin-top: 0.4rem;
            margin-right: 0.4rem;
            box-shadow: 0 3px 10px -4px rgba(79, 70, 229, 0.18);
        }

        /* Elevated Plotly chart cards */
        div[data-testid="stPlotlyChart"] {
            background: #ffffff;
            border-radius: 16px;
            border: 1px solid rgba(15, 23, 42, 0.06);
            box-shadow:
                0 12px 28px -12px rgba(15, 23, 42, 0.11),
                0 3px 8px -3px rgba(15, 23, 42, 0.05);
            padding: 0.7rem 0.75rem 0.55rem 0.75rem;
            margin-bottom: 0.85rem;
        }

        /* Soft shadow around inputs */
        div[data-baseweb="input"],
        div[data-baseweb="select"] > div {
            background: #ffffff !important;
            border-radius: 10px !important;
            border: 1px solid rgba(15, 23, 42, 0.12) !important;
            box-shadow: 0 2px 8px -3px rgba(15, 23, 42, 0.07);
        }

        /* Primary button styling */
        div.stDownloadButton > button[kind="primary"],
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #4f46e5 0%, #059669 100%);
            border: none;
            color: #ffffff;
            font-weight: 700;
            border-radius: 10px;
            box-shadow: 0 10px 22px -8px rgba(79, 70, 229, 0.45);
        }

        /* Expander & dataframe elevation */
        div[data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.07);
            border-radius: 16px;
            box-shadow:
                0 10px 26px -12px rgba(15, 23, 42, 0.10),
                0 2px 6px -2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stDataFrame"] {
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(15, 23, 42, 0.08);
            box-shadow:
                0 12px 26px -12px rgba(15, 23, 42, 0.10),
                0 3px 8px -3px rgba(15, 23, 42, 0.04);
        }

        /* Subtle divider */
        hr {
            border-color: rgba(15, 23, 42, 0.08) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders (train internally in USD, display in INR)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_load_data(
    csv_bytes: bytes,
    remove_outliers: bool,
    remove_duplicates: bool,
) -> tuple[pd.DataFrame, dict]:
    return ml.load_and_clean_data(
        io.BytesIO(csv_bytes),
        remove_outliers=remove_outliers,
        remove_duplicates=remove_duplicates,
    )


@st.cache_resource(show_spinner="Training and cross-validating models...")
def cached_train_models(
    csv_bytes: bytes,
    remove_outliers: bool,
    remove_duplicates: bool,
) -> ml.TrainingResult:
    df, _ = cached_load_data(csv_bytes, remove_outliers, remove_duplicates)
    return ml.train_and_evaluate(df)


def format_seniority(level: int) -> str:
    return dict(ml.SENIORITY_LABELS).get(level, "Mid-Level")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[bytes, str, bool, bool, float]:
    st.sidebar.header("⚙️ Controls")

    source_mode = st.sidebar.radio(
        "Dataset Source",
        options=["Built-in CSV (salary_data.csv)", "Upload custom CSV"],
        index=0,
    )

    csv_bytes: bytes
    source_label = "salary_data.csv"

    if source_mode == "Built-in CSV (salary_data.csv)":
        if not DEFAULT_CSV.exists():
            st.error(f"Could not find default dataset at `{DEFAULT_CSV}`.")
            st.stop()
        csv_bytes = DEFAULT_CSV.read_bytes()
    else:
        uploaded = st.sidebar.file_uploader(
            "Upload Training CSV",
            type=["csv"],
            help="Required columns: Age, Gender, Education Level, Job Title, Years of Experience, Salary.",
        )
        if uploaded is not None:
            csv_bytes = uploaded.getvalue()
            source_label = uploaded.name
        else:
            st.sidebar.info("Using built-in CSV until a file is uploaded.")
            csv_bytes = DEFAULT_CSV.read_bytes()

    st.sidebar.divider()
    st.sidebar.subheader("💱 Currency Conversion")
    usd_to_inr = st.sidebar.number_input(
        "1 USD to INR (₹)",
        min_value=1.0,
        max_value=500.0,
        value=DEFAULT_USD_TO_INR,
        step=0.10,
        format="%.2f",
        help="All salaries in the source CSV are in USD and converted live using this rate.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("🧹 Data Cleaning")
    remove_outliers = st.sidebar.checkbox(
        "Remove salary typos (< $5,000)",
        value=True,
        help="Drops obvious entry errors such as the $350 salary row (likely meant to be $35,000).",
    )
    remove_duplicates = st.sidebar.checkbox(
        "Remove exact duplicate rows",
        value=True,
        help="Prevents duplicate records from inflating cross-validation scores.",
    )

    return csv_bytes, source_label, remove_outliers, remove_duplicates, float(usd_to_inr)


# ---------------------------------------------------------------------------
# Tab 1: Single Prediction
# ---------------------------------------------------------------------------
def render_prediction_tab(
    clean_df: pd.DataFrame,
    result: ml.TrainingResult,
    selected_model: str,
    rate: float,
) -> None:
    col_in, col_out = st.columns([1.02, 1.18], gap="large")

    known_titles = sorted(clean_df["Job Title"].unique().tolist())
    genders = sorted(clean_df["Gender"].unique().tolist())
    edu_options = sorted(
        clean_df["Education Level"].unique().tolist(),
        key=lambda e: ml.EDUCATION_ORDER.get(e.lower(), 1.0),
    )

    min_age = int(np.floor(clean_df["Age"].min()))
    max_age = int(np.ceil(clean_df["Age"].max()))
    max_exp = float(max(30.0, np.ceil(clean_df["Years of Experience"].max())))

    with col_in:
        st.subheader("Candidate Profile")

        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input(
                "Age (Years)",
                min_value=18,
                max_value=75,
                value=min(max(32, min_age), max_age),
                step=1,
            )
        with c2:
            years_exp = st.number_input(
                "Years of Experience",
                min_value=0.0,
                max_value=max_exp + 10.0,
                value=5.0,
                step=0.5,
                format="%.1f",
            )

        if years_exp > max(0, age - 16):
            st.warning(
                f"Experience ({years_exp:.1f} yrs) is unusually high for age {age}. "
                "The estimate may extrapolate beyond typical profiles."
            )

        c3, c4 = st.columns(2)
        with c3:
            gender = st.selectbox("Gender", options=genders, index=0)
        with c4:
            default_edu_idx = next(
                (i for i, e in enumerate(edu_options) if "bachelor" in e.lower()),
                0,
            )
            education = st.selectbox("Education Level", options=edu_options, index=default_edu_idx)

        use_custom_title = st.toggle("Enter a custom job title", value=False)
        if use_custom_title:
            job_title = (
                st.text_input(
                    "Custom Job Title",
                    value="Senior AI Engineer",
                    placeholder="e.g., Principal Data Engineer",
                    help="Seniority keywords (Junior, Senior, Principal, Director, VP, Chief) and domain keywords help estimate unseen roles.",
                ).strip()
                or "Software Engineer"
            )
        else:
            default_idx = known_titles.index("Software Engineer") if "Software Engineer" in known_titles else 0
            job_title = st.selectbox("Job Title", options=known_titles, index=default_idx)

        parsed = ml._parse_job_signals(job_title)
        st.markdown(
            f'<span class="role-chip">Role: {parsed["role_category"]}</span>'
            f'<span class="role-chip">Tier: {format_seniority(parsed["seniority_level"])}</span>',
            unsafe_allow_html=True,
        )

    input_df = pd.DataFrame(
        [
            {
                "Age": age,
                "Gender": gender,
                "Education Level": education,
                "Job Title": job_title,
                "Years of Experience": years_exp,
            }
        ]
    )

    preds_usd, lows_usd, highs_usd = ml.predict_with_interval(result, selected_model, input_df)
    pred_usd = float(preds_usd[0])
    pred_inr = pred_usd * rate
    low_inr = float(lows_usd[0]) * rate
    high_inr = float(highs_usd[0]) * rate

    salaries_inr = clean_df[ml.TARGET_COLUMN].to_numpy(dtype=float) * rate
    median_inr = float(np.median(salaries_inr))
    delta_inr = pred_inr - median_inr
    percentile = float((salaries_inr <= pred_inr).mean() * 100)

    with col_out:
        st.subheader("Estimated Salary (INR)")

        sign = "+" if delta_inr >= 0 else "-"
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">Predicted Annual CTC · {selected_model}</div>
                <div class="prediction-value">{format_inr(pred_inr)}</div>
                <div class="prediction-lakh">{format_inr_short(pred_inr)} / year &nbsp;·&nbsp; {format_inr(pred_inr / 12)} / month</div>
                <div class="prediction-sub">
                    Estimated range: <strong>{format_inr_short(low_inr)} – {format_inr_short(high_inr)}</strong>
                    &nbsp;({format_inr(low_inr)} to {format_inr(high_inr)})<br/>
                    Original USD value: <strong>${pred_usd:,.0f}</strong> at 1 USD = ₹{rate:.2f}
                </div>
                <div class="pill-row">
                    <span class="pill pill-green">{sign}{format_inr_short(abs(delta_inr))} vs median ({format_inr_short(median_inr)})</span>
                    <span class="pill pill-purple">{percentile:.0f}th percentile</span>
                    <span class="pill">{parsed['role_category']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Distribution comparison chart (in Lakhs for clean axis ticks)
        salaries_lakhs = salaries_inr / 1e5
        pred_lakh = pred_inr / 1e5
        low_lakh = low_inr / 1e5
        high_lakh = high_inr / 1e5

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=salaries_lakhs,
                nbinsx=22,
                name="Dataset Salaries",
                marker=dict(
                    color="rgba(79, 70, 229, 0.58)",
                    line=dict(color="rgba(79, 70, 229, 0.85)", width=1),
                ),
                hovertemplate="₹%{x:.1f} L<br>Profiles: %{y}<extra></extra>",
            )
        )
        fig.add_vrect(
            x0=low_lakh,
            x1=high_lakh,
            fillcolor="rgba(5, 150, 105, 0.14)",
            line_width=0,
            annotation_text="Est. range",
            annotation_position="top left",
            annotation_font=dict(color="#047857", size=11),
        )
        fig.add_vline(
            x=pred_lakh,
            line_width=3,
            line_color=ACCENT_EMERALD,
            annotation_text=f"{format_inr_short(pred_inr)}",
            annotation_position="top right",
            annotation_font=dict(color="#0f172a", size=12),
        )
        fig.update_layout(
            xaxis_title="Annual Salary (₹ Lakhs)",
            yaxis_title="Profiles",
            showlegend=False,
        )
        style_fig(fig, height=330, title="Where This Estimate Sits in the Dataset")
        st.plotly_chart(fig, width="stretch", theme=None)

    st.divider()
    st.subheader("Closest Profiles in Dataset")
    st.caption("Real records most similar to your inputs (converted to INR at the active exchange rate).")
    similar = ml.find_similar_profiles(
        clean_df,
        age=age,
        gender=gender,
        education=education,
        job_title=job_title,
        years_exp=years_exp,
        top_k=6,
    )
    sim_disp = similar.copy()
    sim_disp["Salary (INR)"] = (sim_disp["Salary"] * rate).round(0).apply(format_inr)
    sim_disp["Salary (LPA)"] = (sim_disp["Salary"] * rate / 1e5).round(2)
    sim_disp = sim_disp.rename(columns={"Salary": "Salary (USD)"})
    st.dataframe(
        sim_disp[["Age", "Gender", "Education Level", "Job Title", "Years of Experience", "Salary (INR)", "Salary (LPA)", "Salary (USD)"]],
        width="stretch",
        hide_index=True,
        column_config={
            "Age": st.column_config.NumberColumn(format="%d"),
            "Years of Experience": st.column_config.NumberColumn(format="%.1f"),
            "Salary (LPA)": st.column_config.NumberColumn(format="₹%.2f L"),
            "Salary (USD)": st.column_config.NumberColumn(format="$%d"),
        },
    )


# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Prediction
# ---------------------------------------------------------------------------
def render_batch_tab(result: ml.TrainingResult, selected_model: str, rate: float) -> None:
    st.subheader("Batch CSV Prediction (INR)")
    st.write(
        "Upload a CSV containing candidate profiles to predict salaries in **INR** for all rows at once. "
        f"Required columns: `{', '.join(ml.FEATURE_COLUMNS)}`."
    )

    sample_template = pd.DataFrame(
        [
            {
                "Age": 29,
                "Gender": "Female",
                "Education Level": "Master's",
                "Job Title": "Data Scientist",
                "Years of Experience": 4,
            },
            {
                "Age": 42,
                "Gender": "Male",
                "Education Level": "PhD",
                "Job Title": "Senior Engineering Manager",
                "Years of Experience": 14,
            },
        ]
    )
    st.download_button(
        "⬇️ Download Sample Template CSV",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="salary_prediction_template.csv",
        mime="text/csv",
    )

    batch_file = st.file_uploader("Upload CSV for prediction", type=["csv"], key="batch_uploader")
    if batch_file is None:
        st.info("Upload a CSV file above to generate batch predictions in INR.")
        return

    try:
        batch_df = pd.read_csv(io.BytesIO(batch_file.getvalue()), encoding="utf-8-sig")
        batch_df.columns = [str(c).strip() for c in batch_df.columns]
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    missing = [c for c in ml.FEATURE_COLUMNS if c not in batch_df.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        return

    valid_df = batch_df.dropna(subset=ml.FEATURE_COLUMNS).copy()
    valid_df["Age"] = pd.to_numeric(valid_df["Age"], errors="coerce")
    valid_df["Years of Experience"] = pd.to_numeric(valid_df["Years of Experience"], errors="coerce")
    valid_df = valid_df.dropna(subset=["Age", "Years of Experience"]).reset_index(drop=True)

    dropped = len(batch_df) - len(valid_df)
    if dropped > 0:
        st.warning(f"Skipped {dropped} blank or invalid row(s).")

    if valid_df.empty:
        st.error("No valid rows remained to predict.")
        return

    preds_usd, lows_usd, highs_usd = ml.predict_with_interval(result, selected_model, valid_df)
    out_df = valid_df.copy()
    out_df["Predicted_Salary_INR"] = np.round(preds_usd * rate, 0)
    out_df["Predicted_LPA"] = np.round(preds_usd * rate / 1e5, 2)
    out_df["Estimate_Low_INR"] = np.round(lows_usd * rate, 0)
    out_df["Estimate_High_INR"] = np.round(highs_usd * rate, 0)
    out_df["Predicted_Salary_USD"] = np.round(preds_usd, 0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows Predicted", f"{len(out_df):,}")
    m2.metric("Average CTC", format_inr_short(out_df["Predicted_Salary_INR"].mean()))
    m3.metric("Median CTC", format_inr_short(out_df["Predicted_Salary_INR"].median()))

    if ml.TARGET_COLUMN in out_df.columns:
        actual_usd = pd.to_numeric(out_df[ml.TARGET_COLUMN], errors="coerce")
        valid_mask = actual_usd.notna() & (actual_usd >= 5000)
        if valid_mask.any():
            mae_inr = float(
                np.mean(np.abs(actual_usd[valid_mask] * rate - out_df.loc[valid_mask, "Predicted_Salary_INR"]))
            )
            st.caption(
                f"Detected ground-truth `{ml.TARGET_COLUMN}` column (assumed USD) · "
                f"MAE on valid rows: **{format_inr(mae_inr)}** ({format_inr_short(mae_inr)})"
            )

    disp_df = out_df.copy()
    for col in ("Predicted_Salary_INR", "Estimate_Low_INR", "Estimate_High_INR"):
        disp_df[col] = disp_df[col].apply(format_inr)

    st.dataframe(
        disp_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Predicted_Salary_INR": st.column_config.TextColumn("Predicted (INR)"),
            "Predicted_LPA": st.column_config.NumberColumn("Predicted (LPA)", format="₹%.2f L"),
            "Estimate_Low_INR": st.column_config.TextColumn("Low Est. (INR)"),
            "Estimate_High_INR": st.column_config.TextColumn("High Est. (INR)"),
            "Predicted_Salary_USD": st.column_config.NumberColumn("Predicted (USD)", format="$%d"),
        },
    )

    st.download_button(
        "⬇️ Download Predictions CSV (INR)",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="salary_predictions_inr.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# Tab 3: Data Insights
# ---------------------------------------------------------------------------
def render_insights_tab(clean_df: pd.DataFrame, report: dict, rate: float) -> None:
    st.subheader("Dataset Overview (INR)")

    sal_inr = clean_df[ml.TARGET_COLUMN] * rate
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Clean Profiles", f"{len(clean_df):,}")
    k2.metric("Median Salary", format_inr_short(sal_inr.median()))
    k3.metric("Average Salary", format_inr_short(sal_inr.mean()))
    k4.metric("Salary Range", f"{format_inr_short(sal_inr.min())} – {format_inr_short(sal_inr.max())}")

    plot_df = clean_df.copy()
    plot_df["Salary (INR)"] = plot_df[ml.TARGET_COLUMN] * rate
    plot_df["Salary (LPA)"] = plot_df["Salary (INR)"] / 1e5
    eng = ml.engineer_features(clean_df[ml.FEATURE_COLUMNS])
    plot_df["Role Category"] = eng["role_category"]
    plot_df["Seniority"] = eng["seniority_level"].map(format_seniority)

    c1, c2 = st.columns(2)
    with c1:
        fig_exp = px.scatter(
            plot_df,
            x="Years of Experience",
            y="Salary (LPA)",
            color="Education Level",
            color_discrete_sequence=PALETTE,
            hover_data=["Age", "Gender", "Job Title"],
            opacity=0.88,
            labels={"Salary (LPA)": "Annual Salary (₹ Lakhs)"},
        )
        fig_exp.update_traces(marker=dict(size=8, line=dict(width=0.6, color="#ffffff")))
        style_fig(fig_exp, height=365, title="Salary (LPA) vs. Years of Experience")
        st.plotly_chart(fig_exp, width="stretch", theme=None)

    with c2:
        edu_order = sorted(
            plot_df["Education Level"].unique().tolist(),
            key=lambda e: ml.EDUCATION_ORDER.get(e.lower(), 1.0),
        )
        fig_edu = px.box(
            plot_df,
            x="Education Level",
            y="Salary (LPA)",
            color="Education Level",
            color_discrete_sequence=PALETTE,
            category_orders={"Education Level": edu_order},
            points="all",
            labels={"Salary (LPA)": "Annual Salary (₹ Lakhs)"},
        )
        fig_edu.update_layout(showlegend=False)
        style_fig(fig_edu, height=365, title="Salary Distribution by Education Level")
        st.plotly_chart(fig_edu, width="stretch", theme=None)

    c3, c4 = st.columns(2)
    with c3:
        role_stats = (
            plot_df.groupby("Role Category", as_index=False)["Salary (LPA)"]
            .agg(Median_LPA="median", Count="count")
            .sort_values("Median_LPA", ascending=True)
        )
        fig_role = px.bar(
            role_stats,
            x="Median_LPA",
            y="Role Category",
            orientation="h",
            text="Median_LPA",
            labels={"Median_LPA": "Median Salary (₹ Lakhs)", "Role Category": ""},
            hover_data=["Count"],
            color="Median_LPA",
            color_continuous_scale=["#818cf8", "#4f46e5", "#059669"],
        )
        fig_role.update_traces(texttemplate="₹%{text:.1f} L", textposition="outside")
        fig_role.update_layout(coloraxis_showscale=False)
        style_fig(fig_role, height=430, title="Median Salary (LPA) by Role Category")
        fig_role.update_layout(margin=dict(l=64, r=78, t=56, b=64, pad=6))
        st.plotly_chart(fig_role, width="stretch", theme=None)

    with c4:
        seniority_order = [label for _, label in ml.SENIORITY_LABELS]
        fig_gen = px.box(
            plot_df,
            x="Seniority",
            y="Salary (LPA)",
            color="Gender",
            color_discrete_sequence=[ACCENT_EMERALD, ACCENT_VIOLET, ACCENT_CYAN],
            category_orders={"Seniority": seniority_order},
            labels={"Salary (LPA)": "Annual Salary (₹ Lakhs)"},
        )
        style_fig(fig_gen, height=430, title="Salary (LPA) by Seniority Tier & Gender")
        fig_gen.update_xaxes(tickangle=-18, automargin=True)
        st.plotly_chart(fig_gen, width="stretch", theme=None)

    with st.expander("🧹 Data Quality & Cleaning Summary", expanded=False):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw Rows", report["raw_rows"])
        q2.metric("Blank / Invalid", report["blank_rows_removed"] + report["invalid_rows_removed"])
        q3.metric("Outliers Flagged", f"{report['outliers_found']} (drop: {report['outliers_removed']})")
        q4.metric("Duplicates Found", f"{report['duplicates_found']} (drop: {report['duplicates_removed']})")
        if not report["outlier_df"].empty:
            out_disp = report["outlier_df"].copy()
            out_disp["Salary (INR)"] = (out_disp["Salary"] * rate).apply(format_inr)
            st.caption("Flagged low-salary typo row(s):")
            st.dataframe(out_disp, width="stretch", hide_index=True)

    st.subheader("Browse Clean Data")
    search = st.text_input("Filter by job title", placeholder="e.g., Data Scientist, Manager, Director...")
    table_df = clean_df.copy()
    if search.strip():
        table_df = table_df[table_df["Job Title"].str.contains(search.strip(), case=False, na=False)]
    table_df["Salary (INR)"] = (table_df["Salary"] * rate).apply(format_inr)
    table_df["Salary (LPA)"] = (table_df["Salary"] * rate / 1e5).round(2)
    table_df = table_df.rename(columns={"Salary": "Salary (USD)"})
    st.dataframe(
        table_df[["Age", "Gender", "Education Level", "Job Title", "Years of Experience", "Salary (INR)", "Salary (LPA)", "Salary (USD)"]],
        width="stretch",
        hide_index=True,
        column_config={
            "Years of Experience": st.column_config.NumberColumn(format="%.1f"),
            "Salary (LPA)": st.column_config.NumberColumn(format="₹%.2f L"),
            "Salary (USD)": st.column_config.NumberColumn(format="$%d"),
        },
    )


# ---------------------------------------------------------------------------
# Tab 4: Model Performance
# ---------------------------------------------------------------------------
def render_model_tab(result: ml.TrainingResult, selected_model: str, rate: float) -> None:
    st.subheader(f"Model Evaluation — {selected_model}")

    row = result.metrics_df.loc[result.metrics_df["Model"] == selected_model].iloc[0]
    mae_inr = float(row["MAE ($)"]) * rate
    rmse_inr = float(row["RMSE ($)"]) * rate

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cross-Validated R²", f"{row['R²']:.4f}")
    m2.metric("MAE (INR)", format_inr_short(mae_inr))
    m3.metric("RMSE (INR)", format_inr_short(rmse_inr))
    m4.metric("CV Folds", int(row["CV Folds"]))

    st.caption(
        f"Out-of-fold cross-validation metrics (exact: MAE = **{format_inr(mae_inr)}**, "
        f"RMSE = **{format_inr(rmse_inr)}** at 1 USD = ₹{rate:.2f}). "
        "Every record is scored by a model that never trained on it."
    )

    disp_metrics = result.metrics_df.copy()
    disp_metrics["MAE (INR)"] = (disp_metrics["MAE ($)"] * rate).apply(format_inr)
    disp_metrics["RMSE (INR)"] = (disp_metrics["RMSE ($)"] * rate).apply(format_inr)
    disp_metrics = disp_metrics[["Model", "R²", "MAE (INR)", "RMSE (INR)", "CV Folds"]]

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.dataframe(
            disp_metrics,
            width="stretch",
            hide_index=True,
            column_config={
                "R²": st.column_config.NumberColumn(format="%.4f"),
            },
        )
    with c2:
        fig_cmp = px.bar(
            result.metrics_df.sort_values("R²", ascending=True),
            x="R²",
            y="Model",
            orientation="h",
            text="R²",
            color="R²",
            color_continuous_scale=["#818cf8", "#4f46e5"],
        )
        fig_cmp.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        min_r2 = max(0.0, float(result.metrics_df["R²"].min()) - 0.08)
        fig_cmp.update_layout(xaxis_range=[min_r2, 1.045], coloraxis_showscale=False)
        style_fig(fig_cmp, height=300, title="Model Comparison (CV R²)")
        fig_cmp.update_layout(margin=dict(l=64, r=62, t=56, b=64, pad=6), yaxis_title="")
        st.plotly_chart(fig_cmp, width="stretch", theme=None)

    actual_lakhs = result.target * rate / 1e5
    pred_lakhs = result.oof_predictions[selected_model] * rate / 1e5
    residuals_lakhs = actual_lakhs - pred_lakhs

    p1, p2 = st.columns(2)
    with p1:
        min_val = float(min(actual_lakhs.min(), pred_lakhs.min()))
        max_val = float(max(actual_lakhs.max(), pred_lakhs.max()))
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=actual_lakhs,
                y=pred_lakhs,
                mode="markers",
                marker=dict(size=8, opacity=0.78, color=ACCENT_VIOLET, line=dict(width=0.6, color="#ffffff")),
                text=result.feature_df["Job Title"],
                hovertemplate="<b>%{text}</b><br>Actual: ₹%{x:.1f} L<br>Predicted: ₹%{y:.1f} L<extra></extra>",
                name="Profiles",
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                line=dict(color=ACCENT_EMERALD, dash="dash", width=2.2),
                name="Perfect Fit",
            )
        )
        fig_avp.update_layout(
            xaxis_title="Actual Salary (₹ Lakhs)",
            yaxis_title="Predicted Salary (₹ Lakhs)",
            showlegend=False,
        )
        style_fig(fig_avp, height=395, title="Actual vs. Out-of-Fold Predicted (LPA)")
        st.plotly_chart(fig_avp, width="stretch", theme=None)

    with p2:
        fig_res = px.histogram(
            x=residuals_lakhs,
            nbins=24,
            labels={"x": "Residual (₹ Lakhs)", "y": "Count"},
            color_discrete_sequence=[ACCENT_CYAN],
        )
        fig_res.update_traces(marker_line_color="#ffffff", marker_line_width=1)
        fig_res.add_vline(x=0, line_dash="dash", line_color=ACCENT_EMERALD, line_width=2)
        style_fig(fig_res, height=395, title="Residual Distribution (Actual − Predicted)")
        st.plotly_chart(fig_res, width="stretch", theme=None)

    imp_df = ml.get_feature_importance(result, selected_model, top_n=12)
    if not imp_df.empty:
        val_col = imp_df.columns[1]
        plot_imp = imp_df.copy()
        if "Coefficient" in val_col:
            plot_imp[val_col] = plot_imp[val_col] * rate / 1e5
            val_label = "Abs. Effect (₹ Lakhs / unit)"
        else:
            val_label = val_col
        fig_imp = px.bar(
            plot_imp.sort_values(val_col, ascending=True),
            x=val_col,
            y="Feature",
            orientation="h",
            labels={val_col: val_label, "Feature": ""},
            color=val_col,
            color_continuous_scale=["#34d399", "#059669"],
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        style_fig(fig_imp, height=455, title=f"Top Influential Features ({selected_model})")
        fig_imp.update_layout(margin=dict(l=64, r=32, t=56, b=66, pad=6))
        st.plotly_chart(fig_imp, width="stretch", theme=None)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_theme_css()

    csv_bytes, source_label, remove_outliers, remove_duplicates, rate = render_sidebar()

    try:
        clean_df, report = cached_load_data(csv_bytes, remove_outliers, remove_duplicates)
    except Exception as exc:
        st.error(f"Failed to load dataset `{source_label}`: {exc}")
        st.stop()

    if len(clean_df) < 15:
        st.error("Dataset needs at least 15 valid rows to train cross-validated models.")
        st.stop()

    result = cached_train_models(csv_bytes, remove_outliers, remove_duplicates)

    model_names = result.metrics_df["Model"].tolist()
    model_labels = {
        m: f"{m} (Best R²)" if m == result.best_model_name else m
        for m in model_names
    }
    st.sidebar.divider()
    st.sidebar.subheader("🤖 Model")
    selected_model = st.sidebar.selectbox(
        "Regression Model",
        options=model_names,
        index=0,
        format_func=lambda m: model_labels[m],
    )

    best_r2 = float(result.metrics_df.loc[result.metrics_df["Model"] == selected_model, "R²"].iloc[0])
    st.sidebar.caption(
        f"Source: `{source_label}`  \n"
        f"Rows used: **{report['clean_rows']}** / {report['raw_rows']}  \n"
        f"CV R²: **{best_r2:.4f}**  \n"
        f"Display rate: **1 USD = ₹{rate:.2f}**"
    )

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-top">
                <div>
                    <h1 class="hero-title">₹ Salary Predictor</h1>
                    <p class="hero-subtitle">
                        AI-powered annual CTC estimator from your CSV dataset — converted cleanly from USD to Indian Rupees (₹ / Lakhs / Crores).
                    </p>
                </div>
                <div class="rate-badge">💱 1 USD = ₹{rate:.2f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_batch, tab_insights, tab_model = st.tabs(
        ["🔮 Predict Salary", "📄 Batch Prediction", "📊 Data Insights", "📈 Model Performance"]
    )

    with tab_predict:
        render_prediction_tab(clean_df, result, selected_model, rate)
    with tab_batch:
        render_batch_tab(result, selected_model, rate)
    with tab_insights:
        render_insights_tab(clean_df, report, rate)
    with tab_model:
        render_model_tab(result, selected_model, rate)


if __name__ == "__main__":
    main()
