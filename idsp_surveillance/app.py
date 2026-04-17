"""
IDSP Outbreak Intelligence — Streamlit Dashboard

Launch: streamlit run app.py

Architecture:
  7 tabs: Dashboard | Disease Trends | Forecast & Risk | Alerts | Regional View | Model Insights | Data & Download
  Two modes:
    Mode A: Data extracted → full interactive dashboard
    Mode B: No data yet  → guided setup instructions (no crash)

All heavy computations are cached with @st.cache_data / @st.cache_resource.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

# ─── Seed for reproducibility ─────────────────────────────────────────────────
np.random.seed(42)

# ─── Page configuration (MUST be first Streamlit call) ────────────────────────
st.set_page_config(
    page_title="IDSP Outbreak Intelligence",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://idsp.mohfw.gov.in",
        "About": "IDSP Outbreak Intelligence Dashboard — Hackathon Project",
    },
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)

# ─── Import src modules (with graceful fallback if not installed) ──────────────
try:
    from src.visualizations import (
        plot_disease_trend,
        plot_seasonal_heatmap,
        plot_forecast,
        plot_shap_summary,
        plot_alert_history,
        plot_walk_forward_cv,
        plot_state_comparison,
        plot_outbreak_distribution,
        get_kpi_metrics,
        COLORS,
    )
    from src.alerts import (
        compute_alert_level,
        generate_alert_message,
        ALERT_COLORS,
        ALERT_EMOJIS,
        ALERT_LEVELS,
    )
    from src.explainability import (
        get_global_feature_importance,
        compute_shap_summary_df,
    )
    from src.models import load_models, predict_next_n_weeks
    SRC_AVAILABLE = True
except ImportError as e:
    SRC_AVAILABLE = False
    _import_error = str(e)

# ─── Constants ────────────────────────────────────────────────────────────────
DATA_PATHS = {
    "clean": os.path.join("data", "cleaned", "idsp_clean.csv"),
    "features": os.path.join("data", "processed", "features.csv"),
    "state_features": os.path.join("data", "processed", "state_features.csv"),
    "raw_extracted": os.path.join("data", "extracted", "raw_extracted.csv"),
    "disease_mapping": os.path.join("data", "cleaned", "disease_mapping.json"),
    "model_metadata": os.path.join("models", "model_metadata.json"),
}

MAX_YEAR: int = 2025

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFF 100%);
        border: 1px solid #E8F0FE;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(26,115,232,0.08);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(26,115,232,0.16);
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A1A2E 0%, #16213E 100%);
    }
    [data-testid="stSidebar"] * {
        color: #E8F0FE !important;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label {
        color: #A8C7FA !important;
        font-weight: 500;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        font-weight: 500;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #E8F0FE;
        color: #1A73E8 !important;
    }

    /* Alert cards */
    .alert-card {
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 12px;
        border-left: 5px solid;
        transition: transform 0.15s ease;
    }
    .alert-card:hover { transform: translateX(4px); }

    /* Section headers */
    .section-header {
        color: #1A73E8;
        font-size: 1.1rem;
        font-weight: 600;
        border-bottom: 2px solid #E8F0FE;
        padding-bottom: 6px;
        margin-bottom: 16px;
    }

    /* Data table styling */
    .dataframe { font-size: 13px; }

    /* Disclaimer box */
    .disclaimer-box {
        background: #FFF8E1;
        border: 1px solid #FFE082;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 12px;
        color: #5D4037;
        margin-top: 16px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data loading (cached) ────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def load_clean_data() -> Optional[pd.DataFrame]:
    """Load and return idsp_clean.csv. Returns None if file doesn't exist."""
    path = DATA_PATHS["clean"]
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        # Enforce year constraint
        if "year" in df.columns:
            df = df[df["year"] <= MAX_YEAR]
        return df
    except Exception as e:
        st.error(f"Failed to load cleaned data: {e}")
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_features() -> Optional[pd.DataFrame]:
    """Load and return features.csv. Returns None if file doesn't exist."""
    path = DATA_PATHS["features"]
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        if "year" in df.columns:
            df = df[df["year"] <= MAX_YEAR]
        return df
    except Exception as e:
        st.error(f"Failed to load features: {e}")
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_state_features() -> Optional[pd.DataFrame]:
    """Load state-level features. Returns None if file doesn't exist."""
    path = DATA_PATHS["state_features"]
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_trained_models() -> Dict[str, Any]:
    """Load trained models from disk. Returns empty dict if not found."""
    if not SRC_AVAILABLE:
        return {}
    try:
        return load_models()
    except Exception:
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def load_model_metadata() -> Optional[Dict]:
    """Load model training metadata from JSON."""
    path = DATA_PATHS["model_metadata"]
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


# ─── Data availability check ─────────────────────────────────────────────────

def check_data_availability() -> Dict[str, bool]:
    """Check which data files are available."""
    return {
        key: os.path.exists(path)
        for key, path in DATA_PATHS.items()
    }


# ─── Mode B: Setup instructions ───────────────────────────────────────────────

def render_setup_mode(available: Dict[str, bool]) -> None:
    """Render guided setup instructions when data is not yet available."""
    st.markdown("""
    <div style="text-align:center; padding: 30px 0 10px 0;">
        <h1 style="font-size:2.8rem; color:#1A73E8;">🦠 IDSP Outbreak Intelligence</h1>
        <p style="font-size:1.1rem; color:#7F8C8D; max-width:650px; margin:0 auto;">
            Disease outbreak prediction system powered by India's Integrated Disease Surveillance Programme (IDSP) data.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Data Source", "IDSP Weekly PDFs", "2012–2025")
    with col_b:
        st.metric("Target Diseases", "20+ categories", "10 modeled")
    with col_c:
        st.metric("Forecast Horizon", "1–4 weeks", "XGBoost + IForest")

    st.markdown("---")
    st.subheader("🚀 Quick Setup Guide")
    st.info(
        "The analysis pipeline hasn't been run yet. Follow the steps below to set up this dashboard."
    )

    steps = [
        ("Step 1: Download PDFs", "📥",
         "`python -m src.scraper`\n\nDownloads ~730 weekly PDFs from IDSP website (2012–2025). This may take several hours depending on your connection."),
        ("Step 2: Extract Tables", "📄",
         "`python -m src.extractor`\n\nUses pdfplumber to extract outbreak tables from all downloaded PDFs into `data/extracted/raw_extracted.csv`."),
        ("Step 3: Clean Data", "🧹",
         "`python -m src.cleaner`\n\nNormalizes disease names (246+ → 20 categories), cleans dates and case counts. Outputs `data/cleaned/idsp_clean.csv`."),
        ("Step 4: Build Features", "⚙️",
         "`python -m src.features`\n\nEngineers lag, rolling, trend and baseline features. Outputs `data/processed/features.csv`."),
        ("Step 5: Train Models", "🤖",
         "`python -m src.models`\n\nTrains XGBoost forecaster + Isolation Forest. Saves models to `models/`. This may take a few minutes."),
    ]

    for title, icon, desc in steps:
        with st.expander(f"{icon} {title}"):
            st.markdown(desc)

    # Show which files are already available
    st.markdown("---")
    st.subheader("📊 Current Data Status")
    status_cols = st.columns(len(available))
    file_labels = {
        "clean": "Cleaned CSV",
        "features": "Features CSV",
        "state_features": "State Features",
        "raw_extracted": "Raw Extracted",
        "disease_mapping": "Disease Mapping",
        "model_metadata": "Model Metadata",
    }
    for (key, exists), col in zip(available.items(), status_cols):
        with col:
            label = file_labels.get(key, key)
            if exists:
                st.success(f"✅ {label}")
            else:
                st.error(f"❌ {label}")

    st.markdown("""<div class="disclaimer-box">
        <strong>Scientific Disclaimer:</strong> This system uses IDSP-reported outbreak data only (2012–2025).
        Predictions reflect <em>reported outbreak events</em>, not total disease incidence.
        This is a decision support tool — not a clinical prediction system.
    </div>""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar(clean_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Render the sidebar with global filters.

    Returns:
        Dict with selected_disease, selected_state, year_range
    """
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 10px 0 20px 0;">
            <div style="font-size:2.5rem;">🦠</div>
            <div style="font-size:1.2rem; font-weight:700; color:#A8C7FA;">IDSP Outbreak</div>
            <div style="font-size:0.85rem; color:#8AB4F8;">Intelligence System</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔍 Global Filters")

        # Disease selector
        if clean_df is not None:
            disease_col = "disease_normalized" if "disease_normalized" in clean_df.columns else "disease"
            diseases = sorted(clean_df[disease_col].dropna().unique().tolist()) if disease_col in clean_df.columns else []
        else:
            diseases = []

        diseases_options = ["All Diseases"] + diseases
        selected_disease = st.selectbox(
            "Disease",
            options=diseases_options,
            index=0,
            key="sidebar_disease",
        )
        selected_disease = None if selected_disease == "All Diseases" else selected_disease

        # State selector
        if clean_df is not None:
            state_col = "state_normalized" if "state_normalized" in clean_df.columns else "state"
            states = sorted(clean_df[state_col].dropna().unique().tolist()) if state_col in clean_df.columns else []
        else:
            states = []

        states_options = ["All India"] + states
        selected_state = st.selectbox(
            "State / UT",
            options=states_options,
            index=0,
            key="sidebar_state",
        )
        selected_state = None if selected_state == "All India" else selected_state

        # Year range slider
        year_range = st.slider(
            "Year Range",
            min_value=2012,
            max_value=MAX_YEAR,
            value=(2012, MAX_YEAR),
            step=1,
            key="sidebar_year",
        )

        # Data freshness
        st.markdown("---")
        clean_exists = os.path.exists(DATA_PATHS["clean"])
        if clean_exists:
            mtime = os.path.getmtime(DATA_PATHS["clean"])
            import datetime
            mtime_str = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
            st.markdown(f"<div style='font-size:11px;color:#8AB4F8;'>📅 Data last updated<br/>{mtime_str}</div>", unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
        <div style="margin-top:20px; padding:10px; background:rgba(255,255,255,0.05); border-radius:8px; font-size:11px; color:#9AA0A6;">
        ⚠️ <strong>Disclaimer:</strong> Predictions are for decision support only.
        Based on IDSP reported outbreaks 2012–2025. Not a clinical tool.
        </div>
        """, unsafe_allow_html=True)

    return {
        "disease": selected_disease,
        "state": selected_state,
        "year_range": year_range,
    }


# ─── Tab 1: Dashboard ─────────────────────────────────────────────────────────

def render_dashboard_tab(clean_df: pd.DataFrame, features_df: Optional[pd.DataFrame], filters: Dict) -> None:
    """Render the main dashboard overview tab."""
    disease_col = "disease_normalized" if "disease_normalized" in clean_df.columns else "disease"
    state_col = "state_normalized" if "state_normalized" in clean_df.columns else "state"
    count_col = next((c for c in ["cases_clean", "total_cases", "outbreak_count"] if c in clean_df.columns), None)

    # Apply year filter
    yr_min, yr_max = filters["year_range"]
    df = clean_df[(clean_df["year"] >= yr_min) & (clean_df["year"] <= yr_max)].copy()

    # ── Row 1: KPI cards ──────────────────────────────────────────────────────
    kpi = get_kpi_metrics(df) if SRC_AVAILABLE else {}
    c1, c2, c3, c4 = st.columns(4)

    total_outbreaks = int(df[count_col].sum()) if count_col else len(df)
    with c1:
        st.metric("📊 Total Outbreaks (Filtered)", f"{total_outbreaks:,}", help="Sum of all outbreak events in selected range")
    with c2:
        if disease_col in df.columns:
            top_d = df.groupby(disease_col)[count_col].sum().idxmax() if count_col else df[disease_col].value_counts().idxmax()
        else:
            top_d = "N/A"
        st.metric("🦠 Top Disease", str(top_d), help="Disease with most outbreaks in selected range")
    with c3:
        if state_col in df.columns and not df[state_col].isna().all():
            top_s = df.groupby(state_col)[count_col].sum().idxmax() if count_col else df[state_col].value_counts().idxmax()
        else:
            top_s = "N/A"
        st.metric("📍 Most Affected State", str(top_s), help="State with most outbreaks in selected range")
    with c4:
        n_states = df[state_col].nunique() if state_col in df.columns else 0
        st.metric("🌏 States Reporting", str(n_states), help="Unique states/UTs with outbreaks in selected range")

    st.markdown("---")

    # ── Row 2: National outbreak trend ────────────────────────────────────────
    st.markdown('<div class="section-header">📈 National Weekly Outbreak Trend</div>', unsafe_allow_html=True)

    if features_df is not None:
        feat_filtered = features_df[(features_df["year"] >= yr_min) & (features_df["year"] <= yr_max)].copy()
        disease_filter = filters.get("disease")
        if disease_filter and "disease" in feat_filtered.columns:
            feat_filtered = feat_filtered[feat_filtered["disease"] == disease_filter]

        if not feat_filtered.empty:
            fig_trend = plot_disease_trend(
                feat_filtered,
                disease_name=disease_filter or (feat_filtered["disease"].value_counts().idxmax() if "disease" in feat_filtered.columns else "Unknown"),
                state=filters.get("state") or "All India",
            )
            st.plotly_chart(fig_trend, use_container_width=True)
    else:
        # Fallback: use clean_df directly
        if disease_col in df.columns and count_col:
            weekly = df.groupby(["year", "week"])[count_col].sum().reset_index()
            weekly["time_idx"] = weekly["year"].astype(str) + "-W" + weekly["week"].astype(str).str.zfill(2)
            weekly = weekly.sort_values(["year", "week"])
            import plotly.express as px
            fig_fallback = px.area(
                weekly, x="time_idx", y=count_col,
                title="National Weekly Outbreak Trend",
                template="plotly_white",
                color_discrete_sequence=["#1A73E8"],
            )
            fig_fallback.update_layout(xaxis_title="Year-Week", yaxis_title="Outbreak Count", height=380)
            st.plotly_chart(fig_fallback, use_container_width=True)

    # ── Row 3: Top diseases + Top states ─────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-header">🦠 Top 5 Diseases</div>', unsafe_allow_html=True)
        if disease_col in df.columns and count_col:
            top5_d = df.groupby(disease_col)[count_col].sum().nlargest(5).reset_index()
            import plotly.express as px
            fig_d = px.bar(
                top5_d, y=disease_col, x=count_col, orientation="h",
                template="plotly_white",
                color_discrete_sequence=["#1A73E8"],
                labels={disease_col: "Disease", count_col: "Outbreaks"},
            )
            fig_d.update_layout(height=300, margin={"l": 10, "r": 10, "t": 10, "b": 10}, yaxis_title="", showlegend=False)
            st.plotly_chart(fig_d, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">📍 Top 5 States</div>', unsafe_allow_html=True)
        if state_col in df.columns and count_col and not df[state_col].isna().all():
            top5_s = df.groupby(state_col)[count_col].sum().nlargest(5).reset_index()
            fig_s = px.bar(
                top5_s, y=state_col, x=count_col, orientation="h",
                template="plotly_white",
                color_discrete_sequence=["#2ECC71"],
                labels={state_col: "State", count_col: "Outbreaks"},
            )
            fig_s.update_layout(height=300, margin={"l": 10, "r": 10, "t": 10, "b": 10}, yaxis_title="", showlegend=False)
            st.plotly_chart(fig_s, use_container_width=True)

    # ── Row 4: Seasonal heatmap ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">🌡️ Seasonal Outbreak Heatmap</div>', unsafe_allow_html=True)
    if SRC_AVAILABLE:
        fig_heat = plot_seasonal_heatmap(df, top_diseases=10)
        st.plotly_chart(fig_heat, use_container_width=True)


# ─── Tab 2: Disease Trends ────────────────────────────────────────────────────

def render_disease_trends_tab(clean_df: pd.DataFrame, features_df: Optional[pd.DataFrame], filters: Dict) -> None:
    """Deep-dive per-disease analysis tab."""
    disease_col = "disease_normalized" if "disease_normalized" in clean_df.columns else "disease"
    state_col = "state_normalized" if "state_normalized" in clean_df.columns else "state"

    diseases = sorted(clean_df[disease_col].dropna().unique().tolist()) if disease_col in clean_df.columns else []
    selected = st.selectbox(
        "Select Disease for Deep-Dive",
        options=diseases if diseases else ["No diseases found"],
        key="trends_disease",
    )

    yr_min, yr_max = filters["year_range"]
    df = clean_df[(clean_df["year"] >= yr_min) & (clean_df["year"] <= yr_max)].copy()

    if selected and selected != "No diseases found":
        disease_df = df[df[disease_col] == selected].copy()

        col1, col2, col3 = st.columns(3)
        count_col = next((c for c in ["cases_clean", "total_cases"] if c in disease_df.columns), None)
        with col1:
            total = int(disease_df[count_col].sum()) if count_col else len(disease_df)
            st.metric(f"Total Outbreaks ({selected})", f"{total:,}")
        with col2:
            n_states = disease_df[state_col].nunique() if state_col in disease_df.columns else "N/A"
            st.metric("States Affected", str(n_states))
        with col3:
            if count_col:
                peak_idx = disease_df.groupby(["year", "week"])[count_col].sum().idxmax()
                st.metric("Peak Week", f"{peak_idx[0]} W{peak_idx[1]}")

        # Time series
        st.markdown("---")
        src = features_df if features_df is not None else disease_df
        if "outbreak_count" not in src.columns:
            src = disease_df
        if SRC_AVAILABLE:
            fig1 = plot_disease_trend(src, disease_name=selected, state=filters.get("state") or "All India")
            st.plotly_chart(fig1, use_container_width=True)

        # Year comparison
        st.markdown("---")
        st.markdown(f'<div class="section-header">📆 Year-over-Year Comparison ({selected})</div>', unsafe_allow_html=True)

        if "week" in disease_df.columns and count_col:
            import plotly.express as px
            yearly_weekly = disease_df.groupby(["year", "week"])[count_col].sum().reset_index()
            fig_yr = px.line(
                yearly_weekly,
                x="week", y=count_col, color="year",
                title=f"{selected}: Year-by-Year Weekly Comparison",
                template="plotly_white",
                labels={"week": "Week of Year", count_col: "Outbreak Count", "year": "Year"},
            )
            fig_yr.update_layout(height=400)
            st.plotly_chart(fig_yr, use_container_width=True)

        # Seasonal heatmap for this disease
        if SRC_AVAILABLE:
            fig_heat = plot_outbreak_distribution(disease_df if "outbreak_count" not in disease_df.columns else src, disease=selected)
            st.plotly_chart(fig_heat, use_container_width=True)


# ─── Tab 3: Forecast & Risk ───────────────────────────────────────────────────

def render_forecast_tab(features_df: Optional[pd.DataFrame], models: Dict, filters: Dict) -> None:
    """Forward-looking forecast and risk assessment tab."""
    st.markdown("### 🔮 4-Week Outbreak Forecast")

    if features_df is None or not SRC_AVAILABLE:
        st.info("Feature data or ML models not yet available. Run the training pipeline first.")
        st.code("python -m src.features\npython -m src.models")
        return

    diseases = sorted(features_df["disease"].dropna().unique().tolist()) if "disease" in features_df.columns else []
    if not diseases:
        st.warning("No disease data found in features.")
        return

    selected_disease = st.selectbox("Disease to Forecast", diseases, key="forecast_disease")
    horizon = st.slider("Forecast Horizon (weeks)", min_value=1, max_value=4, value=4, key="forecast_horizon")

    if not models.get("xgb"):
        st.warning("XGBoost model not loaded. Please run `python -m src.models` first.")
        return

    with st.spinner("Generating forecast..."):
        try:
            forecast_df = predict_next_n_weeks(features_df, selected_disease, horizon, models)
        except Exception as exc:
            st.error(f"Forecast failed: {exc}")
            return

    if forecast_df is None or forecast_df.empty:
        st.warning("Could not generate forecast for this disease.")
        return

    # Historical data for this disease
    hist_df = features_df[features_df["disease"] == selected_disease].copy() if "disease" in features_df.columns else pd.DataFrame()

    fig = plot_forecast(hist_df, forecast_df, selected_disease)
    st.plotly_chart(fig, use_container_width=True)

    # Forecast table
    st.markdown("---")
    st.markdown("**Forecast Details**")
    display_df = forecast_df[["forecast_step", "year", "week", "predicted", "lower", "upper"]].copy()
    display_df.columns = ["Step", "Year", "Week", "Predicted Outbreaks", "Lower Bound (5%)", "Upper Bound (95%)"]
    st.dataframe(display_df, use_container_width=True)

    # Risk gauge
    st.markdown("---")
    st.markdown("**Risk Assessment (Latest Prediction)**")
    latest_pred = forecast_df.iloc[0]
    hist_rows = hist_df[(hist_df["week"] == int(latest_pred.get("week", 1)))] if not hist_df.empty and "week" in hist_df.columns else pd.DataFrame()
    hist_mean = float(hist_rows["outbreak_count"].mean()) if not hist_rows.empty and "outbreak_count" in hist_rows.columns else 0.0

    level, reason, confidence = compute_alert_level(
        predicted_count=float(latest_pred.get("predicted", 0)),
        historical_mean=hist_mean,
        anomaly_score=0.4,  # Default without real anomaly score
        trend_slope=0.0,
        hist_std=max(1.0, hist_mean * 0.3),
        consecutive_rising_weeks=0,
    )

    level_labels = ALERT_LEVELS if SRC_AVAILABLE else {0: "NORMAL", 1: "WATCH", 2: "WARNING", 3: "ALERT"}
    level_colors = ALERT_COLORS if SRC_AVAILABLE else {0: "#2ECC71", 1: "#F39C12", 2: "#E67E22", 3: "#E74C3C"}
    level_emojis = ALERT_EMOJIS if SRC_AVAILABLE else {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}

    st.markdown(
        f"""<div class="alert-card" style="border-left-color:{level_colors.get(level,'#ccc')}; background:{level_colors.get(level,'#ccc')}22;">
        <strong>{level_emojis.get(level,'')} {level_labels.get(level,'UNKNOWN')} — Level {level}</strong><br/>
        <small>{reason}</small><br/>
        <small>Confidence: {confidence*100:.0f}%</small>
        </div>""",
        unsafe_allow_html=True,
    )


# ─── Tab 4: Alert Center ─────────────────────────────────────────────────────

def render_alerts_tab(features_df: Optional[pd.DataFrame], models: Dict, filters: Dict) -> None:
    """Active alerts and historical alert analysis tab."""
    st.markdown("### 🚨 Outbreak Alert Center")

    if features_df is None:
        st.info("Feature data not yet available. Run the pipeline first.")
        return

    if not SRC_AVAILABLE:
        st.warning("Alert module unavailable. Check src/ imports.")
        return

    diseases = sorted(features_df["disease"].dropna().unique().tolist()) if "disease" in features_df.columns else []
    if not diseases:
        st.warning("No disease data in features.")
        return

    # Get most recent week
    latest = features_df.nlargest(1, ["year", "week"]) if "year" in features_df.columns else features_df.tail(1)
    current_year = int(latest["year"].iloc[0]) if "year" in latest.columns else MAX_YEAR
    current_week = int(latest["week"].iloc[0]) if "week" in latest.columns else 52

    st.info(f"📅 Showing alerts for most recent data: **Year {current_year}, Week {current_week}**")

    # Generate alerts for top diseases
    alert_display_count = st.slider("Show top N diseases", min_value=5, max_value=len(diseases), value=min(15, len(diseases)), key="alert_n")

    alerts = []
    for disease in diseases[:alert_display_count]:
        disease_df = features_df[features_df["disease"] == disease].copy() if "disease" in features_df.columns else pd.DataFrame()
        if disease_df.empty:
            continue

        latest_row = disease_df.sort_values(["year", "week"]).iloc[-1]
        lag1 = float(latest_row.get("outbreak_count_lag_1", 0) or 0)
        hist_mean = float(latest_row.get("hist_mean_same_week", 0) or 0)
        hist_std = float(latest_row.get("hist_std_same_week", 1) or 1)
        trend_slope = float(latest_row.get("trend_slope_4", 0) or 0)
        cons_rising = int(latest_row.get("consecutive_rising_weeks", 0) or 0)
        anomaly_score = float(latest_row.get("anomaly_score", 0.3) or 0.3)

        level, reason, confidence = compute_alert_level(
            predicted_count=lag1,
            historical_mean=hist_mean,
            anomaly_score=anomaly_score,
            trend_slope=trend_slope,
            hist_std=hist_std,
            consecutive_rising_weeks=cons_rising,
        )

        alerts.append({
            "disease": disease,
            "level": level,
            "label": ALERT_LEVELS[level],
            "color": ALERT_COLORS[level],
            "emoji": ALERT_EMOJIS[level],
            "reason": reason,
            "confidence": confidence,
            "lag1": lag1,
            "hist_mean": hist_mean,
        })

    alerts.sort(key=lambda x: -x["level"])

    # Filter by level
    min_level = st.selectbox("Show alerts at or above level:", ["All", "WATCH (1+)", "WARNING (2+)", "ALERT (3)"], key="alert_filter")
    min_level_map = {"All": 0, "WATCH (1+)": 1, "WARNING (2+)": 2, "ALERT (3)": 3}
    min_lvl = min_level_map.get(min_level, 0)
    filtered_alerts = [a for a in alerts if a["level"] >= min_lvl]

    if not filtered_alerts:
        st.success("✅ No alerts above the selected threshold for the current period.")
    else:
        for alert in filtered_alerts:
            bg = alert["color"] + "22"
            st.markdown(
                f"""<div class="alert-card" style="border-left-color:{alert['color']}; background:{bg};">
                <strong>{alert['emoji']} {alert['disease']} — {alert['label']}</strong>
                &nbsp;&nbsp;<small style="color:{COLORS['muted']};">Confidence: {alert['confidence']*100:.0f}%</small><br/>
                <small>Last week: {alert['lag1']:.0f} outbreaks | Historical mean: {alert['hist_mean']:.1f}</small><br/>
                <em style="font-size:12px;">{alert['reason']}</em>
                </div>""",
                unsafe_allow_html=True,
            )

    # Alert history chart (if we have historical data)
    st.markdown("---")
    st.markdown('<div class="section-header">📅 Alert History Timeline</div>', unsafe_allow_html=True)

    if "z_score_vs_hist" in features_df.columns:
        # Synthetic alert_level from z_score for history visualization
        def _quick_level(row):
            z = row.get("z_score_vs_hist", 0) or 0
            if z > 2.0: return 3
            if z > 1.5: return 2
            if z > 1.0: return 1
            return 0

        hist_df = features_df[["disease", "year", "week", "z_score_vs_hist"]].copy().dropna()
        hist_df["alert_level"] = hist_df.apply(_quick_level, axis=1)
        hist_df = hist_df[hist_df["alert_level"] > 0]

        if not hist_df.empty:
            fig_hist = plot_alert_history(hist_df)
            st.plotly_chart(fig_hist, use_container_width=True)


# ─── Tab 5: Regional View ─────────────────────────────────────────────────────

def render_regional_tab(clean_df: pd.DataFrame, state_df: Optional[pd.DataFrame], filters: Dict) -> None:
    """State-level comparison and drill-down tab."""
    disease_col = "disease_normalized" if "disease_normalized" in clean_df.columns else "disease"
    state_col = "state_normalized" if "state_normalized" in clean_df.columns else "state"
    count_col = next((c for c in ["cases_clean", "total_cases", "outbreak_count"] if c in clean_df.columns), None)

    yr_min, yr_max = filters["year_range"]
    df = clean_df[(clean_df["year"] >= yr_min) & (clean_df["year"] <= yr_max)].copy()

    diseases = sorted(df[disease_col].dropna().unique().tolist()) if disease_col in df.columns else []
    selected_d = st.selectbox("Disease Filter (Regional)", ["All Diseases"] + diseases, key="regional_disease")
    sel_d = None if selected_d == "All Diseases" else selected_d

    st.markdown("---")

    if SRC_AVAILABLE:
        fig_state = plot_state_comparison(df, disease=sel_d, top_n=20)
        st.plotly_chart(fig_state, use_container_width=True)

    # District-level table
    st.markdown("---")
    st.markdown('<div class="section-header">🏘️ District-Level Data</div>', unsafe_allow_html=True)

    district_col = "district" if "district" in df.columns else None
    if district_col and count_col:
        group_cols = [c for c in [state_col, district_col, disease_col] if c in df.columns]
        if group_cols:
            district_df = (
                df.groupby(group_cols)[count_col]
                .sum()
                .reset_index()
                .sort_values(count_col, ascending=False)
            )
            if sel_d and disease_col in district_df.columns:
                district_df = district_df[district_df[disease_col] == sel_d]
            st.dataframe(district_df.head(50), use_container_width=True)


# ─── Tab 6: Model Insights ────────────────────────────────────────────────────

def render_model_insights_tab(features_df: Optional[pd.DataFrame], models: Dict, metadata: Optional[Dict]) -> None:
    """SHAP explainability and model performance tab."""
    st.markdown("### 🧠 Model Insights & Explainability")

    if not SRC_AVAILABLE:
        st.warning("Explainability module unavailable.")
        return

    # Model performance summary
    if metadata:
        st.markdown('<div class="section-header">📊 Model Performance Summary</div>', unsafe_allow_html=True)
        test_metrics = metadata.get("test_metrics", {})
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Test MAE", f"{test_metrics.get('mae', 'N/A'):.3f}" if isinstance(test_metrics.get('mae'), (int, float)) else "N/A")
        with c2:
            st.metric("Test RMSE", f"{test_metrics.get('rmse', 'N/A'):.3f}" if isinstance(test_metrics.get('rmse'), (int, float)) else "N/A")
        with c3:
            mean_cv_mae = metadata.get("mean_cv_mae")
            st.metric("Mean CV MAE", f"{mean_cv_mae:.3f}" if isinstance(mean_cv_mae, (int, float)) else "N/A")

        # Walk-forward CV chart
        cv_results = metadata.get("walk_forward_cv", [])
        if cv_results:
            st.markdown("---")
            st.markdown('<div class="section-header">📈 Walk-Forward Cross-Validation</div>', unsafe_allow_html=True)
            fig_cv = plot_walk_forward_cv(cv_results)
            st.plotly_chart(fig_cv, use_container_width=True)

    # Feature importance
    if models.get("xgb") and features_df is not None:
        st.markdown("---")
        st.markdown('<div class="section-header">🔑 Feature Importance</div>', unsafe_allow_html=True)

        feat_cols = [c for c in features_df.columns if c not in ["disease", "year", "week", "outbreak_count", "total_cases", "total_deaths"]]
        try:
            importance_df = get_global_feature_importance(models["xgb"], feat_cols)
            if not importance_df.empty:
                fig_imp = plot_shap_summary(importance_df)
                st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not compute feature importance: {exc}")

        # SHAP summary (if shap installed)
        st.markdown("---")
        st.markdown('<div class="section-header">🔬 SHAP Summary (Mean |SHAP| per Feature)</div>', unsafe_allow_html=True)
        try:
            sample_X = features_df[feat_cols].fillna(0).sample(min(500, len(features_df)), random_state=42)
            shap_df = compute_shap_summary_df(models["xgb"], sample_X, feat_cols)
            if not shap_df.empty:
                fig_shap = plot_shap_summary(shap_df)
                st.plotly_chart(fig_shap, use_container_width=True)
        except Exception as exc:
            st.info(f"SHAP values unavailable: {exc}")

    # Isolation Forest info
    if metadata and "isolation_forest" in metadata:
        st.markdown("---")
        st.markdown('<div class="section-header">🌲 Isolation Forest Performance</div>', unsafe_allow_html=True)
        iforest_meta = metadata["isolation_forest"]
        ci, c2, c3 = st.columns(3)
        with ci:
            st.metric("Test Precision", f"{iforest_meta.get('test_precision', 'N/A'):.3f}" if isinstance(iforest_meta.get('test_precision'), float) else "N/A")
        with c2:
            st.metric("Test Recall", f"{iforest_meta.get('test_recall', 'N/A'):.3f}" if isinstance(iforest_meta.get('test_recall'), float) else "N/A")
        with c3:
            st.metric("Test F1", f"{iforest_meta.get('test_f1', 'N/A'):.3f}" if isinstance(iforest_meta.get('test_f1'), float) else "N/A")


# ─── Tab 7: Data & Download ───────────────────────────────────────────────────

def render_data_tab(clean_df: pd.DataFrame, filters: Dict) -> None:
    """Searchable data browser and CSV download tab."""
    yr_min, yr_max = filters["year_range"]
    df = clean_df[(clean_df["year"] >= yr_min) & (clean_df["year"] <= yr_max)].copy()

    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    state_col = "state_normalized" if "state_normalized" in df.columns else "state"

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        diseases = ["All"] + sorted(df[disease_col].dropna().unique().tolist()) if disease_col in df.columns else ["All"]
        sel_d = st.selectbox("Filter by Disease", diseases, key="data_disease")
    with col2:
        states = ["All"] + sorted(df[state_col].dropna().unique().tolist()) if state_col in df.columns and not df[state_col].isna().all() else ["All"]
        sel_s = st.selectbox("Filter by State", states, key="data_state")
    with col3:
        search = st.text_input("🔍 Search in data", "", key="data_search")

    # Apply filters
    if sel_d != "All" and disease_col in df.columns:
        df = df[df[disease_col] == sel_d]
    if sel_s != "All" and state_col in df.columns:
        df = df[df[state_col] == sel_s]
    if search:
        mask = df.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)
        df = df[mask]

    st.markdown(f"**{len(df):,} records** matching filters")

    # Display table (all columns, but prioritize key ones)
    priority_cols = [c for c in ["year", "week", disease_col, state_col, "district", "cases_clean", "deaths_clean", "status"] if c in df.columns]
    other_cols = [c for c in df.columns if c not in priority_cols]
    display_df = df[priority_cols + other_cols].head(1000)

    st.dataframe(display_df, use_container_width=True, height=400)

    # CSV download
    st.markdown("---")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Filtered Data (CSV)",
            data=csv_data,
            file_name=f"idsp_filtered_{yr_min}_{yr_max}.csv",
            mime="text/csv",
            key="download_filtered",
        )
    with col_dl2:
        all_csv = clean_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download All Cleaned Data (CSV)",
            data=all_csv,
            file_name="idsp_clean_all.csv",
            mime="text/csv",
            key="download_all",
        )

    # Summary statistics
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Dataset Summary Statistics</div>', unsafe_allow_html=True)
    count_col = next((c for c in ["cases_clean", "total_cases", "outbreak_count"] if c in df.columns), None)
    if count_col:
        st.dataframe(df[[count_col]].describe().T, use_container_width=True)

    # Methodology
    with st.expander("📖 Methodology & Data Source"):
        st.markdown("""
        **Data Source:** India's Integrated Disease Surveillance Programme (IDSP)
        [idsp.mohfw.gov.in](https://idsp.mohfw.gov.in)

        **Coverage:** Weekly PDF reports from 2012–2025 (~730 reports, 14 years)

        **What this system predicts:**
        - Weekly IDSP-reported outbreak events per disease (national level)
        - It predicts *reported* outbreak clusters, NOT total case counts

        **What it cannot predict:**
        - Exact case counts at district level (too sparse)
        - Novel disease emergence (no historical pattern)
        - Weather-driven causality (no weather data used)

        **Models:**
        - **XGBoost** (primary forecaster): Lag + rolling + trend + baseline features
        - **Isolation Forest** (anomaly detector): Independent confirmation
        - **Consensus alerting**: Both models must agree for WARNING/ALERT levels

        **Validation:** 5-fold walk-forward expanding-window cross-validation
        Train: 2012–2022 | Validation: 2023 | Test: 2024–2025
        """)


# ─── Main application ─────────────────────────────────────────────────────────

def main() -> None:
    """Main Streamlit application entrypoint."""
    # Check data availability
    available = check_data_availability()
    data_ready = available.get("clean", False)

    # Check module availability
    if not SRC_AVAILABLE:
        st.error(
            f"Failed to import src modules: `{_import_error}`. "
            "Please ensure you are running from the `idsp_surveillance/` directory "
            "and all dependencies are installed: `pip install -r requirements.txt`"
        )
        st.stop()

    # ── Mode B: No data yet ───────────────────────────────────────────────────
    if not data_ready:
        render_setup_mode(available)
        return

    # ── Mode A: Data available ────────────────────────────────────────────────
    with st.spinner("Loading data..."):
        clean_df = load_clean_data()
        features_df = load_features()
        state_df = load_state_features()
        models = load_trained_models()
        metadata = load_model_metadata()

    if clean_df is None or clean_df.empty:
        st.error("Cleaned data file exists but is empty or unreadable. Please re-run the cleaning pipeline.")
        render_setup_mode(available)
        return

    # ── Sidebar ───────────────────────────────────────────────────────────────
    filters = render_sidebar(clean_df)

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="padding: 10px 0 4px 0;">
        <h1 style="font-size:1.9rem; color:#1A73E8; margin:0;">
            🦠 IDSP Outbreak Intelligence
        </h1>
        <p style="color:#7F8C8D; margin:4px 0 0 0; font-size:0.95rem;">
            Pattern recognition &amp; early warning for India's disease surveillance programme
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── 7 Main tabs ───────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏠 Dashboard",
        "📈 Disease Trends",
        "🔮 Forecast & Risk",
        "🚨 Alerts",
        "🗺️ Regional View",
        "🧠 Model Insights",
        "📋 Data & Download",
    ])

    with tab1:
        render_dashboard_tab(clean_df, features_df, filters)

    with tab2:
        render_disease_trends_tab(clean_df, features_df, filters)

    with tab3:
        render_forecast_tab(features_df, models, filters)

    with tab4:
        render_alerts_tab(features_df, models, filters)

    with tab5:
        render_regional_tab(clean_df, state_df, filters)

    with tab6:
        render_model_insights_tab(features_df, models, metadata)

    with tab7:
        render_data_tab(clean_df, filters)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
