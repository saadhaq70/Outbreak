"""
Plotly Visualization Library for IDSP Outbreak Intelligence Dashboard

All charts:
  - Use template="plotly_white" for clean, professional look
  - Use the approved IDSP color palette
  - Are fully interactive (hover, zoom, pan)
  - Return plotly Figure objects (ready for st.plotly_chart())

Functions:
  plot_disease_trend()       — time series per disease
  plot_seasonal_heatmap()    — disease × week intensity heatmap
  plot_forecast()            — forecast with confidence band
  plot_shap_summary()        — feature importance bar chart
  plot_alert_history()       — alert timeline heatmap
  plot_walk_forward_cv()     — cross-validation fold results
  plot_state_comparison()    — state-level comparison bar
  plot_outbreak_distribution() — outbreak count distribution
"""

import logging
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# ─── Color palette ────────────────────────────────────────────────────────────
COLORS: Dict[str, str] = {
    "primary": "#1A73E8",      # Blue — chart lines, primary buttons
    "danger": "#E74C3C",       # Red — emergency alerts
    "warning": "#E67E22",      # Orange — level 2 alerts
    "watch": "#F39C12",        # Yellow — watch level
    "safe": "#2ECC71",         # Green — normal
    "background": "#F0F2F6",   # Light gray-blue
    "surface": "#FFFFFF",      # Card backgrounds
    "text": "#2C3E50",         # Primary text
    "muted": "#7F8C8D",        # Secondary text
    "accent1": "#9B59B6",      # Purple — secondary diseases
    "accent2": "#1ABC9C",      # Teal — additional lines
}

ALERT_COLORS: Dict[int, str] = {
    0: COLORS["safe"],
    1: COLORS["watch"],
    2: COLORS["warning"],
    3: COLORS["danger"],
}

PLOTLY_TEMPLATE: str = "plotly_white"

# A qualitative color sequence for multi-disease charts
DISEASE_COLORS: List[str] = [
    COLORS["primary"], COLORS["danger"], COLORS["safe"],
    COLORS["watch"], COLORS["warning"], COLORS["accent1"],
    COLORS["accent2"], "#E91E63", "#FF5722", "#795548", "#607D8B", "#009688",
]


def _base_layout(
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 450,
) -> Dict[str, Any]:
    """Return a base plotly layout dict with consistent styling."""
    return {
        "title": {
            "text": title,
            "font": {"size": 16, "color": COLORS["text"], "family": "Inter, sans-serif"},
        },
        "xaxis_title": xaxis_title,
        "yaxis_title": yaxis_title,
        "template": PLOTLY_TEMPLATE,
        "height": height,
        "font": {"family": "Inter, sans-serif", "color": COLORS["text"]},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"size": 12}},
        "margin": {"l": 50, "r": 20, "t": 60, "b": 50},
        "plot_bgcolor": COLORS["surface"],
        "paper_bgcolor": COLORS["surface"],
    }


# ─── 1. Disease trend time series ─────────────────────────────────────────────

def plot_disease_trend(
    df: pd.DataFrame,
    disease_name: str,
    state: str = "All India",
) -> go.Figure:
    """
    Plot weekly outbreak count over time for a given disease.

    Args:
        df: Cleaned or feature DataFrame with year, week, disease columns
        disease_name: Disease to filter and plot
        state: State name or "All India" (national level)

    Returns:
        Plotly Figure
    """
    if df is None or df.empty:
        fig = go.Figure()
        fig.update_layout(title="No data available", **_base_layout(""))
        return fig

    # Find disease and count column
    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    count_col = next(
        (c for c in ["outbreak_count", "cases_clean", "total_cases"] if c in df.columns),
        None,
    )

    filtered = df[df[disease_col] == disease_name].copy()
    if filtered.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(f"No data for {disease_name}"))
        return fig

    # Aggregate by year+week
    if count_col:
        agg = filtered.groupby(["year", "week"])[count_col].sum().reset_index()
    else:
        agg = filtered.groupby(["year", "week"]).size().reset_index(name="count")
        count_col = "count"

    # Create a continuous time index
    agg["time_idx"] = agg["year"].astype(str) + "-W" + agg["week"].astype(str).str.zfill(2)
    agg = agg.sort_values(["year", "week"])

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=agg["time_idx"],
        y=agg[count_col],
        mode="lines+markers",
        name=disease_name,
        line={"color": COLORS["primary"], "width": 2},
        marker={"size": 4, "color": COLORS["primary"]},
        hovertemplate="<b>%{x}</b><br>Outbreaks: %{y}<extra></extra>",
    ))

    # Add a rolling mean overlay
    if len(agg) >= 4:
        rolling = agg[count_col].rolling(4, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=agg["time_idx"],
            y=rolling,
            mode="lines",
            name="4-week MA",
            line={"color": COLORS["warning"], "width": 2, "dash": "dash"},
            hovertemplate="4-week MA: %{y:.1f}<extra></extra>",
        ))

    fig.update_layout(
        **_base_layout(
            title=f"Weekly Outbreak Trend: {disease_name} ({state})",
            xaxis_title="Year-Week",
            yaxis_title="Outbreak Count",
            height=400,
        ),
        xaxis={"tickangle": -45, "showgrid": False},
        yaxis={"showgrid": True, "gridcolor": "#ECEFF1"},
    )

    return fig


# ─── 2. Seasonal heatmap ───────────────────────────────────────────────────────

def plot_seasonal_heatmap(
    df: pd.DataFrame,
    top_diseases: int = 10,
) -> go.Figure:
    """
    Plot a disease × week heatmap showing average outbreak intensity by week.

    This reveals seasonal patterns — e.g., Dengue always spikes weeks 35–42.

    Args:
        df: Cleaned or aggregated DataFrame
        top_diseases: Number of top diseases to include

    Returns:
        Plotly Figure
    """
    if df is None or df.empty:
        return go.Figure(layout=_base_layout("No data available"))

    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    count_col = next(
        (c for c in ["outbreak_count", "total_cases"] if c in df.columns),
        None,
    )
    if count_col is None:
        count_col = df.select_dtypes(include=[np.number]).columns[0] if len(df.select_dtypes(include=[np.number]).columns) > 0 else None

    if count_col is None:
        return go.Figure(layout=_base_layout("Insufficient data for heatmap"))

    # Select top diseases by total count
    top_d = (
        df.groupby(disease_col)[count_col]
        .sum()
        .nlargest(top_diseases)
        .index.tolist()
    )
    filtered = df[df[disease_col].isin(top_d)].copy()

    heatmap_data = (
        filtered.groupby([disease_col, "week"])[count_col]
        .mean()
        .unstack(fill_value=0)
    )

    # Ensure all 52 weeks are present
    all_weeks = list(range(1, 53))
    for w in all_weeks:
        if w not in heatmap_data.columns:
            heatmap_data[w] = 0
    heatmap_data = heatmap_data[sorted(heatmap_data.columns)]

    fig = go.Figure(go.Heatmap(
        z=heatmap_data.values,
        x=[f"W{w}" for w in heatmap_data.columns],
        y=heatmap_data.index.tolist(),
        colorscale=[
            [0.0, COLORS["surface"]],
            [0.3, "#AED6F1"],
            [0.6, COLORS["watch"]],
            [0.8, COLORS["warning"]],
            [1.0, COLORS["danger"]],
        ],
        hovertemplate="Disease: %{y}<br>Week: %{x}<br>Avg Outbreaks: %{z:.1f}<extra></extra>",
        colorbar={"title": "Avg Outbreaks"},
    ))

    fig.update_layout(
        **_base_layout(
            title="Seasonal Outbreak Heatmap (Disease × Week)",
            xaxis_title="Week of Year",
            yaxis_title="Disease",
            height=500,
        ),
        xaxis={"tickangle": -45},
    )

    return fig


# ─── 3. Forecast with confidence band ────────────────────────────────────────

def plot_forecast(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    disease: str,
    lower_col: str = "lower",
    upper_col: str = "upper",
    pred_col: str = "predicted",
) -> go.Figure:
    """
    Plot historical actuals plus forward forecast with 90% confidence band.

    Args:
        historical_df: Past outbreak counts (cols: year, week, outbreak_count or similar)
        forecast_df: Forecast rows (cols: week, year, predicted, lower, upper)
        disease: Disease name for title
        lower_col: Column for lower confidence bound
        upper_col: Column for upper confidence bound
        pred_col: Column for point forecast

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # --- Historical ---
    if historical_df is not None and not historical_df.empty:
        count_col = next(
            (c for c in ["outbreak_count", "total_cases"] if c in historical_df.columns), None
        )
        if count_col:
            hist_sorted = historical_df.sort_values(["year", "week"])
            hist_x = hist_sorted["year"].astype(str) + "-W" + hist_sorted["week"].astype(str).str.zfill(2)
            fig.add_trace(go.Scatter(
                x=hist_x,
                y=hist_sorted[count_col],
                mode="lines+markers",
                name="Historical",
                line={"color": COLORS["primary"], "width": 2},
                marker={"size": 4},
                hovertemplate="<b>%{x}</b><br>Outbreaks: %{y}<extra></extra>",
            ))

    # --- Forecast ---
    if forecast_df is not None and not forecast_df.empty and pred_col in forecast_df.columns:
        fc_sorted = forecast_df.sort_values(["year", "week"] if "year" in forecast_df.columns else ["forecast_step"])
        fc_x = (
            fc_sorted["year"].astype(str) + "-W" + fc_sorted["week"].astype(str).str.zfill(2)
            if "year" in fc_sorted.columns
            else [f"Week +{s}" for s in fc_sorted.get("forecast_step", range(len(fc_sorted)))]
        )

        # Confidence band
        if lower_col in fc_sorted.columns and upper_col in fc_sorted.columns:
            fig.add_trace(go.Scatter(
                x=list(fc_x) + list(fc_x)[::-1],
                y=list(fc_sorted[upper_col]) + list(fc_sorted[lower_col])[::-1],
                fill="toself",
                fillcolor="rgba(26,115,232,0.15)",
                line={"color": "rgba(255,255,255,0)"},
                name="90% CI",
                hoverinfo="skip",
            ))

        fig.add_trace(go.Scatter(
            x=fc_x,
            y=fc_sorted[pred_col],
            mode="lines+markers",
            name="Forecast",
            line={"color": COLORS["danger"], "width": 2.5, "dash": "dot"},
            marker={"size": 8, "symbol": "diamond", "color": COLORS["danger"]},
            hovertemplate="<b>%{x}</b><br>Predicted: %{y:.1f}<extra></extra>",
        ))

    fig.update_layout(
        **_base_layout(
            title=f"{'Outbreak Forecast' if not disease else disease + ' — Forecast'}: Next 4 Weeks",
            xaxis_title="Year-Week",
            yaxis_title="Outbreak Count",
            height=430,
        ),
        yaxis={"rangemode": "nonnegative"},
    )
    return fig


# ─── 4. SHAP summary bar chart ────────────────────────────────────────────────

def plot_shap_summary(
    shap_df: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
    top_k: int = 15,
) -> go.Figure:
    """
    Horizontal bar chart of mean absolute SHAP values (global importance).

    Args:
        shap_df: DataFrame with columns: feature_name, mean_abs_shap, description
        feature_names: If shap_df not provided, use these feature names
        top_k: Number of features to show

    Returns:
        Plotly Figure
    """
    if shap_df is None or shap_df.empty:
        return go.Figure(layout=_base_layout("No SHAP data available"))

    # Select relevant columns
    val_col = "mean_abs_shap" if "mean_abs_shap" in shap_df.columns else "importance"
    name_col = "description" if "description" in shap_df.columns else "feature_name"

    plot_df = shap_df.nlargest(top_k, val_col).sort_values(val_col, ascending=True)

    fig = go.Figure(go.Bar(
        x=plot_df[val_col],
        y=plot_df[name_col],
        orientation="h",
        marker={
            "color": [COLORS["primary"]] * len(plot_df),
            "opacity": [max(0.4, min(1.0, v / (plot_df[val_col].max() + 1e-9)))
                       for v in plot_df[val_col]],
        },
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        **_base_layout(
            title="Top Feature Importance (Mean |SHAP| Value)",
            xaxis_title="Mean Absolute SHAP Value",
            yaxis_title="",
            height=max(350, top_k * 28),
        ),
    )
    return fig


# ─── 5. Alert history heatmap ─────────────────────────────────────────────────

def plot_alert_history(
    alert_history_df: pd.DataFrame,
) -> go.Figure:
    """
    Timeline heatmap showing alert levels per disease over time.

    Args:
        alert_history_df: DataFrame with columns: disease, year, week, alert_level

    Returns:
        Plotly Figure
    """
    if alert_history_df is None or alert_history_df.empty:
        return go.Figure(layout=_base_layout("No alert history available"))

    # Pivot: diseases × time
    pivot = (
        alert_history_df
        .groupby(["disease", "year", "week"])["alert_level"]
        .max()
        .reset_index()
    )
    pivot["time_idx"] = pivot["year"].astype(str) + "-W" + pivot["week"].astype(str).str.zfill(2)
    matrix = pivot.pivot(index="disease", columns="time_idx", values="alert_level").fillna(0)

    fig = go.Figure(go.Heatmap(
        z=matrix.values,
        x=matrix.columns.tolist(),
        y=matrix.index.tolist(),
        colorscale=[
            [0.00, COLORS["safe"]],
            [0.33, COLORS["watch"]],
            [0.67, COLORS["warning"]],
            [1.00, COLORS["danger"]],
        ],
        zmin=0,
        zmax=3,
        hovertemplate="Disease: %{y}<br>Week: %{x}<br>Alert Level: %{z}<extra></extra>",
        colorbar={
            "title": "Alert Level",
            "tickvals": [0, 1, 2, 3],
            "ticktext": ["Normal", "Watch", "Warning", "Alert"],
        },
    ))

    fig.update_layout(
        **_base_layout(
            title="Alert History Timeline",
            xaxis_title="Year-Week",
            yaxis_title="Disease",
            height=max(350, len(matrix) * 30 + 100),
        ),
        xaxis={"tickangle": -45},
    )
    return fig


# ─── 6. Walk-forward CV results ───────────────────────────────────────────────

def plot_walk_forward_cv(
    cv_results: List[Dict],
) -> go.Figure:
    """
    Line chart showing MAE and RMSE across walk-forward validation folds.

    Args:
        cv_results: List of dicts from walk_forward_cv() in models.py
                    Each dict: fold, val_year, mae, rmse

    Returns:
        Plotly Figure
    """
    if not cv_results:
        return go.Figure(layout=_base_layout("No CV results available"))

    cv_df = pd.DataFrame(cv_results)
    x_labels = [f"Fold {r['fold']}\n(Val: {r['val_year']})" for r in cv_results]

    fig = make_subplots(rows=1, cols=1)

    fig.add_trace(go.Bar(
        x=x_labels,
        y=cv_df["mae"],
        name="MAE",
        marker_color=COLORS["primary"],
        opacity=0.85,
        hovertemplate="<b>%{x}</b><br>MAE: %{y:.3f}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=x_labels,
        y=cv_df["rmse"],
        name="RMSE",
        mode="lines+markers",
        line={"color": COLORS["warning"], "width": 2},
        marker={"size": 8},
        hovertemplate="<b>%{x}</b><br>RMSE: %{y:.3f}<extra></extra>",
        yaxis="y2",
    ))

    # Add mean MAE reference line
    mean_mae = cv_df["mae"].mean()
    fig.add_hline(
        y=mean_mae,
        line_dash="dot",
        line_color=COLORS["muted"],
        annotation_text=f"Avg MAE: {mean_mae:.3f}",
        annotation_position="top right",
    )

    fig.update_layout(
        **_base_layout(
            title="Walk-Forward Cross-Validation Results",
            xaxis_title="Validation Fold",
            yaxis_title="MAE (bars)",
            height=400,
        ),
        yaxis2={
            "title": "RMSE (line)",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
        },
        barmode="group",
    )
    return fig


# ─── 7. State comparison bar chart ────────────────────────────────────────────

def plot_state_comparison(
    df: pd.DataFrame,
    disease: Optional[str] = None,
    top_n: int = 15,
) -> go.Figure:
    """
    Horizontal bar chart comparing states by total outbreak count.

    Args:
        df: State-level aggregation DataFrame with 'state', and count columns
        disease: Optional disease filter
        top_n: How many states to show

    Returns:
        Plotly Figure
    """
    if df is None or df.empty:
        return go.Figure(layout=_base_layout("No state data available"))

    state_col = "state_normalized" if "state_normalized" in df.columns else "state"
    count_col = next(
        (c for c in ["outbreak_count", "total_cases"] if c in df.columns), None
    )
    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"

    if count_col is None:
        return go.Figure(layout=_base_layout("No numeric column available"))

    filtered = df.copy()
    if disease and disease_col in filtered.columns:
        filtered = filtered[filtered[disease_col] == disease]

    if filtered.empty:
        return go.Figure(layout=_base_layout(f"No data for disease: {disease}"))

    state_totals = (
        filtered.groupby(state_col)[count_col]
        .sum()
        .nlargest(top_n)
        .sort_values(ascending=True)
    )

    # Color gradient based on rank
    n = len(state_totals)
    colors = [
        f"rgba(26,115,232,{0.4 + 0.6 * i / max(1, n - 1)})"
        for i in range(n)
    ]

    fig = go.Figure(go.Bar(
        x=state_totals.values,
        y=state_totals.index.tolist(),
        orientation="h",
        marker={"color": colors},
        hovertemplate="<b>%{y}</b><br>Outbreaks: %{x}<extra></extra>",
    ))

    title = f"Top {top_n} States by Outbreak Count"
    if disease:
        title += f" ({disease})"

    fig.update_layout(
        **_base_layout(
            title=title,
            xaxis_title="Total Outbreak Count",
            yaxis_title="",
            height=max(350, top_n * 28),
        ),
    )
    return fig


# ─── 8. Outbreak distribution histogram ───────────────────────────────────────

def plot_outbreak_distribution(
    df: pd.DataFrame,
    disease: Optional[str] = None,
) -> go.Figure:
    """
    Histogram showing the distribution of weekly outbreak counts.

    Args:
        df: DataFrame with outbreak count column
        disease: Optional disease filter

    Returns:
        Plotly Figure
    """
    if df is None or df.empty:
        return go.Figure(layout=_base_layout("No data available"))

    count_col = next(
        (c for c in ["outbreak_count", "total_cases"] if c in df.columns), None
    )
    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"

    if count_col is None:
        return go.Figure(layout=_base_layout("No numeric column for distribution"))

    filtered = df.copy()
    if disease and disease_col in filtered.columns:
        filtered = filtered[filtered[disease_col] == disease]
        title = f"Weekly Outbreak Distribution: {disease}"
    else:
        title = "Weekly Outbreak Count Distribution"

    if filtered.empty:
        return go.Figure(layout=_base_layout(f"No data for {disease}"))

    values = filtered[count_col].dropna()

    fig = go.Figure(go.Histogram(
        x=values,
        nbinsx=30,
        marker={
            "color": COLORS["primary"],
            "opacity": 0.8,
            "line": {"color": "white", "width": 0.5},
        },
        hovertemplate="Count: %{x}<br>Frequency: %{y}<extra></extra>",
    ))

    # Add mean and 95th percentile lines
    mean_val = float(values.mean())
    p95_val = float(values.quantile(0.95))

    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text=f"Mean: {mean_val:.1f}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=p95_val,
        line_dash="dot",
        line_color=COLORS["danger"],
        annotation_text=f"P95: {p95_val:.1f}",
        annotation_position="top left",
    )

    fig.update_layout(
        **_base_layout(
            title=title,
            xaxis_title="Weekly Outbreak Count",
            yaxis_title="Frequency",
            height=380,
        ),
    )
    return fig


# ─── 9. KPI metric cards (text, used in Dashboard tab) ───────────────────────

def get_kpi_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute key metrics for the Dashboard KPI cards.

    Args:
        df: National-level cleaned or feature DataFrame

    Returns:
        Dict with: total_outbreaks, top_disease, top_state, years_covered, weekly_avg
    """
    if df is None or df.empty:
        return {
            "total_outbreaks": 0,
            "top_disease": "N/A",
            "top_state": "N/A",
            "years_covered": "N/A",
            "weekly_avg": 0,
        }

    disease_col = "disease_normalized" if "disease_normalized" in df.columns else "disease"
    state_col = "state_normalized" if "state_normalized" in df.columns else "state"
    count_col = next((c for c in ["outbreak_count", "cases_clean", "total_cases"] if c in df.columns), None)

    total = int(df[count_col].sum()) if count_col else len(df)
    top_disease = (
        df.groupby(disease_col)[count_col].sum().idxmax()
        if count_col and disease_col in df.columns
        else "N/A"
    )
    top_state = (
        df.groupby(state_col)[count_col].sum().idxmax()
        if count_col and state_col in df.columns and not df[state_col].isna().all()
        else "N/A"
    )

    year_min = int(df["year"].min()) if "year" in df.columns else "N/A"
    year_max = int(df["year"].max()) if "year" in df.columns else "N/A"
    years = f"{year_min}–{year_max}" if year_min != "N/A" else "N/A"

    # Average outbreaks per week
    weeks_count = df.groupby(["year", "week"]).ngroups if "year" in df.columns else 1
    weekly_avg = round(total / max(1, weeks_count), 1)

    return {
        "total_outbreaks": total,
        "top_disease": str(top_disease),
        "top_state": str(top_state),
        "years_covered": years,
        "weekly_avg": weekly_avg,
    }
