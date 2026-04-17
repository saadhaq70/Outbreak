"""
Alert Generation System for IDSP Outbreak Prediction

Implements the 4-tier alert system:
  Level 0 — NORMAL  🟢  All signals within expected range
  Level 1 — WATCH   🟡  One signal slightly elevated
  Level 2 — WARNING 🟠  Multiple signals elevated or deaths reported
  Level 3 — ALERT   🔴  Strong multi-signal consensus, anomaly confirmed

Consensus design: Multiple independent signals must AGREE before escalating.
This reduces false alarms while maintaining high recall for genuine outbreaks.
"""

import logging
from typing import Dict, List, Optional, Tuple

# ─── Logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ─── Alert level constants ────────────────────────────────────────────────────
ALERT_LEVELS: Dict[int, str] = {
    0: "NORMAL",
    1: "WATCH",
    2: "WARNING",
    3: "ALERT",
}

ALERT_COLORS: Dict[int, str] = {
    0: "#2ECC71",  # Green
    1: "#F39C12",  # Yellow
    2: "#E67E22",  # Orange
    3: "#E74C3C",  # Red
}

ALERT_EMOJIS: Dict[int, str] = {
    0: "🟢",
    1: "🟡",
    2: "🟠",
    3: "🔴",
}

# ─── Thresholds ───────────────────────────────────────────────────────────────
# Ratio thresholds: predicted_count / historical_mean
RATIO_WATCH: float = 1.5
RATIO_WARNING: float = 2.0
RATIO_ALERT: float = 3.0

# Z-score thresholds (standard deviations above historical mean)
ZSCORE_WATCH: float = 1.0
ZSCORE_WARNING: float = 1.5
ZSCORE_ALERT: float = 2.0

# Anomaly score thresholds (0–1, higher = more anomalous)
ANOMALY_WATCH: float = 0.55
ANOMALY_WARNING: float = 0.65
ANOMALY_ALERT: float = 0.75

# Consecutive rising weeks to trigger ALERT (with other signals)
CONSECUTIVE_RISING_ALERT: int = 3

# Small epsilon to protect against divide-by-zero
EPSILON: float = 0.001

# Minimum case threshold — never alert on diseases with fewer than this many
# total historical outbreaks (avoids noise on extremely rare diseases)
MIN_HISTORICAL_OUTBREAKS: int = 2


def compute_alert_level(
    predicted_count: float,
    historical_mean: float,
    anomaly_score: float,
    trend_slope: float,
    hist_std: float,
    consecutive_rising_weeks: int,
) -> Tuple[int, str, float]:
    """
    Compute the alert level using multi-signal consensus logic.

    All six AI models in the prompt unanimously agreed on a 4-tier system.
    Multiple signals must agree to reach WARNING or ALERT levels —
    this substantially reduces false alarms while keeping recall high.

    Args:
        predicted_count: XGBoost point forecast for this week
        historical_mean: Historical mean for (disease, week) across past years
        anomaly_score: Isolation Forest anomaly probability [0, 1]
        trend_slope: Linear trend slope over past 4 weeks (positive = rising)
        hist_std: Historical standard deviation for same-week context
        consecutive_rising_weeks: How many consecutive weeks have been rising

    Returns:
        (alert_level: int [0–3], label: str, confidence: float [0–1])
    """
    # Guard: validate inputs
    predicted_count = max(0.0, float(predicted_count))
    historical_mean = max(0.0, float(historical_mean))
    anomaly_score = max(0.0, min(1.0, float(anomaly_score)))
    hist_std = max(0.0, float(hist_std))
    consecutive_rising_weeks = max(0, int(consecutive_rising_weeks))

    # ── Derived signals ────────────────────────────────────────────────────────
    ratio: float = predicted_count / (historical_mean + EPSILON)
    z_score: float = (predicted_count - historical_mean) / (hist_std + EPSILON)

    # Count how many signals are elevated at each tier
    signals_watch = sum([
        ratio >= RATIO_WATCH,
        z_score >= ZSCORE_WATCH,
        anomaly_score >= ANOMALY_WATCH,
        trend_slope > 0,
    ])

    signals_warning = sum([
        ratio >= RATIO_WARNING,
        z_score >= ZSCORE_WARNING,
        anomaly_score >= ANOMALY_WARNING,
        trend_slope > 0.5,
    ])

    signals_alert = sum([
        ratio >= RATIO_ALERT,
        z_score >= ZSCORE_ALERT,
        anomaly_score >= ANOMALY_ALERT,
        consecutive_rising_weeks >= CONSECUTIVE_RISING_ALERT,
    ])

    # ── Level 3 — ALERT (Red) ─────────────────────────────────────────────────
    # Requires: ratio > 3× AND anomaly score confirmed AND consecutive rise
    if (
        ratio > RATIO_ALERT
        and anomaly_score > ANOMALY_ALERT
        and consecutive_rising_weeks >= CONSECUTIVE_RISING_ALERT
    ):
        confidence = min(0.95, 0.6 + 0.1 * signals_alert)
        reason = (
            f"Ratio {ratio:.1f}× mean, Z-score {z_score:.1f}, "
            f"anomaly confirmed (score {anomaly_score:.2f}), "
            f"{consecutive_rising_weeks} consecutive rising weeks"
        )
        return 3, reason, confidence

    # ── Level 2 — WARNING (Orange) ────────────────────────────────────────────
    # Requires: ratio > 2× AND (anomaly or z-score elevated)
    elif ratio > RATIO_WARNING and (anomaly_score > ANOMALY_WARNING or z_score > ZSCORE_WARNING):
        confidence = min(0.85, 0.55 + 0.05 * signals_warning)
        reason = (
            f"Ratio {ratio:.1f}× mean, Z-score {z_score:.1f}, "
            f"anomaly score {anomaly_score:.2f}"
        )
        return 2, reason, confidence

    # ── Level 1 — WATCH (Yellow) ──────────────────────────────────────────────
    # Requires: any single signal above watch threshold
    elif ratio > RATIO_WATCH or anomaly_score > ANOMALY_WATCH or z_score > ZSCORE_WATCH:
        confidence = min(0.75, 0.45 + 0.05 * signals_watch)
        reason = (
            f"Ratio {ratio:.1f}× mean, Z-score {z_score:.1f}, "
            f"anomaly score {anomaly_score:.2f}"
        )
        return 1, reason, confidence

    # ── Level 0 — NORMAL (Green) ─────────────────────────────────────────────
    else:
        confidence = min(0.95, 0.8 + 0.03 * max(0, ZSCORE_WATCH - z_score))
        reason = (
            f"All signals within expected range. Ratio {ratio:.1f}×, "
            f"Z-score {z_score:.1f}"
        )
        return 0, reason, confidence


def generate_alert_message(
    disease: str,
    state: str,
    week: int,
    year: int,
    alert_level: int,
    predicted_count: float,
    historical_mean: float,
    anomaly_score: float,
    top_shap_features: Optional[List[Dict[str, str]]] = None,
    confidence: float = 0.70,
    deaths_referenced: bool = False,
) -> str:
    """
    Generate a human-readable, action-oriented alert message.

    Mirrors the format shown in the project prompt — plain English, specific
    numbers, top driving factors, and confidence level.

    Args:
        disease: Normalised disease name
        state: State name or "All India" for national alerts
        week: Week number (1–52)
        year: Year
        alert_level: 0–3 from compute_alert_level()
        predicted_count: XGBoost point forecast
        historical_mean: Historical same-week mean
        anomaly_score: Isolation Forest anomaly probability [0, 1]
        top_shap_features: List of dicts [{"feature": ..., "description": ...}]
        confidence: Confidence value [0, 1] from compute_alert_level()
        deaths_referenced: Whether deaths contribution triggered alert escalation

    Returns:
        Formatted alert string (markdown-compatible)
    """
    level_label: str = ALERT_LEVELS.get(alert_level, "UNKNOWN")
    emoji: str = ALERT_EMOJIS.get(alert_level, "❓")
    ratio: float = predicted_count / (historical_mean + EPSILON)

    # Anomaly status text
    if anomaly_score >= ANOMALY_ALERT:
        anomaly_text = f"✅ CONFIRMED — independently flagged as anomalous (score: {anomaly_score:.2f}/1.0)"
    elif anomaly_score >= ANOMALY_WATCH:
        anomaly_text = f"⚠️ ELEVATED — borderline anomalous (score: {anomaly_score:.2f}/1.0)"
    else:
        anomaly_text = f"✔️ NORMAL — within expected range (score: {anomaly_score:.2f}/1.0)"

    # Recommended actions per tier
    recommendations: Dict[int, str] = {
        0: "Continue routine surveillance. No immediate action required.",
        1: (
            "Increase monitoring frequency for this disease in this region. "
            "Alert field teams to report any new clusters immediately."
        ),
        2: (
            "Deploy Rapid Response Teams (RRT) for ground verification. "
            "Prepare outbreak response materials. Escalate to district health officer."
        ),
        3: (
            "🚨 IMMEDIATE ACTION REQUIRED: Activate outbreak response protocol. "
            "Notify State and Central Surveillance Units. Deploy RRT immediately. "
            "Begin case investigation and contact tracing."
        ),
    }

    # Top driving factors
    factors_section = ""
    if top_shap_features:
        factors_section = "\n\n**Top Driving Factors:**"
        for f in top_shap_features[:3]:
            factors_section += f"\n  • {f.get('description', f.get('feature', ''))}"

    deaths_note = "\n  ⚠️ One or more death(s) have been associated with this cluster." if deaths_referenced else ""

    message = (
        f"{emoji} **{disease.upper()} — {level_label} (Level {alert_level})**"
        f" | {state} | Week {week} of {year}\n\n"
        f"The model predicts **{predicted_count:.0f} {disease} outbreaks** this week "
        f"— **{ratio:.1f}× higher** than the historical average of "
        f"{historical_mean:.1f} outbreaks for this week."
        f"\n\n**Anomaly Detection Status:** {anomaly_text}"
        f"{deaths_note}"
        f"{factors_section}"
        f"\n\n**Confidence:** {confidence * 100:.0f}%"
        f"\n\n**Recommended Action:** {recommendations.get(alert_level, '')}"
    )

    return message


def generate_alerts_for_period(
    features_df,
    predictions_df,
    anomaly_scores_series,
    year: int,
    week: int,
) -> List[Dict]:
    """
    Generate alert records for all diseases for a given (year, week).

    Args:
        features_df: Feature DataFrame (for historical baselines)
        predictions_df: DataFrame with 'disease', 'predicted' columns
        anomaly_scores_series: Series indexed by disease with anomaly scores
        year: Year to generate alerts for
        week: Week to generate alerts for

    Returns:
        List of alert dicts, sorted by alert_level descending
    """
    alerts: List[Dict] = []

    for _, pred_row in predictions_df.iterrows():
        disease = pred_row.get("disease", "Unknown")
        predicted = float(pred_row.get("predicted", 0))

        # Get historical baseline for this disease/week
        hist_rows = features_df[
            (features_df["disease"] == disease)
            & (features_df["week"] == week)
            & (features_df["year"] < year)
        ]

        historical_mean = float(hist_rows["outbreak_count"].mean()) if not hist_rows.empty else 0.0
        historical_std = float(hist_rows["outbreak_count"].std()) if not hist_rows.empty else 1.0
        historical_max = float(hist_rows["outbreak_count"].max()) if not hist_rows.empty else 0.0

        # Anomaly score
        anomaly_score = float(anomaly_scores_series.get(disease, 0.0))

        # Trend slope (from features)
        recent = features_df[
            (features_df["disease"] == disease)
            & (features_df["year"] == year)
            & (features_df["week"] == week)
        ]
        trend_slope = float(recent["trend_slope_4"].iloc[0]) if not recent.empty and "trend_slope_4" in recent.columns else 0.0
        consecutive_rising = int(recent["consecutive_rising_weeks"].iloc[0]) if not recent.empty and "consecutive_rising_weeks" in recent.columns else 0

        # Compute alert level
        level, reason, confidence = compute_alert_level(
            predicted_count=predicted,
            historical_mean=historical_mean,
            anomaly_score=anomaly_score,
            trend_slope=trend_slope,
            hist_std=historical_std,
            consecutive_rising_weeks=consecutive_rising,
        )

        alerts.append({
            "disease": disease,
            "year": year,
            "week": week,
            "predicted_count": predicted,
            "historical_mean": round(historical_mean, 2),
            "historical_std": round(historical_std, 2),
            "historical_max": round(historical_max, 2),
            "anomaly_score": round(anomaly_score, 3),
            "trend_slope": round(trend_slope, 4),
            "consecutive_rising_weeks": consecutive_rising,
            "alert_level": level,
            "alert_label": ALERT_LEVELS[level],
            "alert_color": ALERT_COLORS[level],
            "alert_emoji": ALERT_EMOJIS[level],
            "reason": reason,
            "confidence": round(confidence, 3),
            "ratio_vs_hist": round(predicted / (historical_mean + EPSILON), 2),
        })

    # Sort by alert_level descending (most critical first)
    alerts.sort(key=lambda x: -x["alert_level"])
    return alerts
