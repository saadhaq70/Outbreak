"""
IDSP Disease Outbreak Prediction System - Source Modules

This package contains all the core modules for the outbreak prediction system:
- scraper: Download PDFs from IDSP website
- extractor: Extract tables from PDFs
- cleaner: Clean and normalize data
- features: Feature engineering pipeline
- models: Machine learning models (XGBoost, Isolation Forest)
- alerts: Alert generation logic
- explainability: SHAP and feature importance
- visualizations: Plotly chart builders

Imports are lazy to avoid ImportError when optional dependencies are not
installed in the current environment (e.g., during unit testing).
"""

__version__ = "1.0.0"
__author__ = "IDSP Outbreak Prediction Team"

__all__ = [
    "get_all_pdf_links",
    "download_all_pdfs",
    "extract_all_pdfs",
    "clean_all",
    "build_features",
    "train_xgboost",
    "train_isolation_forest",
    "compute_alert_level",
    "generate_alert_message",
    "compute_shap_values",
    "shap_to_plain_english",
    "plot_disease_trend",
    "plot_seasonal_heatmap",
    "plot_forecast",
]


def __getattr__(name: str):
    """Lazy import — only load sub-modules when their symbols are accessed."""
    _map = {
        "get_all_pdf_links": ("src.scraper", "get_all_pdf_links"),
        "download_all_pdfs": ("src.scraper", "download_all_pdfs"),
        "extract_all_pdfs": ("src.extractor", "extract_all_pdfs"),
        "clean_all": ("src.cleaner", "clean_all"),
        "build_features": ("src.features", "build_features"),
        "train_xgboost": ("src.models", "train_xgboost"),
        "train_isolation_forest": ("src.models", "train_isolation_forest"),
        "compute_alert_level": ("src.alerts", "compute_alert_level"),
        "generate_alert_message": ("src.alerts", "generate_alert_message"),
        "compute_shap_values": ("src.explainability", "compute_shap_values"),
        "shap_to_plain_english": ("src.explainability", "shap_to_plain_english"),
        "plot_disease_trend": ("src.visualizations", "plot_disease_trend"),
        "plot_seasonal_heatmap": ("src.visualizations", "plot_seasonal_heatmap"),
        "plot_forecast": ("src.visualizations", "plot_forecast"),
    }
    if name in _map:
        import importlib
        module_path, attr = _map[name]
        module = importlib.import_module(module_path)
        return getattr(module, attr)
    raise AttributeError(f"module 'src' has no attribute {name!r}")