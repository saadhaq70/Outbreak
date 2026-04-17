import os
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import json
import glob

def week_to_date(year, week):
    # Convert year and week to a Date object. Assumes week 1 starts on Jan 1.
    return datetime.datetime.strptime(f'{int(year)}-W{int(week):02d}-1', "%G-W%V-%u")

out_dir = r"d:\Outbreak\idsp_surveillance\plots"

# Delete old files
print("Deleting existing plot files...")
old_files = glob.glob(os.path.join(out_dir, "*.png"))
for f in old_files:
    os.remove(f)

# Load data
print("Loading predictions data...")
df = pd.read_csv(os.path.join("data", "processed", "historical_predictions.csv"))

# Filter for test and validation years
df = df[df['year'] >= 2023]

# Load metadata for scores
meta_path = os.path.join("models", "model_metadata.json")
try:
    with open(meta_path, "r") as f:
        meta = json.load(f)
        disease_metrics = meta.get("per_disease_test_metrics", {})
except Exception as e:
    print(f"Warning: Could not load metadata: {e}")
    disease_metrics = {}

os.makedirs(out_dir, exist_ok=True)

diseases = df['disease'].unique()
print(f"Generating new plots with scores for {len(diseases)} diseases...")

for disease in diseases:
    disease_df = df[df['disease'] == disease]
    
    # Aggregate across all states/locations per week for this disease
    agg_df = disease_df.groupby(['year', 'week'])[['outbreak_count', 'xgb_predicted']].sum().reset_index()

    # Sort chronologically
    agg_df = agg_df.sort_values(['year', 'week'])

    # Create proper datetime index for x axis
    agg_df['date'] = agg_df.apply(lambda row: week_to_date(row['year'], row['week']), axis=1)

    # Get metrics
    mets = disease_metrics.get(disease, {})
    mae = mets.get('mae', {}).get('value')
    rmse = mets.get('rmse', {}).get('value')
    mape = mets.get('mape', {}).get('value')
    r2 = mets.get('r2', {}).get('value')
    
    rec = None
    if mets.get('alert_quality') is not None and isinstance(mets['alert_quality'], dict):
        rec = mets.get('alert_quality', {}).get('recall', {}).get('value')
        
    str_mae = str(round(mae, 2)) if isinstance(mae, (int, float)) else 'N/A'
    str_rmse = str(round(rmse, 2)) if isinstance(rmse, (int, float)) else 'N/A'
    str_mape = f"{round(mape, 1)}%" if pd.notnull(mape) and isinstance(mape, (int, float)) else 'N/A'
    str_r2 = str(round(r2, 2)) if isinstance(r2, (int, float)) else 'N/A'
    str_rec = str(round(rec, 2)) if isinstance(rec, (int, float)) else 'N/A'
    
    score_text = f"Scores: MAE={str_mae} | RMSE={str_rmse} | MAPE={str_mape} | R²={str_r2} | Surge Recall={str_rec}"

    # Plotting
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(agg_df['date'], agg_df['outbreak_count'], color='black', linewidth=2, label='Actual Cases')
    ax.plot(agg_df['date'], agg_df['xgb_predicted'], color='darkblue', linestyle='--', linewidth=1.5, label='XGBoost Prediction')

    ax.set_title(f'{disease} Predictions: XGBoost vs Actual (2023-2025)\n{score_text}', fontsize=14, pad=15)
    ax.set_xlabel('Date')
    ax.set_ylabel('Aggregated Cases')
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    
    plt.tight_layout()

    # Save the plot safely formatting the name
    safe_name = disease.replace("/", "_").replace("\\", "_").replace(" ", "_")
    output_path = os.path.join(out_dir, f'predictions_{safe_name}.png')
    plt.savefig(output_path, dpi=300)
    plt.close()

print(f"All {len(diseases)} disease plots correctly saved to {out_dir}")
