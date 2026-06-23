"""
Run all 5 models, compare results, and save to outputs/reports/
"""
import sys, os, json, time, warnings
import pandas as pd
import numpy as np
warnings.filterwarnings('ignore')

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')

from src.feature_engineering import run_feature_pipeline
from src.model_training import (
    load_model_data, prepare_data,
    train_logistic_regression, train_random_forest, train_xgboost,
    train_lightgbm, train_catboost, get_feature_importance, save_best_model,
    print_metrics
)

DATA_PATH = r"C:\Users\jakku\Downloads\Astram event data_anonymized - Astram event data_anonymizedb40ac87.csv"
FIG_DIR = 'outputs/figures'
REPORT_DIR = 'outputs/reports'
MODEL_DIR = 'models'
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Step 1: Feature Engineering
print("="*60)
print("STEP 1: FEATURE ENGINEERING")
print("="*60)
df_raw = pd.read_csv(DATA_PATH, encoding='UTF-8')
print(f"Raw data: {df_raw.shape}")
df_feat = run_feature_pipeline(df_raw)
df_feat.to_csv('data/processed/model_data.csv', index=False)
print(f"Features saved: data/processed/model_data.csv ({df_feat.shape})")

# Step 2: Prepare data
print("\n" + "="*60)
print("STEP 2: PREPARING DATA")
print("="*60)
df = load_model_data('data/processed/model_data.csv')
data = prepare_data(df, target_col='priority')

# Step 3: Train all 5 models
models = {
    'Logistic Regression': train_logistic_regression,
    'Random Forest': train_random_forest,
    'XGBoost': train_xgboost,
    'LightGBM': train_lightgbm,
    'CatBoost': train_catboost,
}

results = {}
all_metrics = {}
timings = {}

print("\n" + "="*60)
print("STEP 3: TRAINING ALL 5 MODELS")
print("="*60)

for name, train_func in models.items():
    print(f"\n{'-'*40}")
    print(f"Training {name}...")
    start = time.time()
    try:
        model, metrics = train_func(data)
        elapsed = time.time() - start
        results[name] = {'model': model, 'metrics': metrics}
        all_metrics[name] = metrics
        timings[name] = round(elapsed, 2)
        print_metrics(name, metrics)
        print(f"Time: {elapsed:.2f}s")
    except Exception as e:
        print(f"FAILED: {e}")
        results[name] = None
        all_metrics[name] = None
        timings[name] = 0

# Step 4: Model Comparison Table
print("\n" + "="*60)
print("STEP 4: MODEL COMPARISON")
print("="*60)

comparison = {}
for name, m in all_metrics.items():
    if m:
        comparison[name] = {
            'Accuracy': round(m['accuracy'], 4),
            'Precision': round(m['precision_weighted'], 4),
            'Recall': round(m['recall_weighted'], 4),
            'F1_Weighted': round(m['f1_weighted'], 4),
            'Time(s)': timings.get(name, 0)
        }
        if 'roc_auc' in m:
            comparison[name]['ROC_AUC'] = round(m['roc_auc'], 4)

comp_df = pd.DataFrame(comparison).T
print("\n" + comp_df.to_string())
print(f"\nBest model by F1-Weighted: {comp_df['F1_Weighted'].idxmax()} ({comp_df['F1_Weighted'].max():.4f})")

# Save comparison to CSV
comp_df.to_csv(f'{REPORT_DIR}/model_comparison.csv')
print(f"\nComparison saved to {REPORT_DIR}/model_comparison.csv")

# Step 5: Save each model's metrics
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8-whitegrid')

# Bar chart comparison
fig, ax = plt.subplots(figsize=(12, 6))
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1_Weighted']
plot_data = comp_df[metrics_to_plot]
plot_data.plot(kind='bar', ax=ax, width=0.8)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1)
ax.legend(loc='lower right')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature importance from best model
best_name = comp_df['F1_Weighted'].idxmax()
best_model = results[best_name]['model']
best_metrics = results[best_name]['metrics']

print(f"\n{'='*60}")
print(f"BEST MODEL: {best_name}")
print(f"F1-Weighted: {best_metrics['f1_weighted']:.4f}")
print(f"{'='*60}")

if hasattr(best_model, 'feature_importances_'):
    importance = get_feature_importance(best_model, data['feature_names'], top_n=15)
    print("\nTop 15 Feature Importances:")
    for i, (feat, imp) in enumerate(importance):
        print(f"  {i+1:2d}. {feat:<35s} {imp:.4f}")

# Save best model
save_best_model(best_model, data['scaler'], data['label_encoder'],
                data['feature_names'], best_metrics, model_dir=MODEL_DIR)

# Step 6: Generate comprehensive report
print(f"\n{'='*60}")
print("STEP 5: GENERATING REPORT")
print(f"{'='*60}")

report = f"""# Model Training Results

## Dataset
- Source: {DATA_PATH}
- After Feature Engineering: {df_feat.shape[0]} rows, {df_feat.shape[1]} columns
- Training samples: {data['X_train'].shape[0]:,}
- Testing samples: {data['X_test'].shape[0]:,}
- Features: {len(data['feature_names'])}

## Models Trained
1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM
5. CatBoost

## Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Weighted"""
if 'roc_auc' in best_metrics:
    report += " | ROC-AUC"
report += " | Time(s) |"
report += "\n|" + "-"*8 + "|" + "-"*10 + "|" + "-"*11 + "|" + "-"*8 + "|" + "-"*13 + "|"
if 'roc_auc' in best_metrics:
    report += "-"*9 + "|"
report += "-"*9 + "|"
report += "\n"

for name, m in all_metrics.items():
    if m:
        report += f"| {name:<20s} | {m['accuracy']:.4f} | {m['precision_weighted']:.4f} | {m['recall_weighted']:.4f} | {m['f1_weighted']:.4f} |"
        if 'roc_auc' in m:
            report += f" {m['roc_auc']:.4f} |"
        report += f" {timings[name]:.1f}s |"
        report += "\n"

report += f"""
## Best Model: {best_name}
- F1-Weighted: {best_metrics['f1_weighted']:.4f}
- Accuracy: {best_metrics['accuracy']:.4f}
- Precision: {best_metrics['precision_weighted']:.4f}
- Recall: {best_metrics['recall_weighted']:.4f}
"""

if 'roc_auc' in best_metrics:
    report += f"- ROC-AUC: {best_metrics['roc_auc']:.4f}\n"

report += f"""
## Feature Importance (Top 15)
"""
if hasattr(best_model, 'feature_importances_'):
    for i, (feat, imp) in enumerate(importance):
        report += f"{i+1}. {feat} ({imp:.4f})\n"

report += f"""
## Individual Model Results
"""

# Detailed per-model results
for name, m in all_metrics.items():
    if m:
        report += f"""
### {name}
- Accuracy: {m['accuracy']:.4f}
- Precision (weighted): {m['precision_weighted']:.4f}
- Recall (weighted): {m['recall_weighted']:.4f}
- F1 (weighted): {m['f1_weighted']:.4f}
"""
        if 'roc_auc' in m:
            report += f"- ROC-AUC: {m['roc_auc']:.4f}\n"
        report += f"- Training Time: {timings[name]:.1f}s\n"

report += """
## Model Selection Reasoning
- **F1-Weighted** is the primary metric (balances precision and recall across all classes)
- Tree-based models handle non-linear feature interactions better
- SMOTE addressed class imbalance in the training data
- Stratified KFold cross-validation ensured robust hyperparameter selection
"""

with open(f'{REPORT_DIR}/model_report.md', 'w') as f:
    f.write(report)

# Save JSON summary
summary = {
    'best_model': best_name,
    'best_f1_weighted': best_metrics['f1_weighted'],
    'best_accuracy': best_metrics['accuracy'],
    'all_models': {name: {
        'accuracy': m['accuracy'],
        'precision': m['precision_weighted'],
        'recall': m['recall_weighted'],
        'f1_weighted': m['f1_weighted'],
        'time_seconds': timings[name]
    } for name, m in all_metrics.items() if m}
}

with open(f'{REPORT_DIR}/model_results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\nReport saved: {REPORT_DIR}/model_report.md")
print(f"JSON saved: {REPORT_DIR}/model_results.json")
print(f"Models saved: {MODEL_DIR}/")
print(f"\n{'='*60}")
print("ALL DONE!")
print(f"Best Model: {best_name} (F1={best_metrics['f1_weighted']:.4f})")
print(f"{'='*60}")