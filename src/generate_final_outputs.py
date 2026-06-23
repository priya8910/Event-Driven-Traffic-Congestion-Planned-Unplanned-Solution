import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "models", "feature_names.txt")

OUTPUT_REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")
OUTPUT_FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(OUTPUT_REPORTS_DIR, exist_ok=True)
os.makedirs(OUTPUT_FIGURES_DIR, exist_ok=True)


def generate_feature_importance():
    model = joblib.load(MODEL_PATH)

    with open(FEATURE_NAMES_PATH, "r") as f:
        feature_names = [line.strip() for line in f.readlines()]

    if not hasattr(model, "feature_importances_"):
        print("This model does not support feature_importances_.")
        return

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    csv_path = os.path.join(
        OUTPUT_REPORTS_DIR,
        "feature_importance_final.csv"
    )

    importance_df.to_csv(csv_path, index=False)

    print("Final feature importance saved to:")
    print(csv_path)

    print("\nTop 20 Features:")
    print(importance_df.head(20))

    plt.figure(figsize=(10, 6))
    top_20 = importance_df.head(20)

    plt.barh(
        top_20["feature"][::-1],
        top_20["importance"][::-1]
    )

    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Top 20 Feature Importances - Final Leakage-Safe Model")
    plt.tight_layout()

    fig_path = os.path.join(
        OUTPUT_FIGURES_DIR,
        "feature_importance_final.png"
    )

    plt.savefig(fig_path, dpi=300)
    plt.close()

    print("\nFeature importance plot saved to:")
    print(fig_path)


if __name__ == "__main__":
    generate_feature_importance()