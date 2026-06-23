import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "models", "feature_names.txt")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "model_data.csv")
METRICS_PATH = os.path.join(BASE_DIR, "outputs", "model_metrics.csv")

FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_feature_names():
    with open(FEATURE_NAMES_PATH, "r") as f:
        return [line.strip() for line in f.readlines()]


def generate_confusion_matrix():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    feature_names = load_feature_names()

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["priority"]).copy()

    X = df[feature_names].copy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    y_true = label_encoder.transform(df["priority"])

    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    cm = confusion_matrix(y_true, y_pred)

    display_labels = label_encoder.classes_

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=display_labels
    )

    plt.figure(figsize=(6, 5))
    disp.plot(values_format="d")
    plt.title("Confusion Matrix - Final LightGBM Model")
    plt.tight_layout()

    output_path = os.path.join(
        FIGURES_DIR,
        "confusion_matrix_final.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Confusion matrix saved to:")
    print(output_path)


def generate_model_comparison_plot():
    metrics = pd.read_csv(METRICS_PATH)

    if "model" not in metrics.columns:
        print("model column not found in model_metrics.csv")
        print(metrics.head())
        return

    metrics = metrics.sort_values(
        by="f1_weighted",
        ascending=True
    )

    plt.figure(figsize=(9, 5))
    plt.barh(
        metrics["model"],
        metrics["f1_weighted"]
    )

    plt.xlabel("Weighted F1 Score")
    plt.ylabel("Model")
    plt.title("Model Comparison - Weighted F1 Score")
    plt.tight_layout()

    output_path = os.path.join(
        FIGURES_DIR,
        "model_comparison_final.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Model comparison plot saved to:")
    print(output_path)


if __name__ == "__main__":
    generate_confusion_matrix()
    generate_model_comparison_plot()