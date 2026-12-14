import os
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Set dynamic project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Crop_recommendation.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# 1. Load dataset
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Please place 'Crop_recommendation.csv' inside the 'data' folder."
    )

df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print("Missing values per column:\n", df.isnull().sum())

# 2. Split features and target
FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X = df[FEATURE_COLS]
y = df["label"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 3. Train-test split and feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train and compare multiple ML models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42),
}

results = {}
best_model_name = None
best_model = None
best_score = 0.0

print("\n--- Model Performance Comparison ---")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")

    results[name] = {
        "accuracy": round(acc * 100, 2),
        "f1_score": round(f1 * 100, 2),
    }
    print(f"{name}: Accuracy = {acc * 100:.2f}%, F1 Score = {f1 * 100:.2f}%")

    if acc > best_score:
        best_score = acc
        best_model_name = name
        best_model = model

print(f"\nBest Model: {best_model_name} (Accuracy: {best_score * 100:.2f}%)")

# 5. Save best model, scaler, encoder, and metrics
os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))

with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
    json.dump({"best_model": best_model_name, "metrics": results}, f, indent=4)

# 6. Generate and save confusion matrix plot
best_preds = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, best_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_,
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# 7. Generate and save feature importance plot
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=importances,
        y=FEATURE_COLS,
        hue=FEATURE_COLS,
        palette="viridis",
        legend=False,
    )
    plt.title(f"Feature Importance - {best_model_name}")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "feature_importance.png"), dpi=150)
    plt.close()

print(f"\nAll model artifacts and charts saved successfully in: {MODELS_DIR}")