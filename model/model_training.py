"""
Machine Learning Pipeline for Breast Tumor Classification
Educational use only — not for clinical diagnosis
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

ARTIFACT_DIR = "model"

def prepare_dataset():
    dataset = load_breast_cancer()
    df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    df["label"] = dataset.target  # 0 = malignant, 1 = benign

    rename_map = {
        "mean radius": "radius_mean",
        "mean texture": "texture_mean",
        "mean perimeter": "perimeter_mean",
        "mean area": "area_mean",
        "mean smoothness": "smoothness_mean",
        "mean compactness": "compactness_mean",
        "mean concavity": "concavity_mean",
        "mean concave points": "concave_points_mean",
        "mean symmetry": "symmetry_mean",
        "worst radius": "radius_worst",
        "worst texture": "texture_worst",
        "worst perimeter": "perimeter_worst",
        "worst area": "area_worst",
        "worst concavity": "concavity_worst",
        "worst concave points": "concave_points_worst",
    }

    df.columns = [rename_map.get(c, c) for c in df.columns]
    return df

def chosen_features():
    # Selected features for the prediction model
    return [
        "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
        "smoothness_mean", "compactness_mean", "concavity_mean",
        "concave_points_mean", "symmetry_mean",
        "radius_worst", "texture_worst", "perimeter_worst",
        "area_worst", "concavity_worst", "concave_points_worst"
    ]

def train_and_save():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    df = prepare_dataset()
    features = chosen_features()

    X = df[features].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=7
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = GradientBoostingClassifier(
        n_estimators=180,
        learning_rate=0.08,
        max_depth=3,
        random_state=7
    )

    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    
    # Calculate all required metrics
    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print("\n=== Model Performance Metrics ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("================================\n")

    # Save model artifacts
    joblib.dump(clf, f"{ARTIFACT_DIR}/model.pkl")
    joblib.dump(scaler, f"{ARTIFACT_DIR}/scaler.pkl")
    joblib.dump(features, f"{ARTIFACT_DIR}/features.pkl")
    joblib.dump(df[features].describe().to_dict(), f"{ARTIFACT_DIR}/stats.pkl")

    print("Artifacts saved successfully.")
    
    # Demonstrate model can be reloaded without retraining
    print("\n=== Testing Model Reload ===")
    loaded_model = joblib.load(f"{ARTIFACT_DIR}/model.pkl")
    loaded_scaler = joblib.load(f"{ARTIFACT_DIR}/scaler.pkl")
    test_pred = loaded_model.predict(loaded_scaler.transform(X_test[:5]))
    print(f"Reloaded model test predictions: {test_pred}")
    print("Model reload successful - no retraining required.\n")

if __name__ == "__main__":
    train_and_save()
