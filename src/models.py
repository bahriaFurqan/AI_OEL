# -*- coding: utf-8 -*-
"""
models.py
=========
Algorithmic Core — trains, evaluates, and serialises the three ML models.

Run this script once to produce serialised model artefacts in models/:
    python src/models.py

Models produced
---------------
  models/decision_tree.joblib   – Crop Recommendation (classification)
  models/knn_clustering.joblib  – Soil Segmentation (KMeans)
  models/linear_regression.joblib – Yield Prediction (regression)
  models/scaler.joblib           – StandardScaler (crop features)
  models/scaler_yield.joblib     – StandardScaler (yield features)
  models/label_encoder.joblib    – LabelEncoder (crop labels)
  models/pca_soil.joblib         – PCA for cluster visualisation
"""

import os
import json
import numpy as np
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    silhouette_score, davies_bouldin_score,
    mean_squared_error, mean_absolute_error, r2_score
)

# ── Local imports ──────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_preprocess, FEATURE_COLS
from utils import (
    plot_feature_importance, plot_cluster_scatter, plot_residuals, save_figure,
    format_classification_metrics, format_clustering_metrics,
    format_regression_metrics
)

ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  Decision Tree Classifier — Crop Recommendation
# ═══════════════════════════════════════════════════════════════════════════════

def train_decision_tree(X_train, X_test, y_train, y_test, label_encoder):
    print("\n" + "=" * 60)
    print(" [1] Decision Tree Classifier - Crop Recommendation")
    print("=" * 60)

    dt = DecisionTreeClassifier(
        criterion="gini",
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
    )
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall":    recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1":        f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    print(format_classification_metrics(metrics))

    # Serialise
    path = os.path.join(MODELS_DIR, "decision_tree.joblib")
    joblib.dump(dt, path)
    print(f"\n  [OK] Saved -> {path}")

    # Feature importance plot
    fig = plot_feature_importance(dt, FEATURE_COLS)
    save_figure(fig, os.path.join(RESULTS_DIR, "feature_importance.png"))
    import matplotlib.pyplot as plt
    plt.close(fig)

    return dt, metrics


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  KMeans Clustering — Soil Profile Segmentation
# ═══════════════════════════════════════════════════════════════════════════════

def train_knn_clustering(X_cluster):
    print("\n" + "=" * 60)
    print(" [2] KMeans Clustering - Soil Profile Segmentation")
    print("=" * 60)

    # Elbow + silhouette to choose optimal k
    k_range = range(2, 8)
    silhouette_scores = []
    inertias          = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_cluster)
        silhouette_scores.append(silhouette_score(X_cluster, labels))
        inertias.append(km.inertia_)

    optimal_k = k_range.start + int(np.argmax(silhouette_scores))
    print(f"  Silhouette scores: {dict(zip(k_range, [f'{s:.3f}' for s in silhouette_scores]))}")
    print(f"  → Optimal k = {optimal_k}  (silhouette = {max(silhouette_scores):.4f})")

    # Final model with optimal k
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_cluster)

    metrics = {
        "silhouette":    silhouette_score(X_cluster, labels),
        "davies_bouldin": davies_bouldin_score(X_cluster, labels),
        "k":             optimal_k,
        "inertias":      inertias,
        "sil_scores":    silhouette_scores,
    }
    print(format_clustering_metrics(metrics))

    # PCA for 2-D visualisation
    pca = PCA(n_components=2, random_state=42)
    X_pca         = pca.fit_transform(X_cluster)
    centers_pca   = pca.transform(kmeans.cluster_centers_)

    # Serialise
    path_km  = os.path.join(MODELS_DIR, "knn_clustering.joblib")
    path_pca = os.path.join(MODELS_DIR, "pca_soil.joblib")
    joblib.dump(kmeans, path_km)
    joblib.dump(pca,    path_pca)
    print(f"  [OK] Saved -> {path_km}")
    print(f"  [OK] Saved -> {path_pca}")

    # Cluster scatter plot
    fig = plot_cluster_scatter(X_pca, labels, centers_pca)
    save_figure(fig, os.path.join(RESULTS_DIR, "cluster_scatter.png"))
    import matplotlib.pyplot as plt
    plt.close(fig)

    # Store PCA-projected arrays for GUI reuse
    np.save(os.path.join(RESULTS_DIR, "X_pca.npy"),       X_pca)
    np.save(os.path.join(RESULTS_DIR, "cluster_labels.npy"), labels)
    np.save(os.path.join(RESULTS_DIR, "centers_pca.npy"),  centers_pca)

    return kmeans, metrics


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Linear Regression — Crop Yield Prediction
# ═══════════════════════════════════════════════════════════════════════════════

def train_linear_regression(X_yield_train, X_yield_test, y_yield_train, y_yield_test):
    print("\n" + "=" * 60)
    print(" [3] Linear Regression - Crop Yield Prediction")
    print("="* 60)

    lr = LinearRegression()
    lr.fit(X_yield_train, y_yield_train)
    y_pred = lr.predict(X_yield_test)

    rmse = float(np.sqrt(mean_squared_error(y_yield_test, y_pred)))
    metrics = {
        "rmse": rmse,
        "mae":  float(mean_absolute_error(y_yield_test, y_pred)),
        "r2":   float(r2_score(y_yield_test, y_pred)),
    }
    print(format_regression_metrics(metrics))

    # Serialise
    path = os.path.join(MODELS_DIR, "linear_regression.joblib")
    joblib.dump(lr, path)
    print(f"\n  [OK] Saved -> {path}")

    # Residual plot
    fig = plot_residuals(y_yield_test, y_pred)
    save_figure(fig, os.path.join(RESULTS_DIR, "residual_plot.png"))
    import matplotlib.pyplot as plt
    plt.close(fig)

    return lr, metrics


# ═══════════════════════════════════════════════════════════════════════════════
# Main — orchestrate training pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_training_pipeline():
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Preprocess ─────────────────────────────────────────────────────────────
    print("\n[models] Starting preprocessing …")
    (
        X_train, X_test, y_train, y_test,
        X_cluster,
        X_yield_train, X_yield_test, y_yield_train, y_yield_test,
        label_encoder, scaler, crop_df
    ) = load_and_preprocess()

    # ── Train ──────────────────────────────────────────────────────────────────
    dt,  dt_metrics  = train_decision_tree(X_train, X_test, y_train, y_test, label_encoder)
    km,  km_metrics  = train_knn_clustering(X_cluster)
    lr,  lr_metrics  = train_linear_regression(
        X_yield_train, X_yield_test, y_yield_train, y_yield_test
    )

    # ── Persist metrics summary ────────────────────────────────────────────────
    summary = {
        "decision_tree":       dt_metrics,
        "knn_clustering":      {k: v for k, v in km_metrics.items()
                                if k not in ("inertias", "sil_scores")},
        "linear_regression":   lr_metrics,
    }
    summary_path = os.path.join(RESULTS_DIR, "metrics_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[models] Metrics summary -> {summary_path}")

    print("\n" + "=" * 60)
    print(" [DONE] Training pipeline complete - all models serialised.")
    print("=" * 60)
    return dt, km, lr


if __name__ == "__main__":
    run_training_pipeline()
