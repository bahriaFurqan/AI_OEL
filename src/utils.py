"""
utils.py
========
Shared utilities for the Smart Agriculture Decision Support System.

Provides:
  - Matplotlib figure generators (feature importance, cluster scatter,
    residual plot) used by both models.py (offline) and gui.py (embedded)
  - Metric formatting helpers
  - Agronomic guidance text per soil cluster
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (overridden by GUI)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure
import seaborn as sns

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = {
    "bg":        "#1a1a2e",
    "surface":   "#16213e",
    "accent":    "#4ade80",
    "accent2":   "#22d3ee",
    "accent3":   "#f59e0b",
    "text":      "#e2e8f0",
    "muted":     "#64748b",
    "danger":    "#f87171",
    "cluster_colors": ["#4ade80", "#22d3ee", "#f59e0b", "#f87171", "#a78bfa"],
}

# Apply a global dark style for all figures
plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["surface"],
    "axes.edgecolor":    PALETTE["muted"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "text.color":        PALETTE["text"],
    "grid.color":        "#2d3748",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
    "figure.dpi":        100,
})


# ── Plot 1 — Feature Importance (Decision Tree) ───────────────────────────────

def plot_feature_importance(model, feature_names: list,
                             figsize=(7, 4)) -> Figure:
    """
    Horizontal bar chart of Decision Tree feature importances.
    Returns a matplotlib Figure (ready to embed in Tkinter canvas).
    """
    importances = model.feature_importances_
    indices     = np.argsort(importances)
    colors      = [PALETTE["accent"] if i == indices[-1]
                   else PALETTE["accent2"] for i in indices]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color=colors, edgecolor="none", height=0.6
    )
    # Value labels
    for bar, val in zip(bars, importances[indices]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8, color=PALETTE["text"])

    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance - Decision Tree Classifier")
    ax.set_xlim(0, importances.max() * 1.2)
    ax.grid(axis="x")
    fig.tight_layout()
    return fig


# ── Plot 2 — Cluster Scatter (KMeans / PCA) ───────────────────────────────────

def plot_cluster_scatter(X_pca: np.ndarray, labels: np.ndarray,
                          centers_pca: np.ndarray = None,
                          figsize=(7, 4)) -> Figure:
    """
    2-D PCA scatter plot coloured by cluster label.
    X_pca      : (n, 2) PCA-projected soil features
    labels     : (n,) cluster assignments
    centers_pca: (k, 2) cluster centre projections (optional)
    """
    unique = np.unique(labels)
    fig, ax = plt.subplots(figsize=figsize)

    for k in unique:
        mask = labels == k
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=PALETTE["cluster_colors"][k % len(PALETTE["cluster_colors"])],
            label=f"Cluster {k}", alpha=0.65, s=30, edgecolors="none"
        )

    if centers_pca is not None:
        ax.scatter(
            centers_pca[:, 0], centers_pca[:, 1],
            marker="X", s=180, c="white", edgecolors="#000", linewidths=0.8,
            zorder=5, label="Centroids"
        )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Soil Profile Clusters - KMeans Segmentation (PCA)")
    ax.legend(loc="upper right", framealpha=0.3)
    ax.grid(True)
    fig.tight_layout()
    return fig


# ── Plot 3 — Residual Plot (Linear Regression) ────────────────────────────────

def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                   figsize=(7, 4)) -> Figure:
    """
    Combined actual-vs-predicted scatter + residual distribution subplot.
    """
    residuals = y_true - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # — Actual vs Predicted —
    ax1.scatter(y_pred, y_true, alpha=0.5, s=20,
                color=PALETTE["accent2"], edgecolors="none")
    lo = min(y_true.min(), y_pred.min()) - 0.5
    hi = max(y_true.max(), y_pred.max()) + 0.5
    ax1.plot([lo, hi], [lo, hi], "--", color=PALETTE["accent"],
             linewidth=1.5, label="Perfect fit")
    ax1.set_xlabel("Predicted Yield (t/ha)")
    ax1.set_ylabel("Actual Yield (t/ha)")
    ax1.set_title("Actual vs Predicted")
    ax1.legend(fontsize=8)
    ax1.grid(True)

    # — Residual Distribution —
    ax2.hist(residuals, bins=30, color=PALETTE["accent3"],
             edgecolor="none", alpha=0.85)
    ax2.axvline(0, color=PALETTE["danger"], linewidth=1.5,
                linestyle="--", label="Zero residual")
    ax2.set_xlabel("Residual (t/ha)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Distribution")
    ax2.legend(fontsize=8)
    ax2.grid(True)

    fig.suptitle("Yield Regression - Residual Analysis", y=1.02,
                 fontsize=11, fontweight="bold", color=PALETTE["text"])
    fig.tight_layout()
    return fig


# ── Metric Formatter ──────────────────────────────────────────────────────────

def format_classification_metrics(metrics: dict) -> str:
    return (
        f"  Accuracy  : {metrics['accuracy']:.4f}\n"
        f"  Precision : {metrics['precision']:.4f}  (macro)\n"
        f"  Recall    : {metrics['recall']:.4f}  (macro)\n"
        f"  F1 Score  : {metrics['f1']:.4f}  (macro)"
    )


def format_clustering_metrics(metrics: dict) -> str:
    return (
        f"  Silhouette Score     : {metrics['silhouette']:.4f}\n"
        f"  Davies-Bouldin Index : {metrics['davies_bouldin']:.4f}\n"
        f"  Optimal k            : {metrics['k']}"
    )


def format_regression_metrics(metrics: dict) -> str:
    return (
        f"  RMSE : {metrics['rmse']:.4f}\n"
        f"  MAE  : {metrics['mae']:.4f}\n"
        f"  R²   : {metrics['r2']:.4f}"
    )


# ── Agronomic Guidance ────────────────────────────────────────────────────────

CLUSTER_GUIDANCE = {
    0: {
        "name":    "Low-Nutrient Sandy Zone",
        "color":   "#4ade80",
        "profile": "Low N, P, K — light, well-drained soil.",
        "advice":  (
            "• Apply nitrogen-rich fertilisers (urea/DAP).\n"
            "• Grow legumes (chickpea, lentil) to fix atmospheric N.\n"
            "• Implement drip irrigation to compensate for low water retention.\n"
            "• Consider green manuring before main crop season."
        ),
    },
    1: {
        "name":    "Moderate-Fertility Loam Zone",
        "color":   "#22d3ee",
        "profile": "Balanced N, P, K — medium-textured soil.",
        "advice":  (
            "• Suitable for a wide range of crops (maize, wheat, vegetables).\n"
            "• Apply balanced NPK (10-26-26) at planting.\n"
            "• Maintain pH between 6.0–7.0 for optimal nutrient availability.\n"
            "• Rotate crops annually to prevent soil degradation."
        ),
    },
    2: {
        "name":    "High-Potassium Clay Zone",
        "color":   "#f59e0b",
        "profile": "Elevated K and P — dense, moisture-retentive soil.",
        "advice":  (
            "• Ideal for tuber crops (potato, cassava) and fruit orchards.\n"
            "• Avoid waterlogging — install subsurface drainage.\n"
            "• Add organic matter to improve aeration and structure.\n"
            "• Monitor pH closely; apply lime if below 5.5."
        ),
    },
    3: {
        "name":    "High-Nitrogen Alluvial Zone",
        "color":   "#f87171",
        "profile": "Rich in nitrogen — fertile river-deposited soil.",
        "advice":  (
            "• Excellent for high-demand cereals (rice, cotton, maize).\n"
            "• Reduce N fertiliser application to prevent run-off.\n"
            "• Monitor salinity — apply gypsum if EC > 4 dS/m.\n"
            "• Best for intensive, double-cropping systems."
        ),
    },
    4: {
        "name":    "Saline-Alkaline Zone",
        "color":   "#a78bfa",
        "profile": "High pH, elevated salts — challenging conditions.",
        "advice":  (
            "• Grow salt-tolerant crops (barley, sugarbeet, cotton).\n"
            "• Apply sulphur or acidic amendments to lower pH.\n"
            "• Practice deep ploughing to break salt crust layers.\n"
            "• Use leaching irrigation during off-season."
        ),
    },
}


def get_agronomic_guidance(cluster_id: int) -> dict:
    """Return agronomic guidance dict for the given cluster ID."""
    return CLUSTER_GUIDANCE.get(cluster_id, CLUSTER_GUIDANCE[0])


# ── Save figure helper ────────────────────────────────────────────────────────

def save_figure(fig: Figure, path: str):
    """Save a matplotlib Figure to disk."""
    fig.savefig(path, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[utils] Saved figure -> {path}")
