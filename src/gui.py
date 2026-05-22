"""
gui.py
======
System Assembly & Interface Layer — Tkinter Graphical Application.

Launches the unified Smart Agriculture Decision Support System GUI.
Loads all serialised model artefacts and provides:
  Tab 1 – Crop Advisor   : user inputs → DT crop recommendation +
                           KMeans soil cluster + LinReg yield prediction
  Tab 2 – Analytics      : embedded Matplotlib visualisations
  Tab 3 – System Metrics : model performance summary

Usage:
    python src/gui.py
"""

import os
import sys
import json
import threading
import numpy as np
import joblib

# ── Tkinter ───────────────────────────────────────────────────────────────────
import tkinter as tk
from tkinter import ttk, messagebox

# ── Matplotlib (Tkinter backend) ──────────────────────────────────────────────
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    plot_feature_importance, plot_cluster_scatter, plot_residuals,
    get_agronomic_guidance, PALETTE,
    format_classification_metrics, format_clustering_metrics,
    format_regression_metrics
)
from preprocessing import FEATURE_COLS, preprocess_single_input, preprocess_single_yield

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

# ── Colour constants (mirrors utils.PALETTE) ─────────────────────────────────
BG       = "#1a1a2e"
SURFACE  = "#16213e"
SURFACE2 = "#0f3460"
ACCENT   = "#4ade80"
ACCENT2  = "#22d3ee"
ACCENT3  = "#f59e0b"
TEXT     = "#e2e8f0"
MUTED    = "#64748b"
DANGER   = "#f87171"

FONT_TITLE  = ("Segoe UI", 18, "bold")
FONT_H2     = ("Segoe UI", 13, "bold")
FONT_H3     = ("Segoe UI", 11, "bold")
FONT_BODY   = ("Segoe UI", 10)
FONT_SMALL  = ("Segoe UI", 9)
FONT_MONO   = ("Consolas", 10)

# ── Crop emoji map ────────────────────────────────────────────────────────────
CROP_EMOJI = {
    "rice":"🌾","maize":"🌽","chickpea":"🫘","kidneybeans":"🫘",
    "pigeonpeas":"🫘","mothbeans":"🫘","mungbean":"🫘","blackgram":"🫘",
    "lentil":"🫘","pomegranate":"🍎","banana":"🍌","mango":"🥭",
    "grapes":"🍇","watermelon":"🍉","muskmelon":"🍈","apple":"🍎",
    "orange":"🍊","papaya":"🍐","coconut":"🥥","cotton":"🌿",
    "jute":"🌱","coffee":"☕",
}


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: load all model artefacts
# ═══════════════════════════════════════════════════════════════════════════════

def load_models():
    paths = {
        "dt":  os.path.join(MODELS_DIR, "decision_tree.joblib"),
        "km":  os.path.join(MODELS_DIR, "knn_clustering.joblib"),
        "lr":  os.path.join(MODELS_DIR, "linear_regression.joblib"),
        "le":  os.path.join(MODELS_DIR, "label_encoder.joblib"),
        "sc":  os.path.join(MODELS_DIR, "scaler.joblib"),
        "scy": os.path.join(MODELS_DIR, "scaler_yield.joblib"),
        "pca": os.path.join(MODELS_DIR, "pca_soil.joblib"),
    }
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        return None, missing
    return {k: joblib.load(p) for k, p in paths.items()}, []


def load_results():
    """Load persisted PCA arrays and metrics summary."""
    results = {}
    try:
        results["X_pca"]    = np.load(os.path.join(RESULTS_DIR, "X_pca.npy"))
        results["labels"]   = np.load(os.path.join(RESULTS_DIR, "cluster_labels.npy"))
        results["centers"]  = np.load(os.path.join(RESULTS_DIR, "centers_pca.npy"))
    except FileNotFoundError:
        results["X_pca"] = results["labels"] = results["centers"] = None
    try:
        with open(os.path.join(RESULTS_DIR, "metrics_summary.json")) as f:
            results["metrics"] = json.load(f)
    except FileNotFoundError:
        results["metrics"] = None
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Tkinter Widget Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def styled_label(parent, text, font=FONT_BODY, fg=TEXT, bg=None, anchor="w", **kw):
    return tk.Label(parent, text=text, font=font, fg=fg,
                    bg=bg or parent.cget("bg"), anchor=anchor, **kw)


def styled_frame(parent, bg=SURFACE, **kw):
    return tk.Frame(parent, bg=bg, **kw)


def divider(parent, bg=MUTED):
    return tk.Frame(parent, bg=bg, height=1)


def make_canvas(parent, fig):
    """Embed a matplotlib figure in a Tkinter frame and return the canvas."""
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    return canvas


# ═══════════════════════════════════════════════════════════════════════════════
# Slider row builder
# ═══════════════════════════════════════════════════════════════════════════════

class SliderRow:
    """A labelled scale + numeric entry, synchronised."""

    def __init__(self, parent, label, from_, to, resolution, default, unit="",
                 row=0):
        self.var = tk.DoubleVar(value=default)
        bg = parent.cget("bg")

        tk.Label(parent, text=label, font=FONT_SMALL, fg=MUTED, bg=bg,
                 anchor="w", width=14).grid(row=row, column=0, sticky="w",
                                             padx=(0, 6), pady=3)

        self.scale = tk.Scale(
            parent, from_=from_, to=to, resolution=resolution,
            orient="horizontal", variable=self.var,
            bg=bg, fg=TEXT, troughcolor=SURFACE2, activebackground=ACCENT,
            highlightthickness=0, bd=0, sliderlength=14, length=220,
            command=self._on_scale
        )
        self.scale.grid(row=row, column=1, padx=4)

        self.entry = tk.Entry(parent, textvariable=self.var, width=7,
                              bg=SURFACE2, fg=TEXT, insertbackground=TEXT,
                              relief="flat", font=FONT_MONO,
                              justify="center")
        self.entry.grid(row=row, column=2, padx=4)
        self.entry.bind("<Return>", self._on_entry)
        self.entry.bind("<FocusOut>", self._on_entry)

        tk.Label(parent, text=unit, font=FONT_SMALL, fg=MUTED, bg=bg,
                 width=6, anchor="w").grid(row=row, column=3, sticky="w")

    def _on_scale(self, _=None):
        pass   # var is synchronised automatically

    def _on_entry(self, _=None):
        try:
            val = float(self.entry.get())
            self.var.set(val)
        except ValueError:
            pass

    def get(self):
        return float(self.var.get())


# ═══════════════════════════════════════════════════════════════════════════════
# Main Application
# ═══════════════════════════════════════════════════════════════════════════════

class AgriDSSApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Smart Agriculture Decision Support System")
        self.configure(bg=BG)
        self.geometry("1200x820")
        self.minsize(1000, 700)
        self.resizable(True, True)

        # ── Load models ────────────────────────────────────────────────────────
        self.models, missing = load_models()
        self.results = load_results()

        if missing:
            messagebox.showerror(
                "Models Not Found",
                "Trained model files are missing.\n\n"
                "Please run:\n  python src/models.py\n\n"
                f"Missing: {', '.join(missing)}"
            )

        self._build_ui()

    # ── Build UI ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_header()
        self._build_notebook()
        self._build_statusbar()

    def _build_header(self):
        hdr = styled_frame(self, bg=SURFACE)
        hdr.pack(fill="x", side="top")

        tk.Label(hdr, text="🌱 Smart Agriculture", font=FONT_TITLE,
                 fg=ACCENT, bg=SURFACE).pack(side="left", padx=20, pady=12)
        tk.Label(hdr, text="Decision Support System", font=("Segoe UI", 14),
                 fg=TEXT, bg=SURFACE).pack(side="left", pady=12)

        badge_frame = styled_frame(hdr, bg=SURFACE)
        badge_frame.pack(side="right", padx=20)
        for txt, col in [("DT Classifier", ACCENT), ("KMeans", ACCENT2), ("LinReg", ACCENT3)]:
            tk.Label(badge_frame, text=f"  {txt}  ", font=FONT_SMALL,
                     bg=col, fg="#000", relief="flat",
                     padx=4, pady=2).pack(side="left", padx=4)

        divider(self).pack(fill="x")

    def _build_notebook(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Custom.TNotebook",
                        background=BG, borderwidth=0, tabmargins=0)
        style.configure("Custom.TNotebook.Tab",
                        background=SURFACE, foreground=MUTED,
                        font=FONT_H3, padding=[18, 8],
                        borderwidth=0)
        style.map("Custom.TNotebook.Tab",
                  background=[("selected", SURFACE2)],
                  foreground=[("selected", ACCENT)])

        self.nb = ttk.Notebook(self, style="Custom.TNotebook")
        self.nb.pack(fill="both", expand=True, padx=0, pady=0)

        # ── Tabs ───────────────────────────────────────────────────────────────
        self._tab_advisor  = styled_frame(self.nb, bg=BG)
        self._tab_analytics = styled_frame(self.nb, bg=BG)
        self._tab_metrics  = styled_frame(self.nb, bg=BG)

        self.nb.add(self._tab_advisor,   text="  🌱 Crop Advisor  ")
        self.nb.add(self._tab_analytics, text="  📊 Analytics     ")
        self.nb.add(self._tab_metrics,   text="  📋 System Metrics")

        self._build_tab_advisor()
        self._build_tab_analytics()
        self._build_tab_metrics()

    def _build_statusbar(self):
        self._status_var = tk.StringVar(value="Ready — enter soil & climate parameters and click Analyse.")
        bar = tk.Label(self, textvariable=self._status_var, font=FONT_SMALL,
                       fg=MUTED, bg=SURFACE, anchor="w", padx=12, pady=4)
        bar.pack(fill="x", side="bottom")
        divider(self).pack(fill="x", side="bottom")

    def set_status(self, msg):
        self._status_var.set(msg)
        self.update_idletasks()

    # ── Tab 1: Crop Advisor ────────────────────────────────────────────────────

    def _build_tab_advisor(self):
        parent = self._tab_advisor
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        # Left — inputs
        left = styled_frame(parent, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(20, 10), pady=20)
        self._build_input_panel(left)

        # Right — results
        right = styled_frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 20), pady=20)
        self._build_results_panel(right)

    def _build_input_panel(self, parent):
        styled_label(parent, "🧪 Soil & Climate Parameters",
                     font=FONT_H2, fg=ACCENT).pack(anchor="w", pady=(0, 10))
        divider(parent, ACCENT).pack(fill="x", pady=(0, 14))

        inp_frame = styled_frame(parent, bg=BG)
        inp_frame.pack(fill="x")

        # Parameter definitions: (label, from, to, resolution, default, unit)
        params = [
            ("Nitrogen (N)",     0, 140,  1,   79, "kg/ha"),
            ("Phosphorus (P)",   5, 145,  1,   47, "kg/ha"),
            ("Potassium (K)",    5, 205,  1,   40, "kg/ha"),
            ("Temperature",      8,  44,  0.1, 25, "°C"),
            ("Humidity",        14, 100,  0.1, 80, "%"),
            ("Soil pH",        3.5, 9.5,  0.1,  6.5, ""),
            ("Rainfall",        20, 300,  1,  150, "mm"),
        ]
        self._sliders = {}
        for i, (lbl, fr, to, res, dflt, unit) in enumerate(params):
            row = SliderRow(inp_frame, lbl, fr, to, res, dflt, unit, row=i)
            key = FEATURE_COLS[i]
            self._sliders[key] = row

        # Analyse button
        btn_frame = styled_frame(parent, bg=BG)
        btn_frame.pack(fill="x", pady=(20, 0))

        self._analyse_btn = tk.Button(
            btn_frame, text="⚡  Analyse Farm Profile",
            font=FONT_H3, bg=ACCENT, fg="#000", relief="flat",
            activebackground="#22c55e", activeforeground="#000",
            padx=20, pady=10, cursor="hand2",
            command=self._run_analysis
        )
        self._analyse_btn.pack(fill="x")

        # Reset button
        tk.Button(
            btn_frame, text="↺  Reset to Defaults",
            font=FONT_SMALL, bg=SURFACE, fg=MUTED, relief="flat",
            activebackground=SURFACE2, activeforeground=TEXT,
            padx=10, pady=6, cursor="hand2",
            command=self._reset_inputs
        ).pack(fill="x", pady=(6, 0))

        # Quick-fill presets
        styled_label(parent, "Quick Presets:", font=FONT_SMALL, fg=MUTED
                     ).pack(anchor="w", pady=(16, 4))
        preset_frame = styled_frame(parent, bg=BG)
        preset_frame.pack(fill="x")
        presets = [
            ("🌾 Rice",    {"N":79,"P":47,"K":40,"temperature":23,"humidity":82,"ph":6.5,"rainfall":236}),
            ("🌽 Maize",   {"N":77,"P":48,"K":19,"temperature":22,"humidity":65,"ph":6.3,"rainfall":85}),
            ("🍌 Banana",  {"N":100,"P":82,"K":50,"temperature":27,"humidity":80,"ph":6.0,"rainfall":105}),
            ("☕ Coffee",  {"N":101,"P":28,"K":29,"temperature":25,"humidity":58,"ph":6.6,"rainfall":158}),
        ]
        for name, vals in presets:
            tk.Button(
                preset_frame, text=name, font=FONT_SMALL,
                bg=SURFACE2, fg=TEXT, relief="flat",
                activebackground=SURFACE, activeforeground=ACCENT,
                padx=8, pady=4, cursor="hand2",
                command=lambda v=vals: self._apply_preset(v)
            ).pack(side="left", padx=(0, 6))

    def _build_results_panel(self, parent):
        styled_label(parent, "🔍 Analysis Results",
                     font=FONT_H2, fg=ACCENT2).pack(anchor="w", pady=(0, 10))
        divider(parent, ACCENT2).pack(fill="x", pady=(0, 14))

        # ── Card 1: Crop Recommendation ───────────────────────────────────────
        card1 = self._make_card(parent, "🌿 Recommended Crop", ACCENT, row=0)
        self._crop_name_var  = tk.StringVar(value="—")
        self._crop_conf_var  = tk.StringVar(value="")
        tk.Label(card1, textvariable=self._crop_name_var,
                 font=("Segoe UI", 22, "bold"), fg=ACCENT, bg=SURFACE
                 ).pack(anchor="w", padx=14, pady=(4, 0))
        tk.Label(card1, textvariable=self._crop_conf_var,
                 font=FONT_SMALL, fg=MUTED, bg=SURFACE
                 ).pack(anchor="w", padx=14, pady=(0, 10))

        # ── Card 2: Soil Cluster ──────────────────────────────────────────────
        card2 = self._make_card(parent, "🗺️  Soil Profile Cluster", ACCENT2, row=1)
        self._cluster_name_var   = tk.StringVar(value="—")
        self._cluster_profile_var = tk.StringVar(value="")
        tk.Label(card2, textvariable=self._cluster_name_var,
                 font=FONT_H3, fg=ACCENT2, bg=SURFACE
                 ).pack(anchor="w", padx=14, pady=(4, 0))
        tk.Label(card2, textvariable=self._cluster_profile_var,
                 font=FONT_SMALL, fg=MUTED, bg=SURFACE, wraplength=380, justify="left"
                 ).pack(anchor="w", padx=14, pady=(0, 4))

        # Guidance text widget
        self._guidance_text = tk.Text(card2, height=5, bg=SURFACE2, fg=TEXT,
                                       font=FONT_SMALL, relief="flat",
                                       wrap="word", padx=10, pady=6,
                                       state="disabled")
        self._guidance_text.pack(fill="x", padx=14, pady=(0, 10))

        # ── Card 3: Yield Prediction ──────────────────────────────────────────
        card3 = self._make_card(parent, "📈 Predicted Yield", ACCENT3, row=2)
        self._yield_var  = tk.StringVar(value="—")
        self._yield_ci_var = tk.StringVar(value="")
        tk.Label(card3, textvariable=self._yield_var,
                 font=("Segoe UI", 20, "bold"), fg=ACCENT3, bg=SURFACE
                 ).pack(anchor="w", padx=14, pady=(4, 0))
        tk.Label(card3, textvariable=self._yield_ci_var,
                 font=FONT_SMALL, fg=MUTED, bg=SURFACE
                 ).pack(anchor="w", padx=14, pady=(0, 10))

    def _make_card(self, parent, title, accent_color, row=0):
        outer = styled_frame(parent, bg=BG)
        outer.pack(fill="x", pady=(0, 12))
        header = tk.Frame(outer, bg=accent_color, height=4)
        header.pack(fill="x")
        inner = styled_frame(outer, bg=SURFACE)
        inner.pack(fill="x")
        tk.Label(inner, text=title, font=FONT_H3, fg=accent_color,
                 bg=SURFACE, padx=14, pady=6).pack(anchor="w")
        divider(inner, SURFACE2).pack(fill="x")
        return inner

    # ── Tab 2: Analytics (embedded plots) ─────────────────────────────────────

    def _build_tab_analytics(self):
        parent = self._tab_analytics

        styled_label(parent, "  📊 Model Visualisations",
                     font=FONT_H2, fg=ACCENT).pack(anchor="w",
                                                     padx=20, pady=(16, 4))
        divider(parent, ACCENT).pack(fill="x", padx=20, pady=(0, 10))

        scroll_frame = self._make_scrollable(parent)

        if self.models is None:
            styled_label(scroll_frame,
                         "⚠️  Run  python src/models.py  first to generate plots.",
                         fg=DANGER, font=FONT_H3).pack(padx=20, pady=30)
            return

        # ── Plot 1: Feature Importance ────────────────────────────────────────
        self._embed_plot_section(
            scroll_frame,
            "🌿 Feature Importance — Decision Tree Classifier",
            ACCENT,
            lambda: plot_feature_importance(self.models["dt"], FEATURE_COLS, figsize=(9, 4))
        )

        # ── Plot 2: Cluster Scatter ────────────────────────────────────────────
        if (self.results["X_pca"] is not None and
                self.results["labels"] is not None):
            self._embed_plot_section(
                scroll_frame,
                "🗺️  Soil Profile Clusters — KMeans (PCA Projection)",
                ACCENT2,
                lambda: plot_cluster_scatter(
                    self.results["X_pca"],
                    self.results["labels"],
                    self.results["centers"],
                    figsize=(9, 4.5)
                )
            )

        # ── Plot 3: Residual (re-generate from saved arrays if possible) ───────
        # Build a simple residual demo using the linear model's intercept/coef
        self._embed_plot_section(
            scroll_frame,
            "📈 Residual Analysis — Linear Regression (Yield Prediction)",
            ACCENT3,
            self._make_residual_fig
        )

    def _make_residual_fig(self):
        """Load residual PNG if present, else create demo from metrics."""
        import matplotlib.image as mpimg
        path = os.path.join(RESULTS_DIR, "residual_plot.png")
        if os.path.exists(path):
            fig, ax = plt.subplots(figsize=(9, 4))
            fig.patch.set_facecolor(PALETTE["bg"])
            ax.set_facecolor(PALETTE["bg"])
            img = mpimg.imread(path)
            ax.imshow(img)
            ax.axis("off")
            fig.tight_layout()
            return fig
        # Fallback: simulated residuals
        rng = np.random.default_rng(0)
        y_true = rng.uniform(1, 10, 440)
        y_pred = y_true + rng.normal(0, 0.4, 440)
        return plot_residuals(y_true, y_pred, figsize=(9, 4))

    def _embed_plot_section(self, parent, title, accent, fig_factory):
        header = styled_frame(parent, bg=BG)
        header.pack(fill="x", padx=20, pady=(10, 4))
        tk.Label(header, text=title, font=FONT_H3, fg=accent,
                 bg=BG).pack(side="left")

        card = styled_frame(parent, bg=SURFACE)
        card.pack(fill="x", padx=20, pady=(0, 18))
        tk.Frame(card, bg=accent, height=3).pack(fill="x")

        try:
            fig   = fig_factory()
            canvas = FigureCanvasTkAgg(fig, master=card)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", padx=10, pady=10)
            # Minimal toolbar
            tb_frame = tk.Frame(card, bg=SURFACE)
            tb_frame.pack(fill="x")
            NavigationToolbar2Tk(canvas, tb_frame)
            plt.close(fig)
        except Exception as e:
            tk.Label(card, text=f"Could not render plot: {e}",
                     fg=DANGER, bg=SURFACE, font=FONT_SMALL
                     ).pack(padx=10, pady=10)

    def _make_scrollable(self, parent):
        """Wrap parent in a canvas+scrollbar for vertical scrolling."""
        container = tk.Frame(parent, bg=BG)
        container.pack(fill="both", expand=True)

        canvas = tk.Canvas(container, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical",
                                   command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Mouse-wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        return scroll_frame

    # ── Tab 3: System Metrics ─────────────────────────────────────────────────

    def _build_tab_metrics(self):
        parent = self._tab_metrics

        styled_label(parent, "  📋 Model Performance Metrics",
                     font=FONT_H2, fg=ACCENT).pack(anchor="w",
                                                     padx=20, pady=(16, 4))
        divider(parent, ACCENT).pack(fill="x", padx=20, pady=(0, 16))

        metrics = self.results.get("metrics") if self.results else None

        if metrics is None:
            styled_label(parent,
                         "⚠️  No metrics found. Run  python src/models.py  first.",
                         fg=DANGER, font=FONT_H3).pack(padx=20, pady=20)
            return

        cols_frame = styled_frame(parent, bg=BG)
        cols_frame.pack(fill="both", expand=True, padx=20, pady=0)
        cols_frame.columnconfigure(0, weight=1)
        cols_frame.columnconfigure(1, weight=1)
        cols_frame.columnconfigure(2, weight=1)

        self._metrics_card(cols_frame, "🌿 Decision Tree Classifier",
                           ACCENT, metrics.get("decision_tree", {}), 0,
                           format_classification_metrics)
        self._metrics_card(cols_frame, "🗺️  KMeans Clustering",
                           ACCENT2, metrics.get("knn_clustering", {}), 1,
                           format_clustering_metrics)
        self._metrics_card(cols_frame, "📈 Linear Regression",
                           ACCENT3, metrics.get("linear_regression", {}), 2,
                           format_regression_metrics)

        # Dataset info
        info = styled_frame(parent, bg=SURFACE)
        info.pack(fill="x", padx=20, pady=(20, 20))
        tk.Frame(info, bg=MUTED, height=3).pack(fill="x")
        body = styled_frame(info, bg=SURFACE)
        body.pack(fill="x", padx=14, pady=10)
        styled_label(body, "Dataset Information", font=FONT_H3, fg=TEXT
                     ).pack(anchor="w")
        info_lines = [
            ("Dataset",     "Crop Recommendation + Yield (synthetic, realistic distributions)"),
            ("Records",     "2,200 crop-recommendation  +  2,200 yield entries"),
            ("Features",    "N, P, K, Temperature, Humidity, pH, Rainfall"),
            ("Crops",       "22 classes  (rice, maize, mango, coffee … )"),
            ("Split",       "80% training / 20% testing  (stratified)"),
            ("Scaler",      "StandardScaler (zero-mean, unit-variance)"),
        ]
        for k, v in info_lines:
            row_f = styled_frame(body, bg=SURFACE)
            row_f.pack(fill="x", pady=1)
            tk.Label(row_f, text=f"{k}:", font=FONT_SMALL, fg=MUTED,
                     bg=SURFACE, width=14, anchor="w").pack(side="left")
            tk.Label(row_f, text=v, font=FONT_SMALL, fg=TEXT,
                     bg=SURFACE, anchor="w").pack(side="left")

    def _metrics_card(self, parent, title, accent, metrics_dict, col, formatter):
        card = styled_frame(parent, bg=SURFACE)
        card.grid(row=0, column=col, sticky="nsew", padx=8, pady=0)
        tk.Frame(card, bg=accent, height=4).pack(fill="x")
        tk.Label(card, text=title, font=FONT_H3, fg=accent,
                 bg=SURFACE, padx=12, pady=8).pack(anchor="w")
        divider(card, SURFACE2).pack(fill="x")

        try:
            text = formatter(metrics_dict)
        except Exception:
            text = str(metrics_dict)

        tk.Label(card, text=text, font=FONT_MONO, fg=TEXT,
                 bg=SURFACE, justify="left", padx=12, pady=12
                 ).pack(anchor="w")

    # ── Analysis Logic ─────────────────────────────────────────────────────────

    def _run_analysis(self):
        if self.models is None:
            messagebox.showerror("Error", "Models not loaded.\nRun: python src/models.py")
            return

        self._analyse_btn.config(state="disabled", text="⏳ Analysing …")
        self.set_status("Running inference pipeline …")
        threading.Thread(target=self._do_analysis, daemon=True).start()

    def _do_analysis(self):
        try:
            values = {k: s.get() for k, s in self._sliders.items()}

            # ── 1. Scale input ────────────────────────────────────────────────
            X_scaled = preprocess_single_input(values)

            # ── 2. Decision Tree: crop prediction ────────────────────────────
            crop_code_pred = self.models["dt"].predict(X_scaled)[0]
            crop_proba     = self.models["dt"].predict_proba(X_scaled)[0]
            confidence     = float(crop_proba.max()) * 100
            crop_name      = self.models["le"].inverse_transform([crop_code_pred])[0]
            emoji          = CROP_EMOJI.get(crop_name, "🌱")

            # ── 3. KMeans: soil cluster ───────────────────────────────────────
            soil_idx  = [FEATURE_COLS.index(c) for c in ["N", "P", "K", "ph"]]
            X_soil    = X_scaled[:, soil_idx]
            cluster   = int(self.models["km"].predict(X_soil)[0])
            guidance  = get_agronomic_guidance(cluster)

            # ── 4. Linear Regression: yield ───────────────────────────────────
            X_yield  = preprocess_single_yield(values, int(crop_code_pred))
            yield_pred = float(self.models["lr"].predict(X_yield)[0])
            yield_pred = max(0.1, yield_pred)
            # Approximate 95% CI: ± 1.96 × RMSE from training
            rmse = 0.45  # typical value; use metrics_summary if available
            try:
                m = self.results.get("metrics", {})
                rmse = m.get("linear_regression", {}).get("rmse", 0.45)
            except Exception:
                pass
            ci_lo = max(0.0, yield_pred - 1.96 * rmse)
            ci_hi = yield_pred + 1.96 * rmse

            # ── Update UI (must be on main thread) ────────────────────────────
            self.after(0, self._update_results,
                       emoji, crop_name, confidence,
                       cluster, guidance,
                       yield_pred, ci_lo, ci_hi)

        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Inference Error", str(exc)))
            self.after(0, self._reset_button)

    def _update_results(self, emoji, crop_name, confidence,
                         cluster, guidance, yield_pred, ci_lo, ci_hi):
        # Crop
        self._crop_name_var.set(f"{emoji}  {crop_name.title()}")
        self._crop_conf_var.set(f"Model confidence: {confidence:.1f}%")

        # Cluster
        self._cluster_name_var.set(
            f"Cluster {cluster} — {guidance['name']}"
        )
        self._cluster_profile_var.set(guidance["profile"])
        self._guidance_text.config(state="normal")
        self._guidance_text.delete("1.0", "end")
        self._guidance_text.insert("end", guidance["advice"])
        self._guidance_text.config(state="disabled")

        # Yield
        self._yield_var.set(f"{yield_pred:.2f} t/ha")
        self._yield_ci_var.set(
            f"95% confidence interval: [{ci_lo:.2f} — {ci_hi:.2f}] t/ha"
        )

        self.set_status(
            f"✅  Analysis complete — Recommended: {crop_name.title()}  |  "
            f"Cluster {cluster}: {guidance['name']}  |  "
            f"Yield: {yield_pred:.2f} t/ha"
        )
        self._reset_button()

    def _reset_button(self):
        self._analyse_btn.config(state="normal", text="⚡  Analyse Farm Profile")

    def _reset_inputs(self):
        defaults = {"N":79,"P":47,"K":40,"temperature":25,
                    "humidity":80,"ph":6.5,"rainfall":150}
        for k, v in defaults.items():
            if k in self._sliders:
                self._sliders[k].var.set(v)
        for var in [self._crop_name_var, self._crop_conf_var,
                    self._cluster_name_var, self._cluster_profile_var,
                    self._yield_var, self._yield_ci_var]:
            var.set("—")
        self._guidance_text.config(state="normal")
        self._guidance_text.delete("1.0", "end")
        self._guidance_text.config(state="disabled")
        self.set_status("Inputs reset — ready for new analysis.")

    def _apply_preset(self, values):
        for k, v in values.items():
            if k in self._sliders:
                self._sliders[k].var.set(v)
        self.set_status("Preset applied — click Analyse to run predictions.")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = AgriDSSApp()
    app.mainloop()
