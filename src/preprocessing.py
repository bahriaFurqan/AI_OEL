"""
preprocessing.py
================
Data Engineering Layer for the Smart Agriculture Decision Support System.

Responsibilities:
  - Generate / load the agricultural dataset
  - Execute comprehensive preprocessing (imputation, outlier treatment,
    feature scaling, categorical encoding)
  - Persist the fitted scaler for inference re-use
  - Expose helper functions consumed by models.py and gui.py
"""

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

CROP_REC_CSV  = os.path.join(DATA_DIR, "crop_recommendation.csv")
CROP_YIELD_CSV = os.path.join(DATA_DIR, "crop_yield.csv")
SCALER_PATH   = os.path.join(MODELS_DIR, "scaler.joblib")
LABEL_ENC_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")

# ── Crop profiles (mean ± std for synthetic generation) ──────────────────────
# Format: [N, P, K, temperature, humidity, ph, rainfall]
CROP_PROFILES = {
    "rice":        ([79,47,40,23,82,6.5,236], [10,8,8,2,6,0.3,30]),
    "maize":       ([77,48,19,22,65,6.3,85],  [12,7,5,3,8,0.4,20]),
    "chickpea":    ([40,67,79,17,16,7.3,73],  [8,10,10,3,4,0.4,15]),
    "kidneybeans": ([20,67,20,18,21,5.8,105], [5,10,5,3,5,0.4,20]),
    "pigeonpeas":  ([20,67,20,27,49,5.8,149], [5,10,5,3,8,0.4,25]),
    "mothbeans":   ([21,47,20,28,53,6.9,53],  [5,8,5,3,8,0.3,10]),
    "mungbean":    ([20,47,20,28,86,6.9,49],  [5,8,5,3,6,0.3,10]),
    "blackgram":   ([40,67,19,29,64,7.1,68],  [8,10,5,3,8,0.3,15]),
    "lentil":      ([18,67,19,24,64,6.9,46],  [5,10,5,3,8,0.3,10]),
    "pomegranate": ([18,18,40,21,89,6.5,107], [5,5,8,3,6,0.4,20]),
    "banana":      ([100,82,50,27,80,6.0,105],[15,12,10,3,8,0.3,20]),
    "mango":       ([20,27,30,31,50,5.8,94],  [5,7,8,3,8,0.4,20]),
    "grapes":      ([23,132,200,24,82,6.0,69],[5,15,20,3,8,0.3,15]),
    "watermelon":  ([100,17,50,25,85,6.5,50], [15,5,10,3,6,0.3,10]),
    "muskmelon":   ([100,17,50,28,92,6.5,25], [15,5,10,3,6,0.3,8]),
    "apple":       ([20,134,199,22,92,5.9,113],[5,15,20,3,6,0.3,20]),
    "orange":      ([20,16,10,22,92,7.0,110], [5,5,5,3,6,0.3,20]),
    "papaya":      ([49,59,50,34,93,6.7,142], [8,10,10,3,5,0.3,25]),
    "coconut":     ([21,16,30,27,95,6.0,175], [5,5,8,3,5,0.3,30]),
    "cotton":      ([117,46,19,24,80,6.7,80], [15,8,5,3,8,0.3,15]),
    "jute":        ([78,46,39,25,80,6.7,175], [12,8,8,3,8,0.3,30]),
    "coffee":      ([101,28,29,25,58,6.6,158],[15,8,8,3,8,0.3,25]),
}

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL   = "label"
SAMPLES_PER_CROP = 100   # 22 crops × 100 = 2 200 rows


# ── Dataset generation ────────────────────────────────────────────────────────

def generate_crop_recommendation_dataset() -> pd.DataFrame:
    """Synthesise a crop-recommendation dataset with realistic distributions."""
    rng = np.random.default_rng(42)
    rows = []
    for crop, (means, stds) in CROP_PROFILES.items():
        for _ in range(SAMPLES_PER_CROP):
            N    = np.clip(rng.normal(means[0], stds[0]), 0, 140)
            P    = np.clip(rng.normal(means[1], stds[1]), 5, 145)
            K    = np.clip(rng.normal(means[2], stds[2]), 5, 205)
            temp = np.clip(rng.normal(means[3], stds[3]), 8,  44)
            hum  = np.clip(rng.normal(means[4], stds[4]), 14, 100)
            ph   = np.clip(rng.normal(means[5], stds[5]), 3.5, 9.5)
            rain = np.clip(rng.normal(means[6], stds[6]), 20, 300)
            rows.append([N, P, K, temp, hum, ph, rain, crop])
    df = pd.DataFrame(rows, columns=FEATURE_COLS + [TARGET_COL])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def generate_yield_dataset(crop_df: pd.DataFrame) -> pd.DataFrame:
    """
    Synthesise a crop-yield dataset (tons/hectare) correlated with soil/
    climate features to support Linear Regression.
    """
    rng = np.random.default_rng(7)
    df = crop_df.copy()

    # Encode crop label as ordinal for yield formula
    le = LabelEncoder()
    df["crop_code"] = le.fit_transform(df[TARGET_COL])

    # Deterministic base yield per crop (tons/ha)
    base_yield = {c: 2.0 + i * 0.4 for i, c in enumerate(sorted(CROP_PROFILES))}
    df["base"] = df[TARGET_COL].map(base_yield)

    # Yield influenced by N, rainfall, temperature (simplified agronomic model)
    noise   = rng.normal(0, 0.3, len(df))
    df["yield_tons_ha"] = (
        df["base"]
        + 0.02  * df["N"]
        + 0.005 * df["rainfall"]
        - 0.03  * (df["temperature"] - 25).abs()
        + noise
    ).clip(0.5, 12.0).round(2)

    yield_cols = FEATURE_COLS + ["crop_code", "yield_tons_ha"]
    return df[yield_cols]


# ── Preprocessing pipeline ────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Median imputation for numeric columns; mode for categoricals."""
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def treat_outliers_iqr(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """IQR-based Winsorisation (cap, not remove) to preserve row count."""
    df = df.copy()
    for col in cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)
    return df


def load_and_preprocess():
    """
    Master preprocessing function.
    Returns
    -------
    X_train, X_test, y_train, y_test           – for Decision Tree (classification)
    X_cluster                                   – for KMeans (soil features only)
    X_yield_train, X_yield_test,
    y_yield_train, y_yield_test                 – for Linear Regression
    label_encoder                               – fitted LabelEncoder
    scaler                                      – fitted StandardScaler
    crop_df                                     – full raw crop-recommendation DF
    """
    os.makedirs(DATA_DIR,   exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── 1. Load / generate datasets ──────────────────────────────────────────
    if not os.path.exists(CROP_REC_CSV):
        print("[preprocessing] Generating synthetic crop-recommendation dataset …")
        crop_df = generate_crop_recommendation_dataset()
        crop_df.to_csv(CROP_REC_CSV, index=False)
    else:
        print(f"[preprocessing] Loading {CROP_REC_CSV}")
        crop_df = pd.read_csv(CROP_REC_CSV)

    if not os.path.exists(CROP_YIELD_CSV):
        print("[preprocessing] Generating synthetic crop-yield dataset …")
        yield_df = generate_yield_dataset(crop_df)
        yield_df.to_csv(CROP_YIELD_CSV, index=False)
    else:
        print(f"[preprocessing] Loading {CROP_YIELD_CSV}")
        yield_df = pd.read_csv(CROP_YIELD_CSV)

    # ── 2. Missing-value imputation ───────────────────────────────────────────
    crop_df  = handle_missing_values(crop_df)
    yield_df = handle_missing_values(yield_df)

    # ── 3. Outlier treatment ──────────────────────────────────────────────────
    crop_df  = treat_outliers_iqr(crop_df,  FEATURE_COLS)
    yield_df = treat_outliers_iqr(yield_df, FEATURE_COLS)

    # ── 4. Label encoding ─────────────────────────────────────────────────────
    le = LabelEncoder()
    y_class = le.fit_transform(crop_df[TARGET_COL])
    joblib.dump(le, LABEL_ENC_PATH)

    # ── 5. Feature scaling ────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(crop_df[FEATURE_COLS])
    joblib.dump(scaler, SCALER_PATH)

    # ── 6. Train / test split (classification) ────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_class, test_size=0.2, random_state=42, stratify=y_class
    )

    # ── 7. Clustering matrix (soil-only features: N, P, K, ph) ───────────────
    soil_cols  = ["N", "P", "K", "ph"]
    soil_idx   = [FEATURE_COLS.index(c) for c in soil_cols]
    X_cluster  = X_scaled[:, soil_idx]

    # ── 8. Regression data ────────────────────────────────────────────────────
    reg_features = FEATURE_COLS + ["crop_code"]
    scaler_yield = StandardScaler()
    X_yield = scaler_yield.fit_transform(yield_df[reg_features])
    y_yield = yield_df["yield_tons_ha"].values
    X_yield_train, X_yield_test, y_yield_train, y_yield_test = train_test_split(
        X_yield, y_yield, test_size=0.2, random_state=42
    )
    joblib.dump(scaler_yield, os.path.join(MODELS_DIR, "scaler_yield.joblib"))

    print("[preprocessing] Pipeline complete.")
    return (
        X_train, X_test, y_train, y_test,
        X_cluster,
        X_yield_train, X_yield_test, y_yield_train, y_yield_test,
        le, scaler, crop_df
    )


# ── Inference helper (used by GUI) ────────────────────────────────────────────

def preprocess_single_input(values: dict) -> np.ndarray:
    """
    Scale a single user-input dict for classification / clustering inference.
    values keys: N, P, K, temperature, humidity, ph, rainfall
    """
    scaler = joblib.load(SCALER_PATH)
    row = np.array([[values[c] for c in FEATURE_COLS]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return scaler.transform(row)


def preprocess_single_yield(values: dict, crop_code: int) -> np.ndarray:
    """Scale a single user-input dict for yield regression inference."""
    scaler_yield = joblib.load(os.path.join(MODELS_DIR, "scaler_yield.joblib"))
    reg_features = FEATURE_COLS + ["crop_code"]
    vals = [values[c] for c in FEATURE_COLS] + [crop_code]
    row  = np.array([vals])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return scaler_yield.transform(row)


if __name__ == "__main__":
    load_and_preprocess()
