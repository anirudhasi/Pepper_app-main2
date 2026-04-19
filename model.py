"""
model.py — Pepper Price Forecasting Pipeline
Enhanced ensemble: GBM + RF + Ridge + XGBoost + LightGBM + ExtraTrees.
Validation-set weight optimisation selects the best combination per market/target.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# Optional boosting libraries (graceful fallback if not installed)
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# ── Constants ─────────────────────────────────────────────────────────────────
TARGETS       = ["Min", "Max", "Modal"]
CI_SIGMA      = 1.5
RANDOM_STATE  = 42
MIN_ROWS      = 30
TEST_DAYS     = 60
FORECAST_DAYS = 30
VAL_FRAC      = 0.20   # fraction of training set used for weight optimisation

WEATHER_FEATURES = [
    "avg_rainfall",
    "temperature_2m_min", "temperature_2m_max", "temperature_2m_avg",
    "rain_min", "rain_max", "rain_avg",
    "soil_temperature_0_to_7cm_min", "soil_temperature_0_to_7cm_max",
    "soil_temperature_0_to_7cm_avg",
    "soil_moisture_0_to_7cm_min", "soil_moisture_0_to_7cm_max",
    "soil_moisture_0_to_7cm_avg",
]

BASE_FEATURES = [
    "dayofyear", "month", "weekofyear", "year",
    "sin_doy", "cos_doy",
] + WEATHER_FEATURES

NUM_COLS = [
    "Min", "Max", "Modal", "Arrivals",
] + WEATHER_FEATURES


# ─────────────────────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────────────────────

def prepare_market_data(df: pd.DataFrame, market: str) -> pd.DataFrame | None:
    """Filter to one market, resolve duplicates, reindex daily, interpolate."""
    mdf = df[df["Market"] == market].sort_values("date").reset_index(drop=True)
    if mdf.empty:
        return None
    mdf = mdf.groupby("date").mean(numeric_only=True).reset_index()
    full_idx = pd.date_range(mdf["date"].min(), mdf["date"].max(), freq="D")
    mdf = mdf.set_index("date").reindex(full_idx)
    mdf.index.name = "date"
    mdf[NUM_COLS] = mdf[NUM_COLS].interpolate(method="time")
    # Forward/back fill any remaining edge NaNs
    mdf[NUM_COLS] = mdf[NUM_COLS].ffill().bfill()
    return mdf


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def build_features(mdf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Add lag, EMA, momentum, rolling-stat, calendar, cyclical, and weather features.
    Returns (enriched_df, feature_sets).
    """
    mdf = mdf.copy()

    # Calendar
    mdf["dayofyear"]  = mdf.index.dayofyear
    mdf["month"]      = mdf.index.month
    mdf["weekofyear"] = mdf.index.isocalendar().week.astype(int)
    mdf["year"]       = mdf.index.year
    mdf["sin_doy"]    = np.sin(2 * np.pi * mdf["dayofyear"] / 365)
    mdf["cos_doy"]    = np.cos(2 * np.pi * mdf["dayofyear"] / 365)

    # Quarter dummies (captures quarterly harvest cycles)
    mdf["quarter"] = mdf.index.quarter

    per_target_extra = []
    for col in TARGETS:
        s = mdf[col]

        # Lags: 1, 3, 7, 14, 21, 30, 45, 60, 90, 365
        for lag in [1, 3, 7, 14, 21, 30, 45, 60, 90]:
            mdf[f"{col}_lag_{lag}"] = s.shift(lag)
        mdf[f"{col}_lag_365"] = s.shift(365)

        # Rolling statistics (7, 14, 30, 60)
        for w in [7, 14, 30, 60]:
            shifted = s.shift(1)
            mdf[f"{col}_roll_mean_{w}"] = shifted.rolling(w).mean()
            mdf[f"{col}_roll_std_{w}"]  = shifted.rolling(w).std()

        # EMA (exponential moving averages)
        for span in [7, 14, 30]:
            mdf[f"{col}_ema_{span}"] = s.shift(1).ewm(span=span, adjust=False).mean()

        # Momentum: % change over 7 and 30 days
        mdf[f"{col}_mom_7"]  = (s - s.shift(7))  / s.shift(7).replace(0, np.nan) * 100
        mdf[f"{col}_mom_30"] = (s - s.shift(30)) / s.shift(30).replace(0, np.nan) * 100

        per_target_extra += [
            f"{col}_mom_7", f"{col}_mom_30",
        ]

    # Price spread (Max − Min) — useful co-variate for all targets
    mdf["spread"] = mdf["Max"] - mdf["Min"]
    mdf["spread_lag_7"] = mdf["spread"].shift(7)

    mdf.dropna(inplace=True)

    feature_sets = {}
    for col in TARGETS:
        lags  = ([f"{col}_lag_{l}" for l in [1, 3, 7, 14, 21, 30, 45, 60, 90]]
                 + [f"{col}_lag_365"])
        rolls = ([f"{col}_roll_mean_{w}" for w in [7, 14, 30, 60]]
                 + [f"{col}_roll_std_{w}"  for w in [7, 14, 30, 60]])
        emas  = [f"{col}_ema_{s}" for s in [7, 14, 30]]
        moms  = [f"{col}_mom_7", f"{col}_mom_30"]
        spread_feats = ["spread", "spread_lag_7", "quarter"]

        feature_sets[col] = BASE_FEATURES + lags + rolls + emas + moms + spread_feats

    return mdf, feature_sets


# ─────────────────────────────────────────────────────────────────────────────
# Model helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_models(n: int):
    """Instantiate all candidate models. Returns an ordered dict {name: model}."""
    n_est = 300 if n > 600 else (200 if n > 200 else 100)
    lr    = 0.05 if n > 600 else 0.10
    n_est_xgb = min(n_est, 200)

    models = {
        "GBM":  GradientBoostingRegressor(
            n_estimators=n_est, max_depth=4, learning_rate=lr,
            subsample=0.8, random_state=RANDOM_STATE),
        "RF":   RandomForestRegressor(
            n_estimators=n_est, max_depth=10,
            random_state=RANDOM_STATE, n_jobs=-1),
        "ET":   ExtraTreesRegressor(
            n_estimators=n_est, max_depth=10,
            random_state=RANDOM_STATE, n_jobs=-1),
        "Ridge": Ridge(alpha=10),
    }
    if HAS_XGB:
        models["XGB"] = XGBRegressor(
            n_estimators=n_est_xgb, max_depth=4, learning_rate=lr,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, verbosity=0, n_jobs=-1)
    if HAS_LGB:
        models["LGB"] = LGBMRegressor(
            n_estimators=n_est_xgb, max_depth=4, learning_rate=lr,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)
    return models


def _optimise_weights(val_preds: dict, y_val: np.ndarray) -> dict:
    """
    Inverse-MAE weighting on the validation set.
    Lower MAE → higher weight. Returns a normalised weight dict.
    """
    maes = {name: mean_absolute_error(y_val, p) for name, p in val_preds.items()}
    # Guard against perfect predictions
    inv = {name: 1.0 / max(mae, 1e-6) for name, mae in maes.items()}
    total = sum(inv.values())
    weights = {name: inv[name] / total for name in inv}
    return weights, maes


def train_ensemble(X_tr, y_tr, X_val, y_val):
    """
    Train all candidate models on X_tr/y_tr, derive weights from X_val/y_val.
    Returns (fitted_models, weights, val_maes).
    """
    n = len(X_tr)
    candidates = _build_models(n)

    fitted = {}
    val_preds = {}
    for name, mdl in candidates.items():
        mdl.fit(X_tr, y_tr)
        fitted[name] = mdl
        val_preds[name] = mdl.predict(X_val)

    weights, val_maes = _optimise_weights(val_preds, y_val)
    return fitted, weights, val_maes


def ensemble_predict(fitted_models: dict, weights: dict, X) -> np.ndarray:
    if hasattr(X, 'ndim') and X.ndim == 1:
        X = X.reshape(1, -1)
    # Replace any NaN values with 0 (scaled features; 0 ≈ mean)
    X = np.nan_to_num(X, nan=0.0)
    preds = np.zeros(X.shape[0])
    for name, mdl in fitted_models.items():
        preds += weights[name] * mdl.predict(X)
    return preds


# ─────────────────────────────────────────────────────────────────────────────
# Recursive forecast
# ─────────────────────────────────────────────────────────────────────────────

def recursive_forecast(target_col, fitted_models, weights, scaler,
                       feature_list, base_series, n_days=30):
    """One-step-ahead recursive forecast for `n_days`."""
    simulated = base_series.copy()
    last_date  = simulated.index[-1]
    fc_dates   = pd.date_range(last_date + pd.Timedelta("1D"), periods=n_days, freq="D")
    fc_prices  = []

    # Pre-compute spread series for lags
    sim_spread = simulated["Max"] - simulated["Min"]

    for fd in fc_dates:
        ser = simulated[target_col]
        spread = sim_spread

        def _safe(series, k):
            idx_pos = len(series) - k
            if idx_pos < 0:
                return series.mean()
            return float(series.iloc[idx_pos])

        def _roll_mean(series, k):
            return float(series.iloc[-k:].mean()) if len(series) >= k else float(series.mean())

        def _roll_std(series, k):
            return float(series.iloc[-k:].std()) if len(series) >= k else 0.0

        def _ema(series, span):
            return float(series.ewm(span=span, adjust=False).mean().iloc[-1])

        def _mom(series, k):
            if len(series) < k + 1:
                return 0.0
            base = float(series.iloc[-k])
            if base == 0:
                return 0.0
            return (float(series.iloc[-1]) - base) / base * 100

        # Weather: use rolling averages of recent history as proxies
        def _weather_avg(col, k=30):
            vals = simulated[col].dropna().iloc[-k:]
            return float(vals.mean()) if len(vals) > 0 else 0.0

        row = {
            "dayofyear":  fd.dayofyear,
            "month":      fd.month,
            "weekofyear": fd.isocalendar()[1],
            "year":       fd.year,
            "quarter":    (fd.month - 1) // 3 + 1,
            "sin_doy":    np.sin(2 * np.pi * fd.dayofyear / 365),
            "cos_doy":    np.cos(2 * np.pi * fd.dayofyear / 365),
        }
        # All weather features
        for wf in WEATHER_FEATURES:
            row[wf] = _weather_avg(wf, 30)

        # Lag features
        for lag in [1, 3, 7, 14, 21, 30, 45, 60, 90]:
            row[f"{target_col}_lag_{lag}"] = _safe(ser, lag)
        row[f"{target_col}_lag_365"] = _safe(ser, 365)

        # Rolling statistics
        for w in [7, 14, 30, 60]:
            row[f"{target_col}_roll_mean_{w}"] = _roll_mean(ser, w)
            row[f"{target_col}_roll_std_{w}"]  = _roll_std(ser, w)

        # EMA
        for span in [7, 14, 30]:
            row[f"{target_col}_ema_{span}"] = _ema(ser, span)

        # Momentum
        row[f"{target_col}_mom_7"]  = _mom(ser, 7)
        row[f"{target_col}_mom_30"] = _mom(ser, 30)

        # Spread features
        row["spread"] = float(spread.iloc[-1]) if len(spread) > 0 else 0.0
        row["spread_lag_7"] = float(spread.iloc[-7]) if len(spread) >= 7 else row["spread"]

        X_new = scaler.transform(pd.DataFrame([row])[feature_list])
        p = ensemble_predict(fitted_models, weights, X_new)[0]
        fc_prices.append(p)

        # Update simulated series
        new_full = {c: np.nan for c in simulated.columns}
        new_full.update(row)
        new_full[target_col] = p
        new_row_df = pd.DataFrame(new_full, index=[fd])
        simulated = pd.concat([simulated, new_row_df])
        # Keep spread in sync
        sim_spread = simulated["Max"] - simulated["Min"]

    return fc_dates, np.array(fc_prices)


# ─────────────────────────────────────────────────────────────────────────────
# Master pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(df: pd.DataFrame, market: str) -> dict | None:
    """
    Full pipeline for one market: prepare → features → split → train → eval → forecast.
    Returns a result dict or None if the market has insufficient data.
    """
    mdf = prepare_market_data(df, market)
    if mdf is None:
        return None

    mdf, feature_sets = build_features(mdf)
    if len(mdf) < MIN_ROWS:
        return {"status": "insufficient_data", "rows": len(mdf), "market": market}

    # Train / test split
    test_n = min(TEST_DAYS, len(mdf) // 4)
    cutoff  = mdf.index[-test_n]
    train   = mdf[mdf.index <= cutoff]
    test    = mdf[mdf.index >  cutoff]

    if len(train) < 20 or len(test) < 5:
        return {"status": "insufficient_data", "rows": len(mdf), "market": market}

    # Within-train validation split for weight optimisation
    val_n   = max(10, int(len(train) * VAL_FRAC))
    train_sub = train.iloc[:-val_n]
    val_sub   = train.iloc[-val_n:]

    if len(train_sub) < 10:
        train_sub = train.iloc[:int(len(train) * 0.8)]
        val_sub   = train.iloc[int(len(train) * 0.8):]

    models_dict   = {}
    weights_dict  = {}
    scalers_dict  = {}
    metrics_dict  = {}
    val_maes_dict = {}
    test_preds    = {}
    resid_stds    = {}
    forecasts     = {}
    fi_dict       = {}

    for col in TARGETS:
        feats = feature_sets[col]
        sc = StandardScaler()

        X_tr_sub  = sc.fit_transform(train_sub[feats])
        X_val_sub = sc.transform(val_sub[feats])
        y_tr_sub  = train_sub[col].values
        y_val_sub = val_sub[col].values

        # Train with weight optimisation
        fitted, weights, val_maes = train_ensemble(
            X_tr_sub, y_tr_sub, X_val_sub, y_val_sub)

        # Re-fit all models on FULL training set using same weights
        sc_full = StandardScaler()
        X_tr_full = sc_full.fit_transform(train[feats])
        y_tr_full = train[col].values

        fitted_full = {}
        for name, mdl in fitted.items():
            import copy
            mdl_clone = copy.deepcopy(mdl)
            mdl_clone.fit(X_tr_full, y_tr_full)
            fitted_full[name] = mdl_clone

        scalers_dict[col]  = sc_full
        models_dict[col]   = fitted_full
        weights_dict[col]  = weights
        val_maes_dict[col] = val_maes

        # Test-set evaluation
        X_te = sc_full.transform(test[feats])
        y_pred = ensemble_predict(fitted_full, weights, X_te)
        y_true = test[col].values
        test_preds[col] = y_pred

        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100
        resid_std = np.std(y_true - y_pred)
        resid_stds[col] = resid_std

        metrics_dict[col] = {
            "MAE":  round(mae, 0),
            "RMSE": round(rmse, 0),
            "MAPE": round(mape, 2),
        }

        # Feature importances — average across tree-based models
        importances = None
        count = 0
        for name, mdl in fitted_full.items():
            if hasattr(mdl, "feature_importances_"):
                imp = pd.Series(mdl.feature_importances_, index=feats)
                importances = imp if importances is None else importances + imp
                count += 1
        if importances is not None and count > 0:
            fi_dict[col] = (importances / count).sort_values(ascending=False)
        else:
            fi_dict[col] = pd.Series(0, index=feats)

        # 30-day recursive forecast
        fc_dates, fc_prices = recursive_forecast(
            col, fitted_full, weights, sc_full, feats, mdf.copy(), FORECAST_DAYS)
        ci = CI_SIGMA * resid_std
        forecasts[col] = {
            "dates":  fc_dates,
            "prices": fc_prices,
            "low":    fc_prices - ci,
            "high":   fc_prices + ci,
        }

    return {
        "status":        "ok",
        "market":        market,
        "mdf":           mdf,
        "train":         train,
        "test":          test,
        "test_preds":    test_preds,
        "metrics":       metrics_dict,
        "forecasts":     forecasts,
        "fi":            fi_dict,
        "last_date":     mdf.index[-1],
        "feature_sets":  feature_sets,
        "model_weights": weights_dict,
        "val_maes":      val_maes_dict,
        "models_used":   list(list(models_dict.values())[0].keys()),
    }
