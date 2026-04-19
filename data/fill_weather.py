"""
fill_weather.py — Extrapolate missing weather columns for 2025–2026 rows in final.csv.

Strategy: for each (Market, weather_column), decompose historical data into
  - Monthly seasonality  (mean per calendar month, market-specific)
  - Inter-annual trend   (linear regression over year)
Then predict 2025/2026 values = seasonal_mean + trend_adjustment.
3-tier fallback: Market+Month → District+Month → Global+Month.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

WEATHER_COLS = [
    "avg_rainfall",
    "temperature_2m_min", "temperature_2m_max", "temperature_2m_avg",
    "rain_min", "rain_max", "rain_avg",
    "soil_temperature_0_to_7cm_min", "soil_temperature_0_to_7cm_max", "soil_temperature_0_to_7cm_avg",
    "soil_moisture_0_to_7cm_min", "soil_moisture_0_to_7cm_max", "soil_moisture_0_to_7cm_avg",
]

MIN_TREND_YEARS = 3   # need at least this many yearly data-points to fit a trend


def _fit_trend(years, values):
    """Return trend slope (units/year). Needs >= MIN_TREND_YEARS distinct years."""
    yr_arr = np.array(years).reshape(-1, 1)
    val_arr = np.array(values)
    if len(years) < MIN_TREND_YEARS:
        return 0.0
    lr = LinearRegression().fit(yr_arr, val_arr)
    return float(lr.coef_[0])


def _build_lookup(df_hist, group_cols):
    """
    Build a lookup table: (group, month) → {col: monthly_mean, col+'_trend': slope/yr}.
    df_hist must have 'year' and 'month' columns and non-null weather.
    """
    records = []
    grp_vals = df_hist[group_cols].drop_duplicates().values.tolist()
    for grp in grp_vals:
        mask = np.ones(len(df_hist), dtype=bool)
        for c, v in zip(group_cols, grp):
            mask &= df_hist[c] == v
        sub = df_hist[mask]
        for month in range(1, 13):
            mon_sub = sub[sub["month"] == month]
            if mon_sub.empty:
                continue
            row = dict(zip(group_cols, grp))
            row["month"] = month
            # Annual means for trend fitting
            ann = mon_sub.groupby("year")[WEATHER_COLS].mean()
            for col in WEATHER_COLS:
                if col in ann.columns and ann[col].notna().any():
                    valid = ann[col].dropna()
                    row[col] = float(valid.mean())
                    row[col + "_trend"] = _fit_trend(valid.index.tolist(),
                                                     valid.values.tolist())
                else:
                    row[col] = np.nan
                    row[col + "_trend"] = 0.0
            records.append(row)
    return pd.DataFrame(records)


def extrapolate_value(base_mean, trend_slope, base_year, target_year):
    """Apply linear trend extrapolation."""
    return base_mean + trend_slope * (target_year - base_year)


def fill_weather(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["Market_u"]  = df["Market"].str.upper().str.strip()
    df["District_u"] = df["District"].str.upper().str.strip()

    # Historical rows = rows where weather is NOT missing
    hist = df[df["avg_rainfall"].notna()].copy()
    print(f"Historical rows (non-null weather): {len(hist)}")

    # Build lookup tables
    print("Building market+month lookup …")
    mkt_lkp = _build_lookup(hist.rename(columns={"Market_u": "Market_u"}),
                             ["Market_u", "month"])

    print("Building district+month lookup …")
    dist_lkp = _build_lookup(hist, ["District_u", "month"])

    print("Building global+month lookup …")
    glob_lkp = _build_lookup(hist, ["month"])

    # Reference base year for trend extrapolation (mean year in historical data)
    base_year = int(hist["year"].median())
    print(f"Trend base year: {base_year}")

    # Rows that need filling
    missing_mask = df["avg_rainfall"].isnull()
    missing_idx  = df.index[missing_mask]
    print(f"\nRows to fill: {missing_mask.sum()}")

    source_counts = {"market": 0, "district": 0, "global": 0, "failed": 0}

    for idx in missing_idx:
        row = df.loc[idx]
        mkt  = row["Market_u"]
        dist = row["District_u"]
        month = int(row["month"])
        year  = int(row["year"])

        for col in WEATHER_COLS:
            if not pd.isna(df.at[idx, col]):
                continue

            val = np.nan
            src = "failed"

            # Tier 1: Market + Month
            t1 = mkt_lkp[(mkt_lkp["Market_u"] == mkt) & (mkt_lkp["month"] == month)]
            if not t1.empty and not pd.isna(t1.iloc[0].get(col, np.nan)):
                base = float(t1.iloc[0][col])
                slope = float(t1.iloc[0].get(col + "_trend", 0.0))
                val = extrapolate_value(base, slope, base_year, year)
                src = "market"

            # Tier 2: District + Month
            if pd.isna(val):
                t2 = dist_lkp[(dist_lkp["District_u"] == dist) & (dist_lkp["month"] == month)]
                if not t2.empty and not pd.isna(t2.iloc[0].get(col, np.nan)):
                    base = float(t2.iloc[0][col])
                    slope = float(t2.iloc[0].get(col + "_trend", 0.0))
                    val = extrapolate_value(base, slope, base_year, year)
                    src = "district"

            # Tier 3: Global + Month
            if pd.isna(val):
                t3 = glob_lkp[glob_lkp["month"] == month]
                if not t3.empty and not pd.isna(t3.iloc[0].get(col, np.nan)):
                    base = float(t3.iloc[0][col])
                    slope = float(t3.iloc[0].get(col + "_trend", 0.0))
                    val = extrapolate_value(base, slope, base_year, year)
                    src = "global"

            df.at[idx, col] = val
            source_counts[src] = source_counts.get(src, 0) + 1

    print(f"\nFill sources (all cols combined): {source_counts}")
    still_missing = df.loc[missing_idx, WEATHER_COLS].isnull().sum().sum()
    print(f"Still missing after fill: {still_missing}")

    # Drop helper cols
    df.drop(columns=["year", "month", "Market_u", "District_u"], inplace=True)
    return df


if __name__ == "__main__":
    print("Loading final.csv …")
    df = pd.read_csv("data/final.csv")
    print(f"Shape before: {df.shape}")

    df_filled = fill_weather(df)

    # Restore date format
    df_filled["date"] = pd.to_datetime(df_filled["date"]).dt.strftime("%Y-%m-%d")

    df_filled.to_csv("data/final.csv", index=False)
    print(f"\nSaved data/final.csv  shape={df_filled.shape}")
    print(f"Null counts after fill:")
    print(df_filled[["avg_rainfall","temperature_2m_avg","soil_moisture_0_to_7cm_avg"]].isnull().sum())
