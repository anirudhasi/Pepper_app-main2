"""
Merge final.csv (historical) with MacroData'25-26'.xlsx (latest data)
and extrapolate missing weather/climate features.
"""

import pandas as pd
import numpy as np

# ─── 1. Load data ───────────────────────────────────────────────────────────
df_base = pd.read_csv("data/final.csv")
df_new  = pd.read_excel("data/MacroData'25-26'.xlsx")

WEATHER_COLS = [
    "avg_rainfall",
    "temperature_2m_min", "temperature_2m_max", "temperature_2m_avg",
    "rain_min", "rain_max", "rain_avg",
    "soil_temperature_0_to_7cm_min", "soil_temperature_0_to_7cm_max", "soil_temperature_0_to_7cm_avg",
    "soil_moisture_0_to_7cm_min", "soil_moisture_0_to_7cm_max", "soil_moisture_0_to_7cm_avg",
]

# ─── 2. Normalise dates in base ──────────────────────────────────────────────
df_base["date"] = pd.to_datetime(df_base["date"])

# ─── 3. Normalise & select columns from xlsx ─────────────────────────────────
def parse_date(d):
    if pd.isna(d):
        return pd.NaT
    d = str(d).strip()
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"]:
        try:
            return pd.to_datetime(d, format=fmt)
        except Exception:
            pass
    return pd.to_datetime(d, errors="coerce")

df_new["date"] = df_new["Date"].apply(parse_date)

# Clean district names (remove stray unicode chars)
df_new["District"] = df_new["District"].str.replace(r"[^\x00-\x7F]+", "", regex=True).str.strip()

df_new_clean = df_new[["date", "Market", "District", "Arrivals", "Min", "Max", "Modal"]].copy()

# ─── 4. Remove duplicates already present in base ────────────────────────────
df_base_keys = set(zip(df_base["date"].dt.strftime("%Y-%m-%d"),
                       df_base["Market"].str.upper().str.strip(),
                       df_base["District"].str.upper().str.strip()))

df_new_clean["_key"] = list(zip(
    df_new_clean["date"].dt.strftime("%Y-%m-%d"),
    df_new_clean["Market"].str.upper().str.strip(),
    df_new_clean["District"].str.upper().str.strip()
))

df_new_unique = df_new_clean[~df_new_clean["_key"].isin(df_base_keys)].drop(columns=["_key"])
print(f"New rows to add (after removing duplicates already in base): {len(df_new_unique)}")

# ─── 5. Build lookup tables for weather extrapolation ────────────────────────
# Prep base for lookups
df_base["month"]    = df_base["date"].dt.month
df_base["Market_u"] = df_base["Market"].str.upper().str.strip()
df_base["Dist_u"]   = df_base["District"].str.upper().str.strip()

# Lookup 1 – Market + Month monthly averages
market_month_avg = (
    df_base.groupby(["Market_u", "month"])[WEATHER_COLS]
    .mean()
    .reset_index()
)

# Lookup 2 – District + Month monthly averages
dist_month_avg = (
    df_base.groupby(["Dist_u", "month"])[WEATHER_COLS]
    .mean()
    .reset_index()
)

# Lookup 3 – Global Month averages
global_month_avg = (
    df_base.groupby("month")[WEATHER_COLS]
    .mean()
    .reset_index()
)

# ─── 6. Extrapolate weather for new rows ─────────────────────────────────────
df_new_unique = df_new_unique.copy()
df_new_unique["month"]    = df_new_unique["date"].dt.month
df_new_unique["Market_u"] = df_new_unique["Market"].str.upper().str.strip()
df_new_unique["Dist_u"]   = df_new_unique["District"].str.upper().str.strip()

# Merge lookups (left join layers)
df_w = (
    df_new_unique
    .merge(market_month_avg, on=["Market_u", "month"], how="left", suffixes=("", "_mkt"))
    .merge(dist_month_avg,   on=["Dist_u",   "month"], how="left", suffixes=("", "_dist"))
    .merge(global_month_avg, on="month",               how="left", suffixes=("", "_glob"))
)

# For each weather column pick best available estimate (market → district → global)
source_log = {}
for col in WEATHER_COLS:
    mkt_col  = col
    dist_col = col + "_dist"
    glob_col = col + "_glob"

    result = df_w[mkt_col].copy()
    mask_dist = result.isna()
    result[mask_dist] = df_w.loc[mask_dist, dist_col]
    mask_glob = result.isna()
    result[mask_glob] = df_w.loc[mask_glob, glob_col]

    df_w[col] = result

    n_mkt  = (~mask_dist).sum()
    n_dist = (mask_dist & ~mask_glob).sum()
    n_glob = mask_glob.sum()
    source_log[col] = {"market_month": int(n_mkt), "district_month": int(n_dist), "global_month": int(n_glob)}

print("\nExtrapolation source breakdown per weather column:")
for col, s in source_log.items():
    print(f"  {col}: market_month={s['market_month']}, district_month={s['district_month']}, global_month={s['global_month']}")

# ─── 7. Finalise new rows ─────────────────────────────────────────────────────
final_cols = ["date", "Market", "District", "Arrivals", "Min", "Max", "Modal"] + WEATHER_COLS
df_new_final = df_w[final_cols].copy()

# ─── 8. Concatenate & sort ────────────────────────────────────────────────────
df_base_export = df_base[final_cols].copy()

df_merged = pd.concat([df_base_export, df_new_final], ignore_index=True)
df_merged.sort_values(["date", "Market", "District"], inplace=True)
df_merged.reset_index(drop=True, inplace=True)
df_merged["date"] = df_merged["date"].dt.strftime("%Y-%m-%d")

print(f"\nMerged dataset shape: {df_merged.shape}")
print(f"Date range: {df_merged['date'].min()} to {df_merged['date'].max()}")

# ─── 9. Save ──────────────────────────────────────────────────────────────────
df_merged.to_csv("data/final.csv", index=False)
print("\nSaved: data/final.csv")

# ─── 10. Summary stats for new rows ───────────────────────────────────────────
print("\n=== Preview of newly added rows (first 20) ===")
print(df_new_final.head(20).to_string())
print("\n=== Newly added row stats ===")
print(f"Total new rows: {len(df_new_final)}")
print(f"Date range of new rows: {df_new_final['date'].min()} to {df_new_final['date'].max()}")
print(f"New markets added: {sorted(set(df_new_final['Market'].str.upper()) - set(df_base_export['Market'].str.upper()))}")
