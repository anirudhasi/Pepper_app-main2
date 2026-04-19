# Dataset Merge & Extrapolation Methodology

## Overview

**Base file:** `final.csv` — 10,530 rows, Jan 2019 to Feb 2025  
**New file:** `MacroData'25-26'.xlsx` — 354 rows, Jan 2025 to Sep 2026  
**Merged output:** `final.csv` — 10,847 rows, Jan 2019 to Sep 2026  
**Original backup:** `final_original.csv`

---

## Step 1 — Backup

`final_original.csv` is an unmodified copy of the original `final.csv` created before any changes.

---

## Step 2 — Date Normalisation

Dates in `MacroData'25-26'.xlsx` appear in two mixed formats:
- ISO datetime: `2025-06-01 00:00:00`
- Indian format: `21/01/2025`

Both were parsed and standardised to `YYYY-MM-DD` to match the base file.

---

## Step 3 — Column Alignment

The xlsx file has 16 columns; only the 7 that match `final.csv` were retained:

| xlsx column | final.csv column |
|-------------|-----------------|
| `Date`      | `date`          |
| `Market`    | `Market`        |
| `District`  | `District`      |
| `Arrivals`  | `Arrivals`      |
| `Min`       | `Min`           |
| `Max`       | `Max`           |
| `Modal`     | `Modal`         |

Columns discarded from xlsx (not needed for model): `Sl. No.`, `Month`, `Variety`, `Grade`, `Unit`, `Item Name`, `Week`, `Quarters`, `Year`.

---

## Step 4 — Duplicate Removal

37 rows in the xlsx had exact matches (same date + Market + District) already present in `final.csv`. These were excluded to avoid duplication. **317 new rows** were added.

---

## Step 5 — Weather Feature Extrapolation

The 13 weather/climate columns present in `final.csv` but absent in the xlsx were extrapolated for all 317 new rows:

| Column | Description |
|--------|-------------|
| `avg_rainfall` | Average rainfall (mm) |
| `temperature_2m_min` | Min 2m air temperature (°C) |
| `temperature_2m_max` | Max 2m air temperature (°C) |
| `temperature_2m_avg` | Average 2m air temperature (°C) |
| `rain_min` | Min rainfall (mm) |
| `rain_max` | Max rainfall (mm) |
| `rain_avg` | Average rainfall (mm) |
| `soil_temperature_0_to_7cm_min` | Min soil temperature 0-7cm (°C) |
| `soil_temperature_0_to_7cm_max` | Max soil temperature 0-7cm (°C) |
| `soil_temperature_0_to_7cm_avg` | Average soil temperature 0-7cm (°C) |
| `soil_moisture_0_to_7cm_min` | Min soil moisture 0-7cm (m³/m³) |
| `soil_moisture_0_to_7cm_max` | Max soil moisture 0-7cm (m³/m³) |
| `soil_moisture_0_to_7cm_avg` | Average soil moisture 0-7cm (m³/m³) |

### Extrapolation Methodology — 3-Tier Hierarchical Monthly Average

Weather is strongly seasonal and location-dependent. The strategy is:

**Tier 1 — Market + Month Average (282/317 rows = 89%)**  
For each new row, compute the historical average for the same `Market` and calendar `Month` from `final.csv`. This is the most accurate since it captures the micro-climate specific to that market location.

*Rationale:* Black pepper markets are geographically concentrated. Weather at a specific market in June 2025 is best estimated from June readings at that same market over 2019–2025.

**Tier 2 — District + Month Average (20/317 rows = 6%)**  
If a Market has no historical records in `final.csv` (4 new markets: BHADRAVATHI, CHALLAKERE, HULIYAR, MYSURU), use the average for the same `District` and calendar `Month`.

*Rationale:* Districts span 500–3000 km². Weather within a district is correlated; the district average is a reasonable proxy for an unobserved market.

**Tier 3 — Global Month Average (15/317 rows = 5%)**  
If neither Market nor District is found in `final.csv`, fall back to the global average for that calendar `Month` across all markets.

*Rationale:* All Karnataka pepper markets are in the Western Ghats climate zone. Global monthly averages capture the seasonal signal even when location data is unavailable.

### Source Breakdown (same for all 13 weather columns)

| Tier | Source | Rows | % |
|------|--------|------|---|
| 1 | Market + Month historical average | 282 | 89% |
| 2 | District + Month historical average | 20 | 6% |
| 3 | Global Month average | 15 | 5% |

---

## Step 6 — Final Merge

New rows were appended to the base dataset and sorted by `date → Market → District`.

**Final dataset summary:**
- Rows: 10,847
- Columns: 20 (unchanged)
- Date range: 2019-01-01 to 2026-09-02
- Null values: 0 (all weather columns fully populated)
- New markets: BHADRAVATHI, CHALLAKERE, HULIYAR, MYSURU

---

## Limitations & Caveats

1. **Extrapolated weather is historical average, not actual measurement.** For model training purposes this introduces smoothing; actual 2025-26 weather may differ from historical norms (e.g., anomalous monsoon years).
2. **Monthly granularity.** The xlsx data is aggregated at a monthly or weekly level; the base data has daily records. Extrapolated weather values are month-level averages applied uniformly to all dates within that month.
3. **New markets (Tier 2/3).** BHADRAVATHI (Shivamogga district), CHALLAKERE (Chitradurga), HULIYAR (Tumakuru), MYSURU (Mysuru) use district- or global-level weather proxies. These should be treated with lower confidence for model features.

---

*Generated: 2026-04-07 | Script: `data/merge_datasets.py`*
