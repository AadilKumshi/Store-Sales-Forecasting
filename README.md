# Grocery Store Sales Forecaster

A multi-horizon 16-day retail sales forecasting pipeline across **54 stores** and **33 product families** (`1,782` time series) on the Corporación Favorita dataset, combining leak-free lag/rolling feature engineering, **LightGBM Quantile models (`P10`, `P50`, `P90`)**, and **Keras GRU** deep learning benchmarks. Reduced Mean RMSLE from **0.4661** (Seasonal Naive baseline) to **0.4025** (**13.6% improvement**) with **~81.8% P10–P90 interval coverage** using strict 3-fold walk-forward validation.


## Project Overview

Predicting daily retail sales 16 days ahead across nearly 1,800 store–product combinations requires handling strong weekly seasonality, promotions, local holidays, and strict temporal boundaries to prevent data leakage. This project evaluates all models using **RMSLE** and **P10–P90 Interval Coverage**, following a disciplined, leak-free workflow:

- **Data Cleaning & Calendar Engineering:** Joined store metadata (`stores.csv`), mapped location-aware holiday types (`0–3`), reindexed and forward-filled oil prices (`oil.csv`), and added calendar features (`year`, `month`, `day_of_month`, `day_of_week`, `is_weekend`, `is_jan_1`, `is_payday`).
- **Seasonal Naive Baseline:** Built a simple `(store_nbr, family, day_of_week)` lookup baseline (`0.4661` Mean RMSLE) to measure the real lift added by feature engineering and ML.
- **Leak-Free Lag & Rolling Features:** Engineered past-only snapshots (`sales_lag_16/21/28`) and window summaries (`sales_roll_mean_7/28`, `sales_roll_std_28`) strictly shifted **16+ days into the past** so zero future data leaks into any forecast day.
- **Quantile Forecasting with LightGBM:** Trained three global `LGBMRegressor(objective='quantile')` models (`alpha = 0.1, 0.5, 0.9`) on `log1p(sales)` to optimize RMSLE directly while producing calibrated uncertainty intervals.
- **Deep Learning Benchmark (Keras GRU):** Built 3D sequence tensors (`LOOKBACK=28`, `HORIZON=16`) with `store_id` and `family_id` embeddings (`GRU v1`), then upgraded to `GRU v2` by adding 16-day known future features (`promo_log`, `dow_scaled`, `hol_scaled`, `payday_f`) and tightening the sliding window step from `7` to `3`.

---

## Performance Progression

All models were evaluated on leak-free 16-day **walk-forward validation** windows (with head-to-head benchmarking on **Fold 3**: `2017-07-31` to `2017-08-15`).

<div align="center">

<table>
  <thead>
    <tr>
      <th align="left">Stage</th>
      <th align="left">Model</th>
      <th align="left">Mean RMSLE</th>
      <th align="left">Fold 3 RMSLE</th>
      <th align="left">P10–P90 Coverage</th>
      <th align="left">Key Upgrade</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Baseline</td>
      <td align="left">Seasonal Naive</td>
      <td align="left">0.4661</td>
      <td align="left">—</td>
      <td align="left">—</td>
      <td align="left">(<code>store_nbr</code>, <code>family</code>, <code>day_of_week</code>) only</td>
    </tr>
    <tr>
      <td align="left">Deep Learning v1</td>
      <td align="left">Keras GRU (<code>v1</code>)</td>
      <td align="left">—</td>
      <td align="left">0.5545</td>
      <td align="left">—</td>
      <td align="left">28-day past clips + Store/Family embeddings</td>
    </tr>
    <tr>
      <td align="left">Deep Learning v2</td>
      <td align="left">Keras GRU (<code>v2</code>)</td>
      <td align="left">—</td>
      <td align="left">0.5078</td>
      <td align="left">—</td>
      <td align="left">Added 16-day known future features + step=3</td>
    </tr>
    <tr>
      <td align="left"><b>Production Model</b></td>
      <td align="left"><b>LightGBM Quantile</b></td>
      <td align="left"><b>0.4025</b></td>
      <td align="left"><b>0.4207</b></td>
      <td align="left"><b>~81.8%</b></td>
      <td align="left"><b>22 tabular + leak-free lag/rolling features</b></td>
    </tr>
  </tbody>
</table>

</div>

---

## Final Models

- **Primary Production Model (`LightGBM Quantile`):** Three global `LGBMRegressor(objective='quantile')` models (`lgb_p10`, `lgb_p50`, `lgb_p90`) trained on `log1p(sales)` across 22 tabular, calendar, external, and leak-free lag/rolling features.
  - **Mean P50 RMSLE:** `0.4025` (**13.6% better** than Seasonal Naive)
  - **Fold 3 Snapshot:** `0.4207` P50 RMSLE | `~81.8%` P10–P90 Coverage (target: 80%)
  - **Error Analysis:** Strongest on daily staples (**Produce** `0.1631`, **Dairy** `0.1644`, **Grocery I** `0.1727`) and promoted items (`0.3723` vs. `0.4548` non-promo); highest error on spiky discretionary categories (**School & Office Supplies** `0.9244`).
- **Deep Learning Benchmark (`Keras GRU v2`):** Global multi-input sequence model combining a 28-day past `GRU` branch, 8-dim `store_id` & `family_id` embeddings, and a 16-day known future branch.
  - **Fold 3 RMSLE:** `0.5078` (improved from `0.5545` in `GRU v1`)



## Features Used

- **Store Metadata:** `store_nbr`, `family`, `city`, `state`, `type`, `cluster`
- **Calendar & Events:** `year`, `month`, `day_of_month`, `day_of_week`, `is_weekend`, `is_jan_1`, `is_payday`, `holiday_type`
- **External Signals:** `onpromotion`, `dcoilwtico`
- **Leak-Free Lag & Rolling Stats (16+ days past):** `sales_lag_16`, `sales_lag_21`, `sales_lag_28`, `sales_roll_mean_7`, `sales_roll_mean_28`, `sales_roll_std_28`


## Data Information

Built on the public Kaggle **Store Sales - Time Series Forecasting (Corporación Favorita)** dataset (`train.csv`, `stores.csv`, `holidays_events.csv`, and `oil.csv`), filtered to `2016-01-01` onward for model training and walk-forward evaluation.
