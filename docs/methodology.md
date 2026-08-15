# Methodology

## Data Preparation (`01_load_data.py`)

Joins `orders` + `customers` + `order_items` (aggregated per order: item count, freight, price) + `payments` (summed per order), filtered to `order_status == 'delivered'` only. One row per delivered order.

## RFM Scoring (`02_rfm_segments.py`)

- **Recency:** days between the order snapshot date (max order date + 1 day) and each customer's most recent order.
- **Frequency:** count of distinct orders per customer.
- **Monetary:** sum of `order_value` (total payment) per customer.

Scores are assigned by quintile (1-5). Recency uses `pd.qcut` directly since it has enough distinct values. Frequency and monetary are quintile-binned on their **rank** (`rank(method="first")`) rather than raw value — the Olist dataset has heavy ties at low frequency (most customers order exactly once), which breaks `qcut`'s duplicate-bin-edge requirement on raw values; ranking preserves relative ordering while giving qcut distinct edges to split on.

Segments are assigned from a standard RFM segment map (Champions, Loyal Customers, At Risk, Hibernating, etc.) keyed on (R score, average of F/M score).

## Cohort Retention (`03_cohort_retention.py`)

Each customer's cohort is their first-purchase month. `cohort_index` = months elapsed since that cohort month for each subsequent order. Retention % = (customers active in month N) / (cohort's month-0 size). Exported both long-form (`exports/cohort_matrix.csv`, BI-tool friendly) and wide/pivoted (`data/cleaned/cohort_matrix_wide.csv`, dashboard heatmap friendly).

## Churn Model (`04_churn_model.py`)

**Why not "no purchase in the 90 days after last purchase":** in this dataset the large majority of customers have exactly one order, so "last purchase" == "first purchase" for almost everyone — that definition would tautologically label ~everyone churned and leave the model with a single class to train on (confirmed by an early run of this script). It measures nothing.

**Actual definition used:** churn = customer did **not** place a second order within 90 days of their **first** order. Eligibility is restricted to customers whose first order happened at least 90 days before the dataset's max date, so every eligible customer has had a fair, fully-observed 90-day window to return.

**Leakage control:** features (`first_order_value`, `first_order_items`, `recency_at_cutoff`) are computed only from each customer's first order — never from later orders, which would leak the very outcome being predicted (a second order) into the feature set.

**Model:** `sklearn.ensemble.GradientBoostingClassifier`, default hyperparameters, 75/25 stratified train/test split.

**Result:** AUC 0.52 (near chance) on a 98.7%-churned test set. This is reported as-is rather than tuned to look better, because it's a genuine and informative negative result: whatever predicts repeat purchase in this marketplace, it isn't visible in first-order value/item-count/timing alone. A natural extension (not built here, to keep the honest scope) would add delivery-experience features (estimated vs. actual delivery date, review score) — Olist research literature consistently finds delivery experience, not order size, drives repeat purchase in this specific marketplace.
