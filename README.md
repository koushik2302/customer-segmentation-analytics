# Customer Segmentation Analytics

> **The single biggest revenue segment is customers who already stopped buying.**
>
> RFM segmentation on 93,357 real Olist marketplace customers puts "At Risk" as the top segment by revenue (24.7% of BRL 15.4M total, from just 15.6% of customers) — ahead of "Loyal Customers" (21.6%) and "Champions" (15.8%). That's not a data artifact: only 5.45% of customers make a repeat purchase within a month of their first order. In a marketplace this dominated by one-time buyers, "At Risk" isn't a segment to retain — it's the win-back opportunity, and it's larger than the loyal base.

## Project Overview

RFM (Recency/Frequency/Monetary) customer segmentation, cohort retention analysis, and a churn-risk model, built end-to-end on the real Olist Brazilian E-Commerce dataset (Kaggle) — 96,477 delivered transactions, 93,357 unique customers — delivered as an interactive Streamlit dashboard.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download the real dataset (requires a Kaggle API key at ~/.kaggle/kaggle.json)
python scripts/download_data.py

# Run the analysis pipeline
python scripts/01_load_data.py
python scripts/02_rfm_segments.py
python scripts/03_cohort_retention.py
python scripts/04_churn_model.py

# Run the test suite (hand-computed reference values)
python tests/test_analytics.py

# Launch the dashboard
streamlit run app/app.py
```

## Dataset

**Olist Brazilian E-Commerce Public Dataset** (Kaggle: `olistbr/brazilian-ecommerce`) — real orders from a Brazilian multi-seller marketplace, 2016-2018. After filtering to delivered orders: 96,477 order-level transactions across 93,357 unique customers.

## Tech Stack

| Component | Tool |
|---|---|
| Analysis | Python (pandas, NumPy) |
| Churn model | scikit-learn (Gradient Boosting) |
| Frontend | Streamlit + Altair |
| BI export | Flat CSVs in `exports/`, Power BI/Tableau-ready |

## Project Structure

```
customer-segmentation-analytics/
├── data/{raw,cleaned}/
├── scripts/            # 01_load_data, 02_rfm_segments, 03_cohort_retention, 04_churn_model
├── app/                # Streamlit dashboard
├── exports/             # rfm_segments.csv, cohort_matrix.csv, churn_risk.csv
└── docs/methodology.md
```

## Key Results

**RFM segment revenue (93,357 customers, BRL 15.4M total revenue):**

| Segment | Customers | % of Customers | Revenue Share |
|---|---|---|---|
| At Risk | 14,597 | 15.6% | **24.7%** |
| Loyal Customers | 13,964 | 15.0% | 21.6% |
| Champions | 8,494 | 9.1% | 15.8% |
| Potential Loyalists | 10,990 | 11.8% | 11.6% |
| Need Attention | 11,196 | 12.0% | 7.6% |
| Hibernating | 10,665 | 11.4% | 7.4% |
| Promising | 13,582 | 14.5% | 7.0% |
| New Customers | 7,563 | 8.1% | 3.7% |
| Lost | 1,550 | 1.7% | 0.4% |

**Cohort retention:** average month-1 repeat-purchase rate across 22 monthly cohorts is **5.45%** — consistent with a multi-seller marketplace where most customers buy once (not a single-brand retailer with a subscription-like repeat pattern).

**Churn model (90-day repeat-purchase prediction, first-order features only):** AUC 0.52 on held-out data — effectively no better than chance. This is the honest result, not a dressed-up one: with 98.7% of eligible customers not returning within 90 days, first-order signals (order value, item count, time observed) don't meaningfully separate the ~1.3% who return. Feature importance still shows first-order value (70%) dominates over recency (25%) and item count (5%), suggesting that if repeat-purchase drivers exist here, they're more likely in post-purchase experience (delivery time, review score) than in the order itself — a natural next step documented in `docs/methodology.md`.

## Methodology

See `docs/methodology.md` for RFM scoring logic, cohort definition, and the churn model's feature/leakage design.

## License

MIT
