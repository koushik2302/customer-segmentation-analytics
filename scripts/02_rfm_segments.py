"""
Computes RFM (Recency/Frequency/Monetary) scores per customer and maps
them to standard business segments. Writes data/cleaned/rfm.csv and
exports/rfm_segments.csv (flat table for Power BI/Tableau).
"""
import os
import pandas as pd

CLEANED = os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")
EXPORTS = os.path.join(os.path.dirname(__file__), "..", "exports")

SEGMENT_MAP = {
    (5, 5): "Champions", (5, 4): "Champions", (4, 5): "Champions",
    (4, 4): "Loyal Customers", (3, 5): "Loyal Customers", (3, 4): "Loyal Customers",
    (5, 3): "Potential Loyalists", (4, 3): "Potential Loyalists", (3, 3): "Potential Loyalists",
    (5, 2): "New Customers", (5, 1): "New Customers",
    (4, 2): "Promising", (3, 2): "Promising", (4, 1): "Promising",
    (2, 5): "At Risk", (2, 4): "At Risk", (1, 5): "At Risk", (1, 4): "At Risk",
    (2, 3): "Need Attention", (2, 2): "Need Attention", (3, 1): "Need Attention",
    (1, 3): "Hibernating", (1, 2): "Hibernating",
    (2, 1): "Lost", (1, 1): "Lost",
}


def score(rfm: pd.DataFrame) -> pd.DataFrame:
    rfm["R_score"] = pd.qcut(rfm["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    # frequency/monetary have many ties at low values in this dataset -> rank-based qcut avoids duplicate-edge errors
    rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    fm_avg = ((rfm["F_score"] + rfm["M_score"]) / 2).round().astype(int).clip(1, 5)
    rfm["segment"] = [SEGMENT_MAP.get((r, fm), "Other") for r, fm in zip(rfm["R_score"], fm_avg)]
    return rfm


def build_rfm():
    tx = pd.read_csv(os.path.join(CLEANED, "transactions.csv"), parse_dates=["order_purchase_timestamp"])
    snapshot_date = tx["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    rfm = tx.groupby("customer_unique_id").agg(
        recency_days=("order_purchase_timestamp", lambda s: (snapshot_date - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("order_value", "sum"),
    ).reset_index()

    rfm = score(rfm)

    os.makedirs(EXPORTS, exist_ok=True)
    rfm.to_csv(os.path.join(CLEANED, "rfm.csv"), index=False)
    rfm.to_csv(os.path.join(EXPORTS, "rfm_segments.csv"), index=False)

    summary = rfm.groupby("segment").agg(
        customers=("customer_unique_id", "count"),
        total_revenue=("monetary", "sum"),
        avg_recency_days=("recency_days", "mean"),
    ).sort_values("total_revenue", ascending=False)
    summary["revenue_share_pct"] = (summary["total_revenue"] / summary["total_revenue"].sum() * 100).round(1)
    print(summary)
    return rfm


if __name__ == "__main__":
    build_rfm()
