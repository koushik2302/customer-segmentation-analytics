"""
Builds a month-of-first-purchase cohort retention matrix: for each cohort,
what % of customers made a repeat purchase in each subsequent month.
Writes exports/cohort_matrix.csv (long format, Power BI/Tableau-ready)
and data/cleaned/cohort_matrix_wide.csv (wide, for the heatmap).
"""
import os
import pandas as pd

CLEANED = os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")
EXPORTS = os.path.join(os.path.dirname(__file__), "..", "exports")


def build_cohorts():
    tx = pd.read_csv(os.path.join(CLEANED, "transactions.csv"), parse_dates=["order_purchase_timestamp"])
    tx["order_month"] = tx["order_purchase_timestamp"].dt.to_period("M")

    first_purchase = tx.groupby("customer_unique_id")["order_month"].min().rename("cohort_month")
    tx = tx.join(first_purchase, on="customer_unique_id")

    tx["cohort_index"] = (
        (tx["order_month"].dt.year - tx["cohort_month"].dt.year) * 12
        + (tx["order_month"].dt.month - tx["cohort_month"].dt.month)
    )

    cohort_data = tx.groupby(["cohort_month", "cohort_index"])["customer_unique_id"].nunique().reset_index()
    cohort_sizes = cohort_data[cohort_data["cohort_index"] == 0].set_index("cohort_month")["customer_unique_id"]

    cohort_data["cohort_size"] = cohort_data["cohort_month"].map(cohort_sizes)
    cohort_data["retention_pct"] = (cohort_data["customer_unique_id"] / cohort_data["cohort_size"] * 100).round(2)

    cohort_data["cohort_month"] = cohort_data["cohort_month"].astype(str)
    os.makedirs(EXPORTS, exist_ok=True)
    cohort_data.to_csv(os.path.join(EXPORTS, "cohort_matrix.csv"), index=False)

    wide = cohort_data.pivot(index="cohort_month", columns="cohort_index", values="retention_pct")
    wide.to_csv(os.path.join(CLEANED, "cohort_matrix_wide.csv"))

    month0_repeat = cohort_data[cohort_data["cohort_index"] == 1]["retention_pct"]
    print(f"Cohorts built: {cohort_data['cohort_month'].nunique()} monthly cohorts")
    print(f"Average month-1 repeat-purchase rate: {month0_repeat.mean():.2f}%")
    return cohort_data


if __name__ == "__main__":
    build_cohorts()
