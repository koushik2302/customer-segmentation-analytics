"""
Loads and joins the raw Olist tables into a single transaction fact table:
one row per (order, order_item), with customer, payment, and delivery info.
Writes data/cleaned/transactions.csv.
"""
import os
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
CLEANED = os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")


def load():
    orders = pd.read_csv(os.path.join(RAW, "olist_orders_dataset.csv"), parse_dates=[
        "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"
    ])
    items = pd.read_csv(os.path.join(RAW, "olist_order_items_dataset.csv"))
    customers = pd.read_csv(os.path.join(RAW, "olist_customers_dataset.csv"))
    payments = pd.read_csv(os.path.join(RAW, "olist_order_payments_dataset.csv"))

    # only delivered/completed orders count toward customer value
    orders = orders[orders["order_status"] == "delivered"].copy()

    payments_agg = payments.groupby("order_id", as_index=False)["payment_value"].sum()

    items_agg = items.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        freight_value=("freight_value", "sum"),
        price=("price", "sum"),
    )

    df = orders.merge(customers, on="customer_id", how="left")
    df = df.merge(items_agg, on="order_id", how="left")
    df = df.merge(payments_agg, on="order_id", how="left")

    df = df.dropna(subset=["order_purchase_timestamp", "payment_value", "customer_unique_id"])
    df["order_value"] = df["payment_value"]

    keep = [
        "order_id", "customer_unique_id", "order_purchase_timestamp",
        "order_delivered_customer_date", "order_estimated_delivery_date",
        "customer_state", "item_count", "order_value",
    ]
    df = df[keep].reset_index(drop=True)

    os.makedirs(CLEANED, exist_ok=True)
    out_path = os.path.join(CLEANED, "transactions.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} transaction rows for {df['customer_unique_id'].nunique():,} unique customers -> {out_path}")
    return df


if __name__ == "__main__":
    load()
