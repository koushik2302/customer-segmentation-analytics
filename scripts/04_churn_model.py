"""
Churn model: predicts whether a customer will make a SECOND purchase within
90 days of their first, using only first-order behavioral features (no
leakage from the outcome window). Reports AUC and feature importance (the
model's job here is explaining WHO is at risk and WHY, not just a single
accuracy number).
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report

CLEANED = os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")
EXPORTS = os.path.join(os.path.dirname(__file__), "..", "exports")


def build_features():
    """
    Olist customers are overwhelmingly one-time buyers, so "no purchase in
    the next 90 days" can't be measured from *last* purchase alone (that's
    tautologically true for everyone). Instead: churn = did this customer
    place a SECOND order within 90 days of their FIRST order? Only customers
    whose first order was >=90 days before the dataset's max date are
    eligible (they've had a full window to return), which is what makes
    "not churned" observable at all.
    """
    tx = pd.read_csv(os.path.join(CLEANED, "transactions.csv"), parse_dates=["order_purchase_timestamp"])
    max_date = tx["order_purchase_timestamp"].max()

    # features come ONLY from each customer's first order, to avoid leaking
    # the second-order outcome (which defines churn) into the feature set
    first_order_rows = tx.sort_values("order_purchase_timestamp").groupby("customer_unique_id").first().reset_index()
    first_order_rows = first_order_rows.rename(columns={
        "order_purchase_timestamp": "first_purchase",
        "order_value": "first_order_value",
        "item_count": "first_order_items",
    })

    eligible = first_order_rows[first_order_rows["first_purchase"] <= max_date - pd.Timedelta(days=90)].copy()

    tx_eligible = tx.merge(eligible[["customer_unique_id", "first_purchase"]], on="customer_unique_id")
    tx_eligible["days_since_first"] = (tx_eligible["order_purchase_timestamp"] - tx_eligible["first_purchase"]).dt.days
    returned = tx_eligible[(tx_eligible["days_since_first"] > 0) & (tx_eligible["days_since_first"] <= 90)]
    returned_ids = set(returned["customer_unique_id"])

    eligible["recency_at_cutoff"] = (max_date - eligible["first_purchase"]).dt.days
    eligible["churned"] = (~eligible["customer_unique_id"].isin(returned_ids)).astype(int)

    features = ["first_order_value", "first_order_items", "recency_at_cutoff"]
    return eligible, features


def train():
    df, features = build_features()
    X, y = df[features], df["churned"]

    print(f"Training on {len(df):,} customers, churn rate: {y.mean():.1%}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"\nAUC: {auc:.3f}")
    print(classification_report(y_test, model.predict(X_test)))

    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("\nFeature importance:")
    print(importances)

    df["churn_risk_score"] = model.predict_proba(X[features])[:, 1]
    os.makedirs(EXPORTS, exist_ok=True)
    out_cols = ["customer_unique_id", "first_order_value", "first_order_items", "recency_at_cutoff", "churned", "churn_risk_score"]
    df[out_cols].to_csv(os.path.join(EXPORTS, "churn_risk.csv"), index=False)
    print(f"\nWrote churn risk scores -> {os.path.join(EXPORTS, 'churn_risk.csv')}")
    return model, auc


if __name__ == "__main__":
    train()
