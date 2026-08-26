"""
Customer Segmentation Analytics — Streamlit dashboard.
Reads the exported CSVs (rfm_segments, cohort_matrix, churn_risk) built by
scripts/02-04, so the dashboard has no live DB dependency and can deploy
directly to Streamlit Cloud.
"""
import os
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

EXPORTS = os.path.join(os.path.dirname(__file__), "..", "exports")

# Sequential blue ramp (magnitude encoding) + status palette (state encoding)
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"]
GOOD, WARNING, CRITICAL, MUTED = "#0ca30c", "#fab219", "#d03b3b", "#898781"

st.set_page_config(page_title="Customer Segmentation Analytics", layout="wide", page_icon="📊")
st.title("📊 Customer Segmentation Analytics")
st.caption("RFM segmentation, cohort retention, and churn risk — Olist Brazilian E-Commerce dataset")


REQUIRED_EXPORTS = ["rfm_segments.csv", "cohort_matrix.csv", "churn_risk.csv"]


@st.cache_data
def load():
    rfm = pd.read_csv(os.path.join(EXPORTS, "rfm_segments.csv"))
    cohort = pd.read_csv(os.path.join(EXPORTS, "cohort_matrix.csv"))
    churn = pd.read_csv(os.path.join(EXPORTS, "churn_risk.csv"))
    return rfm, cohort, churn


missing = [f for f in REQUIRED_EXPORTS if not os.path.exists(os.path.join(EXPORTS, f))]
if missing:
    st.error(
        f"Missing export file(s): {', '.join(missing)}. "
        "Run the pipeline first: `python scripts/01_load_data.py`, then "
        "`02_rfm_segments.py`, `03_cohort_retention.py`, `04_churn_model.py` "
        "(see README Quick Start)."
    )
    st.stop()

rfm, cohort, churn = load()

if rfm.empty or cohort.empty or churn.empty:
    st.error("One or more export files are empty — re-run the pipeline scripts (see README Quick Start).")
    st.stop()

# ------------------------------------------------------------------ KPI row

k1, k2, k3, k4 = st.columns(4)
with k1:
    with st.container(border=True):
        st.metric("Total customers", f"{len(rfm):,}")
with k2:
    with st.container(border=True):
        st.metric("Total revenue", f"R$ {rfm['monetary'].sum() / 1e6:.1f}M")
with k3:
    with st.container(border=True):
        st.metric("Avg. order value", f"R$ {rfm['monetary'].mean():,.0f}")
with k4:
    with st.container(border=True):
        st.metric("90-day churn rate", f"{churn['churned'].mean():.1%}")

st.divider()

tab1, tab2, tab3 = st.tabs(["📈 RFM Segments", "🔁 Cohort Retention", "⚠️ Churn Risk"])

# ------------------------------------------------------------------ RFM tab

with tab1:
    seg_summary = rfm.groupby("segment").agg(
        customers=("customer_unique_id", "count"),
        total_revenue=("monetary", "sum"),
    ).reset_index()
    seg_summary["revenue_share_pct"] = (seg_summary["total_revenue"] / seg_summary["total_revenue"].sum() * 100).round(1)
    seg_summary["customer_share_pct"] = (seg_summary["customers"] / seg_summary["customers"].sum() * 100).round(1)
    seg_summary = seg_summary.sort_values("total_revenue", ascending=False)

    top_segment = seg_summary.iloc[0]
    st.info(
        f"**{top_segment['segment']}** is the largest revenue driver: "
        f"{top_segment['customers']:,} customers ({top_segment['customer_share_pct']}% of base) "
        f"generate **{top_segment['revenue_share_pct']}%** of total revenue."
    )

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        with st.container(border=True):
            st.markdown("**Revenue by segment**")
            bar = alt.Chart(seg_summary).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                x=alt.X("total_revenue:Q", title="Total revenue (BRL)"),
                y=alt.Y("segment:N", sort="-x", title=None),
                color=alt.Color("total_revenue:Q", scale=alt.Scale(range=BLUE_RAMP), legend=None),
                tooltip=[
                    alt.Tooltip("segment:N", title="Segment"),
                    alt.Tooltip("customers:Q", title="Customers", format=","),
                    alt.Tooltip("total_revenue:Q", title="Revenue (BRL)", format=",.0f"),
                    alt.Tooltip("revenue_share_pct:Q", title="Revenue share %"),
                ],
            ).properties(height=340)
            st.altair_chart(bar, use_container_width=True)
    with col_right:
        with st.container(border=True):
            st.markdown("**Revenue share vs. customer share**")
            share_df = seg_summary.melt(
                id_vars="segment", value_vars=["revenue_share_pct", "customer_share_pct"],
                var_name="metric", value_name="pct",
            )
            share_df["metric"] = share_df["metric"].map({"revenue_share_pct": "Revenue share", "customer_share_pct": "Customer share"})
            grouped = alt.Chart(share_df).mark_bar().encode(
                y=alt.Y("segment:N", sort=seg_summary["segment"].tolist(), title=None),
                x=alt.X("pct:Q", title="% of total"),
                color=alt.Color("metric:N", scale=alt.Scale(domain=["Revenue share", "Customer share"], range=["#2a78d6", "#d9d8d0"]), legend=alt.Legend(title=None, orient="bottom")),
                yOffset="metric:N",
                tooltip=["segment:N", "metric:N", alt.Tooltip("pct:Q", format=".1f")],
            ).properties(height=340)
            st.altair_chart(grouped, use_container_width=True)

    with st.container(border=True):
        st.markdown("**Explore a segment**")
        selected = st.selectbox("Segment", seg_summary["segment"].tolist())
        seg_rows = rfm[rfm["segment"] == selected]
        e1, e2, e3 = st.columns(3)
        e1.metric("Customers", f"{len(seg_rows):,}")
        e2.metric("Avg. recency (days)", f"{seg_rows['recency_days'].mean():.0f}")
        e3.metric("Avg. spend (BRL)", f"{seg_rows['monetary'].mean():,.0f}")
        st.dataframe(seg_rows.head(200), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ Cohort tab

with tab2:
    month1 = cohort[cohort["cohort_index"] == 1]["retention_pct"]
    st.warning(
        f"Average month-1 repeat-purchase rate across {cohort['cohort_month'].nunique()} monthly cohorts: "
        f"**{month1.mean():.2f}%** — the large majority of Olist customers are one-time buyers, which is "
        "typical for a multi-seller marketplace rather than a single-brand retailer."
    )
    with st.container(border=True):
        st.markdown("**Monthly cohort retention heatmap**")
        heat_df = cohort[cohort["cohort_index"] <= 11].copy()
        heatmap = alt.Chart(heat_df).mark_rect().encode(
            x=alt.X("cohort_index:O", title="Months since first purchase"),
            y=alt.Y("cohort_month:N", title="Cohort (first purchase month)", sort=None),
            color=alt.Color("retention_pct:Q", title="Retention %", scale=alt.Scale(range=BLUE_RAMP)),
            tooltip=[
                alt.Tooltip("cohort_month:N", title="Cohort"),
                alt.Tooltip("cohort_index:O", title="Month #"),
                alt.Tooltip("retention_pct:Q", title="Retention %", format=".1f"),
                alt.Tooltip("customer_unique_id:Q", title="Active customers", format=","),
            ],
        ).properties(height=420)
        st.altair_chart(heatmap, use_container_width=True)

    with st.container(border=True):
        st.markdown("**Retention curve, month 0 → 11 (all cohorts averaged)**")
        avg_curve = heat_df.groupby("cohort_index", as_index=False)["retention_pct"].mean()
        line = alt.Chart(avg_curve).mark_line(point=True, color="#2a78d6").encode(
            x=alt.X("cohort_index:O", title="Months since first purchase"),
            y=alt.Y("retention_pct:Q", title="Avg. retention %"),
            tooltip=[alt.Tooltip("cohort_index:O", title="Month #"), alt.Tooltip("retention_pct:Q", format=".2f")],
        ).properties(height=240)
        st.altair_chart(line, use_container_width=True)

# ------------------------------------------------------------------ Churn tab

with tab3:
    st.write(
        "Model predicts whether a customer places a **second** order within 90 days of their "
        "first, using only first-order features (order value, item count, days observed) — "
        "no outcome leakage. AUC is 0.52 (near chance) on this dataset — reported honestly; "
        "see `docs/methodology.md` for why and what it implies."
    )

    risk_bins = pd.cut(churn["churn_risk_score"], bins=[0, 0.9, 0.97, 1.0], labels=["Lower risk", "Medium risk", "High risk"])
    churn = churn.copy()
    churn["risk_tier"] = risk_bins
    tier_counts = churn["risk_tier"].value_counts().reindex(["Lower risk", "Medium risk", "High risk"]).reset_index()
    tier_counts.columns = ["risk_tier", "count"]

    col_left, col_right = st.columns([1, 1.2])
    with col_left:
        with st.container(border=True):
            st.markdown("**Customers by risk tier**")
            tier_chart = alt.Chart(tier_counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("risk_tier:N", title=None, sort=["Lower risk", "Medium risk", "High risk"]),
                y=alt.Y("count:Q", title="Customers"),
                color=alt.Color("risk_tier:N", scale=alt.Scale(domain=["Lower risk", "Medium risk", "High risk"], range=[GOOD, WARNING, CRITICAL]), legend=None),
                tooltip=["risk_tier:N", alt.Tooltip("count:Q", format=",")],
            ).properties(height=300)
            st.altair_chart(tier_chart, use_container_width=True)
    with col_right:
        with st.container(border=True):
            st.markdown("**Churn risk score distribution**")
            hist = alt.Chart(churn).mark_bar(color="#2a78d6").encode(
                x=alt.X("churn_risk_score:Q", bin=alt.Bin(maxbins=40), title="Churn risk score"),
                y=alt.Y("count():Q", title="Customers"),
                tooltip=[alt.Tooltip("count():Q", title="Customers")],
            ).properties(height=300)
            st.altair_chart(hist, use_container_width=True)

    with st.container(border=True):
        st.markdown("**Highest-risk customers**")
        st.dataframe(
            churn.sort_values("churn_risk_score", ascending=False).head(200),
            use_container_width=True, hide_index=True,
        )
