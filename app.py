import joblib
import pandas as pd
import streamlit as st

from src.features import FEATURE_COLS, clean_and_engineer

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn_model.joblib"

st.set_page_config(page_title="Customer Churn & Retention ROI Simulator", layout="wide")
st.title("Customer Churn & Retention ROI Simulator")
st.caption("Score churn risk, simulate retention offer economics, and inspect high-risk customers.")


@st.cache_data
def load_scored_data(model_file_path: str) -> pd.DataFrame:
    raw = pd.read_csv(DATA_URL)
    feat_df = clean_and_engineer(raw)
    pipeline = joblib.load(model_file_path)
    feat_df["churn_prob"] = pipeline.predict_proba(feat_df[FEATURE_COLS])[:, 1]
    return feat_df


try:
    scored_df = load_scored_data(MODEL_PATH)
except FileNotFoundError:
    st.error("Model file not found at `models/churn_model.joblib`. Run `python src/train.py` first.")
    st.stop()

st.sidebar.header("Retention Campaign Parameters")
prob_threshold = st.sidebar.slider("Churn Risk Cutoff", 0.10, 0.90, 0.50, 0.05)
offer_cost = st.sidebar.number_input("Retention Offer Cost per Targeted Customer ($)", 0.0, 200.0, 25.0, 5.0)
save_rate = st.sidebar.slider("Offer Success / Save Rate", 0.05, 0.80, 0.30, 0.05)
retained_months = st.sidebar.slider("Value Horizon if Saved (Months)", 1, 24, 6, 1)

targeted = scored_df[scored_df["churn_prob"] >= prob_threshold].copy()
targeted["expected_saved_value"] = (
    targeted["churn_prob"] * save_rate * targeted["MonthlyCharges"] * retained_months
)

num_targeted = len(targeted)
total_offer_cost = num_targeted * offer_cost
gross_value_saved = targeted["expected_saved_value"].sum()
net_roi = gross_value_saved - total_offer_cost

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers Targeted", f"{num_targeted:,}")
col2.metric("Campaign Offer Cost", f"${total_offer_cost:,.2f}")
col3.metric("Expected Value Saved", f"${gross_value_saved:,.2f}")
col4.metric("Net Campaign ROI", f"${net_roi:,.2f}", delta=f"{(net_roi / total_offer_cost * 100):.1f}%" if total_offer_cost > 0 else None)

st.subheader("Top High-Risk Customers to Target")
display_cols = [
    "customerID",
    "Contract",
    "tenure",
    "MonthlyCharges",
    "num_addons",
    "churn_prob",
    "expected_saved_value",
]
st.dataframe(
    targeted.sort_values("expected_saved_value", ascending=False)[display_cols].head(25),
    use_container_width=True,
)
st.subheader("Top High-Risk Customers by Expected Saved Value")
top_customers = targeted.sort_values("expected_saved_value", ascending=False).head(10)
chart_data = top_customers.set_index("customerID")["expected_saved_value"]
st.bar_chart(chart_data)
