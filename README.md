# Customer Churn & Retention ROI Simulator

An interactive machine learning web app that scores telecom customer churn risk and simulates the financial ROI of targeted retention campaigns.

## Live Demo
[Launch the Streamlit App](https://customer-churn-roi-simulator-nxsukt9wa7qzwatgnopkw6.streamlit.app)

## Model Performance
- **Algorithm:** XGBoost Classifier
- **Test ROC-AUC:** `0.8432`
- **Test PR-AUC:** `0.6612`

## Key Features
- **Interactive Campaign Simulator:** Adjust churn risk cutoff, retention offer cost, expected save rate, and value horizon (months) to see real-time ROI.
- **High-Risk Customer Targeting:** Inspect ranked high-risk customers with predicted churn probability and expected saved value.
- **Default Scenario Snapshot (0.50 cutoff, $25 cost, 30% save rate, 6-month horizon):**
  - Customers Targeted: **2,736**
  - Campaign Offer Cost: **$68,400.00**
  - Expected Value Saved: **$275,216.92**
  - Net Campaign ROI: **$206,816.92 (+302.4%)**

## Tech Stack
- **Python**, **Pandas**, **NumPy**
- **Scikit-learn**, **XGBoost**, **Joblib**
- **Streamlit**

## Run Locally
```bash
git clone [https://github.com/anushankalhara/customer-churn-roi-simulator.git](https://github.com/anushankalhara/customer-churn-roi-simulator.git)
cd customer-churn-roi-simulator
pip install -r requirements.txt
streamlit run app.py
