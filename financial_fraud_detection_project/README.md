# AI-Based Financial Anomaly and Fraud Detection System

A runnable starter implementation based on the modules and workflow described in the project report.

## Included
- Data cleaning and behavioural feature engineering
- User profile features: average spending, amount deviation, transaction frequency and unfamiliar location
- Isolation Forest anomaly scoring
- Random Forest fraud probability classification
- Combined 0–100 risk score and Low / Medium / High risk tiers
- Streamlit dashboard for overview, transaction analysis, ledger, behavioural profiling, model views and evaluation
- Sample CSV dataset for testing

## 1. Requirements
Python 3.10 or newer is recommended.

## 2. Install
Open a terminal in this folder and run:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Run

```bash
streamlit run app.py
```

The dashboard loads `data/sample_transactions.csv` by default. Use the sidebar uploader to analyse another CSV.

## 4. CSV format
The required columns are:

| Column | Meaning |
|---|---|
| `user_id` | Unique customer/user identifier |
| `amount` | Transaction amount |
| `timestamp` | Date/time parseable by pandas |
| `location` | Transaction city/location |
| `transaction_type` | UPI, Card, Online, ATM, etc. |
| `is_fraud` | Label: 1 = fraud, 0 = legitimate |

Some common alternative column names are automatically mapped (for example `customer_id`, `transaction_amount`, `date`, `city`, `type`, and `fraud`).

## Important project notes
- The sample data is synthetic and is only for demonstrating the application. Do not report its metrics as real-world performance.
- The 70/30 split and evaluation metrics are calculated from the uploaded labelled data.
- The Isolation Forest and Random Forest are trained when the dashboard starts.
- The risk score is a project-level heuristic combining Random Forest fraud probability (55%) and normalized Isolation Forest anomaly score (45%). It is not a bank-approved risk formula.
- The explainability page currently displays global Random Forest feature importance. A transaction-specific SHAP waterfall can be added when the exact SHAP output is validated against the final trained feature matrix.
- This is a batch CSV prototype, not a live banking/payment gateway integration.

## Files
- `app.py` — Streamlit user interface
- `preprocessing.py` — cleaning and feature engineering
- `fraud_model.py` — model training, scoring and evaluation
- `sample_data.py` — script to regenerate the illustrative sample dataset
- `data/sample_transactions.csv` — included sample data
