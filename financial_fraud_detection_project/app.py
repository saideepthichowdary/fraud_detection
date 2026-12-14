"""Streamlit dashboard: AI-Based Financial Anomaly and Fraud Detection System."""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from preprocessing import prepare_transactions
from fraud_model import FraudDetectionModel

st.set_page_config(page_title="Financial Fraud Detection", page_icon="🛡️", layout="wide")
st.title("AI-Based Financial Anomaly and Fraud Detection System")
st.caption("Hybrid anomaly detection, fraud classification, behavioural profiling and risk-based alerts")


uploaded = st.sidebar.file_uploader("Upload transaction CSV", type=["csv"])
if uploaded:
    raw = pd.read_csv(uploaded)
else:
    st.sidebar.info("Using the included sample dataset. Upload your own CSV to analyse it.")
    raw = pd.read_csv("data/sample_transactions.csv")

try:
    clean = prepare_transactions(raw)
    if clean["is_fraud"].nunique() < 2:
        st.error("The dataset must contain both 0 and 1 values in is_fraud to train the classifier.")
        st.stop()
    model = FraudDetectionModel().fit(clean)
    scored = model.score(clean)
except Exception as exc:
    st.error(str(exc))
    st.stop()

pages = ["Executive Dashboard", "Analyze Transaction", "Transaction Ledger", "Behavioural Profiling",
         "Isolation Forest", "Random Forest", "SHAP Explainability", "Model Evaluation", "Resources & Tools"]
page = st.sidebar.radio("Navigation", pages)

if page == "Executive Dashboard":
    a, b, c, d = st.columns(4)
    a.metric("Transactions", f"{len(scored):,}")
    b.metric("High-risk alerts", int((scored.risk_level == "High").sum()))
    c.metric("Average risk score", f"{scored.risk_score.mean():.1f}/100")
    d.metric("Fraud labels", int(scored.is_fraud.sum()))
    st.subheader("Risk distribution")
    st.bar_chart(scored["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0))
    st.subheader("Latest high-risk transactions")
    st.dataframe(scored[scored.risk_level == "High"].sort_values("risk_score", ascending=False).head(15), use_container_width=True)

elif page == "Analyze Transaction":
    st.subheader("Screen one transaction")
    with st.form("transaction_form"):
        user_id = st.text_input("User ID", "U001")
        amount = st.number_input("Transaction amount", min_value=0.01, value=2500.0)
        timestamp = st.text_input("Transaction date and time (ISO format)", value=pd.Timestamp.now().isoformat())
        location = st.text_input("Location", "Bengaluru")
        transaction_type = st.selectbox("Transaction type", sorted(clean.transaction_type.unique()))
        submitted = st.form_submit_button("Analyse transaction")
    if submitted:
        one = pd.DataFrame([{"user_id": user_id, "amount": amount, "timestamp": timestamp,
                             "location": location, "transaction_type": transaction_type, "is_fraud": 0}])
        # Add historical rows for this user so the behavioural profile is meaningful.
        history = clean[clean.user_id == user_id].tail(30)
        combined = pd.concat([history, one], ignore_index=True)
        result = model.score(combined).tail(1).iloc[0]
        st.metric("Risk score", f"{result.risk_score:.1f}/100", str(result.risk_level))
        st.write(f"Fraud probability: **{result.fraud_probability:.1f}%**")
        st.write(f"Anomaly score: **{result.anomaly_score:.1f}/100**")
        st.warning("Review this transaction." if result.risk_level == "High" else "No high-risk alert generated.")

elif page == "Transaction Ledger":
    risk = st.multiselect("Risk level", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    types = st.multiselect("Transaction type", sorted(scored.transaction_type.unique()), default=sorted(scored.transaction_type.unique()))
    view = scored[scored.risk_level.astype(str).isin(risk) & scored.transaction_type.isin(types)]
    st.dataframe(view.sort_values("risk_score", ascending=False), use_container_width=True)
    st.download_button("Download scored transactions", view.to_csv(index=False), "scored_transactions.csv", "text/csv")

elif page == "Behavioural Profiling":
    user = st.selectbox("Select user", sorted(scored.user_id.unique()))
    profile = scored[scored.user_id == user]
    st.metric("Average transaction amount", f"{profile.amount.mean():,.2f}")
    st.metric("Most frequent location", profile.location.mode().iat[0] if not profile.empty else "N/A")
    st.dataframe(profile[["timestamp", "amount", "location", "amount_deviation_ratio", "unfamiliar_location", "risk_score"]], use_container_width=True)
    st.line_chart(profile.set_index("timestamp")["amount"])

elif page == "Isolation Forest":
    st.subheader("Anomaly detection")
    st.write("Isolation Forest identifies transactions that differ from the overall transaction patterns.")
    st.bar_chart(scored.sort_values("anomaly_score", ascending=False).head(20).set_index("timestamp")["anomaly_score"])
    st.dataframe(scored.sort_values("anomaly_score", ascending=False).head(25), use_container_width=True)

elif page == "Random Forest":
    st.subheader("Fraud classification")
    st.write("The Random Forest classifier estimates the probability that a transaction is fraudulent.")
    importance = pd.Series(model.random_forest.feature_importances_, index=model.feature_columns).sort_values(ascending=False).head(15)
    st.bar_chart(importance)
    st.dataframe(scored.sort_values("fraud_probability", ascending=False).head(25), use_container_width=True)

elif page == "SHAP Explainability":
    st.subheader("Transaction explanation")
    st.info("This view shows model feature importance as a global explanation. For a transaction-specific SHAP waterfall, install SHAP and extend this view using the TreeExplainer API.")
    importance = pd.Series(model.random_forest.feature_importances_, index=model.feature_columns).sort_values(ascending=False).head(15)
    st.bar_chart(importance)
    st.caption("Feature importance indicates which inputs the Random Forest relied on most overall; it is not a causal explanation.")

elif page == "Model Evaluation":
    cols = st.columns(5)
    for col, (name, value) in zip(cols, model.metrics.items()):
        col.metric(name, "N/A" if pd.isna(value) else f"{value:.3f}")
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(model.confusion, index=["Actual legitimate", "Actual fraud"], columns=["Predicted legitimate", "Predicted fraud"]))

else:
    st.subheader("Project files")
    st.markdown("- `app.py`: Streamlit dashboard\n- `preprocessing.py`: cleaning and feature engineering\n- `fraud_model.py`: Isolation Forest, Random Forest, scoring and evaluation\n- `data/sample_transactions.csv`: illustrative dataset\n- `requirements.txt`: Python dependencies")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.download_button("Download current scored data", scored.to_csv(index=False), "fraud_detection_results.csv", "text/csv")
