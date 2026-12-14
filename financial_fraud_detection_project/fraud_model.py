"""Training and scoring functions for Isolation Forest + Random Forest."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from preprocessing import add_features, model_matrix

class FraudDetectionModel:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.isolation_forest = IsolationForest(n_estimators=150, contamination="auto", random_state=random_state)
        self.random_forest = RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=random_state, n_jobs=-1)
        self.feature_columns = None
        self.is_trained = False
        self.metrics = {}
        self.confusion = None

    def fit(self, clean_df: pd.DataFrame):
        featured = add_features(clean_df)
        X = model_matrix(featured)
        y = featured["is_fraud"].astype(int)
        if y.nunique() < 2:
            raise ValueError("Training needs both legitimate (0) and fraudulent (1) examples in is_fraud.")
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=self.random_state, stratify=stratify)
        self.feature_columns = X.columns.tolist()
        self.isolation_forest.fit(X_train)
        self.random_forest.fit(X_train, y_train)
        probabilities = self.random_forest.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        self.metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else float("nan")
        }
        self.confusion = confusion_matrix(y_test, predictions, labels=[0, 1])
        self.is_trained = True
        return self

    def score(self, clean_df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_trained:
            raise RuntimeError("Train the model before scoring transactions.")
        featured = add_features(clean_df)
        X = model_matrix(featured).reindex(columns=self.feature_columns, fill_value=0)
        probabilities = self.random_forest.predict_proba(X)[:, 1]
        # IsolationForest decision_function: lower values are more anomalous.
        raw_anomaly = -self.isolation_forest.decision_function(X)
        lo, hi = np.min(raw_anomaly), np.max(raw_anomaly)
        anomaly_score = (raw_anomaly - lo) / (hi - lo) * 100 if hi > lo else np.zeros(len(raw_anomaly))
        featured["fraud_probability"] = probabilities * 100
        featured["anomaly_score"] = anomaly_score
        featured["risk_score"] = np.clip(0.55 * probabilities * 100 + 0.45 * anomaly_score, 0, 100)
        featured["risk_level"] = pd.cut(featured["risk_score"], bins=[-0.01, 34, 69, 100], labels=["Low", "Medium", "High"])
        featured["alert_status"] = np.where(featured["risk_level"].astype(str) == "High", "Review", "Monitor")
        return featured
