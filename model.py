"""
model.py — shared scoring + explainability logic for SENTRY-DB.

This is the piece that stays constant whether the data came from a local
CSV (original SENTRY) or Databricks Delta (this version). Keeping this
decoupled from the data source is the actual architectural point of this
project: storage/compute changed, the modeling contract didn't.
"""

import pickle
import shap
import numpy as np
import pandas as pd
from pathlib import Path


class FraudScorer:
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No model found at {model_path}. "
                "Run notebooks/02_train_model.py in Databricks first, "
                "then download the artifact to this path."
            )
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        self.explainer = shap.TreeExplainer(self.model)

    def score(self, transaction: dict) -> dict:
        """Score a single transaction and return risk + top contributing features."""
        row = pd.DataFrame([transaction])
        prob = float(self.model.predict_proba(row)[0][1])
        shap_values = self.explainer.shap_values(row)

        # Rank features by absolute SHAP contribution for this transaction
        contributions = sorted(
            zip(row.columns, shap_values[0]),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]

        return {
            "fraud_probability": round(prob, 4),
            "is_flagged": prob > 0.5,
            "top_factors": [
                {"feature": feat, "impact": round(float(val), 4)}
                for feat, val in contributions
            ],
        }
