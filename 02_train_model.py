# Databricks notebook source
# ---------------------------------------------------------------------------
# 02_train_model.py
#
# Run this INSIDE a Databricks workspace, after 01_ingest_to_delta.py.
# It reads features from the Delta table (instead of a local CSV), trains
# the same XGBoost + SMOTE pipeline SENTRY already uses, computes SHAP
# values, and saves the model artifact so it can be downloaded and served
# locally by app.py.
# ---------------------------------------------------------------------------

# COMMAND ----------

# MAGIC %pip install imbalanced-learn shap xgboost

# COMMAND ----------

import pandas as pd
import numpy as np
import shap
import pickle
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

TABLE_NAME = "main.default.transactions"
MODEL_OUT_PATH = "/dbfs/FileStore/sentry/model.pkl"

# COMMAND ----------

# Read from Delta into a pandas DataFrame for the modeling step
# (fine at this dataset size; for much larger data you'd keep this
# distributed with Spark ML instead of collecting to pandas)
spark_df = spark.table(TABLE_NAME)
df = spark_df.toPandas()

X = df.drop(columns=["Class"])
y = df["Class"]

print(f"Total rows: {len(df)}, fraud rate: {y.mean():.4%}")

# COMMAND ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Same imbalance handling as the original SENTRY pipeline
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE:  {pd.Series(y_train_res).value_counts().to_dict()}")

# COMMAND ----------

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
)
model.fit(X_train_res, y_train_res)

# COMMAND ----------

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, preds))
print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")

# COMMAND ----------

# SHAP explainability — same as original SENTRY, kept intact
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test.sample(min(500, len(X_test)), random_state=42))

# In a Databricks notebook this renders inline; for the portfolio, screenshot
# this plot and drop it into your GitHub README
shap.summary_plot(shap_values, X_test.sample(min(500, len(X_test)), random_state=42))

# COMMAND ----------

# Save model artifact to DBFS so you can download it locally afterwards:
# Data > DBFS > FileStore > sentry > model.pkl
with open(MODEL_OUT_PATH, "wb") as f:
    pickle.dump(model, f)

print(f"Model saved to {MODEL_OUT_PATH}")
print("Download it via: https://<your-workspace>/files/sentry/model.pkl")
