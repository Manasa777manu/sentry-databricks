# SENTRY-DB — Real-Time Fraud Detection on Databricks

Extension of the original **SENTRY** fraud detection system, migrating the data
layer onto **Databricks (Delta Lake)** so the pipeline reflects a real
Lakehouse-style architecture instead of local CSV files.

## Why this exists
The original SENTRY combined XGBoost + SMOTE + SHAP for real-time credit card
fraud scoring with a Flask/SSE dashboard. This version keeps that same
modeling core but moves ingestion, storage, and feature querying onto
Databricks — matching how a real financial-services data team would build it.

## Architecture

```
raw CSV (Kaggle credit card dataset)
        │
        ▼
notebooks/01_ingest_to_delta.py   → loads raw data into a Delta table
        │
        ▼
notebooks/02_train_model.py       → reads from Delta, trains XGBoost + SMOTE,
                                     computes SHAP values, saves model artifact
        │
        ▼
src/model.py                      → shared scoring + explainability logic
        │
        ▼
app.py                            → Flask/SSE API, scores incoming transactions,
                                     streams alerts to the live dashboard
```

## Setup

1. Create a free Databricks workspace (Community Edition or free trial):
   https://www.databricks.com/try-databricks
2. Copy `.env.example` to `.env` and fill in your workspace URL + access token.
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Upload `notebooks/01_ingest_to_delta.py` and `02_train_model.py` into your
   Databricks workspace and run them there (they use `dbutils` / Spark, so
   they won't run locally — that's expected).
5. Export the trained model artifact from Databricks (e.g. to DBFS or a
   volume), download it locally into `data/model.pkl`.
6. Run the API locally:
   ```
   python app.py
   ```

## What to say about this project in interviews

- You moved a working ML pipeline from local files onto a Lakehouse
  architecture (Delta Lake tables, Spark-based feature engineering).
- The model layer (XGBoost, SMOTE, SHAP) didn't change — you decoupled
  storage/compute from modeling, which is the actual skill being tested here.
- You can speak to *why* Delta Lake matters (ACID transactions, versioning,
  schema enforcement) vs. flat CSVs — that's a real differentiator over most
  fresher portfolios.

## Dataset
Uses the public Kaggle "Credit Card Fraud Detection" dataset (or any similar
public transaction dataset). Not included in this repo — download separately.

## Results

Trained XGBoost + SMOTE model on Databricks Delta table (284,807 transactions):

- ROC-AUC: 0.9826
- Fraud recall: 0.86
- Fraud precision: 0.80

Model and training pipeline run entirely on Databricks — see notebooks/ for the code.
