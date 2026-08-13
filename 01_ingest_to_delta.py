# Databricks notebook source
# ---------------------------------------------------------------------------
# 01_ingest_to_delta.py
#
# Run this INSIDE a Databricks workspace (import as a notebook, or run as a
# Databricks job). It will NOT run on your local machine — it depends on
# Spark + dbutils, which only exist in the Databricks runtime.
#
# What it does:
#   1. Reads the raw credit-card-transaction CSV (uploaded to DBFS/a volume)
#   2. Writes it out as a managed Delta table
#   3. Runs a couple of sanity checks so you have something to screenshot
#      for your README / portfolio
# ---------------------------------------------------------------------------

# COMMAND ----------

# Upload your CSV first via: Catalog > Add Data > Upload File
# then update this path to wherever Databricks puts it.
RAW_PATH = "/Volumes/main/default/sentry_raw/creditcard.csv"
TABLE_NAME = "main.default.transactions"

# COMMAND ----------

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(RAW_PATH)
)

print(f"Rows loaded: {df.count()}")
df.printSchema()

# COMMAND ----------

# Write as a managed Delta table — this gives you ACID transactions,
# time travel, and schema enforcement for free, which is the whole point
# of doing this instead of just reading a CSV in pandas.
(
    df.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(TABLE_NAME)
)

print(f"Wrote Delta table: {TABLE_NAME}")

# COMMAND ----------

# Sanity check — class imbalance (fraud vs. legit), useful to screenshot
display(spark.sql(f"""
    SELECT Class, COUNT(*) as n
    FROM {TABLE_NAME}
    GROUP BY Class
"""))

# COMMAND ----------

# Sanity check — table history (proves Delta's versioning capability,
# good talking point for interviews)
display(spark.sql(f"DESCRIBE HISTORY {TABLE_NAME}"))
