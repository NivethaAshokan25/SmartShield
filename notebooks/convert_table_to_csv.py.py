# Databricks notebook source
base_export_path = "/Workspace/Users/balanivetha2001@gmail.com/SmartShield/data/processed"

# COMMAND ----------

spark.table("bronze_transactions") \
    .limit(1000) \
    .toPandas() \
    .to_csv("/Workspace/Users/balanivetha2001@gmail.com/SmartShield/data/processed/bronze_transactions.csv", index=False)

# COMMAND ----------

spark.table("silver_transactions") \
    .limit(1000) \
    .toPandas() \
    .to_csv("/Workspace/Users/balanivetha2001@gmail.com/SmartShield/data/processed/silver_transactions.csv", index=False)

# COMMAND ----------

spark.table("gold_fraud_features") \
    .limit(1000) \
    .toPandas() \
    .to_csv("/Workspace/Users/balanivetha2001@gmail.com/SmartShield/data/processed/gold_fraud_features.csv", index=False)

# COMMAND ----------

spark.table("fraud_alerts_table") \
    .limit(1000) \
    .toPandas() \
    .to_csv("/Workspace/Users/balanivetha2001@gmail.com/SmartShield/data/processed/fraud_alerts_table.csv", index=False)

# COMMAND ----------

spark.table("production_fraud_alerts") \
    .limit(1000) \
    .toPandas() \
    .to_csv("/Workspace/Users/balanivetha2001@gmail.com/SmartShield/data/processed/production_fraud_alerts.csv", index=False)