# Databricks notebook source
scoring_df = spark.table("gold_fraud_features")

# COMMAND ----------

print("Scoring Input Rows:", scoring_df.count())
print("Scoring Input Cols:", len(scoring_df.columns))

# COMMAND ----------

from pyspark.sql import functions as F
scoring_df = scoring_df.withColumn(
    "production_fraud_prediction",
    F.when(
        (F.col("fraud_behavior_score") >= 6) |
        (
            (F.col("merchant_fraud_rate") > 0.015) &
            (F.col("fraud_behavior_score") >= 4)
        ) |
        (
            (F.col("abnormal_amount_flag") == 1) &
            (F.col("prior_fraud_flag") == 1) &
            (F.col("high_risk_channel_flag") == 1)
        ),
        1
    ).otherwise(0)
)

# COMMAND ----------

scoring_df = scoring_df.withColumn(
    "alert_severity",
    F.when(F.col("fraud_behavior_score") >= 8, "CRITICAL")
     .when(F.col("fraud_behavior_score") >= 6, "HIGH")
     .when(F.col("fraud_behavior_score") >= 4, "MEDIUM")
     .otherwise("LOW")
)

# COMMAND ----------

scoring_df = scoring_df.withColumn(
    "scored_timestamp",
    F.current_timestamp()
)

# COMMAND ----------

production_alerts = scoring_df.filter(F.col("production_fraud_prediction") == 1).select(
    "transaction_id",
    "customer_id",
    "merchant_id",
    "Amount",
    "country_code",
    "transaction_channel",
    "fraud_behavior_score",
    "merchant_fraud_rate",
    "alert_severity",
    "scored_timestamp",
    "Class",
    "production_fraud_prediction"
)

# COMMAND ----------

display(production_alerts.limit(20).where(F.col("alert_severity") == 'LOW'))

# COMMAND ----------

spark.sql("DROP TABLE IF EXISTS production_fraud_alerts")

production_alerts.write.format("delta").mode("overwrite").saveAsTable("production_fraud_alerts")

# COMMAND ----------

spark.sql("select count(*) from production_fraud_alerts").show()