# Databricks notebook source
gold_df = spark.table("silver_transactions")

# COMMAND ----------

print("Silver Input Count:", gold_df.count())
print("Silver Input Columns:", len(gold_df.columns))

# COMMAND ----------

from pyspark.sql.window import Window

# COMMAND ----------

cust_window = Window.partitionBy("customer_id")

# COMMAND ----------

from pyspark.sql import functions as F
gold_df = gold_df.withColumn(
    "customer_avg_spend",
    F.avg("Amount").over(cust_window)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "customer_transaction_count",
    F.count("transaction_id").over(cust_window)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "customer_fraud_history",
    F.sum("Class").over(cust_window)
)

# COMMAND ----------

display(
    gold_df.select(
        "customer_id",
        "Amount",
        "customer_avg_spend",
        "customer_transaction_count",
        "customer_fraud_history",
        "Class"
    ).where(F.col("Class") == 1).limit(20)
)

# COMMAND ----------

display(gold_df.count())

# COMMAND ----------

merchant_window = Window.partitionBy("merchant_id")

# COMMAND ----------

gold_df = gold_df.withColumn(
    "merchant_total_txns",
    F.count("transaction_id").over(merchant_window)
)

gold_df = gold_df.withColumn(
    "merchant_fraud_txns",
    F.sum("Class").over(merchant_window)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "merchant_fraud_rate",
    F.round(F.col("merchant_fraud_txns") / F.col("merchant_total_txns"), 4)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "amount_vs_customer_avg_ratio",
    F.round(F.col("Amount") / F.col("customer_avg_spend"), 2)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "abnormal_amount_flag",
    F.when(F.col("amount_vs_customer_avg_ratio") > 3, 1).otherwise(0)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "customer_fraud_exposure_flag",
    F.when(F.col("customer_fraud_history") > 0, 1).otherwise(0)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "fraud_intensity_score",
    F.col("risk_signal_count") +
    F.col("abnormal_amount_flag") +
    F.col("customer_fraud_exposure_flag") +
    F.col("high_risk_country_flag") +
    F.col("high_risk_channel_flag")
)

# COMMAND ----------

display(
    gold_df.select(
        "transaction_id",
        "customer_id",
        "merchant_id",
        "Amount",
        "customer_avg_spend",
        "merchant_fraud_rate",
        "amount_vs_customer_avg_ratio",
        "abnormal_amount_flag",
        "fraud_intensity_score",
        "Class"
    ).limit(20)
)

# COMMAND ----------

print("Gold Current Column Count:", len(gold_df.columns))

# COMMAND ----------

gold_df = gold_df.withColumn(
    "high_risk_merchant_flag",
    F.when(F.col("merchant_fraud_rate") > 0.01, 1).otherwise(0)
)

# COMMAND ----------

gold_df = gold_df.withColumn(
    "fraud_behavior_score",
    F.col("fraud_intensity_score") +
    F.col("high_risk_merchant_flag") +
    F.col("abnormal_amount_flag") +
    F.col("prior_fraud_flag")
)

# COMMAND ----------

display(
    gold_df.select(
        "transaction_id",
        "customer_id",
        "merchant_id",
        "merchant_fraud_rate",
        "amount_vs_customer_avg_ratio",
        "fraud_intensity_score",
        "high_risk_merchant_flag",
        "fraud_behavior_score",
        "Class"
    ).limit(20)
)

# COMMAND ----------

print("Gold Final Column Count:", len(gold_df.columns))

# COMMAND ----------

gold_df.write.format("delta").mode("overwrite").saveAsTable("gold_fraud_features")

# COMMAND ----------

spark.sql("select count(*) from gold_fraud_features").show()

# COMMAND ----------

display(spark.table("gold_fraud_features").limit(5))