# Databricks notebook source
bronze_df = spark.table("bronze_transactions")

# COMMAND ----------

print("Bronze Count:", bronze_df.count())
display(bronze_df.limit(5))

# COMMAND ----------

from pyspark.sql import functions as F
null_profile = bronze_df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c)
    for c in bronze_df.columns
])

display(null_profile)

# COMMAND ----------

dup_txn = bronze_df.groupBy("transaction_id").count().filter("count > 1")
print("Duplicate Transaction IDs:", dup_txn.count())

# COMMAND ----------

from pyspark.sql.window import Window

bronze_df = bronze_df.withColumn("row_num", F.row_number().over(Window.orderBy(F.monotonically_increasing_id())))

bronze_df = bronze_df.withColumn(
    "transaction_id",
    F.concat(F.lit("TXN_"), F.col("row_num"))
).drop("row_num")

# COMMAND ----------

display(
    bronze_df.groupBy("Class").count()
)

# COMMAND ----------

silver_df = bronze_df \
    .withColumn("Amount", F.col("Amount").cast("double")) \
    .withColumn("Time", F.col("Time").cast("double")) \
    .withColumn("Class", F.col("Class").cast("integer")) \
    .withColumn("customer_tenure_months", F.col("customer_tenure_months").cast("integer")) \
    .withColumn("prior_fraud_flag", F.col("prior_fraud_flag").cast("integer")) \
    .withColumn("transaction_hour", F.col("transaction_hour").cast("integer"))

# COMMAND ----------

silver_df = silver_df.withColumn(
    "valid_amount_flag",
    F.when(F.col("Amount") > 0, 1).otherwise(0)
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "valid_customer_flag",
    F.when(F.col("customer_id").isNotNull(), 1).otherwise(0)
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "valid_merchant_flag",
    F.when(F.col("merchant_id").isNotNull(), 1).otherwise(0)
)

# COMMAND ----------

print("Silver Column Count:", len(silver_df.columns))

# COMMAND ----------

silver_df = silver_df.filter(
    (F.col("valid_amount_flag") == 1) &
    (F.col("valid_customer_flag") == 1) &
    (F.col("valid_merchant_flag") == 1)
)

# COMMAND ----------

print("Post Validation Count:", silver_df.count())

# COMMAND ----------

silver_df = silver_df.withColumn(
    "amount_band",
    F.when(F.col("Amount") < 50, "LOW")
     .when(F.col("Amount") < 200, "MEDIUM")
     .when(F.col("Amount") < 1000, "HIGH")
     .otherwise("VERY_HIGH")
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "high_risk_country_flag",
    F.when(F.col("country_code").isin("AE","SG"), 1).otherwise(0)
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "high_risk_channel_flag",
    F.when(F.col("transaction_channel").isin("Online","MobileApp"), 1).otherwise(0)
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "night_transaction_flag",
    F.when(F.col("transaction_day_segment") == "LateNight", 1).otherwise(0)
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "new_customer_flag",
    F.when(F.col("customer_tenure_months") < 6, 1).otherwise(0)
)

# COMMAND ----------

display(
    silver_df.select(
        "Amount",
        "amount_band",
        "country_code",
        "high_risk_country_flag",
        "transaction_channel",
        "high_risk_channel_flag",
        "transaction_day_segment",
        "night_transaction_flag",
        "customer_tenure_months",
        "new_customer_flag"
    ).limit(20)
)

# COMMAND ----------

print("Silver Final Column Count:", len(silver_df.columns))

# COMMAND ----------

silver_df = silver_df.withColumn(
    "dq_score",
    F.col("valid_amount_flag") +
    F.col("valid_customer_flag") +
    F.col("valid_merchant_flag")
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "risk_signal_count",
    F.col("high_risk_country_flag") +
    F.col("high_risk_channel_flag") +
    F.col("night_transaction_flag") +
    F.col("new_customer_flag") +
    F.col("prior_fraud_flag")
)

# COMMAND ----------

display(
    silver_df.select(
        "transaction_id",
        "customer_id",
        "merchant_id",
        "Amount",
        "Class",
        "dq_score",
        "risk_signal_count"
    ).limit(20)
)

# COMMAND ----------

print("Silver Curated Column Count:", len(silver_df.columns))

# COMMAND ----------

silver_df.write.format("delta").mode("overwrite").saveAsTable("silver_transactions")

# COMMAND ----------

spark.sql("select count(*) from silver_transactions").show()

# COMMAND ----------

display(spark.table("silver_transactions").limit(5))