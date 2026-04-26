# Databricks notebook source
ml_df = spark.table("gold_fraud_features")

# COMMAND ----------

print("Gold ML Input Rows:", ml_df.count())
print("Gold ML Input Columns:", len(ml_df.columns))

# COMMAND ----------

feature_cols = [
    "Amount",
    "customer_tenure_months",
    "prior_fraud_flag",
    "transaction_hour",
    "valid_amount_flag",
    "high_risk_country_flag",
    "high_risk_channel_flag",
    "night_transaction_flag",
    "new_customer_flag",
    "dq_score",
    "risk_signal_count",
    "customer_avg_spend",
    "customer_transaction_count",
    "customer_fraud_history",
    "merchant_total_txns",
    "merchant_fraud_txns",
    "merchant_fraud_rate",
    "amount_vs_customer_avg_ratio",
    "abnormal_amount_flag",
    "customer_fraud_exposure_flag",
    "fraud_intensity_score",
    "high_risk_merchant_flag",
    "fraud_behavior_score"
]

# COMMAND ----------

label_col = "Class"

# COMMAND ----------

model_df = ml_df.select(feature_cols + [label_col])

# COMMAND ----------

print("Model Columns:", len(model_df.columns))
display(model_df.limit(5))

# COMMAND ----------

model_df.groupBy("Class").count().show()

# COMMAND ----------

from pyspark.sql import functions as F
fraud_df = model_df.filter(F.col("Class") == 1)
legit_df = model_df.filter(F.col("Class") == 0).sample(False, 0.02, seed=42)

balanced_df = fraud_df.union(legit_df)

# COMMAND ----------

balanced_df.groupBy("Class").count().show()

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)

final_ml_df = assembler.transform(balanced_df).select("features", "Class")

# COMMAND ----------

train_df, test_df = final_ml_df.randomSplit([0.8, 0.2], seed=42)

# COMMAND ----------

print("Train Count:", train_df.count())
print("Test Count:", test_df.count())

# COMMAND ----------

from pyspark.ml.classification import LogisticRegression

lr = LogisticRegression(
    featuresCol="features",
    labelCol="Class",
    predictionCol="prediction"
)

lr_model = lr.fit(train_df)

# COMMAND ----------

lr_pred = lr_model.transform(test_df)

# COMMAND ----------

display(lr_pred.select("Class", "prediction", "probability").limit(10))

# COMMAND ----------

from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# COMMAND ----------

auc_eval = BinaryClassificationEvaluator(
    labelCol="Class",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

lr_auc = auc_eval.evaluate(lr_pred)
print("LR AUC:", lr_auc)

# COMMAND ----------

precision_eval = MulticlassClassificationEvaluator(
    labelCol="Class",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

lr_precision = precision_eval.evaluate(lr_pred)
print("LR Precision:", lr_precision)

# COMMAND ----------

recall_eval = MulticlassClassificationEvaluator(
    labelCol="Class",
    predictionCol="prediction",
    metricName="weightedRecall"
)

lr_recall = recall_eval.evaluate(lr_pred)
print("LR Recall:", lr_recall)

# COMMAND ----------

f1_eval = MulticlassClassificationEvaluator(
    labelCol="Class",
    predictionCol="prediction",
    metricName="f1"
)

lr_f1 = f1_eval.evaluate(lr_pred)
print("LR F1:", lr_f1)

# COMMAND ----------

from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="Class",
    predictionCol="prediction",
    numTrees=50,
    maxDepth=8,
    seed=42
)

rf_model = rf.fit(train_df)

# COMMAND ----------

rf_pred = rf_model.transform(test_df)

# COMMAND ----------

rf_auc = auc_eval.evaluate(rf_pred)
print("RF AUC:", rf_auc)

# COMMAND ----------

rf_precision = precision_eval.evaluate(rf_pred)
print("RF Precision:", rf_precision)

# COMMAND ----------

rf_recall = recall_eval.evaluate(rf_pred)
print("RF Recall:", rf_recall)

# COMMAND ----------

rf_f1 = f1_eval.evaluate(rf_pred)
print("RF F1:", rf_f1)

# COMMAND ----------

from pyspark.ml.classification import GBTClassifier

gbt = GBTClassifier(
    featuresCol="features",
    labelCol="Class",
    predictionCol="prediction",
    maxIter=30,
    maxDepth=6,
    seed=42
)

gbt_model = gbt.fit(train_df)

# COMMAND ----------

gbt_pred = gbt_model.transform(test_df)

# COMMAND ----------

gbt_auc = auc_eval.evaluate(gbt_pred)
print("GBT AUC:", gbt_auc)

gbt_precision = precision_eval.evaluate(gbt_pred)
print("GBT Precision:", gbt_precision)

gbt_recall = recall_eval.evaluate(gbt_pred)
print("GBT Recall:", gbt_recall)

gbt_f1 = f1_eval.evaluate(gbt_pred)
print("GBT F1:", gbt_f1)

# COMMAND ----------

comparison_data = [
    ("Logistic Regression", lr_auc, lr_precision, lr_recall, lr_f1),
    ("Random Forest", rf_auc, rf_precision, rf_recall, rf_f1),
    ("GBT Classifier", gbt_auc, gbt_precision, gbt_recall, gbt_f1)
]

comparison_df = spark.createDataFrame(
    comparison_data,
    ["Model", "AUC", "Precision", "Recall", "F1"]
)

display(comparison_df)

# COMMAND ----------

full_feature_df = assembler.transform(model_df).select("features", "Class")

# COMMAND ----------

final_predictions = gbt_model.transform(full_feature_df)

# COMMAND ----------

display(final_predictions.select("Class", "prediction", "probability").limit(20))

# COMMAND ----------

fraud_alerts = final_predictions.filter(F.col("prediction") == 1)
print("Predicted Fraud Alerts:", fraud_alerts.count())

# COMMAND ----------

fraud_alerts.write.format("delta").mode("overwrite").saveAsTable("fraud_alerts_table")

# COMMAND ----------

spark.sql("select count(*) from fraud_alerts_table").show()

# COMMAND ----------

scoring_df = ml_df.select(
    "transaction_id",
    "customer_id",
    "merchant_id",
    "country_code",
    "transaction_channel",
    *feature_cols,
    "Class"
)

# COMMAND ----------

scoring_vector_df = assembler.transform(scoring_df)

# COMMAND ----------

scored_predictions = gbt_model.transform(scoring_vector_df)

# COMMAND ----------


from pyspark.ml.functions import vector_to_array

scored_predictions = scored_predictions.withColumn(
    "probability_array",
    vector_to_array("probability")
)

# COMMAND ----------

scored_predictions = scored_predictions.withColumn(
    "fraud_probability",
    F.round(F.expr("probability_array[1]"), 4)
)

# COMMAND ----------

fraud_alerts_final = scored_predictions.filter(F.col("prediction") == 1).select(
    "transaction_id",
    "customer_id",
    "merchant_id",
    "Amount",
    "country_code",
    "transaction_channel",
    "fraud_behavior_score",
    "Class",
    "prediction"
)

# COMMAND ----------

display(fraud_alerts_final.limit(20))

# COMMAND ----------

spark.sql("DROP TABLE IF EXISTS fraud_alerts_table")
fraud_alerts_final.write.format("delta").mode("overwrite").saveAsTable("fraud_alerts_table")

# COMMAND ----------

spark.sql("select count(*) from fraud_alerts_table").show()
display(spark.table("fraud_alerts_table").limit(10))