# Databricks notebook source
# MAGIC %md
# MAGIC DASHBOARD 1 — FRAUD ALERTS BY COUNTRY

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     country_code,
# MAGIC     COUNT(*) AS total_alerts
# MAGIC FROM production_fraud_alerts
# MAGIC GROUP BY country_code
# MAGIC ORDER BY total_alerts DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC DASHBOARD 2 — FRAUD ALERTS BY TRANSACTION CHANNEL

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     transaction_channel,
# MAGIC     COUNT(*) AS total_alerts
# MAGIC FROM production_fraud_alerts
# MAGIC GROUP BY transaction_channel
# MAGIC ORDER BY total_alerts DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC DASHBOARD 3 — ALERT SEVERITY DISTRIBUTION

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     alert_severity,
# MAGIC     COUNT(*) AS severity_count
# MAGIC FROM production_fraud_alerts
# MAGIC GROUP BY alert_severity
# MAGIC ORDER BY severity_count DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC DASHBOARD 4 — TOP 10 HIGH RISK MERCHANTS

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     merchant_id,
# MAGIC     COUNT(*) AS fraud_alert_count,
# MAGIC     ROUND(AVG(fraud_behavior_score),2) AS avg_risk_score
# MAGIC FROM production_fraud_alerts
# MAGIC GROUP BY merchant_id
# MAGIC ORDER BY fraud_alert_count DESC
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC DASHBOARD 5 — FRAUD ALERT AMOUNT BAND

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     CASE
# MAGIC         WHEN Amount < 50 THEN 'LOW'
# MAGIC         WHEN Amount < 200 THEN 'MEDIUM'
# MAGIC         WHEN Amount < 1000 THEN 'HIGH'
# MAGIC         ELSE 'VERY_HIGH'
# MAGIC     END AS amount_band,
# MAGIC     COUNT(*) AS total_alerts
# MAGIC FROM production_fraud_alerts
# MAGIC GROUP BY
# MAGIC     CASE
# MAGIC         WHEN Amount < 50 THEN 'LOW'
# MAGIC         WHEN Amount < 200 THEN 'MEDIUM'
# MAGIC         WHEN Amount < 1000 THEN 'HIGH'
# MAGIC         ELSE 'VERY_HIGH'
# MAGIC     END
# MAGIC ORDER BY total_alerts DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC DASHBOARD 6 — DAILY PIPELINE ALERT TREND

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     DATE(scored_timestamp) AS scored_date,
# MAGIC     COUNT(*) AS alerts_generated
# MAGIC FROM production_fraud_alerts
# MAGIC GROUP BY DATE(scored_timestamp)
# MAGIC ORDER BY scored_date;

# COMMAND ----------

# MAGIC %md
# MAGIC DASHBOARD 7 — ACTUAL FRAUD VS PREDICTED ALERTS

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS actual_fraud_records,
# MAGIC     SUM(CASE WHEN production_fraud_prediction = 1 THEN 1 ELSE 0 END) AS predicted_alerts
# MAGIC FROM production_fraud_alerts;