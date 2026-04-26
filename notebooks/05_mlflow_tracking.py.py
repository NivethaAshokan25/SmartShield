# Databricks notebook source
import mlflow
import mlflow.spark

# COMMAND ----------

mlflow.set_experiment("/Shared/fraud_detection_experiment")

# COMMAND ----------

lr_auc = 0.9977429500718494
lr_precision = 0.9845742007758076
lr_recall = 0.9847893114080165
lr_f1 = 0.9846540693931117

rf_auc = 0.998200749356248
rf_precision = 0.9868148799745715
rf_recall = 0.9870503597122302
rf_f1 = 0.9867887020164856

gbt_auc = 0.9980612094822016
gbt_precision = 0.987031157133327
gbt_recall = 0.9872559095580677
gbt_f1 = 0.9870586851300687

# COMMAND ----------

with mlflow.start_run(run_name="Logistic_Regression_Model"):

    mlflow.log_param("model_type", "Logistic Regression")

    mlflow.log_metric("AUC", lr_auc)
    mlflow.log_metric("Precision", lr_precision)
    mlflow.log_metric("Recall", lr_recall)
    mlflow.log_metric("F1", lr_f1)

# COMMAND ----------

with mlflow.start_run(run_name="Random_Forest_Model"):

    mlflow.log_param("model_type", "Random Forest")
    mlflow.log_param("numTrees", 50)
    mlflow.log_param("maxDepth", 8)

    mlflow.log_metric("AUC", rf_auc)
    mlflow.log_metric("Precision", rf_precision)
    mlflow.log_metric("Recall", rf_recall)
    mlflow.log_metric("F1", rf_f1)

# COMMAND ----------

with mlflow.start_run(run_name="GBT_Best_Model"):

    mlflow.log_param("model_type", "GBT Classifier")
    mlflow.log_param("maxIter", 30)
    mlflow.log_param("maxDepth", 6)
    mlflow.log_param("selected_as_best_model", "YES")

    mlflow.log_metric("AUC", gbt_auc)
    mlflow.log_metric("Precision", gbt_precision)
    mlflow.log_metric("Recall", gbt_recall)
    mlflow.log_metric("F1", gbt_f1)