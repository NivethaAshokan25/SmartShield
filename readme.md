# SmartShield: End-to-End Financial Fraud Detection Platform on Databricks

**Databricks Lakehouse** | **Delta Lake** | **Spark ML** | **MLflow** | **Databricks SQL** | **Workflows**

SmartShield is a production-style end-to-end fraud analytics platform built on the [Databricks Lakehouse](https://www.databricks.com/product/databricks-lakehouse-platform) ecosystem to simulate large-scale financial transaction surveillance.

---

## Project Objective

Financial institutions process millions of transactions daily, making manual fraud surveillance impossible at scale.

**SmartShield aims to:**
- Simulate enterprise-scale daily transaction ingestion
- Build a scalable Medallion Lakehouse fraud processing platform
- Engineer fraud behavioral indicators
- Train and benchmark machine learning fraud classifiers
- Generate selective production fraud alerts
- Operationalize the end-to-end pipeline using Databricks orchestration

> **Production KPI:**  
> ~1.13M incoming transactions → ~5K analyst-review fraud alerts per batch cycle

---

## Architecture Diagram

![SmartShield Architecture](architecture/SmartShield_Architecture.png)

---

## Technology Stack

| Layer                | Technology Used                                                                 |
|----------------------|--------------------------------------------------------------------------------|
| Data Platform        | [Databricks](https://www.databricks.com/)                                       |
| Storage Layer        | [Delta Lake](https://delta.io/)                                                 |
| Processing Engine    | [PySpark](https://spark.apache.org/docs/latest/api/python/)                     |
| ML Training          | [Spark MLlib](https://spark.apache.org/mllib/)                                  |
| Experiment Tracking  | [MLflow](https://mlflow.org/)                                                   |
| Dashboarding         | [Databricks SQL](https://www.databricks.com/product/databricks-sql)             |
| Orchestration        | [Databricks Workflows](https://docs.databricks.com/en/workflows/index.html)     |
| Data Format          | CSV / Delta Tables                                                              |

---

## Dataset Information

- **Base Dataset Source:** [Financial Transactions Dataset (Kaggle)](https://www.kaggle.com/datasets)
- Synthetic scaling strategy expanded dataset to ~1.13 million records for enterprise batch fraud simulation.
- Daily raw feed landing simulated via:  
  `/FileStore/smartshield/raw_daily_feed/`

---

## Medallion Lakehouse Pipeline

### 1. Bronze Layer — Raw Ingestion ([01_bronze_ingestion.py](notebooks/01_bronze_ingestion.py))
- Ingest daily synthetic raw transaction files
- Append source metadata
- Persist immutable raw history in `bronze_transactions`

**Output Table:** `bronze_transactions`

---

### 2. Silver Layer — Cleansing & Validation ([02_silver_transformation.py](notebooks/02_silver_transformation.py))
- Null handling
- Duplicate transaction validation
- Data standardization
- Risk signal derivation
- Fraud flag normalization

**Output Table:** `silver_transactions`

---

### 3. Gold Layer — Fraud Feature Engineering ([03_gold_feature_engineering.py](notebooks/03_gold_feature_engineering.py))
- Engineered features:
  - `customer_avg_spend`
  - `customer_transaction_count`
  - `customer_fraud_history`
  - `merchant_fraud_rate`
  - `high_risk_channel_flag`
  - `abnormal_amount_flag`
  - `prior_fraud_flag`
  - `fraud_behavior_score`

**Output Table:** `gold_fraud_features`

---

## Machine Learning Fraud Modeling

**Notebook:** [04_ml_fraud_model_training.py](notebooks/04_ml_fraud_model_training.py)

Three classification models trained and benchmarked:
- Logistic Regression
- Random Forest Classifier
- Gradient Boosted Trees (GBT)

| Model                | AUC    | Precision | Recall   | F1      |
|----------------------|--------|-----------|----------|---------|
| Logistic Regression  | 0.9977 | 0.9846    | 0.9848   | 0.9847  |
| Random Forest        | 0.9982 | 0.9868    | 0.9871   | 0.9868  |
| GBT Classifier       | 0.9981 | 0.9870    | 0.9873   | 0.9871  |

**Selected Production Candidate:** GBT Classifier

---

## ML Experiment Tracking

**Notebook:** [05_mlflow_experiment_tracking.py](notebooks/05_mlflow_experiment_tracking.py)

All candidate models logged into an MLflow experiment for:
- Parameter comparison
- Metric benchmarking
- Best model candidate identification

**Experiment Name:**  
`/Shared/fraud_detection_experiment`

---

## Production Fraud Scoring Pipeline

**Notebook:** [06_fraud_scoring_pipeline.py](notebooks/06_fraud_scoring_pipeline.py)

Hybrid fraud surveillance scoring (ML-assisted + business rule thresholds) generates a production-ready analyst queue.

**Output Table:** `production_fraud_alerts`

> **Production KPI:**  
> Total Transactions Processed: ~1.13M  
> Final Predicted Fraud Alerts: ~5,129  
> Actual Fraud Records Captured: ~1,835

---

## Databricks SQL Dashboard Analytics

**SQL File:** [07_dashboard_queries.sql](notebooks/07_dashboard_queries.sql)

Business dashboards:
- Fraud Alerts by Country
- Fraud Alerts by Transaction Channel
- Alert Severity Distribution
- Top Risky Merchants
- Fraud Amount Band Analysis
- Actual Fraud vs Predicted Alerts KPI

---

## Workflow Orchestration

**Documentation:** [08_workflow_setup.md](notebooks/08_workflow_setup.md)

SmartShield platform operationalized using [Databricks Workflows](https://docs.databricks.com/en/workflows/index.html):


Bronze Ingestion
    ↓
Silver Transformation
    ↓
Gold Feature Engineering
    ↓
Production Fraud Scoring
    ↓
Dashboard Refresh


- **Schedule:** Daily Batch Execution
- **Retry Count:** 2
- **Email Alert Notifications**

---

## Repository Structure


smartshield-fraud-detection-databricks/
│
├── notebooks/
│   ├── 01_bronze_ingestion.py
│   ├── 02_silver_transformation.py
│   ├── 03_gold_feature_engineering.py
│   ├── 04_ml_fraud_model_training.py
│   ├── 05_mlflow_experiment_tracking.py
│   ├── 06_fraud_scoring_pipeline.py
│   ├── 07_dashboard_queries.sql
│   └── 08_workflow_setup.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── screenshots/
├── architecture/
├── presentation/
├── requirements.txt
└── README.md


---

## Key Business Outcomes

- Built a complete enterprise-style Medallion Lakehouse fraud detection pipeline
- Simulated daily ingestion of over 1.13M financial transactions
- Reduced operational analyst review volume to ~0.45% high-risk alerts
- Benchmarked three Spark ML fraud classifiers with MLflow experiment tracking
- Automated recurring fraud surveillance through Databricks Workflows
- Delivered downstream SQL-ready fraud monitoring analytics

---

## Future Enhancements

- Real-time fraud scoring using Structured Streaming
- Model Registry deployment with REST serving
- Alert feedback loop retraining
- Analyst case management integration
- Drift monitoring and anomaly alerting

---

## Author

**Bala Nivetha A**