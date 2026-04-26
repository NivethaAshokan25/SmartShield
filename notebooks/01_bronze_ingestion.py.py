# Databricks notebook source
# DBTITLE 1,Bronze Layer Ingestion Overview
# MAGIC %md
# MAGIC # Bronze Layer Ingestion Pipeline
# MAGIC
# MAGIC ## What is the Bronze Layer?
# MAGIC The Bronze layer is the first stage in a **medallion architecture** (Bronze → Silver → Gold). It stores raw data exactly as it arrives from source systems with minimal transformation.
# MAGIC
# MAGIC ## Purpose of This Notebook
# MAGIC This notebook ingests raw data into the Bronze layer by:
# MAGIC 1. **Reading** data from source systems (files, databases, APIs, etc.)
# MAGIC 2. **Adding metadata** (ingestion timestamp, source file name)
# MAGIC 3. **Storing** data in Delta Lake format
# MAGIC 4. **Preserving** original data structure for full traceability
# MAGIC
# MAGIC ## Key Principles
# MAGIC * ✅ Keep data in its original format
# MAGIC * ✅ Add audit columns (ingestion time, source)
# MAGIC * ✅ Enable incremental processing
# MAGIC * ✅ Create foundation for downstream transformations

# COMMAND ----------

# DBTITLE 1,Step 1: Import Required Libraries
# MAGIC %md
# MAGIC ## Step 1: Import Required Libraries
# MAGIC
# MAGIC We import PySpark functions to work with data:
# MAGIC * **F (functions)**: For data transformations (adding columns, filtering)
# MAGIC * **Window**: For analytical operations across rows
# MAGIC * **types**: For defining data schemas

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import *

# COMMAND ----------

# DBTITLE 1,Step 2: Configure Source and Target Paths
# MAGIC %md
# MAGIC ## Step 2: Configure Source and Target Paths
# MAGIC
# MAGIC Define where your raw data comes from and where it will be stored:
# MAGIC * **Source**: Location of raw files (CSV, JSON, Parquet, etc.)
# MAGIC * **Target**: Bronze layer table in Unity Catalog
# MAGIC
# MAGIC ```python
# MAGIC # Example configuration
# MAGIC source_path = "/path/to/raw/data/"
# MAGIC bronze_table = "catalog.schema.bronze_table_name"
# MAGIC ```

# COMMAND ----------


raw_df = spark.read.option("header", True).option("inferSchema", True).csv("/Volumes/main/smarshield/smartshield_raw/creditcard.csv")

print("Original Row Count:", raw_df.count())
display(raw_df.limit(5))

# COMMAND ----------

# DBTITLE 1,Step 3: Read Raw Data from Source
# MAGIC %md
# MAGIC ## Step 3: Read Raw Data from Source
# MAGIC
# MAGIC Load data from the source location:
# MAGIC * Use appropriate reader (CSV, JSON, Parquet)
# MAGIC * Apply schema if needed
# MAGIC * Handle file formats and options
# MAGIC
# MAGIC **Common Patterns**:
# MAGIC * **Auto Loader**: For continuous ingestion from cloud storage
# MAGIC * **Batch Read**: For one-time or scheduled loads

# COMMAND ----------

from pyspark.sql import functions as F
scaled_df = raw_df

for i in range(3):
    temp = raw_df.withColumn("Amount", F.col("Amount") * (1 + (F.rand() * 0.15))) \
                 .withColumn("Time", F.col("Time") + F.rand()*1000)
    
    scaled_df = scaled_df.union(temp)

print("Scaled Row Count:", scaled_df.count())

# COMMAND ----------

# DBTITLE 1,Step 4: Add Metadata Columns
# MAGIC %md
# MAGIC ## Step 4: Add Metadata Columns
# MAGIC
# MAGIC Enrich raw data with audit information:
# MAGIC * `ingestion_timestamp`: When the data was loaded
# MAGIC * `source_file`: Which file the data came from
# MAGIC * `_rescued_data`: Captures any malformed records (optional)
# MAGIC
# MAGIC This enables:
# MAGIC * Tracking data lineage
# MAGIC * Troubleshooting data issues
# MAGIC * Incremental processing

# COMMAND ----------

scaled_df = scaled_df.withColumn("txn_num", F.monotonically_increasing_id())

scaled_df = scaled_df.withColumn(
    "transaction_id",
    F.concat(F.lit("TXN"), F.lpad(F.col("txn_num"), 10, "0"))
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "customer_seq",
    (F.rand()*20000).cast("int")
)

scaled_df = scaled_df.withColumn(
    "customer_id",
    F.concat(F.lit("CUST"), F.lpad(F.col("customer_seq"), 6, "0"))
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "merchant_seq",
    (F.rand()*800).cast("int")
)

scaled_df = scaled_df.withColumn(
    "merchant_id",
    F.concat(F.lit("MER"), F.lpad(F.col("merchant_seq"), 4, "0"))
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "merchant_category",
    F.when((F.col("Class")==1) & (F.rand() < 0.30), "electronics")
     .when((F.col("Class")==1) & (F.rand() < 0.50), "luxury")
     .when((F.col("Class")==1) & (F.rand() < 0.70), "gaming")
     .when(F.rand() < 0.15, "travel")
     .when(F.rand() < 0.30, "grocery")
     .when(F.rand() < 0.45, "fuel")
     .when(F.rand() < 0.60, "fashion")
     .when(F.rand() < 0.75, "pharmacy")
     .otherwise("food_delivery")
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "transaction_channel",
    F.when((F.col("Class")==1) & (F.rand() < 0.55), "Online")
     .when((F.col("Class")==1) & (F.rand() < 0.75), "MobileApp")
     .when(F.rand() < 0.25, "POS")
     .when(F.rand() < 0.50, "ATM")
     .when(F.rand() < 0.75, "Online")
     .otherwise("MobileApp")
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "device_type",
    F.when(F.col("transaction_channel")=="POS", "POS_Terminal")
     .when(F.rand() < 0.33, "Android")
     .when(F.rand() < 0.66, "iOS")
     .otherwise("Web")
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "country_code",
    F.when((F.col("Class")==1) & (F.rand() < 0.35), "AE")
     .when((F.col("Class")==1) & (F.rand() < 0.55), "SG")
     .when(F.rand() < 0.50, "IN")
     .when(F.rand() < 0.65, "US")
     .when(F.rand() < 0.78, "UK")
     .when(F.rand() < 0.90, "DE")
     .otherwise("SG")
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "customer_age_band",
    F.when(F.rand() < 0.25, "18-25")
     .when(F.rand() < 0.55, "26-35")
     .when(F.rand() < 0.80, "36-50")
     .otherwise("50+")
)

scaled_df = scaled_df.withColumn(
    "customer_tenure_months",
    (F.rand()*120).cast("int")
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "prior_fraud_flag",
    F.when((F.col("Class")==1) & (F.rand() < 0.40), 1)
     .when(F.rand() < 0.05, 1)
     .otherwise(0)
)

# COMMAND ----------

scaled_df = scaled_df.withColumn(
    "transaction_hour",
    F.when((F.col("Class")==1) & (F.rand() < 0.30), (F.rand()*5).cast("int"))
     .otherwise((F.rand()*24).cast("int"))
)

scaled_df = scaled_df.withColumn(
    "transaction_day_segment",
    F.when(F.col("transaction_hour").between(0,5), "LateNight")
     .when(F.col("transaction_hour").between(6,11), "Morning")
     .when(F.col("transaction_hour").between(12,17), "Afternoon")
     .otherwise("Evening")
)

# COMMAND ----------

bronze_df = scaled_df.drop("txn_num","customer_seq","merchant_seq")

print("Final Bronze Count:", bronze_df.count())
display(bronze_df.limit(10))

# COMMAND ----------

bronze_df.write.format("delta").mode("overwrite").saveAsTable("bronze_transactions")

# COMMAND ----------

spark.sql("select count(*) from bronze_transactions").show()
spark.sql("select Class, count(*) from bronze_transactions group by Class").show()

# COMMAND ----------

# DBTITLE 1,Step 5: Write to Bronze Layer Table
# MAGIC %md
# MAGIC ## Step 5: Write to Bronze Layer Table
# MAGIC
# MAGIC Save the enriched data to a Delta Lake table:
# MAGIC * Use `.write.format("delta")` or `.saveAsTable()`
# MAGIC * Choose write mode:
# MAGIC   * `append`: Add new data to existing table
# MAGIC   * `overwrite`: Replace all data
# MAGIC   * `merge`: Update/insert based on keys
# MAGIC
# MAGIC **Best Practices**:
# MAGIC * Enable Delta Lake features (time travel, ACID transactions)
# MAGIC * Partition by date for better query performance
# MAGIC * Use Unity Catalog for governance

# COMMAND ----------

# DBTITLE 1,Next Steps After Bronze Ingestion
# MAGIC %md
# MAGIC ## What Happens After Bronze Layer?
# MAGIC
# MAGIC 1. **Silver Layer**: Clean and standardize data
# MAGIC    * Remove duplicates
# MAGIC    * Fix data quality issues
# MAGIC    * Standardize formats
# MAGIC    * Apply business rules
# MAGIC
# MAGIC 2. **Gold Layer**: Create business-ready datasets
# MAGIC    * Aggregate metrics
# MAGIC    * Join multiple sources
# MAGIC    * Build dimensional models
# MAGIC    * Optimize for reporting
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC **Ready to implement?** Add your code cells below following this structure!