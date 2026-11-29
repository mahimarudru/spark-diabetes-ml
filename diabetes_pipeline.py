"""
==============================================================================
ASSIGNMENT 3: MACHINE LEARNING PIPELINE USING SPARK MLLIB
Title: Healthcare Disease Prediction Using Apache Spark MLlib
Dataset: Pima Indians Diabetes Dataset
==============================================================================

DATASET SOURCE (Pima Indians Diabetes Dataset):
  Kaggle  : https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
  UCI ML  : https://archive.ics.uci.edu/dataset/34/diabetes
  Direct  : https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv

The dataset is automatically downloaded when the script runs.
Alternatively, download diabetes.csv manually from either link above
and place it in the same folder as this script.
=============================================================================="""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. SPARK SESSION SETUP
# ─────────────────────────────────────────────────────────────────────────────
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = (
    SparkSession.builder
    .appName("HealthcareDiabetesPrediction")
    .master("local[*]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

print("=" * 70)
print("  ASSIGNMENT 3 — Healthcare Diabetes Prediction (Spark MLlib)")
print("=" * 70)
print(f"\n  Spark version : {spark.version}")
print(f"  Python version: {sys.version.split()[0]}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("─" * 70)
print("STEP 1 ▸ Loading Pima Indians Diabetes Dataset")
print("─" * 70)

DATASET_PATH = "diabetes.csv"

# If the CSV is not present, auto-download it
# Source: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
# Mirror: https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv
if not os.path.exists(DATASET_PATH):
    print("  Dataset not found locally — downloading …")
    print("  Source: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database")
    import urllib.request
    URL = (
        "https://raw.githubusercontent.com/plotly/datasets/master/"
        "diabetes.csv"
    )
    try:
        urllib.request.urlretrieve(URL, DATASET_PATH)
        print(f"  ✔ Downloaded → {DATASET_PATH}")
    except Exception as e:
        print(f"  ✘ Download failed: {e}")
        print("  Creating synthetic dataset for demonstration …")
        # Synthetic fallback: 768 rows mirroring Pima distribution
        import random, csv, math
        random.seed(42)
        header = [
            "Pregnancies","Glucose","BloodPressure","SkinThickness",
            "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"
        ]
        rows = []
        for _ in range(768):
            outcome = random.choice([0, 0, 1])
            rows.append([
                random.randint(0, 17),
                random.randint(50, 199),
                random.randint(0, 122),
                random.randint(0, 99),
                random.randint(0, 846),
                round(random.uniform(0, 67.1), 1),
                round(random.uniform(0.078, 2.42), 3),
                random.randint(21, 81),
                outcome
            ])
        with open(DATASET_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"  ✔ Synthetic dataset created → {DATASET_PATH}")

df_raw = spark.read.csv(DATASET_PATH, header=True, inferSchema=True)
print(f"\n  Rows : {df_raw.count():,}")
print(f"  Cols : {len(df_raw.columns)}")
print("\n  Schema:")
df_raw.printSchema()
print("\n  Sample rows:")
df_raw.show(5, truncate=False)

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("─" * 70)
print("STEP 2 ▸ Data Preprocessing")
print("─" * 70)

# 2a — Cast all columns to Double for MLlib compatibility
for col_name in df_raw.columns:
    df_raw = df_raw.withColumn(col_name, F.col(col_name).cast(DoubleType()))

# 2b — Identify missing / zero values
# In Pima dataset, zeros in medical columns are physiologically invalid
zero_invalid_cols = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
]
print("\n  Zero-value counts (physiologically invalid) before imputation:")
for c in zero_invalid_cols:
    cnt = df_raw.filter(F.col(c) == 0).count()
    print(f"    {c:<30} zeros = {cnt}")

# 2c — Replace zeros with column median (robust imputation)
df_clean = df_raw
for c in zero_invalid_cols:
    median_val = (
        df_raw
        .filter(F.col(c) != 0)
        .approxQuantile(c, [0.5], 0.001)[0]
    )
    df_clean = df_clean.withColumn(
        c, F.when(F.col(c) == 0, median_val).otherwise(F.col(c))
    )
    print(f"  ✔ Imputed {c:<26} with median = {median_val:.2f}")

# 2d — Null count check
print("\n  Null-value check after imputation:")
null_counts = df_clean.select(
    [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df_clean.columns]
)
null_counts.show()

# 2e — Class distribution
print("  Class distribution (Outcome):")
df_clean.groupBy("Outcome").count().orderBy("Outcome").show()

# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("─" * 70)
print("STEP 3 ▸ Feature Engineering")
print("─" * 70)

FEATURE_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
LABEL_COL = "Outcome"

# VectorAssembler → raw feature vector
assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features")

# StandardScaler → normalise feature magnitudes (zero mean, unit std)
scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withMean=True,
    withStd=True
)

print(f"  Feature columns : {FEATURE_COLS}")
print(f"  Label column    : {LABEL_COL}")
print("  Transformers    : VectorAssembler → StandardScaler")

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("─" * 70)
print("STEP 4 ▸ Train / Test Split  (80 % / 20 %  |  seed=42)")
print("─" * 70)

train_df, test_df = df_clean.randomSplit([0.8, 0.2], seed=42)
print(f"  Training rows : {train_df.count():,}")
print(f"  Testing rows  : {test_df.count():,}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. BUILD PIPELINES FOR THREE CLASSIFIERS
# ─────────────────────────────────────────────────────────────────────────────
print("─" * 70)
print("STEP 5 ▸ Building ML Pipelines")
print("─" * 70)

lr  = LogisticRegression(labelCol=LABEL_COL, featuresCol="features",
                         maxIter=100, regParam=0.01, elasticNetParam=0.0)
dt  = DecisionTreeClassifier(labelCol=LABEL_COL, featuresCol="features",
                              maxDepth=10, seed=42)
rf  = RandomForestClassifier(labelCol=LABEL_COL, featuresCol="features",
                              numTrees=100, maxDepth=10, seed=42)

classifiers = {
    "Logistic Regression" : lr,
    "Decision Tree"       : dt,
    "Random Forest"       : rf,
}

pipelines = {}
for name, clf in classifiers.items():
    pipelines[name] = Pipeline(stages=[assembler, scaler, clf])
    print(f"  ✔ Pipeline ready: {name}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAIN AND EVALUATE ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("─" * 70)
print("STEP 6 ▸ Training & Evaluation")
print("─" * 70)

evaluator_auc  = BinaryClassificationEvaluator(
    labelCol=LABEL_COL, metricName="areaUnderROC")
evaluator_acc  = MulticlassClassificationEvaluator(
    labelCol=LABEL_COL, metricName="accuracy")
evaluator_prec = MulticlassClassificationEvaluator(
    labelCol=LABEL_COL, metricName="weightedPrecision")
evaluator_rec  = MulticlassClassificationEvaluator(
    labelCol=LABEL_COL, metricName="weightedRecall")
evaluator_f1   = MulticlassClassificationEvaluator(
    labelCol=LABEL_COL, metricName="f1")

results = {}
trained_models = {}

for name, pipeline in pipelines.items():
    print(f"\n  ── Training: {name} ──")
    model = pipeline.fit(train_df)
    preds = model.transform(test_df)

    acc   = evaluator_acc.evaluate(preds)
    prec  = evaluator_prec.evaluate(preds)
    rec   = evaluator_rec.evaluate(preds)
    f1    = evaluator_f1.evaluate(preds)
    auc   = evaluator_auc.evaluate(preds)

    results[name] = {
        "Accuracy" : acc,
        "Precision": prec,
        "Recall"   : rec,
        "F1-Score" : f1,
        "AUC-ROC"  : auc,
    }
    trained_models[name] = (model, preds)

    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    print(f"    AUC-ROC   : {auc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. PERFORMANCE COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("STEP 7 ▸ Performance Comparison Table")
print("─" * 70)

header = f"{'Algorithm':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'AUC-ROC':>10}"
print("\n" + header)
print("─" * len(header))

for name, metrics in results.items():
    print(
        f"{name:<25}"
        f" {metrics['Accuracy']:>10.4f}"
        f" {metrics['Precision']:>10.4f}"
        f" {metrics['Recall']:>10.4f}"
        f" {metrics['F1-Score']:>10.4f}"
        f" {metrics['AUC-ROC']:>10.4f}"
    )

# ─────────────────────────────────────────────────────────────────────────────
# 8. BEST MODEL IDENTIFICATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("STEP 8 ▸ Best Model Identification (by F1-Score)")
print("─" * 70)

best_name = max(results, key=lambda k: results[k]["F1-Score"])
best_metrics = results[best_name]
print(f"\n  🏆 Best Model : {best_name}")
print(f"     Accuracy   : {best_metrics['Accuracy']:.4f}")
print(f"     Precision  : {best_metrics['Precision']:.4f}")
print(f"     Recall     : {best_metrics['Recall']:.4f}")
print(f"     F1-Score   : {best_metrics['F1-Score']:.4f}")
print(f"     AUC-ROC    : {best_metrics['AUC-ROC']:.4f}")

best_model = trained_models[best_name][0]

# ─────────────────────────────────────────────────────────────────────────────
# 9. PREDICT ON NEW PATIENT RECORDS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("STEP 9 ▸ Predicting Diabetes Status for New Patient Records")
print("─" * 70)

new_patients_data = [
    # Pregnancies, Glucose, BloodPressure, SkinThickness,
    # Insulin, BMI, DiabetesPedigreeFunction, Age
    (6.0, 148.0, 72.0, 35.0, 0.0, 33.6, 0.627, 50.0),   # high-risk profile
    (1.0,  85.0, 66.0, 29.0, 0.0, 26.6, 0.351, 31.0),   # low-risk profile
    (8.0, 183.0, 64.0,  0.0, 0.0, 23.3, 0.672, 32.0),   # moderate-risk
    (2.0, 100.0, 70.0, 25.0, 0.0, 28.0, 0.400, 35.0),   # borderline
]

schema_cols = FEATURE_COLS
new_patients_df = spark.createDataFrame(
    [dict(zip(schema_cols, row)) for row in new_patients_data]
)

# Impute zeros in medical columns (same logic as training)
for c in zero_invalid_cols:
    median_val = (
        df_raw
        .filter(F.col(c) != 0)
        .approxQuantile(c, [0.5], 0.001)[0]
    )
    new_patients_df = new_patients_df.withColumn(
        c, F.when(F.col(c) == 0, median_val).otherwise(F.col(c))
    )

predictions = best_model.transform(new_patients_df)
print(f"\n  Using best model: {best_name}")
print("\n  Patient Prediction Results:")
print(f"  {'Patient':<10} {'Prediction':<15} {'Probability (Diabetic)'}")
print("  " + "-" * 55)

pred_rows = predictions.select("prediction", "probability").collect()
for i, row in enumerate(pred_rows):
    pred_label = "DIABETIC" if int(row["prediction"]) == 1 else "NOT DIABETIC"
    prob_diabetic = row["probability"][1]
    print(f"  Patient {i+1:<4}  {pred_label:<15}  {prob_diabetic:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 10. SPARK MLLIB DISTRIBUTED ML EXPLANATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("STEP 10 ▸ How Spark MLlib Supports Distributed ML")
print("─" * 70)

explanation = """
  Apache Spark MLlib achieves scalable, distributed machine learning through
  the following key mechanisms:

  1. RESILIENT DISTRIBUTED DATASETS (RDDs) & DATAFRAMES
     ─────────────────────────────────────────────────────
     Data is partitioned across cluster nodes automatically. Each worker
     operates on its local shard in parallel, eliminating the need to load
     the entire dataset into a single machine's memory.

  2. LAZY EVALUATION & DIRECTED ACYCLIC GRAPH (DAG)
     ─────────────────────────────────────────────────
     Spark builds a logical DAG of transformations and only executes when an
     action (e.g., .collect(), .count()) is called. This enables Spark to
     optimise query plans, fuse stages, and minimise data shuffles.

  3. PARALLEL GRADIENT COMPUTATION (Logistic Regression)
     ─────────────────────────────────────────────────────
     Gradient descent is computed locally on each partition; gradients are
     then aggregated via an all-reduce operation. This achieves nearly
     linear scalability with the number of cores.

  4. DISTRIBUTED TREE BUILDING (Decision Tree / Random Forest)
     ─────────────────────────────────────────────────────────
     MLlib uses a "histogram" strategy: each worker computes histograms of
     feature statistics over its partitions. These are merged across workers
     to find optimal splits — without moving raw data.

  5. PIPELINE API
     ─────────────
     The Pipeline abstraction chains Transformers and Estimators in a
     reproducible, serialisable workflow that can be re-fitted on new data
     at scale across a cluster.

  6. IN-MEMORY CACHING
     ────────────────────
     df.cache() / df.persist() stores intermediate DataFrames in distributed
     memory, dramatically reducing I/O when the same data is used multiple
     times (e.g., during cross-validation).

  7. FAULT TOLERANCE
     ─────────────────
     If a worker node fails, Spark re-computes lost partitions using lineage
     information stored in the DAG, ensuring resilience without data
     replication overhead.
"""
print(explanation)

# ─────────────────────────────────────────────────────────────────────────────
# 11. SAVE RESULTS TO CSV
# ─────────────────────────────────────────────────────────────────────────────
import csv as _csv

out_file = "performance_comparison.csv"
with open(out_file, "w", newline="") as f:
    writer = _csv.writer(f)
    writer.writerow(["Algorithm","Accuracy","Precision","Recall","F1-Score","AUC-ROC"])
    for name, m in results.items():
        writer.writerow([
            name,
            round(m["Accuracy"],  4),
            round(m["Precision"], 4),
            round(m["Recall"],    4),
            round(m["F1-Score"],  4),
            round(m["AUC-ROC"],   4),
        ])
print(f"  ✔ Performance results saved → {out_file}")

# ─────────────────────────────────────────────────────────────────────────────
# 12. SAVE BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────
model_dir = "best_model"
try:
    best_model.write().overwrite().save(model_dir)
    print(f"  ✔ Best model saved  → {model_dir}/")
except Exception as e:
    print(f"  ⚠ Model save skipped: {e}")

print("\n" + "=" * 70)
print("  ASSIGNMENT 3 COMPLETE")
print("=" * 70)

spark.stop()
