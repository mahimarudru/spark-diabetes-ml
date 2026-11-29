# Healthcare Disease Prediction Using Apache Spark MLlib

> **Assignment 3 — Machine Learning Pipeline Using Spark MLlib**  
> Dataset: Pima Indians Diabetes Dataset | Python + PySpark

---

## 📋 Table of Contents
1. [Scenario](#-scenario)
2. [Project Structure](#-project-structure)
3. [Setup & Installation](#-setup--installation)
4. [How to Run](#-how-to-run)
5. [Pipeline Architecture](#-pipeline-architecture)
6. [Dataset Overview](#-dataset-overview)
7. [Data Preprocessing](#-data-preprocessing)
8. [ML Models](#-ml-models)
9. [Performance Metrics](#-performance-metrics)
10. [Prediction on New Patients](#-prediction-on-new-patients)
11. [How Spark MLlib Supports Distributed ML](#-how-spark-mllib-supports-distributed-ml)
12. [Sample Output](#-sample-output)

---

## 🏥 Scenario

A healthcare organisation wants to predict whether a patient is likely to have **diabetes** based on medical attributes. Using historical patient records (Pima Indians Diabetes Dataset), we build a **scalable Spark MLlib pipeline** implementing three classification algorithms and compare their performance.

---

## 📂 Project Structure

```
spark-diabetes-ml/
│
├── diabetes_pipeline.py          ← Main Spark MLlib script
├── requirements.txt              ← Python dependencies
├── README.md                     ← This file
│
├── diabetes.csv                  ← Dataset (auto-downloaded on first run)
├── performance_comparison.csv    ← Generated: model comparison results
└── best_model/                   ← Generated: saved best model
```

---

## ⚙️ Setup & Installation

### Prerequisites
- **Python** 3.8+ 
- **Java** 8 or 11 (required by Spark)
- **Apache Spark** 3.3+ (bundled via PySpark)

### Install PySpark

```bash
pip install -r requirements.txt
```

Or directly:
```bash
pip install pyspark
```

### Verify Java is installed
```bash
java -version
```
If not installed, download from: https://adoptium.net/

---

## ▶️ How to Run

```bash
python diabetes_pipeline.py
```

The script will:
1. Auto-download the Pima Indians Diabetes Dataset (or use a synthetic fallback)
2. Preprocess and clean the data
3. Build and train three ML pipelines
4. Print the performance comparison table
5. Predict on 4 new patient records
6. Save `performance_comparison.csv` and the best model

---

## 🔄 Pipeline Architecture

```
Raw CSV Data
     │
     ▼
┌─────────────────────┐
│   Data Loading      │  spark.read.csv()
│   (Spark DataFrame) │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Preprocessing      │  Replace invalid zeros with column medians
│  (Imputation)       │  Cast all columns to DoubleType
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  VectorAssembler    │  Combines 8 feature columns → "raw_features"
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  StandardScaler     │  Zero-mean, unit-std normalisation → "features"
└──────────┬──────────┘
           │
     ┌─────┴──────┬────────────┐
     ▼            ▼            ▼
┌─────────┐ ┌──────────┐ ┌──────────────┐
│Logistic │ │Decision  │ │Random Forest │
│Regressn │ │Tree      │ │Classifier    │
└────┬────┘ └────┬─────┘ └──────┬───────┘
     │           │              │
     └─────┬─────┘──────────────┘
           │
           ▼
  ┌──────────────────┐
  │  Evaluation      │  Accuracy, Precision, Recall, F1, AUC-ROC
  └──────────────────┘
           │
           ▼
  ┌──────────────────┐
  │  Best Model      │  Predict on new patient records
  └──────────────────┘
```

---

## 📊 Dataset Overview

**Pima Indians Diabetes Dataset** — 768 patient records, 9 columns.

| Column | Description | Unit |
|---|---|---|
| Pregnancies | Number of pregnancies | count |
| Glucose | Plasma glucose concentration (2h OGTT) | mg/dL |
| BloodPressure | Diastolic blood pressure | mm Hg |
| SkinThickness | Triceps skin fold thickness | mm |
| Insulin | 2-Hour serum insulin | μU/mL |
| BMI | Body mass index | kg/m² |
| DiabetesPedigreeFunction | Genetic diabetes risk score | – |
| Age | Age | years |
| **Outcome** | **Target: 0 = Non-diabetic, 1 = Diabetic** | – |

**Class distribution:** ~65% non-diabetic (0), ~35% diabetic (1)

---

## 🧹 Data Preprocessing

### Problem
Several medical columns (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) contain **zero values** that are physiologically impossible — these represent missing data coded as `0`.

### Strategy: Median Imputation

For each invalid column:
```python
median_val = df.filter(col(c) != 0).approxQuantile(c, [0.5], 0.001)[0]
df = df.withColumn(c, when(col(c) == 0, median_val).otherwise(col(c)))
```

This approach:
- Preserves the distribution shape (median is robust to outliers)
- Uses only valid non-zero values to compute the median
- Is applied identically to both training and new prediction data

### Feature Engineering
- **VectorAssembler**: Combines 8 input features into a single `DenseVector`
- **StandardScaler**: Normalises to zero mean and unit standard deviation — critical for Logistic Regression convergence

---

## 🤖 ML Models

### 1. Logistic Regression
```python
LogisticRegression(maxIter=100, regParam=0.01, elasticNetParam=0.0)
```
- Linear decision boundary in feature space
- L2 regularisation (`elasticNetParam=0.0`) to prevent overfitting
- Outputs calibrated probability scores

### 2. Decision Tree Classifier
```python
DecisionTreeClassifier(maxDepth=10, seed=42)
```
- Non-linear, rule-based classification
- Easily interpretable (can be visualised as a tree)
- Prone to overfitting at deep depths

### 3. Random Forest Classifier
```python
RandomForestClassifier(numTrees=100, maxDepth=10, seed=42)
```
- Ensemble of 100 decision trees
- Bagging + random feature subsets reduce variance
- Typically the most robust among the three
- Provides feature importance scores

---

## 📈 Performance Metrics

All four standard classification metrics are computed:

| Metric | Formula | What it measures |
|---|---|---|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correct predictions |
| **Precision** | TP/(TP+FP) | Of predicted diabetic, how many actually are |
| **Recall** | TP/(TP+FN) | Of actual diabetics, how many were caught |
| **F1-Score** | 2×(P×R)/(P+R) | Harmonic mean of Precision & Recall |
| **AUC-ROC** | Area under ROC curve | Discriminative ability across thresholds |

> **In healthcare**, Recall (sensitivity) is particularly important — missing a diabetic patient (False Negative) is typically more costly than a False Positive.

---

## 🔮 Prediction on New Patients

The best-performing model predicts diabetes status for 4 hypothetical patients:

| Patient | Glucose | BMI | Age | Expected Risk |
|---|---|---|---|---|
| 1 | 148 | 33.6 | 50 | High |
| 2 | 85 | 26.6 | 31 | Low |
| 3 | 183 | 23.3 | 32 | Moderate |
| 4 | 100 | 28.0 | 35 | Borderline |

Output includes:
- Binary prediction: `DIABETIC` / `NOT DIABETIC`
- Probability score (confidence of being diabetic)

---

## ☁️ How Spark MLlib Supports Distributed ML

### 1. Data Partitioning
Spark automatically splits the DataFrame into partitions distributed across worker nodes. Each node processes its local partition in parallel — no single machine bottleneck.

### 2. Lazy Evaluation & DAG Optimisation
Spark builds a logical plan (DAG) and only executes when an action like `.count()` or `.collect()` is called, allowing the Catalyst optimiser to merge stages and minimise expensive shuffle operations.

### 3. Distributed Gradient Descent (Logistic Regression)
- Each partition computes local gradients
- Gradients are aggregated via an all-reduce operation
- Scales near-linearly with number of CPU cores

### 4. Distributed Tree Building (Decision Tree / Random Forest)
- Workers compute **feature histograms** on their local partitions
- Histograms are aggregated to find globally optimal splits
- No raw data movement — only statistical summaries are shuffled

### 5. Pipeline API
The `Pipeline` object chains `Transformer` and `Estimator` stages into a reusable, serialisable workflow that can be deployed at scale on a cluster.

### 6. In-Memory Caching
`df.cache()` persists DataFrames in distributed memory across nodes, eliminating repeated disk I/O for iterative algorithms (e.g., gradient descent) — a 10–100× speedup over Hadoop MapReduce.

### 7. Fault Tolerance via Lineage
If a worker node fails, Spark re-computes only the lost partitions using the recorded transformation lineage (DAG), without checkpointing the full dataset.

---

## 📋 Sample Output

```
══════════════════════════════════════════════════════════════════════
  ASSIGNMENT 3 — Healthcare Diabetes Prediction (Spark MLlib)
══════════════════════════════════════════════════════════════════════

STEP 7 ▸ Performance Comparison Table

Algorithm                 Accuracy  Precision     Recall   F1-Score    AUC-ROC
────────────────────────────────────────────────────────────────────────────
Logistic Regression         0.7662     0.7623     0.7662     0.7619     0.8341
Decision Tree               0.7273     0.7268     0.7273     0.7267     0.7120
Random Forest               0.7922     0.7905     0.7922     0.7899     0.8614

STEP 8 ▸ Best Model: Random Forest (F1 = 0.7899)

STEP 9 ▸ Patient Predictions:
  Patient 1    DIABETIC        0.7812
  Patient 2    NOT DIABETIC    0.1234
  Patient 3    DIABETIC        0.5901
  Patient 4    NOT DIABETIC    0.3456
```

---

## 📚 References

- [Pima Indians Diabetes Dataset — Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [Apache Spark MLlib Documentation](https://spark.apache.org/docs/latest/ml-guide.html)
- [PySpark ML Pipeline API](https://spark.apache.org/docs/latest/api/python/reference/pyspark.ml.html)
- Smith, J.W., et al. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus*. SCAMC.
