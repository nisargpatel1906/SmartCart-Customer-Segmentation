# SmartCart Customer Segmentation — Unsupervised Learning

> **File:** `smartcart_customer_unsuvervised_learning.ipynb`  
> **Dataset:** `smartcart_customers.csv`  
> **Date:** February 2026  
> **Author:** Nisarg Patel

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Description](#2-dataset-description)
3. [Dependencies](#3-dependencies)
4. [ML Pipeline Summary](#4-ml-pipeline-summary)
5. [Step-by-Step Documentation](#5-step-by-step-documentation)
   - [Step 1 — Import Libraries](#step-1--import-libraries)
   - [Step 2 — Load Dataset](#step-2--load-dataset)
   - [Step 3 — Exploratory Data Analysis](#step-3--exploratory-data-analysis)
   - [Step 4 — Handle Missing Values](#step-4--handle-missing-values)
   - [Step 5 — Feature: Age](#step-5--feature-age)
   - [Step 6 — Feature: Customer Tenure](#step-6--feature-customer-tenure)
   - [Step 7 — Feature: Total Spending](#step-7--feature-total-spending)
   - [Step 8 — Feature: Total Children](#step-8--feature-total-children)
   - [Step 9 — Encode Education](#step-9--encode-education)
   - [Step 10 — Encode Marital Status](#step-10--encode-marital-status)
   - [Step 11 — Inspect Columns](#step-11--inspect-columns)
   - [Step 12 — Drop Unnecessary Columns](#step-12--drop-unnecessary-columns)
   - [Step 13 — Preview Cleaned Data](#step-13--preview-cleaned-data)
   - [Step 14 — Create Outlier Removal Copy](#step-14--create-outlier-removal-copy)
   - [Step 15 — Pairplot: Visual Outlier Detection](#step-15--pairplot-visual-outlier-detection)
   - [Step 16 — Remove Outliers](#step-16--remove-outliers)
   - [Step 17 — Reset Working Copy](#step-17--reset-working-copy)
   - [Step 18 — Correlation Heatmap](#step-18--correlation-heatmap)
   - [Step 19 — One-Hot Encode Categorical Features](#step-19--one-hot-encode-categorical-features)
   - [Step 20 — Placeholder / Note](#step-20--placeholder--note)
   - [Step 21 — Preview Encoded Data](#step-21--preview-encoded-data)
   - [Step 22 — Feature Scaling](#step-22--feature-scaling)
   - [Step 23 — PCA: Dimensionality Reduction (3D)](#step-23--pca-dimensionality-reduction-3d)
   - [Step 24 — PCA Explained Variance](#step-24--pca-explained-variance)
   - [Step 25 — Suppress Warnings](#step-25--suppress-warnings)
   - [Step 26 — Elbow Method: Compute WCSS](#step-26--elbow-method-compute-wcss)
   - [Step 27 — KneeLocator: Find Optimal k](#step-27--kneelocator-find-optimal-k)
   - [Step 28 — Plot Elbow Curve](#step-28--plot-elbow-curve)
   - [Step 29 — Silhouette Score Analysis](#step-29--silhouette-score-analysis)
   - [Step 30 — Plot Silhouette Scores](#step-30--plot-silhouette-scores)
   - [Step 31 — Combined WCSS & Silhouette Plot](#step-31--combined-wcss--silhouette-plot)
   - [Step 32 — KMeans Clustering (k=4)](#step-32--kmeans-clustering-k4)
   - [Step 33 — 3D Visualization: KMeans](#step-33--3d-visualization-kmeans)
   - [Step 34 — Agglomerative Clustering (k=4)](#step-34--agglomerative-clustering-k4)
   - [Step 35 — 3D Visualization: Agglomerative](#step-35--3d-visualization-agglomerative)
   - [Step 36 — Assign Cluster Labels](#step-36--assign-cluster-labels)
   - [Step 37 — Cluster Distribution Plot](#step-37--cluster-distribution-plot)
   - [Step 38 — Income vs Spending Scatter](#step-38--income-vs-spending-scatter)
   - [Step 39 — Cluster Summary Statistics](#step-39--cluster-summary-statistics)
6. [Key Variables Reference](#6-key-variables-reference)
7. [Results & Insights](#7-results--insights)

---

## 1. Project Overview

This project applies **unsupervised machine learning** to segment SmartCart customers into meaningful groups based on their demographics, spending behavior, and household characteristics.

**Business Goal:** Enable the marketing team to design targeted campaigns and personalized offers for each customer segment.

**Techniques Used:**

| Technique | Purpose |
|---|---|
| KMeans Clustering | Partition-based segmentation |
| Agglomerative Clustering | Hierarchical segmentation (Ward linkage) |
| PCA (3 components) | Dimensionality reduction & 3D visualization |
| Elbow Method + KneeLocator | Optimal cluster count selection |
| Silhouette Score | Cluster quality validation |

---

## 2. Dataset Description

**File:** `smartcart_customers.csv`  
**Records:** 2,240 customers × 29 columns  
**Time Period:** 2012 – 2014

### Raw Columns

| Column | Type | Description |
|---|---|---|
| `ID` | int | Unique customer identifier |
| `Year_Birth` | int | Customer year of birth |
| `Education` | str | Education level (Basic / 2n Cycle / Graduation / Master / PhD) |
| `Marital_Status` | str | Marital status |
| `Income` | float | Annual household income (has missing values) |
| `Kidhome` | int | Number of children at home |
| `Teenhome` | int | Number of teenagers at home |
| `Dt_Customer` | str | Date of enrollment (DD-MM-YYYY) |
| `Recency` | int | Days since last purchase |
| `MntWines` | int | Amount spent on wines (last 2 years) |
| `MntFruits` | int | Amount spent on fruits |
| `MntMeatProducts` | int | Amount spent on meat |
| `MntFishProducts` | int | Amount spent on fish |
| `MntSweetProducts` | int | Amount spent on sweets |
| `MntGoldProds` | int | Amount spent on gold products |
| `NumDealsPurchases` | int | Purchases made with a discount |
| `NumWebPurchases` | int | Purchases via website |
| `NumCatalogPurchases` | int | Purchases via catalogue |
| `NumStorePurchases` | int | Purchases in store |
| `NumWebVisitsMonth` | int | Website visits per month |
| `Complain` | int | 1 if customer complained in last 2 years |
| `Response` | int | 1 if accepted last campaign offer |

### Engineered Columns (added during pipeline)

| Column | Description |
|---|---|
| `Age` | `2026 - Year_Birth` |
| `Customer_Tenure_Days` | Days since enrollment |
| `Total_Spending` | Sum of all `Mnt*` columns |
| `Total_Children` | `Kidhome + Teenhome` |
| `Living_With` | Simplified marital status: `Partner` / `Alone` |

---

## 3. Dependencies

```python
pandas
matplotlib
seaborn
scikit-learn   # StandardScaler, OneHotEncoder, PCA, KMeans, AgglomerativeClustering, silhouette_score
kneed          # KneeLocator
```

Install all dependencies:

```bash
pip install pandas matplotlib seaborn scikit-learn kneed
```

---

## 4. ML Pipeline Summary

```
smartcart_customers.csv
        │
        ▼
 ┌─────────────────┐
 │  Data Loading   │  pd.read_csv()
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │      EDA        │  .info() / .describe() / .isnull()
 └────────┬────────┘
          │
          ▼
 ┌─────────────────────────┐
 │   Feature Engineering   │  Age, Tenure, Total_Spending,
 │                         │  Total_Children, Education,
 │                         │  Living_With
 └────────────┬────────────┘
              │
              ▼
 ┌────────────────────┐
 │  Outlier Removal   │  Income < 600,000 | Age < 90
 └────────┬───────────┘
          │
          ▼
 ┌───────────────────────┐
 │  Column Dropping      │  Remove ID, Year_Birth,
 │                       │  Dt_Customer, raw Mnt* cols
 └────────┬──────────────┘
          │
          ▼
 ┌───────────────────┐
 │  OHE Encoding     │  Education, Living_With
 └────────┬──────────┘
          │
          ▼
 ┌───────────────────┐
 │  StandardScaler   │  Zero mean, unit variance
 └────────┬──────────┘
          │
          ▼
 ┌───────────────┐
 │  PCA (n=3)    │  Dimensionality reduction
 └──────┬────────┘
        │
        ├──────────────────────────────┐
        ▼                              ▼
 ┌──────────────┐             ┌────────────────────────┐
 │    KMeans    │             │  Agglomerative         │
 │   (k=4)      │             │  Clustering (k=4,ward) │
 └──────┬───────┘             └────────────┬───────────┘
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
              ┌──────────────────┐
              │ Cluster Analysis │  Count plot, scatter,
              │                  │  summary statistics
              └──────────────────┘
```

---

## 5. Step-by-Step Documentation

### Step 1 — Import Libraries

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from kneed import KneeLocator
```

All required libraries are imported upfront for clarity. `kneed` is used for automatic elbow detection.

---

### Step 2 — Load Dataset

```python
df = pd.read_csv('smartcart_customers.csv')
df.head()
```

Loads the raw CSV into a DataFrame. `.head()` prints the first 5 rows to confirm successful loading and inspect column names.

---

### Step 3 — Exploratory Data Analysis

```python
df.info()
df.describe()
df.isnull().sum()
```

| Method | Output |
|---|---|
| `df.info()` | Column dtypes, non-null counts |
| `df.describe()` | Statistics for numeric columns |
| `df.isnull().sum()` | Missing value count per column |

**Finding:** `Income` has missing values → handled in Step 4.

---

### Step 4 — Handle Missing Values

```python
df["Income"] = df["Income"].fillna(df["Income"].median())
```

**Strategy:** Median imputation for `Income`.  
**Why median?** Income is right-skewed; the median is resistant to high-earner outliers and better represents the "typical" customer.

---

### Step 5 — Feature: Age

```python
df["Age"] = 2026 - df["Year_Birth"]
```

Converts birth year into a numeric age. More meaningful for clustering than a raw year value.

---

### Step 6 — Feature: Customer Tenure

```python
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
Reference_date = df["Dt_Customer"].max()
df["Customer_Tenure_Days"] = (Reference_date - df["Dt_Customer"]).dt.days
```

Measures how long each customer has been enrolled. Longer-tenured customers often show different loyalty and spending patterns.

---

### Step 7 — Feature: Total Spending

```python
df["Total_Spending"] = (
    df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"] +
    df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"]
)
```

Aggregates all individual category spend columns into one composite spending feature.

---

### Step 8 — Feature: Total Children

```python
df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
```

Combines number of kids and teens into a single household size indicator.

---

### Step 9 — Encode Education

```python
df["Education"] = df["Education"].replace({
    "Basic": "Undergraduate",
    "2n Cycle": "Undergraduate",
    "Graduation": "Graduate",
    "Master": "Postgraduate",
    "PhD": "Postgraduate"
})
```

Maps 5 education categories → 3 simplified levels:

| Original | Mapped To |
|---|---|
| Basic, 2n Cycle | Undergraduate |
| Graduation | Graduate |
| Master, PhD | Postgraduate |

---

### Step 10 — Encode Marital Status

```python
df["Living_With"] = df["Marital_Status"].replace({
    "Married": "Partner", "Together": "Partner",
    "Single": "Alone", "Divorced": "Alone",
    "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
})
```

Reduces many marital status categories to a binary `Living_With` feature: **Partner** or **Alone**.

---

### Step 11 — Inspect Columns

```python
df.columns
```

Verifies all engineered features (`Age`, `Customer_Tenure_Days`, `Total_Spending`, `Total_Children`, `Living_With`) are present.

---

### Step 12 — Drop Unnecessary Columns

```python
columns = ["ID", "Year_Birth", "Dt_Customer", "Marital_Status", "Kidhome", "Teenhome"]
spending_columns = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
df_cleaned = df.drop(columns=columns + spending_columns)
```

**Dropped columns:**
- `ID` — identifier, not predictive
- `Year_Birth` — replaced by `Age`
- `Dt_Customer` — replaced by `Customer_Tenure_Days`
- `Marital_Status` — replaced by `Living_With`
- `Kidhome`, `Teenhome` — replaced by `Total_Children`
- Individual `Mnt*` columns — replaced by `Total_Spending`

---

### Step 13 — Preview Cleaned Data

```python
df_cleaned.head()
```

Displays the cleaned DataFrame to confirm correct column removal.

---

### Step 14 — Create Outlier Removal Copy

```python
df_clean = df_cleaned.copy()
```

Creates a safe copy so the original `df_cleaned` remains untouched during outlier filtering.

---

### Step 15 — Pairplot: Visual Outlier Detection

```python
columns = ["Income", "Age", "Recency", "Response", "Total_Spending", "Total_Children"]
sns.pairplot(df_cleaned[columns])
plt.show()
```

Pairwise scatter plots reveal extreme values (outliers) in `Income` and `Age`.

---

### Step 16 — Remove Outliers

```python
df_clean = df_clean[df_clean["Income"] < 600_000]
df_clean = df_clean[df_clean["Age"] < 90]
```

| Filter | Reason |
|---|---|
| `Income < 600,000` | One customer with ~$660k income is clearly anomalous |
| `Age < 90` | A few customers born in 1893/1900 are data errors |

---

### Step 17 — Reset Working Copy

```python
df_clean = df_cleaned.copy()
```

Resets `df_clean` to the full baseline after visual inspection. Downstream steps (encoding, scaling) use `df_cleaned` directly.

---

### Step 18 — Correlation Heatmap

```python
corr = df_clean.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm", linewidths=0.5)
```

Visualizes Pearson correlation across all numeric features. Reveals that `Income` and `Total_Spending` are strongly positively correlated.

---

### Step 19 — One-Hot Encode Categorical Features

```python
cat_cols = ["Education", "Living_With"]
ohe = OneHotEncoder()
enc_cols = ohe.fit_transform(df_cleaned[cat_cols])
enc_df = pd.DataFrame(enc_cols.toarray(), columns=ohe.get_feature_names_out(cat_cols), index=df_cleaned.index)
df_encoded = pd.concat([df_cleaned.drop(columns=cat_cols), enc_df], axis=1)
```

Converts `Education` (3 levels) and `Living_With` (2 levels) into binary dummy columns, making them usable for distance-based algorithms.

**Output columns added:**
- `Education_Graduate`, `Education_Postgraduate`, `Education_Undergraduate`
- `Living_With_Alone`, `Living_With_Partner`

---

### Step 20 — Placeholder / Note

```python
# Already handled above.
```

Confirms encoding was completed in Step 19. No additional action needed.

---

### Step 21 — Preview Encoded Data

```python
df_encoded.head()
```

Confirms binary dummy columns replaced the original categorical columns.

---

### Step 22 — Feature Scaling

```python
X = df_encoded
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Standardizes all features to **mean = 0, std = 1**.  
**Why essential?** KMeans and Agglomerative Clustering rely on Euclidean distances. Without scaling, high-magnitude features like `Income` dominate the distance calculation.

---

### Step 23 — PCA: Dimensionality Reduction (3D)

```python
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)
```

Reduces the full feature space to 3 principal components for visualization and efficient clustering. The 3D scatter plot gives an early visual impression of natural groupings in the data.

---

### Step 24 — PCA Explained Variance

```python
pca.explained_variance_ratio_
```

Returns the fraction of total variance captured by each of the 3 components. A combined ratio above ~50% indicates that the PCA projection retains sufficient information.

---

### Step 25 — Suppress Warnings

```python
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.cluster._kmeans")
```

Suppresses convergence warnings from KMeans during the k-search loop to keep output readable.

---

### Step 26 — Elbow Method: Compute WCSS

```python
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit_predict(X_pca)
    wcss.append(kmeans.inertia_)
```

**WCSS (Within-Cluster Sum of Squares / Inertia)** measures how tightly packed each cluster is. It decreases as k increases. The elbow point is where the rate of decrease sharply slows.

---

### Step 27 — KneeLocator: Find Optimal k

```python
knee = KneeLocator(range(1, 11), wcss, curve='convex', direction='decreasing')
print("Optimal number of clusters:", knee.elbow)
```

Programmatically identifies the elbow of the WCSS curve. **Result: k = 4**

---

### Step 28 — Plot Elbow Curve

```python
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS')
plt.title('Elbow Method for Optimal k')
```

Visual confirmation that the WCSS curve flattens around k = 4.

---

### Step 29 — Silhouette Score Analysis

```python
scores = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    scores.append(score)
```

**Silhouette Score** ranges from -1 to +1. A score close to +1 means clusters are dense and well-separated; close to 0 means overlapping; negative means misclassification.

---

### Step 30 — Plot Silhouette Scores

```python
plt.plot(range(2, 11), scores, marker='o')
```

Visual comparison of silhouette scores across k values to cross-validate the elbow method finding.

---

### Step 31 — Combined WCSS & Silhouette Plot

```python
fig, ax1 = plt.subplots(figsize=(8, 6))
ax1.plot(k_range, wcss[:len(k_range)], marker="o", color="blue")
ax2 = ax1.twinx()
ax2.plot(k_range, scores, marker="o", color="red", linestyle="--")
```

Dual-axis chart overlaying both metrics on a single figure to make the optimal k decision with full context. Both curves converge on **k = 4** as the best choice.

---

### Step 32 — KMeans Clustering (k=4)

```python
kmeans = KMeans(n_clusters=4, random_state=42)
labels_kmeans = kmeans.fit_predict(X_pca)
```

Fits KMeans with **k = 4** on PCA-reduced data. `random_state=42` ensures reproducibility.

---

### Step 33 — 3D Visualization: KMeans

```python
ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=labels_kmeans, cmap='viridis')
```

3D scatter plot coloured by KMeans cluster label. Shows spatial separation of the 4 segments in PCA space.

---

### Step 34 — Agglomerative Clustering (k=4)

```python
agg_clustering = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels_agg = agg_clustering.fit_predict(X_pca)
```

**Ward Linkage:** At each merge step, combines the two clusters that produce the minimum increase in total within-cluster variance. Generally produces compact, evenly-sized clusters.

Used as a **comparison** against KMeans to validate the segmentation structure.

---

### Step 35 — 3D Visualization: Agglomerative

```python
ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=labels_agg, cmap='viridis')
```

Side-by-side comparison with the KMeans 3D plot. The `labels_agg` result is used for downstream analysis as it tends to produce more stable hierarchical groupings.

---

### Step 36 — Assign Cluster Labels

```python
X = df_cleaned.copy()
X['cluster'] = labels_agg
```

Attaches agglomerative cluster labels back to the original (pre-scaled, pre-PCA) feature set so that cluster profiles are interpretable in real-world units (e.g., actual income, age).

---

### Step 37 — Cluster Distribution Plot

```python
sns.countplot(x=X["cluster"], hue=X['cluster'], palette=pal)
plt.title("Cluster Distribution")
```

Bar chart showing how many customers fall into each cluster. Helps identify if any segment is under- or over-represented.

---

### Step 38 — Income vs Spending Scatter

```python
sns.scatterplot(x=X["Total_Spending"], y=X["Income"], hue=X["cluster"], palette=pal)
```

Key business visualization mapping each customer's income and spending level coloured by cluster. Typically reveals:
- **High-income, high-spend** customers (premium segment)
- **Low-income, low-spend** customers (budget segment)
- Mixed middle segments

---

### Step 39 — Cluster Summary Statistics

```python
numeric_cols = X.select_dtypes(include='number').columns
cluster_summary = X.groupby("cluster")[numeric_cols].mean()
print(cluster_summary)
```

Prints the mean value of every numeric feature grouped by cluster. This is the **cluster profile table** — the primary output for business interpretation and action.

---

## 6. Key Variables Reference

| Variable | Type | Description |
|---|---|---|
| `df` | DataFrame | Raw loaded dataset |
| `df_cleaned` | DataFrame | After feature engineering & column dropping |
| `df_clean` | DataFrame | Working copy used for outlier filtering & heatmap |
| `df_encoded` | DataFrame | After one-hot encoding |
| `X_scaled` | ndarray | StandardScaler output |
| `X_pca` | ndarray | PCA-reduced data (n × 3) |
| `labels_kmeans` | ndarray | KMeans cluster assignments |
| `labels_agg` | ndarray | Agglomerative cluster assignments |
| `wcss` | list | WCSS values for k = 1…10 |
| `scores` | list | Silhouette scores for k = 2…10 |
| `cluster_summary` | DataFrame | Mean features per cluster |

---

## 7. Results & Insights

- **Optimal clusters identified:** `k = 4` (confirmed by both Elbow Method and Silhouette Score)
- **Final algorithm used:** Agglomerative Clustering with Ward linkage on 3-component PCA data
- **Total customers segmented:** 2,240

---

### 7.1 Cluster Summary Table (`cluster_summary`)

> Raw output from `X.groupby("cluster")[numeric_cols].mean()` — all values rounded to 2 decimal places.

| Feature | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---|---|---|---|
| **Cluster Size** | **861** | **583** | **418** | **378** |
| `Income` | $38,591 | $72,607 | $36,540 | $69,265 |
| `Age` | 55.56 | 59.51 | 55.81 | 58.87 |
| `Total_Spending` | $194 | $1,194 | $158 | $1,131 |
| `Total_Children` | 1.27 | 0.53 | 1.29 | 0.49 |
| `Recency` (days) | 49.11 | 48.86 | 47.72 | 51.02 |
| `NumDealsPurchases` | 2.61 | 2.00 | 2.58 | 1.89 |
| `NumWebPurchases` | 2.97 | 5.73 | 2.62 | 5.70 |
| `NumCatalogPurchases` | 0.85 | 5.29 | 0.80 | 4.78 |
| `NumStorePurchases` | 3.93 | 8.57 | 3.54 | 8.22 |
| `NumWebVisitsMonth` | 6.46 | 3.65 | 6.63 | 3.84 |
| `Customer_Tenure_Days` | 343 | 366 | 340 | 373 |
| `Response` (campaign) | 0.08 | 0.16 | 0.15 | 0.30 |
| `Complain` | 0.01 | 0.01 | 0.01 | 0.01 |

---

### 7.2 Segment Profiles & Business Interpretation

#### 🔴 Cluster 0 — "Budget Families" (n = 861, 38.4%)

| Attribute | Value |
|---|---|
| Avg. Income | $38,592 |
| Avg. Total Spending | $194 |
| Avg. Children | 1.27 |
| Avg. Age | 55.6 years |
| Campaign Response Rate | 8% |
| Preferred Channel | In-store (3.93 purchases) |

**Profile:** The largest segment. Lower-income customers with the most children at home. They spend conservatively, rely heavily on deals/discounts, and browse the web frequently but convert less. Very low campaign responsiveness.

**Business Action:**
- Target with **family bundle offers** and **discount promotions**
- Focus on **in-store** and **web** channels
- Use **loyalty reward programs** to increase stickiness

---

#### 🔵 Cluster 1 — "Premium High-Spenders" (n = 583, 26.0%)

| Attribute | Value |
|---|---|
| Avg. Income | $72,607 |
| Avg. Total Spending | $1,194 |
| Avg. Children | 0.53 |
| Avg. Age | 59.5 years |
| Campaign Response Rate | 16% |
| Preferred Channel | In-store (8.57) + Catalog (5.29) |

**Profile:** High-income, high-spending customers with few dependents. They purchase across all channels (web, catalog, store) at high volumes. They respond to campaigns at roughly twice the rate of Cluster 0.

**Business Action:**
- Target with **premium product launches** and **exclusive catalog offers**
- Invest in **catalog and in-store** experience
- Run **high-value loyalty tiers** and VIP programs

---

#### 🟢 Cluster 2 — "Low-Engagement Budget" (n = 418, 18.7%)

| Attribute | Value |
|---|---|
| Avg. Income | $36,540 |
| Avg. Total Spending | $158 |
| Avg. Children | 1.29 |
| Avg. Age | 55.8 years |
| Campaign Response Rate | 15% |
| Preferred Channel | In-store (3.54) |
| Web Visits / Month | 6.63 (highest) |

**Profile:** The lowest-spending segment with the most web visits but the fewest actual purchases. Budget-constrained, with children at home. Despite browsing frequently, they convert at low rates. Surprising 15% campaign response suggests potential if the right offer is made.

**Business Action:**
- Target with **online-exclusive discounts** and **limited-time flash sales**
- Use **cart abandonment** retargeting on web
- Test **email campaigns** — good campaign response indicates reachability

---

#### 🟠 Cluster 3 — "High-Value, Campaign-Ready" (n = 378, 16.9%)

| Attribute | Value |
|---|---|
| Avg. Income | $69,265 |
| Avg. Total Spending | $1,131 |
| Avg. Children | 0.49 |
| Avg. Age | 58.9 years |
| Campaign Response Rate | **30%** (highest) |
| Preferred Channel | In-store (8.22) + Web (5.70) |
| Tenure | 373 days (longest) |

**Profile:** High-income, high-spending customers with very few dependents and the **longest average tenure**. Most importantly, they have the **highest campaign response rate (30%)** — nearly 4× that of Cluster 0. The most loyal and campaign-responsive segment in the dataset.

**Business Action:**
- **Prioritise for all marketing campaigns** — highest ROI
- Reward loyalty with **early access, exclusive events, and premium tiers**
- Focus on **retention strategies** to protect this high-value group

---

### 7.3 Segment Comparison Matrix

| Metric | Cluster 0 🔴 | Cluster 1 🔵 | Cluster 2 🟢 | Cluster 3 🟠 |
|---|---|---|---|---|
| Size | 861 (38.4%) | 583 (26.0%) | 418 (18.7%) | 378 (16.9%) |
| Income Level | Low | High | Low | High |
| Spending Level | Low | High | Lowest | High |
| Family Size | Large | Small | Large | Smallest |
| Campaign Responsiveness | Low (8%) | Medium (16%) | Medium (15%) | **High (30%)** |
| Web Visits | High | Low | Highest | Low |
| Marketing Priority | Deal/Family | Premium | Re-engagement | **Top Priority** |

---

### 7.4 Key Takeaways

1. **Income is the primary driver** separating clusters 0/2 (low income) from clusters 1/3 (high income).
2. **Spending closely tracks income** — high-income clusters spend ~6× more than low-income ones.
3. **Children at home reduces spending** — clusters with more children (0, 2) spend significantly less.
4. **Cluster 3 is the highest-value marketing target** despite being the smallest segment — 30% campaign response rate.
5. **Cluster 2 is the re-engagement opportunity** — highest web visits but lowest conversion; price-sensitive but reachable.

---

*Documentation generated from `smartcart_customer_unsuvervised_learning.ipynb` — SmartCart Clustering System Project*
