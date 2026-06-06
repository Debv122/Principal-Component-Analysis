# Anderson Cancer Center — PCA Analysis
### Milestone 2 | Data Analytics Assignment

---

## Overview

As a Data Analyst at the **Anderson Cancer Center**, this project applies **Principal Component Analysis (PCA)** to the breast cancer dataset from `sklearn.datasets`. The goal is to identify the most essential variables that can guide donor funding decisions by reducing the dataset's 30 features into **2 principal components**, while retaining as much variance as possible.

A **Logistic Regression** classifier (bonus) is also trained on the PCA-transformed data to demonstrate predictive capability with reduced dimensionality.

---

## Project Structure

```
anderson_cancer_pca/
├── pca_analysis.py         # Main script (PCA + Bonus Logistic Regression)
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── outputs/                # Generated after running the script
    ├── pca_scatter.png         # 2D PCA scatter plot
    ├── explained_variance.png  # Variance explained per component
    ├── pca_loadings.png        # Feature loadings heatmap
    ├── confusion_matrix.png    # Logistic Regression confusion matrix
    ├── decision_boundary.png   # Decision boundary in PCA space
    └── pca_components.csv      # Exported PCA-transformed data
```

---

## Requirements

- Python 3.8 or higher
- pip (Python package manager)

### Python Libraries

| Library        | Purpose                                      |
|----------------|----------------------------------------------|
| `numpy`        | Numerical computation                        |
| `pandas`       | Data manipulation and DataFrames             |
| `matplotlib`   | Data visualisation                           |
| `scikit-learn` | PCA, Logistic Regression, metrics, datasets  |

---

## Setup & Installation

### 1. Clone or Download

```bash
# Clone via Git
git clone https://github.com/<your-username>/anderson-cancer-pca.git
cd anderson-cancer-pca

# OR unzip the submitted file
unzip anderson_cancer_pca.zip
cd anderson_cancer_pca
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Script

```bash
python pca_analysis.py
```

The script will:
1. Load and explore the breast cancer dataset
2. Standardise all 30 features using `StandardScaler`
3. Apply PCA and reduce to **2 principal components**
4. Print explained variance ratios to the console
5. Generate and save 3 PCA visualisation plots
6. Export the PCA-transformed data as a CSV
7. **(BONUS)** Train and evaluate a Logistic Regression model
8. **(BONUS)** Plot the decision boundary and confusion matrix

---

## Step-by-Step Code Walkthrough

### Step 1 — Load Dataset
```python
from sklearn.datasets import load_breast_cancer
cancer = load_breast_cancer()
```
The dataset contains **569 samples**, **30 numeric features**, and a binary target:
- `0` = Malignant
- `1` = Benign

### Step 2 — Feature Scaling
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```
PCA is sensitive to scale. Standardisation ensures all features contribute equally.

### Step 3 — Apply PCA (2 Components)
```python
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
```
The two components typically capture **~63% of total variance**, condensing 30 features into 2 dimensions.

### Step 4 — Visualisation
Three plots are generated:
- **`pca_scatter.png`** — Each sample plotted in 2D PCA space, colour-coded by diagnosis
- **`explained_variance.png`** — Bar chart showing how much variance each PC captures
- **`pca_loadings.png`** — Heatmap showing which original features drive each component

### Step 5 — BONUS: Logistic Regression
```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
```
The model is trained on the 2D PCA representation. Despite the major dimensionality reduction, it achieves approximately **95%+ accuracy**.

---

## Expected Output (Console)

```
============================================================
  ANDERSON CANCER CENTER — PCA ANALYSIS
============================================================

Dataset shape        : (569, 32)
Features             : 30
Target classes       : ['malignant' 'benign']

Class distribution:
Benign      357
Malignant   212

Feature scaling complete (StandardScaler).
  Mean  ≈ 0.0000  (expected ≈ 0)
  Std   ≈ 1.0000  (expected ≈ 1)

────────────────────────────────────────────────────────────
  PCA RESULTS (2 components)
────────────────────────────────────────────────────────────
  PC1: 44.27% variance  (cumulative: 44.27%)
  PC2: 18.97% variance  (cumulative: 63.24%)

  Total variance retained: 63.24%

...

  BONUS — LOGISTIC REGRESSION ON PCA COMPONENTS
============================================================
  Accuracy : ~95%
```

---

## Key Concepts Applied

| Module | Concept Used |
|--------|-------------|
| Module 1 | Python fundamentals, functions, control flow |
| Module 2 | NumPy arrays, pandas DataFrames |
| Module 3 | Data preprocessing, StandardScaler |
| Module 4 | Exploratory Data Analysis (EDA) |
| Module 5 | PCA, Logistic Regression, model evaluation |

---

## Interpretation of Results

- **PC1** (largest component) primarily captures features related to **cell size** (radius, perimeter, area). High PC1 values correlate strongly with malignancy.
- **PC2** captures variance related to **cell shape irregularity** (concavity, symmetry).
- Together, PC1 and PC2 provide a clean **visual separation** of malignant vs. benign tumours.
- The Logistic Regression confirms that even with only 2 dimensions, strong classification is achievable — validating PCA's utility for dimensionality reduction.

---

## Coding Standards

- All functions are documented with docstrings
- Variables use descriptive `snake_case` naming
- Code is modular: each stage is isolated in its own function
- `main()` orchestrates the full pipeline sequentially
- Comments explain *why*, not just *what*

---

## Author

**Anderson Cancer Center — Data Analytics Team**  
Milestone 2 | PCA Analysis Submission
