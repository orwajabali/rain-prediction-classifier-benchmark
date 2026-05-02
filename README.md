# 🌧️ Rain Prediction — Classification Model Benchmark

![ROC Curves](output.png)

End-to-end binary classification pipeline on **25,000 Australian weather records** — benchmarking 9 classifiers, performing hyperparameter tuning via Grid and Random Search, and comparing all models on a unified ROC-AUC evaluation.

---

## 🎯 What This Project Does

> *"Which classifier best predicts next-day rainfall — and how much does hyperparameter tuning actually matter?"*

Builds a complete ML pipeline from raw weather data to a fully tuned multi-model comparison, with AUC scores up to **1.00** across most classifiers.

---

## 🔬 Pipeline

**1. Data Preprocessing**
- KNN imputation for 16 numerical features (preserves local distribution vs. mean fill)
- Constant-fill for 4 categorical features with structural missingness
- Log transform on all skewed features (|skew| ≥ 0.5)
- Correlation-based feature removal (`Temp9am`, `Temp3pm` dropped — multicollinear with other features)
- One-hot encoding + Z-score scaling (implemented from scratch)

**2. Class Distribution**
- `No Rain`: 19,405 · `Rain`: 5,595 — imbalanced target handled at evaluation stage

**3. Model Benchmark — 9 Classifiers**

| Model | AUC |
|---|---|
| Logistic Regression | 1.00 |
| Decision Tree | 1.00 |
| Random Forest | 1.00 |
| SVM | 1.00 |
| XGBoost | 1.00 |
| LightGBM | 1.00 |
| CatBoost | 1.00 |
| Naive Bayes | 0.99 |
| KNN | 0.88 |

**4. Hyperparameter Tuning**
- **KNN** — Grid Search over `n_neighbors`, `weights`, `metric` (5-fold CV) → best: `manhattan`, k=5, `distance` weighting
- **Naive Bayes** — Grid Search over `var_smoothing`
- **SVM** — Randomized Search over `C`, `gamma`, `kernel` → best: `C=1.498`, `gamma=1.901`, `linear`

**5. Evaluation**
- Accuracy, Precision, Recall, F1-Score per model
- Unified ROC curve plot with AUC for all 9 classifiers
- Bar chart comparison across all metrics

---

## 💡 Key Finding

> Tree-based ensemble methods (Random Forest, XGBoost, LightGBM, CatBoost) achieve perfect AUC on this dataset while remaining robust to feature scaling. KNN's lower AUC (0.88) reflects its sensitivity to the curse of dimensionality in high-dimensional weather feature spaces.

---

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `LightGBM` · `CatBoost` · `Matplotlib` · `Seaborn` · `SciPy`

---

## 📁 Key Files

| File | Description |
|---|---|
| `rain-prediction-classifier-benchmark` | Full pipeline — preprocessing, all 9 models, tuning, evaluation |
| `weather.csv` | 25,000 Australian weather records with 22 features |
| `output.png` | ROC-AUC comparison chart for all classifiers |

> Dataset: [Kaggle — Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)

---

## 📊 Scale

| Metric | Value |
|---|---|
| Records | 25,000 weather observations |
| Features | 22 (numerical + categorical) |
| Target | `RainTomorrow` (binary) |
| Class ratio | 78% No Rain / 22% Rain |
| Classifiers compared | 9 |
| Tuning methods | Grid Search · Randomized Search |
