# User Churn Prediction — End-to-End ML Pipeline

Predicting customer churn using an end-to-end machine learning pipeline: EDA, feature engineering, model comparison, and actionable business recommendations.

**Tools:** Python · scikit-learn · pandas · matplotlib · seaborn

---

## Business Question

> Which customers are most likely to churn — and what can the business do about it?

Churn prediction is a core DS problem at every consumer platform. This project builds a full ML pipeline from raw data to deployment-ready model with business insights.

---

## Dataset

**IBM Telco Customer Churn** — 7,043 customers, 20 features, 26.5% churn rate.  
Source: [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)

---

## Pipeline

| Notebook | Description |
|----------|-------------|
| `01_eda_preprocessing.ipynb` | EDA, missing value treatment, feature engineering |
| `02_modeling.ipynb` | Logistic Regression vs. Random Forest vs. Gradient Boosting; ROC curves; 5-fold CV |
| `03_feature_importance_insights.ipynb` | Feature importance, churn by tenure segment, retention recommendations |

---

## Model Results

| Model | Accuracy | AUC-ROC | CV AUC |
|-------|----------|---------|--------|
| Logistic Regression | ~80% | ~0.85 | ~0.84 |
| Random Forest | ~80% | ~0.84 | ~0.83 |
| **Gradient Boosting** | **~81%** | **~0.86** | **~0.85** |

Gradient Boosting achieves the best AUC with stable cross-validation performance.

---

## Key Findings

- **New customers (0–6 months) churn at ~47%** — 2x the overall average
- **Month-to-month contracts** are the strongest behavioral churn predictor
- **Tenure** is the most important feature — retention compounds over time
- Model can correctly flag ~70% of churners before they leave

---

## Figures

**EDA Overview**
![EDA](output/figures/fig1_eda.png)

**Churn Rate by Category**
![Category](output/figures/fig2_churn_by_category.png)

**Model Comparison — ROC & CV AUC**
![Models](output/figures/fig3_model_comparison.png)

**Confusion Matrix**
![CM](output/figures/fig4_confusion_matrix.png)

**Feature Importance**
![FI](output/figures/fig5_feature_importance.png)

**Churn by Tenure Segment**
![Tenure](output/figures/fig6_churn_by_tenure.png)

---

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run notebooks in order in Jupyter:
1. `notebooks/01_eda_preprocessing.ipynb`
2. `notebooks/02_modeling.ipynb`
3. `notebooks/03_feature_importance_insights.ipynb`

---

## Project Structure

```
.
├── data/
│   ├── telco_churn_raw.csv          # Downloaded by notebook 01
│   └── telco_churn_clean.csv        # Processed by notebook 01
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_modeling.ipynb
│   └── 03_feature_importance_insights.ipynb
├── output/
│   ├── figures/                     # PNG plots
│   └── tables/                      # CSV outputs
└── README.md
```
