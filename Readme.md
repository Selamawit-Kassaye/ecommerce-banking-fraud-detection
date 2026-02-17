# Fraud Detection – E-Commerce & Bank Transactions

## Project Overview

Fraudulent transactions are a major challenge for e-commerce platforms and financial institutions. They can cause direct financial losses and harm customer trust, while overly aggressive detection systems can disrupt legitimate transactions.

This project addresses these challenges for **Adey Innovations Inc.**, a leading fintech company, by developing robust machine learning models to detect fraud in **e-commerce transactions** and **bank credit card transactions**.

**Objectives:**

- Accurately identify fraudulent transactions while minimizing false positives.
- Handle **highly imbalanced datasets**, typical in fraud detection.
- Provide **interpretable insights** into model decisions using SHAP.
- Deliver actionable **business recommendations** to improve fraud prevention.

By combining data analysis, feature engineering, advanced modeling, and explainability techniques, this project provides both predictive power and insight into the drivers of fraudulent behavior.

---

## Tasks & Workflow

### ** Data Analysis & Preprocessing**

- Cleaned datasets: removed duplicates, corrected data types.
- Converted IP addresses to integer format for geolocation mapping.
- Merged `Fraud_Data.csv` with `IpAddress_to_Country.csv` using range-based lookup.
- Engineered features:
  - Time-based: `hour_of_day`, `day_of_week`, `time_since_signup`
  - Transaction frequency per user
- Encoded categorical features and normalized numeric features.
- Handled class imbalance using **SMOTE** on training sets.

### ** Model Building & Training**

- Performed stratified train-test split.
- Baseline model: **Logistic Regression**, evaluated using:
  - AUC-PR
  - F1-Score
  - Confusion Matrix
- Ensemble model: **XGBoost** with basic hyperparameter tuning.
- Applied **5-fold stratified cross-validation** for reliable performance estimation.
- Selected **XGBoost** as the final model for both datasets based on metrics.

### ** Model Explainability**

- Extracted **feature importance** from XGBoost.
- Computed **SHAP values** for global and local interpretation.
- Generated:
  - **SHAP summary plots** for global feature importance
  - **SHAP force plots** for representative true positive (TP), false positive (FP), and false negative (FN) predictions
- Identified **top 5 features driving fraud predictions**.
- Provided actionable business recommendations based on SHAP insights.

---

## Key Findings & Business Insights

1. Fraud is often associated with **short time since signup**, high purchase amounts from new devices, and certain high-risk countries.
2. SHAP analysis highlighted both expected and counterintuitive drivers, offering deeper insight into fraud patterns.
3. **Business Recommendations:**
   - Verify transactions within X hours of signup.
   - Flag high-value transactions from new devices for additional checks.
   - Monitor transactions from countries with high fraud prevalence.

---

## Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib xgboost shap
```
