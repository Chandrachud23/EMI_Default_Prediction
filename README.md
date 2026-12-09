# EMI Default Prediction

An end-to-end system that predicts whether a borrower will **default on their next EMI**. It is trained on a real, noisy loan book from an Indian bank's retail portfolio in Tier-3 towns and suburbs, where about 88% of borrowers are non-defaulters.

**Runner-up, IDFC FIRST Bank FAME 2.0 (2023).**

```
Client/  React + Tailwind dashboard: register borrowers, upload Excel sheets, view risk
Api/     Flask service that serves the trained model (final_model.joblib)
darwin-chandrachud-pati-nitrourkela.ipynb   EDA, cleaning, feature engineering, modelling
```

## Modelling highlights

- **Data repair with financial reasoning:** imputes negative family sizes from age bands, fixes mis-scaled percentages, and drops columns that are mostly null.
- **KNN imputation** (k = 7) for correlated delinquency features such as DPD, defaults in the last 3 months and repayment failures, chosen over mean or median imputation.
- **Feature engineering:** squared risk features (`Max_DPD_L3m`, `N_Default_L3m`, `Perc_Repay_Fail`, …) widen the gap between classes in a skewed dataset. Outliers are kept on purpose, because extreme behaviour is the signal.
- A **gradient-boosted classifier** (XGBoost / scikit-learn) is exported with `joblib` and served over a REST endpoint.

## Run

```bash
# API
cd Api && pip install -r requirements.txt && python app.py

# Client
cd Client && npm install && npm start
```

## Stack

Python · pandas · scikit-learn · XGBoost · Flask · React · Tailwind CSS
