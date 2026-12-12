# FinTech Savings Account Dormancy and Customer Churn Prediction

GUVI AIML mini project using Python, scikit-learn, MySQL and Streamlit.

## Project objective
Estimate whether a savings-account customer may churn within 90 days (`churn_90d`: 1 = churn, 0 = no churn) and produce customer risk bands for review.

## Verified project results
- Dataset: 100,000 records, 17 columns; historical churn prevalence 5%.
- No duplicate full rows or duplicate customer IDs were found.
- Selected model: Logistic Regression (highest validation PR-AUC = 0.1619 among the three evaluated models).
- Selected threshold: approximately 0.734082, selected by maximum validation F1-score.
- Final test metrics: accuracy 0.9149, precision 0.2177, recall 0.2710, F1 0.2414, ROC-AUC 0.7394, PR-AUC 0.1821.
- MySQL: `fintech_churn_db.customers`, 100,000 rows validated on MySQL 8.4.13.
- Full batch risk report: 100,000 rows; High 6,003, Medium 25,405, Low 68,592.

## Project notebooks
1. `01_data_understanding.ipynb`
2. `02_data_cleaning.ipynb`
3. `03_exploratory_data_analysis_corrected.ipynb`
4. `04_feature_engineering.ipynb`
5. `05_model_training_comparison.ipynb`
6. `06_threshold_optimization_final_evaluation.ipynb`
7. `07_customer_churn_risk_prediction.ipynb`
8. `08_mysql_database_integration.ipynb`

## Suggested project layout
```text
fintech_churn_prediction/
├── data/raw/
├── data/processed/
├── notebooks/
├── models/
├── outputs/model_data/
├── outputs/final_evaluation/
├── outputs/customer_risk/
├── outputs/mysql/
├── sql/schema.sql
├── app.py
├── requirements.txt
└── README.md
```

## Run the app locally
1. Activate the project virtual environment.
2. Install packages from `requirements.txt`.
3. Start the MySQL Windows service and ensure `fintech_churn_db.customers` is populated.
4. Confirm the saved model, preprocessor and JSON configuration artifacts exist in the project directories.
5. Run `streamlit run app.py` from the project root.
6. Connect using the MySQL host, port, username and password in the masked sidebar fields.

## Security
Do not put database passwords in source code, notebooks, `.env` files committed to GitHub, screenshots or reports. Use a dedicated least-privilege database account for any non-local deployment.

## Important interpretation note
The model has limited recall on the final test set (0.2710). At the selected threshold it missed 729 of 1,000 actual churners and flagged 1,245 customers, of whom 271 were true positives. Model scores are not separately calibrated and the app is an academic decision-support prototype, not a production banking system.
