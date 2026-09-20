# Customer Churn Analysis (Python, pandas, Matplotlib, SQL)

End-to-end churn analysis of the IBM Telco Customer Churn dataset (7,043 customers).

- **Clean:** pandas (type fixes, missing values, category cleanup, feature engineering)
- **Segment:** SQL queries (SQLite) by tenure, plan, contract, usage (add-on services), billing and payment
- **Visualize:** 7 Matplotlib charts in `outputs/charts/`
- **Model:** logistic regression and random forest (test AUC ~0.84)
- **Report:** `retention_strategy_report.md`

## Run it
```bash
pip install pandas matplotlib scikit-learn
python churn_analysis.py
```
Data source: https://github.com/IBM/telco-customer-churn-on-icp4d (`data/telco.csv`).

## Files
| File | Purpose |
|---|---|
| `churn_analysis.py` | Full pipeline: clean, SQL, charts, models |
| `queries.sql` | The 10 named SQL segmentation queries |
| `retention_strategy_report.md` | Findings and retention recommendations |
| `outputs/` | Cleaned data, SQL result CSVs, model metrics, charts |
