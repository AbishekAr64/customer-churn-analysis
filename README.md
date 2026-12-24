# Customer Churn Analysis (Python, pandas, Matplotlib, SQL)

End-to-end churn analysis of the IBM Telco Customer Churn dataset (7,043 customers).

**[Try the live app](https://abishek-churn-risk.streamlit.app)**: enter a customer's details and see their chance of leaving.

- **Clean:** pandas (type fixes, missing values, category cleanup, feature engineering)
- **Segment:** SQL queries (SQLite) by tenure, plan, contract, usage (add-on services), billing and payment
- **Visualize:** 7 Matplotlib charts in `outputs/charts/`
- **Model:** logistic regression and random forest (test AUC ~0.84)
- **Report:** `retention_strategy_report.md`

## Run it
```bash
pip install -r requirements.txt
python churn_analysis.py
```

## Churn risk app
Enter a customer's details and see their estimated chance of leaving, the main reasons, and which changes are linked to lower risk. Use it [online](https://abishek-churn-risk.streamlit.app) or run it yourself:
```bash
streamlit run app.py
```
The app uses its own logistic regression (test AUC 0.84) without class weighting, so its percentages are realistic. See the notes in `churn_model.py`.

Run the tests with `pip install pytest`, then `python -m pytest tests`.

Data source: https://github.com/IBM/telco-customer-churn-on-icp4d (`data/telco.csv`).

## Files
| File | Purpose |
|---|---|
| `churn_analysis.py` | Full pipeline: clean, SQL, charts, models |
| `app.py` | Churn risk web app (Streamlit) |
| `churn_model.py` | Prediction model used by the app |
| `tests/` | Tests for the model and app |
| `queries.sql` | The 10 named SQL segmentation queries |
| `retention_strategy_report.md` | Findings and retention recommendations |
| `outputs/` | Cleaned data, SQL result CSVs, model metrics, charts |
