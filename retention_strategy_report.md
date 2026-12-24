# Customer Churn Analysis: Retention Strategy Report

**Dataset:** IBM Telco Customer Churn (7,043 customers, 21 fields)
**Tools:** Python (pandas, Matplotlib, scikit-learn), SQL (SQLite)

## 1. Executive summary

26.5% of customers (1,869 of 7,043) churned, representing **$139,131 in lost monthly recurring revenue**. Churn is not evenly spread. It is heavily concentrated in a small, identifiable group:

- **Month-to-month customers** are 55% of the base but **89% of churners** and **87% of lost revenue**.
- **First-year customers** churn at 47.4%, versus 6.6% for customers with 5+ years of tenure.
- A **high-risk segment** (month-to-month + fiber optic + 12 months or less of tenure) is only 13% of customers, yet churns at **70.2%** and accounts for **34% of all churners** and **38% of lost revenue**.

A logistic regression model built on these attributes predicts churn with a test ROC-AUC of 0.84, so the risk is predictable enough to act on.

## 2. Data preparation

| Step | Detail |
|---|---|
| Duplicates | 0 duplicate rows or customer IDs found |
| Missing values | 11 blank `TotalCharges` values (stored as text). All belong to brand-new customers with tenure = 0, so they were set to 0 |
| Category cleanup | "No internet service" and "No phone service" collapsed to "No" for add-on columns |
| Type fixes | `TotalCharges` converted from text to numeric; `SeniorCitizen` recoded from 0/1 to No/Yes |
| Features built | `churn_flag`, `tenure_band`, `addon_count` (number of add-on services, used as a usage proxy), `charge_band` |

Customers were then loaded into SQLite and segmented with the queries in `queries.sql`.

## 3. Key findings

### 3.1 Tenure: the first year is the danger zone

![Churn by tenure](outputs/charts/01_churn_by_tenure.png)

| Tenure | Customers | Churn rate |
|---|---|---|
| 0-12 months | 2,186 | 47.4% |
| 13-24 months | 1,024 | 28.7% |
| 25-48 months | 1,594 | 20.4% |
| 49-60 months | 832 | 14.4% |
| 61+ months | 1,407 | 6.6% |

More than half of all churners (1,037 of 1,869) left within their first year.

### 3.2 Contract type is the strongest single lever

![Churn by contract](outputs/charts/02_churn_by_contract.png)

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | 42.7% |
| One year | 1,473 | 11.3% |
| Two year | 1,695 | 2.8% |

Contract type matters more than tenure alone. Even long-tenured month-to-month customers (61+ months) still churn at 22%, while one-year and two-year customers stay low at every tenure.

![Heatmap](outputs/charts/06_heatmap_contract_tenure.png)

### 3.3 Plan: fiber optic customers churn at more than twice the DSL rate

![Churn by plan](outputs/charts/03_churn_by_plan.png)

| Internet plan | Churn rate | Avg. monthly charge |
|---|---|---|
| Fiber optic | 41.9% | $91.50 |
| DSL | 19.0% | $58.10 |
| No internet | 7.4% | $21.08 |

Fiber is the highest-value plan and also the leakiest. The data cannot say why (price, service quality, or competition), but fiber remained the top risk factor in the model even after controlling for contract, tenure and services.

### 3.4 Usage: engagement with add-on services protects against churn

![Churn by add-ons](outputs/charts/04_churn_by_addons.png)

Among internet customers, churn falls steadily from **52.2%** with zero add-ons to **5.3%** with all six. Tech support and online security stand out:

| Protection services | Customers | Churn rate |
|---|---|---|
| Has tech support or online security | 2,964 | 17.1% |
| Neither | 2,553 | 49.0% |

Streaming TV and movies, by contrast, were associated with *higher* churn in the model, possibly because they mark price-sensitive, high-bill customers.

### 3.5 Billing and payment

| Payment method | Churn rate |
|---|---|
| Electronic check | 45.3% |
| Mailed check | 19.1% |
| Bank transfer (automatic) | 16.7% |
| Credit card (automatic) | 15.2% |

Customers on manual electronic checks churn about 3x as often as those on automatic payment. Monthly bills of $70-90 show the highest churn (37.8%), versus 10.9% below $35.

### 3.6 The high-risk segment

| Segment | Customers | Churn rate | Monthly revenue lost |
|---|---|---|---|
| Month-to-month + fiber + <=12 months | 916 | **70.2%** | $53,178 |
| Everyone else | 6,127 | 20.0% | $85,953 |

## 4. Predictive model

Logistic regression and random forest were trained on an 80/20 stratified split with class weighting to handle the 73/27 imbalance.

| Model | 5-fold CV AUC | Test AUC | Churn recall | Churn precision |
|---|---|---|---|---|
| Logistic regression | 0.845 +/- 0.012 | 0.839 | 77.5% | 50.8% |
| Random forest | 0.844 +/- 0.010 | 0.843 | 77.3% | 53.2% |

Both models perform similarly, so the simpler, interpretable logistic regression is preferred. It catches roughly 3 in 4 churners, at the cost of about half of flagged customers being false alarms, which is acceptable for low-cost retention outreach.

![Model drivers](outputs/charts/07_model_drivers.png)

Strongest risk-increasing factors: fiber optic service, electronic check payment, streaming add-ons, paperless billing. Strongest protective factors: two-year and one-year contracts, longer tenure, tech support and online security. (`MonthlyCharges` shows a small negative coefficient only because fiber and add-on effects are already captured elsewhere; it should not be read as "higher bills reduce churn.")

## 5. Retention strategy recommendations

| Priority | Action | Target | Evidence |
|---|---|---|---|
| 1 | **Contract-upgrade offers.** Discount or bill credit for moving from month-to-month to a 1-year plan | 3,875 month-to-month customers, starting with the high-risk segment | 42.7% vs 11.3% churn; month-to-month is 87% of lost revenue |
| 2 | **First-year onboarding program.** Proactive check-ins at months 1, 3 and 6, plus a bundled trial of tech support | All new customers | 47.4% first-year churn; 55% of churners leave within 12 months |
| 3 | **Fiber service-quality review and save offers.** Investigate causes of fiber churn; route at-risk fiber customers to a retention team | 3,096 fiber customers | 41.9% churn vs 19.0% for DSL |
| 4 | **Bundle tech support and online security.** Offer free trials or discounted bundles | Internet customers with no protection services (2,553) | 49.0% vs 17.1% churn |
| 5 | **Move customers to autopay.** Small one-time credit for switching from electronic check | 2,365 electronic-check customers | 45.3% vs ~16% churn |
| 6 | **Deploy the model as a monthly risk score.** Rank customers by churn probability and prioritise outreach | Whole base | Test AUC 0.84, recall 77.5% |

**Illustrative impact (what-if, not a measured result):** if a targeted program cut churn in the 916-customer high-risk segment from 70% to 60%, about 92 customers (roughly $7,600 in monthly revenue) would be retained.

## 6. Limitations

- **Correlation, not causation.** The data shows which customers churn, not that changing contracts or payment methods would prevent it. Recommendations should be validated with A/B tests before scaling.
- **Snapshot data.** There is no time dimension, so seasonality and the timing of churn events cannot be assessed.
- **Missing drivers.** The dataset has no pricing history, competitor offers, support tickets or satisfaction scores, all of which likely explain part of the fiber churn.
- **"Usage" is a proxy.** The dataset contains no call, data or minutes usage, so add-on service count stands in for engagement.
- **Precision trade-off.** About half of customers flagged by the model will not actually churn, so interventions should be low-cost.
