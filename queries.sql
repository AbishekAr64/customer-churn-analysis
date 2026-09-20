-- Customer churn segmentation queries (SQLite dialect)
-- Table: customers (cleaned Telco data, loaded by churn_analysis.py)
-- Helper columns created during cleaning: churn_flag (0/1), tenure_band, addon_count, charge_band

-- name: overall
SELECT COUNT(*)                                   AS customers,
       SUM(churn_flag)                            AS churned,
       ROUND(100.0 * AVG(churn_flag), 1)          AS churn_rate_pct,
       ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges END), 0) AS monthly_revenue_lost
FROM customers;

-- name: by_tenure
SELECT tenure_band,
       COUNT(*)                          AS customers,
       SUM(churn_flag)                   AS churned,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct
FROM customers
GROUP BY tenure_band
ORDER BY MIN(tenure);

-- name: by_contract
SELECT Contract,
       COUNT(*)                          AS customers,
       SUM(churn_flag)                   AS churned,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct,
       ROUND(AVG(MonthlyCharges), 2)     AS avg_monthly_charge
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- name: by_plan
SELECT InternetService                   AS plan,
       COUNT(*)                          AS customers,
       SUM(churn_flag)                   AS churned,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct,
       ROUND(AVG(MonthlyCharges), 2)     AS avg_monthly_charge
FROM customers
GROUP BY InternetService
ORDER BY churn_rate_pct DESC;

-- name: by_usage_addons
-- "Usage" proxy: number of add-on services (security, backup, protection,
-- tech support, streaming TV/movies) each customer subscribes to.
SELECT addon_count,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct
FROM customers
WHERE InternetService <> 'No'
GROUP BY addon_count
ORDER BY addon_count;

-- name: by_charge_band
SELECT charge_band,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct
FROM customers
GROUP BY charge_band
ORDER BY MIN(MonthlyCharges);

-- name: by_payment
SELECT PaymentMethod,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- name: by_support_security
SELECT CASE WHEN TechSupport = 'Yes' OR OnlineSecurity = 'Yes'
            THEN 'Has tech support or security'
            ELSE 'Neither' END       AS protection_services,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct
FROM customers
WHERE InternetService <> 'No'
GROUP BY protection_services;

-- name: high_risk_segment
-- Month-to-month + fiber optic + first-year customers vs. everyone else
SELECT CASE WHEN Contract = 'Month-to-month'
             AND InternetService = 'Fiber optic'
             AND tenure <= 12
            THEN 'High-risk (M2M + fiber + <=12 mo)'
            ELSE 'All other customers' END AS segment,
       COUNT(*)                          AS customers,
       SUM(churn_flag)                   AS churned,
       ROUND(100.0 * AVG(churn_flag), 1) AS churn_rate_pct,
       ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges END), 0) AS monthly_revenue_lost
FROM customers
GROUP BY segment
ORDER BY churn_rate_pct DESC;

-- name: revenue_at_risk_by_contract
SELECT Contract,
       ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges END), 0) AS monthly_revenue_lost,
       ROUND(100.0 * SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges END)
             / (SELECT SUM(MonthlyCharges) FROM customers WHERE churn_flag = 1), 1) AS pct_of_total_lost
FROM customers
GROUP BY Contract
ORDER BY monthly_revenue_lost DESC;
