"""
Customer Churn Analysis - IBM Telco Customer Churn dataset
Pipeline: clean (pandas) -> segment (SQL via SQLite) -> visualize (Matplotlib) -> model (scikit-learn)

Run:  python churn_analysis.py
Needs: data/telco.csv  (https://github.com/IBM/telco-customer-churn-on-icp4d)
"""
import re
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

PALETTE = {"stay": "#4C78A8", "churn": "#E45756", "neutral": "#9AA5B1"}
plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
})

# ---------------------------------------------------------------- 1. CLEAN
def load_and_clean(path):
    df = pd.read_csv(path)
    raw_rows = len(df)
    log = {"raw_rows": raw_rows, "duplicate_rows": int(df.duplicated().sum())}
    df = df.drop_duplicates()

    # TotalCharges is text: 11 blanks belong to brand-new customers (tenure == 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    log["blank_total_charges"] = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Collapse "No internet service" / "No phone service" into "No"
    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
    for c in addon_cols + ["MultipleLines"]:
        df[c] = df[c].replace({"No internet service": "No", "No phone service": "No"})
    # keep a clean 'internet or not' signal in InternetService itself

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["churn_flag"] = (df["Churn"] == "Yes").astype(int)

    # Feature engineering used by SQL + charts
    df["tenure_band"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 60, 100],
        labels=["0-12 mo", "13-24 mo", "25-48 mo", "49-60 mo", "61+ mo"]).astype(str)
    df["addon_count"] = (df[addon_cols] == "Yes").sum(axis=1)
    df["charge_band"] = pd.cut(
        df["MonthlyCharges"], bins=[0, 35, 70, 90, 200],
        labels=["<$35", "$35-70", "$70-90", "$90+"]).astype(str)
    log["clean_rows"] = len(df)
    return df, log


# ---------------------------------------------------------------- 2. SQL
def run_sql(df, sql_path):
    con = sqlite3.connect(":memory:")
    df.to_sql("customers", con, index=False)
    text = Path(sql_path).read_text()
    blocks = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)[1:]
    results = {}
    for name, body in zip(blocks[0::2], blocks[1::2]):
        results[name] = pd.read_sql_query(body.strip(), con)
    con.close()
    return results


# ---------------------------------------------------------------- 3. CHARTS
def bar_rate(ax, labels, rates, overall, title, xlabel=""):
    colors = [PALETTE["churn"] if r > overall else PALETTE["stay"] for r in rates]
    bars = ax.bar(labels, rates, color=colors, width=0.65)
    ax.axhline(overall, color="#333", ls="--", lw=1)
    ax.text(len(labels) - 0.5, overall + 0.8, f"avg {overall:.1f}%", ha="right", fontsize=8)
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.8, f"{r:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, max(rates) * 1.18)


def make_charts(df, sql, model_info):
    overall = 100 * df["churn_flag"].mean()

    # 1 tenure
    fig, ax = plt.subplots(figsize=(7, 4))
    t = sql["by_tenure"]
    bar_rate(ax, t["tenure_band"], t["churn_rate_pct"], overall, "Churn is concentrated in the first year")
    fig.tight_layout(); fig.savefig(CHARTS / "01_churn_by_tenure.png"); plt.close(fig)

    # 2 contract
    fig, ax = plt.subplots(figsize=(7, 4))
    c = sql["by_contract"]
    bar_rate(ax, c["Contract"], c["churn_rate_pct"], overall, "Month-to-month contracts churn ~15x more than 2-year")
    fig.tight_layout(); fig.savefig(CHARTS / "02_churn_by_contract.png"); plt.close(fig)

    # 3 plan
    fig, ax = plt.subplots(figsize=(6, 4))
    p = sql["by_plan"]
    bar_rate(ax, p["plan"], p["churn_rate_pct"], overall, "Fiber optic customers churn at more than 2x DSL")
    fig.tight_layout(); fig.savefig(CHARTS / "03_churn_by_plan.png"); plt.close(fig)

    # 4 usage / add-ons
    fig, ax = plt.subplots(figsize=(7, 4))
    u = sql["by_usage_addons"]
    bar_rate(ax, u["addon_count"].astype(str), u["churn_rate_pct"], overall,
             "More add-on services = lower churn (internet customers)", "Number of add-on services")
    fig.tight_layout(); fig.savefig(CHARTS / "04_churn_by_addons.png"); plt.close(fig)

    # 5 monthly charges distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(18, 120, 35)
    ax.hist(df.loc[df.churn_flag == 0, "MonthlyCharges"], bins=bins, alpha=.7,
            color=PALETTE["stay"], label="Stayed", density=True)
    ax.hist(df.loc[df.churn_flag == 1, "MonthlyCharges"], bins=bins, alpha=.7,
            color=PALETTE["churn"], label="Churned", density=True)
    ax.set_xlabel("Monthly charges ($)"); ax.set_ylabel("Density")
    ax.set_title("Churners skew toward higher monthly bills", loc="left"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(CHARTS / "05_monthly_charges_dist.png"); plt.close(fig)

    # 6 heatmap: contract x tenure
    fig, ax = plt.subplots(figsize=(7, 3.6))
    order = ["0-12 mo", "13-24 mo", "25-48 mo", "49-60 mo", "61+ mo"]
    pv = (df.pivot_table(index="Contract", columns="tenure_band", values="churn_flag", aggfunc="mean")
            .reindex(columns=order) * 100)
    im = ax.imshow(pv.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
    ax.set_yticks(range(len(pv.index))); ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                        color="white" if v > 30 else "black", fontsize=10)
    ax.set_title("Churn rate by contract and tenure", loc="left")
    fig.colorbar(im, ax=ax, label="Churn rate (%)")
    fig.tight_layout(); fig.savefig(CHARTS / "06_heatmap_contract_tenure.png"); plt.close(fig)

    # 7 model drivers (logistic regression coefficients)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    d = model_info["drivers"]
    top = pd.concat([d.head(8), d.tail(8)]).sort_values()
    ax.barh(top.index, top.values,
            color=[PALETTE["churn"] if v > 0 else PALETTE["stay"] for v in top.values])
    ax.axvline(0, color="#333", lw=.8)
    ax.set_xlabel("Logistic regression coefficient (log-odds of churn)")
    ax.set_title("Top churn drivers: red raises risk, blue lowers it", loc="left")
    fig.tight_layout(); fig.savefig(CHARTS / "07_model_drivers.png"); plt.close(fig)


# ---------------------------------------------------------------- 4. MODEL
def fit_models(df):
    y = df["churn_flag"]
    # TotalCharges is ~ tenure x MonthlyCharges (collinear), so it is excluded to keep
    # coefficients interpretable.
    X = df.drop(columns=["customerID", "Churn", "churn_flag", "tenure_band", "charge_band",
                         "addon_count", "TotalCharges"])
    num = ["tenure", "MonthlyCharges"]
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
    ])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
    }
    metrics = {}
    fitted = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("clf", m)])
        cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc")
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rep = classification_report(yte, pred, output_dict=True)
        metrics[name] = {
            "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
            "test_auc": roc_auc_score(yte, proba),
            "accuracy": rep["accuracy"],
            "churn_precision": rep["1"]["precision"],
            "churn_recall": rep["1"]["recall"],
            "churn_f1": rep["1"]["f1-score"],
        }
        fitted[name] = pipe

    # Standardized LR coefficients -> interpretable drivers
    lr = fitted["Logistic Regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    names = [re.sub(r"^(num|cat)__", "", n) for n in names]
    coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values(ascending=False)
    return {"metrics": pd.DataFrame(metrics).T, "drivers": coefs}


# ---------------------------------------------------------------- MAIN
def main():
    df, log = load_and_clean(ROOT / "data" / "telco.csv")
    df.to_csv(OUT / "telco_cleaned.csv", index=False)

    sql = run_sql(df, ROOT / "queries.sql")
    for name, res in sql.items():
        res.to_csv(OUT / f"sql_{name}.csv", index=False)

    model_info = fit_models(df)
    model_info["metrics"].round(3).to_csv(OUT / "model_metrics.csv")
    model_info["drivers"].round(3).to_csv(OUT / "model_drivers.csv", header=["coef"])
    make_charts(df, sql, model_info)

    print("== CLEANING LOG =="); print(log)
    for name, res in sql.items():
        print(f"\n== SQL: {name} =="); print(res.to_string(index=False))
    import pandas as _pd; _pd.set_option("display.width", 200); _pd.set_option("display.max_columns", 20)
    print("\n== MODEL METRICS =="); print(model_info["metrics"].round(3))
    print("\n== TOP + / - DRIVERS ==")
    print(model_info["drivers"].head(8).round(2)); print(model_info["drivers"].tail(8).round(2))


if __name__ == "__main__":
    main()
