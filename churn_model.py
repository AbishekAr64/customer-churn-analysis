"""
Churn risk model used by the web app (app.py).

It differs from the models in churn_analysis.py on purpose:
- No class weighting. Weighting helps catch churners but inflates the probabilities;
  the app shows a percentage, so it has to be realistic.
- MonthlyCharges is left out. It is almost fully determined by the services a customer
  has, so its coefficient is misleading when shown as a "reason".
- gender is left out. It carries almost no signal.
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_analysis import load_and_clean

DATA = Path(__file__).parent / "data" / "telco.csv"

NUMERIC = ["tenure"]
CATEGORICAL = [
    "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]


@dataclass
class ChurnModel:
    pipeline: Pipeline
    baseline: pd.Series      # average log-odds contribution of each feature
    average_rate: float      # churn rate in the training data
    test_auc: float
    test_y: pd.Series
    test_proba: pd.Series

    def predict(self, customer: dict) -> float:
        """Probability (0-1) that this customer churns."""
        row = pd.DataFrame([normalise(customer)])[FEATURES]
        return float(self.pipeline.predict_proba(row)[0, 1])

    def reasons(self, customer: dict) -> pd.Series:
        """Push of each feature on the risk (log-odds) compared with the average customer.
        Positive raises the risk, negative lowers it. Largest effect first."""
        row = pd.DataFrame([normalise(customer)])[FEATURES]
        diff = _contributions(self.pipeline, row).iloc[0] - self.baseline
        return diff.reindex(diff.abs().sort_values(ascending=False).index)

    def what_if(self, customer: dict) -> list[tuple[str, float]]:
        """Predicted risk after each single change the company could offer, best first."""
        c = normalise(customer)
        options = []
        if c["Contract"] == "Month-to-month":
            options.append(("Move to a one-year contract", {"Contract": "One year"}))
        if c["Contract"] != "Two year":
            options.append(("Move to a two-year contract", {"Contract": "Two year"}))
        if c["InternetService"] != "No":
            if c["TechSupport"] == "No":
                options.append(("Add tech support", {"TechSupport": "Yes"}))
            if c["OnlineSecurity"] == "No":
                options.append(("Add online security", {"OnlineSecurity": "Yes"}))
        if "automatic" not in c["PaymentMethod"]:
            options.append(("Switch to automatic card payment",
                            {"PaymentMethod": "Credit card (automatic)"}))
        now = self.predict(c)
        results = [(label, self.predict({**c, **change})) for label, change in options]
        return sorted([r for r in results if r[1] < now], key=lambda r: r[1])


def normalise(customer: dict) -> dict:
    """Remove impossible combinations, e.g. online backup without internet."""
    c = dict(customer)
    if c["InternetService"] == "No":
        c.update({a: "No" for a in ADDONS})
    if c["PhoneService"] == "No":
        c["MultipleLines"] = "No"
    return c


def _contributions(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Log-odds contribution per original feature (one-hot columns summed together)."""
    pre, clf = pipeline.named_steps["pre"], pipeline.named_steps["clf"]
    owners = list(NUMERIC)
    for col, cats in zip(CATEGORICAL, pre.named_transformers_["cat"].categories_):
        owners += [col] * (len(cats) - 1)          # drop="first"
    values = pre.transform(X)
    values = values.toarray() if hasattr(values, "toarray") else values
    parts = pd.DataFrame(values * clf.coef_[0], index=X.index)
    return parts.T.groupby(owners).sum().T


def train(path=DATA) -> ChurnModel:
    df, _ = load_and_clean(path)
    X, y = df[FEATURES], df["churn_flag"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([
        ("pre", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(drop="first"), CATEGORICAL),
        ])),
        ("clf", LogisticRegression(max_iter=1000)),
    ]).fit(Xtr, ytr)
    proba = pd.Series(pipe.predict_proba(Xte)[:, 1], index=Xte.index)
    return ChurnModel(pipe, _contributions(pipe, Xtr).mean(), float(ytr.mean()),
                      float(roc_auc_score(yte, proba)), yte, proba)
