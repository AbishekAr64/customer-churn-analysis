import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from churn_model import FEATURES, train  # noqa: E402

RISKY = dict(
    tenure=1, SeniorCitizen="No", Partner="No", Dependents="No", PhoneService="Yes",
    MultipleLines="No", InternetService="Fiber optic", OnlineSecurity="No", OnlineBackup="No",
    DeviceProtection="No", TechSupport="No", StreamingTV="No", StreamingMovies="No",
    Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Electronic check")
LOYAL = {**RISKY, "tenure": 70, "InternetService": "DSL", "Contract": "Two year",
         "TechSupport": "Yes", "OnlineSecurity": "Yes",
         "PaymentMethod": "Credit card (automatic)"}


@pytest.fixture(scope="module")
def model():
    return train()


def test_ranks_customers_as_well_as_the_report(model):
    assert model.test_auc > 0.83


def test_percentages_match_what_really_happened(model):
    bands = pd.cut(model.test_proba, [0, .1, .25, .5, 1], include_lowest=True)
    t = pd.DataFrame({"p": model.test_proba, "y": model.test_y}).groupby(bands, observed=True).agg(
        predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    print(t)
    assert ((t.predicted - t.actual).abs() < 0.07).all()


def test_risky_and_loyal_customers(model):
    assert model.predict(RISKY) > 0.6
    assert model.predict(LOYAL) < 0.05


def test_reasons_add_up_to_the_prediction(model):
    import numpy as np
    logit = lambda p: np.log(p / (1 - p))
    gap = logit(model.predict(RISKY)) - logit(model.predict(LOYAL))
    assert gap == pytest.approx(model.reasons(RISKY).sum() - model.reasons(LOYAL).sum())
    assert set(model.reasons(RISKY).index) == set(FEATURES)


def test_impossible_addons_are_ignored(model):
    none = {**RISKY, "InternetService": "No"}
    assert model.predict({**none, "StreamingTV": "Yes"}) == model.predict(none)


def test_what_if_only_offers_improvements(model):
    now = model.predict(RISKY)
    assert model.what_if(RISKY) and all(r < now for _, r in model.what_if(RISKY))


def test_app_runs_and_reacts():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    before = at.metric[0].value
    at.selectbox[0].select("Two year").run()
    assert not at.exception and at.metric[0].value != before
    at.multiselect[0].select("TechSupport").run()
    at.selectbox[2].select("No").run()
    assert not at.exception and at.multiselect[0].disabled
