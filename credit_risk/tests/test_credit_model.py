import numpy as np
import pandas as pd
import pytest

from credit_model import metrics
from credit_model.calibration import apply_platt, fit_platt
from credit_model.logistic_regression import LogisticRegressionGD, sigmoid
from credit_model.model import CreditScoringModel
from credit_model.preprocessing import Preprocessor


@pytest.fixture
def toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 3000
    income = rng.lognormal(11, 0.6, n)
    fico = rng.normal(700, 30, n)
    purpose = rng.choice(["car", "debt_consolidation", "small_business"], n, p=[0.3, 0.6, 0.1])
    z = -1.5 - 0.6 * (fico - 700) / 30 - 0.4 * np.log(income / 60000) + 1.0 * (purpose == "small_business")
    frame = pd.DataFrame({"annual_inc": income, "fico_range_low": fico, "purpose": purpose,
                          "y": (rng.random(n) < sigmoid(z)).astype(float)})
    frame.loc[rng.random(n) < 0.1, "annual_inc"] = np.nan
    return frame


def fit_toy(frame):
    prep = Preprocessor.fit(frame, ["annual_inc", "fico_range_low"], ["purpose"], ["annual_inc"])
    X = prep.transform(frame)
    clf = LogisticRegressionGD(l2=1e-4, epochs=60, batch_size=512).fit(X, frame["y"].to_numpy())
    return prep, X, clf


def test_sigmoid_does_not_overflow():
    assert sigmoid(np.array([-1000.0, 0.0, 1000.0])).tolist() == [0.0, 0.5, 1.0]


def test_analytic_gradient_matches_finite_differences(toy):
    _, X, _ = fit_toy(toy)
    assert LogisticRegressionGD(l2=1e-3).gradient_check(X[:300], toy["y"].to_numpy()[:300]) < 1e-7


def test_model_matches_sklearn_on_same_objective(toy):
    from sklearn.linear_model import LogisticRegression

    _, X, clf = fit_toy(toy)
    y = toy["y"].to_numpy()
    sk = LogisticRegression(C=1 / (clf.l2 * len(y)), max_iter=2000).fit(X, y)
    assert np.max(np.abs(clf.predict_proba(X) - sk.predict_proba(X)[:, 1])) < 0.02


def test_preprocessor_handles_missing_fields_and_unknown_categories(toy):
    prep, X, _ = fit_toy(toy)
    # The most frequent category is the baseline and has no column.
    assert prep.reference["purpose"] == "debt_consolidation"
    out = prep.transform(pd.DataFrame([{"purpose": "spaceship"}]))  # no numeric fields at all
    assert out.shape == (1, X.shape[1]) and np.isfinite(out).all()
    # Missing income → the train median, scaled; missing flag = 1; unknown purpose → all zeros.
    median_scaled = (prep.medians["annual_inc"] - prep.means["annual_inc"]) / prep.stds["annual_inc"]
    assert out[0, 0] == pytest.approx(median_scaled) and out[0, 2] == 1 and out[0, 3:].sum() == 0


def test_numpy_metrics_match_sklearn(toy):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(1)
    y = toy["y"].to_numpy()
    score = np.round(rng.random(len(y)) + 0.3 * y, 2)  # rounding creates ties
    assert metrics.roc_auc(y, score) == pytest.approx(roc_auc_score(y, score))
    assert metrics.average_precision(y, score) == pytest.approx(average_precision_score(y, score), abs=0.01)


def test_platt_recovers_known_shift():
    rng = np.random.default_rng(2)
    raw = rng.uniform(0.02, 0.6, 20000)
    y = (rng.random(len(raw)) < apply_platt(raw, {"a": 1.0, "c": 0.4})).astype(float)
    fitted = fit_platt(raw, y)
    assert fitted["a"] == pytest.approx(1.0, abs=0.1) and fitted["c"] == pytest.approx(0.4, abs=0.1)


def test_psi_is_zero_for_identical_and_large_for_shifted():
    edges = [0.0, 1.0]
    base = metrics.bin_shares(np.array([-1, 0.5, 2, 2]), edges)
    assert metrics.psi(base, base) == pytest.approx(0)
    assert metrics.psi(base, metrics.bin_shares(np.array([2, 2, 2, 2]), edges)) > 0.25


def test_artifact_round_trip_and_explanations(toy, tmp_path):
    prep, _, clf = fit_toy(toy)
    model = CreditScoringModel("test_v1", prep, clf, {"a": 1.0, "c": 0.0}, threshold=0.2)
    loaded = CreditScoringModel.load(model.save(tmp_path).parent)
    applicant = pd.DataFrame([{"annual_inc": 30000, "fico_range_low": 640, "purpose": "small_business"}])
    assert loaded.predict_pd(applicant) == pytest.approx(model.predict_pd(applicant))
    reasons = loaded.explain(applicant)[0]
    # Low FICO, low income and a small-business purpose all push risk up.
    assert {r["feature"] for r in reasons["increase_risk"]} == {"fico_range_low", "annual_inc", "purpose"}
    assert loaded.decide(0.1, 0.05) == "approve" and loaded.decide(0.22, 0.05) == "review"
    assert loaded.decide(0.3, 0.05) == "decline"
