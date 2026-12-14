from app.core.config import settings

BASE = f"{settings.API_V1_PREFIX}{settings.SCORING_PREFIX}"
SAFE = {
    "loan_amnt": 8000, "purpose": "car", "annual_inc": 150000, "emp_length_yrs": 10, "home_ownership": "MORTGAGE",
    "verification_status": "Not Verified", "dti": 5, "fico_range_low": 800, "inq_last_6mths": 0,
}
RISKY = {
    "loan_amnt": 35000, "purpose": "small_business", "annual_inc": 22000, "home_ownership": "RENT",
    "verification_status": "Verified", "dti": 38, "fico_range_low": 662, "inq_last_6mths": 5,
    "acc_open_past_24mths": 12,
}


def test_scores_store_and_explain_applications(client):
    safe = client.post(f"{BASE}/applications", json=SAFE)
    risky = client.post(f"{BASE}/applications", json=RISKY)
    assert safe.status_code == risky.status_code == 201
    safe, risky = safe.json(), risky.json()

    assert safe["pd"] < safe["threshold"] and safe["decision"] == "approve"
    assert risky["pd"] > safe["pd"] * 4 and risky["decision"] in {"review", "decline"}
    assert risky["model_version"] == "credit_lr_v1"
    assert "purpose" in {r["feature"] for r in risky["reasons"]["increase_risk"]}

    detail = client.get(f"{BASE}/applications/{risky['id']}").json()
    assert detail["applicant"]["purpose"] == "small_business" and detail["pd"] == risky["pd"]

    page = client.get(f"{BASE}/applications", params={"limit": 1}).json()
    assert page["total"] == 2 and page["items"][0]["id"] == risky["id"]
    assert client.get(f"{BASE}/applications", params={"decision": "approve"}).json()["total"] == 1


def test_rejects_invalid_input(client):
    assert client.post(f"{BASE}/applications", json={**SAFE, "fico_range_low": 100}).status_code == 422
    assert client.post(f"{BASE}/applications", json={**SAFE, "purpose": "spaceship"}).status_code == 422
    # Leakage guard: post-origination fields are not part of the contract.
    assert client.post(f"{BASE}/applications", json={**SAFE, "recoveries": 0}).status_code == 422


def test_soft_delete_hides_application(client):
    created = client.post(f"{BASE}/applications", json=SAFE).json()
    assert client.delete(f"{BASE}/applications/{created['id']}").status_code == 204
    missing = client.get(f"{BASE}/applications/{created['id']}")
    assert missing.status_code == 404 and missing.json()["code"] == "application_not_found"
    assert client.get(f"{BASE}/applications").json()["total"] == 0


def test_model_info_and_fields(client):
    info = client.get(f"{BASE}/model").json()
    assert info["version"] == "credit_lr_v1" and info["test_auc"] > info["benchmark_sub_grade_auc"]
    fields = {f["name"]: f for f in client.get(f"{BASE}/model/fields").json()}
    assert len(fields) == 54 and fields["purpose"]["options"][0] == "debt_consolidation"
    assert fields["loan_amnt"]["required"] and not fields["revol_bal"]["required"]
    assert 1_000 < fields["revol_bal"]["default"] < 100_000  # median back on the dollar scale


def test_drift_report(client):
    assert client.get(f"{BASE}/monitoring/drift").json()["status"] == "insufficient_data"
    for _ in range(5):
        client.post(f"{BASE}/applications", json=RISKY)
    report = client.get(f"{BASE}/monitoring/drift").json()
    assert report["status"] == "ok" and report["samples"] == 5
    # Identical risky applicants are nothing like the training population.
    assert report["features"][0]["status"] == "shifted"
