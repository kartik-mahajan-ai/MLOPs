from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

GOOD = {"loom_age_yr": 20, "thread_count": 120, "power_cuts_min": 30,
        "weaver_exp_yr": 10, "humidity_pct": 60, "shift_hours": 9.0,
        "fabric": "cotton", "shed": "Shed 2"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_a_number():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert isinstance(r.json()["metres_per_shift"], float)


def test_rule_loom_age_above_55_rejected():
    assert client.post("/predict", json={**GOOD, "loom_age_yr": 56}).status_code == 422
    assert client.post("/predict", json={**GOOD, "loom_age_yr": 55}).status_code == 200


def test_rule_negative_power_cuts_rejected():
    assert client.post("/predict", json={**GOOD, "power_cuts_min": -1}).status_code == 422
    assert client.post("/predict", json={**GOOD, "power_cuts_min": 0}).status_code == 200


def test_missing_field_rejected():
    body = dict(GOOD)
    body.pop("shed")
    assert client.post("/predict", json=body).status_code == 422


def test_prediction_writes_one_json_log_line():
    import io, json
    from app.main import handler
    buf = io.StringIO()
    old = handler.setStream(buf)       # send the log to a buffer we can read
    try:
        client.post("/predict", json=GOOD)
    finally:
        handler.setStream(old)
    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])       # fails if the line is not valid JSON
    assert entry["event"] == "prediction"
    assert "prediction" in entry


def test_unknown_fabric_still_predicts():
    assert client.post("/predict", json={**GOOD, "fabric": "linen"}).status_code == 200
