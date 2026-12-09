"""Tests for the demo API. Run from the project root:  python -m pytest tests -q"""

import io

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from app import api

ROOT = api.dm.PROJECT_ROOT
DATA = pd.read_csv(ROOT / "data" / "student-por-clean.csv")
SAMPLE = ROOT / "sample_data" / "sample_students.csv"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """API backed by a small numeric-only pipeline (the shape of the team's current model)."""
    numeric = DATA.select_dtypes("number").drop(columns=["G3"])
    model = Pipeline([("model", LinearRegression())]).fit(numeric, DATA["G3"])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    api._cache.clear()
    return TestClient(api.app)


def test_health_and_schema(client):
    health = client.get("/health").json()
    n_numeric = DATA.select_dtypes("number").shape[1] - 1  # all numeric columns except G3
    assert health["status"] == "ok" and health["n_features"] == n_numeric
    features = {f["name"]: f for f in client.get("/schema").json()["features"]}
    assert features["G2"]["min"] == DATA["G2"].min() and features["G2"]["max"] == DATA["G2"].max()


def test_single_prediction_is_clipped_and_flagged(client):
    row = DATA.drop(columns=["G3"]).iloc[0].to_dict()
    ok = client.post("/predict", json={"features": row}).json()
    assert 0 <= ok["predicted_g3"] <= 20
    row.update(G1=0, G2=0, failures=3, absences=0)
    low = client.post("/predict", json={"features": row}).json()
    assert low["below_pass_mark"] is True


def test_missing_column_is_a_clear_422(client):
    row = DATA.drop(columns=["G3", "G2"]).iloc[0].to_dict()
    response = client.post("/predict", json={"features": row})
    assert response.status_code == 422
    assert response.json()["detail"]["missing_columns"] == ["G2"]


def test_batch_sample_csv(client):
    response = client.post("/predict-batch", files={"file": ("s.csv", SAMPLE.read_bytes(), "text/csv")})
    body = response.json()
    assert response.status_code == 200 and body["n_rows"] == 12
    assert "school" in body["ignored_columns"]  # text columns the numeric model does not use


def test_batch_semicolon_file_and_bad_file(client):
    raw = DATA.drop(columns=["G3"]).head(3).to_csv(index=False, sep=";").encode()
    assert client.post("/predict-batch", files={"file": ("s.csv", raw, "text/csv")}).json()["n_rows"] == 3
    empty = client.post("/predict-batch", files={"file": ("s.csv", b"G1,G2\n", "text/csv")})
    assert empty.status_code == 422


def test_missing_model_file_gives_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nope.joblib"))
    api._cache.clear()
    assert TestClient(api.app).get("/health").status_code == 503


def test_categorical_pipeline_and_unknown_category():
    """A pipeline with one-hot categoricals (the demo pipeline) works from raw rows."""
    pipeline = joblib.load(ROOT / "models" / "demo_pipeline.joblib")
    row = DATA.drop(columns=["G3"]).iloc[[5]].to_dict(orient="records")
    assert len(api.dm.predict_grades(pipeline, row)) == 1
    row[0]["school"] = "XX"  # unseen category is ignored by handle_unknown="ignore"
    assert len(api.dm.predict_grades(pipeline, row)) == 1
