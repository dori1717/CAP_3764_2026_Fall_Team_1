"""FastAPI service that scores students with the saved G3 pipeline.

Run from the project root:
    uvicorn app.api:app --port 8000
Interactive docs: http://127.0.0.1:8000/docs
"""

import io
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from my_modules import deployment_module as dm

MAX_UPLOAD_BYTES = 5 * 1024 * 1024

app = FastAPI(
    title="Student Performance G3 Predictor",
    description="Predict a student's final Portuguese grade (G3) from G2 and other fields.",
)

_cache = {}


def get_pipeline():
    """Load the pipeline on first use so a missing file gives a clear 503, not a crash."""
    if "pipeline" not in _cache:
        try:
            pipeline = dm.load_pipeline()
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        problem = dm.check_pipeline(pipeline)
        if problem:
            raise HTTPException(status_code=503, detail=problem)
        _cache["pipeline"] = pipeline
    return _cache["pipeline"]


class StudentRecord(BaseModel):
    features: dict[str, Any]


def _score(rows):
    try:
        return dm.predict_grades(get_pipeline(), rows)
    except dm.InputError as error:
        raise HTTPException(
            status_code=422,
            detail={"message": str(error), "missing_columns": error.missing_columns},
        ) from error


@app.get("/health")
def health():
    pipeline = get_pipeline()
    final_step = getattr(pipeline, "steps", [(None, pipeline)])[-1][1]
    return {
        "status": "ok",
        "model_path": str(dm.model_path()),
        "model_type": type(final_step).__name__,
        "n_features": len(dm.required_columns(pipeline)),
    }


@app.get("/schema")
def schema():
    return {"features": dm.build_schema(get_pipeline())}


@app.post("/predict")
def predict(record: StudentRecord):
    return _score([record.features])[0]


def _read_csv(raw):
    frame = pd.read_csv(io.BytesIO(raw))
    if frame.shape[1] == 1 and ";" in str(frame.columns[0]):  # raw UCI files use ";"
        frame = pd.read_csv(io.BytesIO(raw), sep=";")
    return frame


@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 5 MB.")
    try:
        frame = _read_csv(raw)
    except Exception as error:
        raise HTTPException(status_code=422, detail={
            "message": f"Could not read the file as CSV: {error}",
            "missing_columns": []}) from error
    if frame.empty:
        raise HTTPException(status_code=422, detail={
            "message": "The CSV has no rows.", "missing_columns": []})
    needed = dm.required_columns(get_pipeline())
    predictions = _score(frame.to_dict(orient="records"))
    return {
        "n_rows": len(predictions),
        "ignored_columns": [c for c in frame.columns if c not in needed],
        "predictions": predictions,
    }
