"""Shared helpers for the FastAPI + Streamlit demo.

The saved model is a scikit-learn Pipeline that was fit on a pandas DataFrame
of raw student columns. The columns the demo needs are read from the pipeline
itself (``feature_names_in_``), so the API and the form adapt to whichever
features the final model uses.
"""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Where notebooks/04_modeling.ipynb saves the tuned pipeline (the outputs/ folder is not tracked by git).
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "student_performance_pipeline.pkl"
REFERENCE_DATA_PATH = PROJECT_ROOT / "data" / "student-por-clean.csv"

GRADE_MIN, GRADE_MAX = 0, 20
PASS_MARK = 10  # a final grade below 10 is a failing grade in this dataset


class InputError(ValueError):
    """The input rows cannot be scored; the message is safe to show to users."""

    def __init__(self, message, missing_columns=None):
        super().__init__(message)
        self.missing_columns = missing_columns or []


def model_path():
    """Model location: the MODEL_PATH environment variable, else the path 04_modeling.ipynb writes."""
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_pipeline(path=None):
    path = Path(path) if path else model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Run notebooks/04_modeling.ipynb to create it "
            "(it saves outputs/models/student_performance_pipeline.pkl), or set MODEL_PATH."
        )
    return joblib.load(path)


def check_pipeline(pipeline):
    """Score one real row at start-up so a broken model file fails with a clear message.

    A pipeline saved with a different scikit-learn version can load without error and then fail
    on the first prediction. Return None if it works, otherwise a message to show the user.
    """
    import sklearn

    try:
        row = pd.read_csv(REFERENCE_DATA_PATH).drop(columns=["G3"]).head(1)
        predict_grades(pipeline, row.to_dict(orient="records"))
    except Exception as error:  # noqa: BLE001 - any failure here means the model is unusable
        return (
            f"The model file loaded but cannot make predictions in this environment "
            f"(scikit-learn {sklearn.__version__}): {type(error).__name__}: {error}. "
            "It was probably saved with a different scikit-learn version. "
            "Run notebooks/04_modeling.ipynb in the cap3764 environment to create it again."
        )
    return None


def required_columns(pipeline):
    columns = getattr(pipeline, "feature_names_in_", None)
    if columns is None:
        raise ValueError(
            "The pipeline has no feature_names_in_. Fit it on a pandas DataFrame "
            "(not a NumPy array) so it records its input columns."
        )
    return [str(c) for c in columns]


def build_schema(pipeline, reference=None):
    """Describe each required input column so a form can be built for it."""
    if reference is None:
        reference = pd.read_csv(REFERENCE_DATA_PATH)
    schema = []
    for name in required_columns(pipeline):
        if name not in reference.columns:
            schema.append({"name": name, "type": "number", "integer": False,
                           "min": None, "max": None, "default": 0.0})
        elif pd.api.types.is_numeric_dtype(reference[name]):
            col = reference[name]
            is_int = bool((col.dropna() % 1 == 0).all())
            cast = int if is_int else float
            schema.append({"name": name, "type": "number", "integer": is_int,
                           "min": cast(col.min()), "max": cast(col.max()),
                           "default": cast(col.median())})
        else:
            col = reference[name].astype(str)
            schema.append({"name": name, "type": "category",
                           "options": sorted(col.unique().tolist()),
                           "default": col.mode().iloc[0]})
    return schema


def prepare_frame(rows, pipeline):
    """Keep only the columns the pipeline needs, in order, and check them."""
    frame = pd.DataFrame(rows)
    needed = required_columns(pipeline)
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise InputError("Missing required columns: " + ", ".join(missing), missing)
    frame = frame[needed].copy()
    blank = frame.isna().any(axis=1)
    if blank.any():
        bad = (blank[blank].index + 1).tolist()[:10]
        raise InputError(f"Missing values in rows (1-based): {bad}")
    return frame


def predict_grades(pipeline, rows):
    """Return one dict per input row with the clipped G3 prediction."""
    frame = prepare_frame(rows, pipeline)
    try:
        raw = np.asarray(pipeline.predict(frame), dtype=float)
    except ValueError as error:  # e.g. a category the model has never seen
        raise InputError(f"The model could not score these rows: {error}") from error
    grades = np.clip(raw, GRADE_MIN, GRADE_MAX).round(2)
    return [{"predicted_g3": float(g), "below_pass_mark": bool(g < PASS_MARK)}
            for g in grades]
