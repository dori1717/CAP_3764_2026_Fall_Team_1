"""Create a PLACEHOLDER pipeline for rehearsing the demo before the final model exists.

    python scripts/make_demo_pipeline.py

Writes models/demo_pipeline.joblib. It is NOT the team's final model: it is a plain
Linear Regression on the numeric columns plus a few one-hot encoded categoricals,
trained on the same 80/20 split (seed 42) as the notebooks. Use it with:

    MODEL_PATH=models/demo_pipeline.joblib uvicorn app.api:app --port 8000
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

CATEGORICAL = ["school", "sex", "higher", "internet", "schoolsup"]

data = pd.read_csv(root / "data" / "student-por-clean.csv")
numeric = data.select_dtypes("number").drop(columns=["G3"]).columns.tolist()
features = data[numeric + CATEGORICAL]
X_train, X_test, y_train, y_test = train_test_split(
    features, data["G3"], test_size=0.2, random_state=42
)

pipeline = Pipeline([
    ("prep", ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )),
    ("model", LinearRegression()),
]).fit(X_train, y_train)

out = root / "models" / "demo_pipeline.joblib"
out.parent.mkdir(exist_ok=True)
joblib.dump(pipeline, out)
print(f"Saved {out}  (test R^2 = {pipeline.score(X_test, y_test):.3f})")
