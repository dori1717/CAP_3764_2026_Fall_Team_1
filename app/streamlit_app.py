"""Streamlit front end for the Student Performance G3 predictor.

Start the API first, then from the project root:
    streamlit run app/streamlit_app.py
"""

import io
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "sample_data" / "sample_students.csv"
KEY_FIELDS = ["G2", "G1", "failures", "absences", "studytime", "higher"]
PASS_MARK = 10

st.set_page_config(page_title="Student G3 Predictor", page_icon="🎓", layout="wide")

api_url = st.sidebar.text_input(
    "API address", os.environ.get("API_URL", "http://127.0.0.1:8000")
).rstrip("/")


def error_text(response):
    """Turn an API error response into a short readable message."""
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        return response.text
    return detail.get("message", str(detail)) if isinstance(detail, dict) else str(detail)


def fetch(url):
    response = requests.get(url, timeout=10)
    return response.status_code, response.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_schema(url):
    return fetch(f"{url}/schema")[1]["features"]


st.title("🎓 Student final-grade (G3) predictor")
st.caption(
    "Estimates a student's final Portuguese grade (0–20) after the second grading "
    "period. Intended to help staff prioritize students for academic support."
)

try:
    status, health = fetch(f"{api_url}/health")
except requests.RequestException:
    st.error(f"Cannot reach the API at {api_url}. Start it with: "
             "`uvicorn app.api:app --port 8000`")
    st.stop()
if status != 200:
    st.error(f"The API is running but has no model loaded: {health.get('detail')}")
    st.stop()
st.sidebar.success(f"API connected · {health['model_type']} · {health['n_features']} inputs")

single_tab, batch_tab = st.tabs(["One student", "Batch (CSV upload)"])

with single_tab:
    schema = fetch_schema(api_url)
    key = [f for f in schema if f["name"] in KEY_FIELDS]
    key.sort(key=lambda f: KEY_FIELDS.index(f["name"]))
    other = [f for f in schema if f["name"] not in KEY_FIELDS]
    if not key:
        key, other = other, []

    def widget(feature, column):
        name, label = feature["name"], feature["name"]
        if feature["type"] == "category":
            options = feature["options"]
            return column.selectbox(label, options, options.index(feature["default"]),
                                    key=f"f_{name}")
        if feature["min"] is None:
            return column.number_input(label, value=float(feature["default"]), key=f"f_{name}")
        if feature["integer"]:
            return column.number_input(label, feature["min"], feature["max"],
                                       feature["default"], step=1, key=f"f_{name}")
        return column.number_input(label, feature["min"], feature["max"],
                                   feature["default"], step=0.1, key=f"f_{name}")

    with st.form("student_form"):
        st.subheader("Student details")
        values = {}
        cols = st.columns(min(3, max(len(key), 1)))
        for i, feature in enumerate(key):
            values[feature["name"]] = widget(feature, cols[i % len(cols)])
        if other:
            with st.expander(f"More fields ({len(other)})"):
                cols = st.columns(3)
                for i, feature in enumerate(other):
                    values[feature["name"]] = widget(feature, cols[i % 3])
        submitted = st.form_submit_button("Predict final grade", type="primary")

    if submitted:
        payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items()}
        try:
            response = requests.post(f"{api_url}/predict", json={"features": payload}, timeout=15)
        except requests.RequestException as error:
            st.error(f"Request failed: {error}")
        else:
            if response.ok:
                result = response.json()
                left, right = st.columns([1, 2])
                left.metric("Predicted final grade (G3)", f"{result['predicted_g3']:.1f} / 20")
                if result["below_pass_mark"]:
                    right.warning(f"Below the pass mark of {PASS_MARK}: consider flagging "
                                  "this student for academic support.")
                else:
                    right.success(f"At or above the pass mark of {PASS_MARK}.")
            else:
                st.error(error_text(response))
    st.caption("G2 must be known to use this tool. The model learns from past grades, so it "
               "cannot foresee a sudden drop to 0 after G2.")

with batch_tab:
    st.subheader("Predict for many students")
    st.write("Upload a CSV with one student per row and the same columns as the training "
             "data (G3 is not needed). Extra columns are ignored.")
    if SAMPLE_CSV.exists():
        st.download_button("Download sample CSV", SAMPLE_CSV.read_bytes(),
                           file_name=SAMPLE_CSV.name, mime="text/csv")
    upload = st.file_uploader("Student CSV", type="csv")
    if upload is not None:
        raw = upload.getvalue()
        try:
            table = pd.read_csv(io.BytesIO(raw))
            if table.shape[1] == 1 and ";" in str(table.columns[0]):
                table = pd.read_csv(io.BytesIO(raw), sep=";")
        except Exception as error:
            st.error(f"Could not read that file as CSV: {error}")
            st.stop()
        st.write(f"{len(table)} students uploaded.")
        st.dataframe(table.head(5))
        if st.button("Predict all", type="primary"):
            try:
                response = requests.post(f"{api_url}/predict-batch", timeout=60,
                                         files={"file": (upload.name, raw, "text/csv")})
            except requests.RequestException as error:
                st.error(f"Request failed: {error}")
                st.stop()
            if not response.ok:
                st.error(error_text(response))
                st.stop()
            preds = pd.DataFrame(response.json()["predictions"])
            out = pd.DataFrame({"student": range(1, len(preds) + 1)})
            for col in ["school", "sex", "G1", "G2"]:
                if col in table.columns:
                    out[col] = table[col].values
            out["predicted_G3"] = preds["predicted_g3"].values
            out["below_pass_mark"] = preds["below_pass_mark"].values
            if "G3" in table.columns:
                out["actual_G3"] = table["G3"].values
            a, b, c = st.columns(3)
            a.metric("Students", len(out))
            b.metric("Below pass mark", int(out["below_pass_mark"].sum()))
            c.metric("Average predicted G3", f"{out['predicted_G3'].mean():.1f}")
            st.dataframe(out.sort_values("predicted_G3"), hide_index=True)
            st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(),
                               file_name="g3_predictions.csv", mime="text/csv")
