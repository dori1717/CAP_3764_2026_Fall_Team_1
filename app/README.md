# Live demo: FastAPI + Streamlit

A small service that predicts a student's final grade (G3) with the team's saved model.

- `app/api.py` — FastAPI service (`/predict`, `/predict-batch`, `/health`, `/schema`, docs at `/docs`)
- `app/streamlit_app.py` — Streamlit page for the live demo; it talks to the API
- `my_modules/deployment_module.py` — shared loading, validation and prediction code
- `sample_data/sample_students.csv` — 12 held-out students (no G3 column) for the batch demo
- `tests/test_deployment.py` — API tests

## Launch (two terminals, from the project root)

```bash
conda activate cap3764

# Terminal 1: the API
uvicorn app.api:app --port 8000

# Terminal 2: the web page (opens http://localhost:8501)
streamlit run app/streamlit_app.py
```

Or both at once: `bash scripts/run_demo.sh` (Ctrl-C stops both).

The API loads the tuned pipeline that `notebooks/04_modeling.ipynb` saves to
`outputs/models/student_performance_pipeline.pkl`. That folder is not tracked by git, so **run
`04_modeling.ipynb` once (Run All) on your own computer before the first launch**, or get the file from Aiana.
To use another file, set `MODEL_PATH`, for example
`MODEL_PATH=models/demo_pipeline.joblib uvicorn app.api:app --port 8000`.

### Rehearsing without the real model

```bash
python scripts/make_demo_pipeline.py          # writes models/demo_pipeline.joblib (placeholder, not the final model)
MODEL_PATH=models/demo_pipeline.joblib bash scripts/run_demo.sh
```

## What the model file must look like

The demo works with any scikit-learn `Pipeline` that was **fit on a pandas DataFrame of raw columns**,
with all preprocessing (encoding, scaling, imputing) inside the pipeline. The API reads the required
columns from `pipeline.feature_names_in_`, so nothing else needs to change. The team's pipeline
(tuned Gradient Boosting on all 32 features) already has this form.

Use a file created with the same scikit-learn version as `student_performance_environment.yml` (1.8);
a pickle made with another version may not load. Running `04_modeling.ipynb` in the `cap3764`
environment guarantees this.

## Demo flow (about 3 minutes)

1. Open the Streamlit page; the sidebar should say "API connected".
2. **One student:** change G2 (for example 14 → 8) and press *Predict final grade*. Show the predicted G3 and the pass-mark message.
3. **Batch:** open the *Batch* tab, upload `sample_data/sample_students.csv`, press *Predict all*. Point out the 3 students below the pass mark and download the predictions CSV.
4. Optional: open `http://localhost:8000/docs` to show the API.

Predictions are clipped to 0–20. "Below pass mark" means predicted G3 < 10.

## Tests

```bash
python -m pytest tests -q
```

## Troubleshooting

| Message | Fix |
|---|---|
| "Cannot reach the API" | Start Terminal 1 first; check the API address in the sidebar. |
| "Model file not found" | Run `notebooks/04_modeling.ipynb` (Run All) to create `outputs/models/student_performance_pipeline.pkl`, or set `MODEL_PATH`. |
| "Missing required columns: ..." | The CSV needs the columns listed; use the sample CSV as a template. |
| Port already in use | Close the old terminal, or use `--port 8001` and change the API address in the sidebar. |
