# Student Performance

CAP 3764 Fall 2026 · Team 1

We estimate a student's final Portuguese course grade (G3) after the second grading period (G2). The intended use is to help school staff prioritize students for academic support.

## Data

We use the Portuguese-language course data from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance). The cleaned dataset contains 649 student records and 33 columns, including G3, which ranges from 0 to 20. The variables cover prior grades, school and study factors, and demographic and social information. The raw semicolon-delimited CSV and the cleaned CSV are tracked in `data/`. The cleaning notebook checks dimensions, data types, missing values, and duplicate rows, then trims column names and drops any duplicates.

## Reproduce the notebook results

From a terminal with Conda installed:

```bash
git clone https://github.com/dori1717/CAP_3764_2026_Fall_Team_1.git
cd CAP_3764_2026_Fall_Team_1
conda env create -f student_performance_environment.yml
conda activate cap3764
jupyter lab
```

If the environment already exists, use `conda env update -n cap3764 -f student_performance_environment.yml --prune` before activating it. In JupyterLab, open the notebooks directly from `notebooks/`, select the Python kernel from the activated environment, and run all cells in the following order.

| Notebook | Purpose |
|---|---|
| `01_data_collection_cleaning.ipynb` | Load the raw CSV and regenerate `data/student-por-clean.csv`. |
| `02_numerical_eda.ipynb` | Explore distributions, relationships with G3, and numerical visualizations. |
| `03_categorical_eda.ipynb` | Summarize categorical variables and compare final grades across groups. |
| `04_modeling.ipynb` | Compare baselines and regression models, tune three estimators using five-fold cross-validation, and export the selected pipeline. |
| `05_error_analysis.ipynb` | Inspect Linear Regression predictions and subgroup errors and produce an annotated actual vs. predicted plot. |

Shared Python code is in `my_modules/`. The numerical Linear Regression comparison and error analysis use the same features, 80/20 split (seed 42), and shared implementation. The tuned pipeline uses all 32 input features. Generated plots are written to `outputs/visualizations/`. Run the notebooks in order to regenerate them.

## Run the deployment demo

Create or update the Conda environment using the setup instructions above. Open `notebooks/04_modeling.ipynb` in JupyterLab using the Python kernel from the activated `cap3764` environment and choose **Run All**. The notebook creates `outputs/models/student_performance_pipeline.pkl` locally. Run this step before the first launch on a fresh checkout.

From the repository root:

```bash
conda activate cap3764
bash scripts/run_demo.sh
```

Open Streamlit at http://localhost:8501 and check that the sidebar says **API connected**. FastAPI's interactive docs are at http://localhost:8000/docs. Press Ctrl+C in the terminal to stop the demo.

1. In **One student**, enter student details and click **Predict final grade**. Change G2 from 14 to 8 to show how the prediction responds.
2. In **Batch (CSV upload)**, upload `sample_data/sample_students.csv` and click **Predict all**. The sample contains 12 students. Use **Download predictions (CSV)** to export the results.

See the [deployment guide](app/README.md) for separate startup commands, API tests, and troubleshooting.

## Evaluation and limitations

On the 130-record test split, the G2 baseline achieved MAE 0.677 and RMSE 1.170. Gradient Boosting had the lowest five-fold CV RMSE among the tuned models (1.255) and was exported for the demo. Its test MAE was 0.713 and its test RMSE was 1.242.

This test split was also examined in the second submission. The second-submission error analysis reports MAE for the entire test split and separately for students with positive G3 grades. The positive-grade MAE applies to that subgroup. G2 must be available at inference time, and results from these two schools may differ at other schools.

## Team

Dariya Damirbekova, Aiana Albert, Mehruza Nosirova, and Bakai Assylbekov
