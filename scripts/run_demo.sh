#!/usr/bin/env bash
# Start the API and the Streamlit app together. Stop both with Ctrl-C.
#   bash scripts/run_demo.sh                                   # uses outputs/models/student_performance_pipeline.pkl
#   MODEL_PATH=models/demo_pipeline.joblib bash scripts/run_demo.sh   # rehearsal model
set -e
cd "$(dirname "$0")/.."
uvicorn app.api:app --port 8000 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT
sleep 2
streamlit run app/streamlit_app.py
