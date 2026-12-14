#!/usr/bin/env bash
# One-shot: install, generate data, train, launch app
set -e
pip install -r requirements.txt
python src/generate_demo_data.py
python src/federated_train.py
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.enableCORS false --server.enableXsrfProtection false
