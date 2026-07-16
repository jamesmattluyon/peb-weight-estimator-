# ASI Quick Quote — PEB Steel Weight Estimator

A machine learning web app that predicts steel weight per m² for Pre-Engineered Buildings (PEB), used for quick project quotes.

## What it does

- Input building parameters (span, height, wind speed, bay spacing, etc.)
- Returns estimated steel weight per m² using two ML models
- Shows the 3 most similar historical projects for reference

## How to run locally

1. Make sure Python is installed
2. Double-click `run.bat`
3. Browser opens at `http://localhost:8501`

## Built with

- [Streamlit](https://streamlit.io) — web app framework
- scikit-learn — Random Forest + Huber Regression models
- pandas / numpy — data processing
- gspread — Google Sheets integration (optional)

## Data source

Loads from local Excel file (`data/`) by default.
Automatically switches to Google Sheets if credentials are configured.
