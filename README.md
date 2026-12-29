# BioPulse Dual-Risk Surveillance

## Project Summary
**BioPulse Dual-Risk** is an interactive public health surveillance dashboard built with Streamlit to monitor and visualize dual-disease risk across Tamil Nadu. It combines daily surveillance data, weather ingestion, and machine learning (XGBoost) to track **dengue**, **diarrhea**, and **combined dual-risk probabilities** in one accessible web interface.

- **Live App:** https://biopulse-dual-risk-my7gaage3hcfxtgsmfbtg9.streamlit.app
- **Repository:** https://github.com/shalinisaravanan0305-2005/biopulse-dual-risk

## Key Features
- **Interactive City/District & Date Filtering:** Dynamically explore surveillance records and risk metrics by location and timeframe.
- **Risk Trend Visualizations:** View temporal trends for dengue, diarrhea, and combined dual-risk probabilities.
- **Clean Data Tables:** Displays formatted surveillance dataframes with readable date columns (`YYYY-MM-DD`) and responsive layouts.
- **XGBoost Model Integration:** Automatically loads trained XGBoost models and surfaces model status and validation metrics (`metrics.json`).
- **Modular Data Pipeline:** Includes dedicated scripts for generating surveillance data and ingesting weather inputs.

## Tech Stack
- **Language:** Python 3.11+
- **Frontend / Dashboard:** Streamlit
- **Machine Learning:** XGBoost
- **Data Handling:** Pandas

## Repository Structure
```text
biopulse-dual-risk/
├── __init__.py          # Package initialization
├── app.py               # Main Streamlit dashboard application
├── config.py            # Project configuration settings
├── generate_data.py     # Script to generate surveillance data
├── ingest_weather.py    # Script to ingest weather data
├── metrics.json         # Saved model evaluation metrics
└── requirements.txt     # Python dependencies
