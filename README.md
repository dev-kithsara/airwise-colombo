# 🌬️ AirWise Colombo

**24–72 Hour PM2.5 Air Quality Forecasting & Actionable Health Advice for Colombo, Sri Lanka**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost%20%7C%20LightGBM-orange)](https://scikit-learn.org/)
[![Data](https://img.shields.io/badge/Data-Open--Meteo%20%26%20CAMS-green)](https://open-meteo.com/)

---

## 📌 Overview

Air pollution in Colombo fluctuates significantly across monsoon transitions, dry spells, and urban traffic cycles. While live air quality readings tell residents what the air is like _right now_, **asthma patients, schools, and outdoor workers rarely know what tomorrow's air quality will look like**, making it difficult to plan ahead.

**AirWise Colombo** is an end-to-end Applied Machine Learning web application that forecasts **PM2.5 concentrations for the next 24, 48, and 72 hours** (`Day +1`, `Day +2`, `Day +3`), classifies each day into clear health risk levels (**Good**, **Moderate**, or **Unhealthy**), and translates raw µg/m³ values into **plain-language, persona-specific health guidance**.

---

## 🎯 What Users Get from AirWise

Rather than displaying complex environmental metrics alone, AirWise is built as a practical decision-support tool:

- **🟢🟡🔴 Live & 3-Day Risk Forecast:** Instant overview of today's live PM2.5 level alongside predicted 24h, 48h, and 72h PM2.5 values with color-coded health badges (**Good**, **Moderate**, **Unhealthy**).
- **📈 Interactive Forecast Chart:** Plotly visualizations featuring shaded US EPA / WHO health threshold bands and model uncertainty ranges.
- **👤 Persona-Based Health Advice:** Tailored, plain-language action plans based on who you are:
  - **Asthma & Sensitive Patients:** Early warnings to carry inhalers, wear masks, or avoid peak outdoor exposure.
  - **Schools & Sports Teachers:** Advance notice to reschedule outdoor PT and sports practices indoors.
  - **Outdoor Workers:** Practical guidance on hydration, rest breaks, and N95 mask usage during high-risk days.
- **🌐 Bilingual Support (English & Sinhala):** Plain-language health recommendations accessible in both English and Sinhala.
- **🔍 "Why This Forecast?" Explanations:** Human-readable summaries of the top weather and pollution drivers behind each prediction (e.g., _low rainfall, dry spells, or Northeast monsoon wind shifts_).
- **📊 Historical Explorer & Model Benchmarks:** Backtest view comparing past actual vs. predicted PM2.5 levels, plus an interactive benchmark tab showing model evaluation metrics and SHAP explainability plots.

---

## 🏗️ System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     Open-Meteo APIs (Colombo: 6.9271°N, 79.8612°E)      │
│   • Historical & Live Air Quality API (CAMS Global: PM2.5, PM10, AOD)   │
│   • Historical Archive (ERA5) & Live Weather Forecast API               │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    Data Ingestion & Feature Pipeline                    │
│   • src/fetch_data.py  → Chunked historical & live API fetching         │
│   • src/features.py    → Lag, shifted rolling stats, cyclical & weather │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                 Machine Learning & Explainability Layer                 │
│   • Multi-Horizon Regression (24h, 48h, 72h PM2.5)                      │
│   • Multi-Class Classification (Good / Moderate / Unhealthy)            │
│   • Chronological Split, TimeSeriesSplit CV, Class Imbalance Tuning     │
│   • SHAP Explainability & Error Analysis (.joblib serialized models)    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     Product Layer (Streamlit Web App)                   │
│   • Live Forecast & Plotly Charts   • Multilingual Persona Advice       │
│   • Historical Backtest Explorer    • ML Benchmarks & SHAP Dashboard    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Machine Learning Concepts & Methodology

AirWise Colombo is designed around rigorous time-series ML practices to prevent data leakage and maximize safety-critical performance:

### 1. Supervised Learning Framing

- **Multi-Horizon Regression:** Separate direct-horizon models predicting continuous PM2.5 concentrations (µg/m³) for **+24h, +48h, and +72h**.
- **Multi-Class Classification:** Categorizing each forecasted day into **Good**, **Moderate**, or **Unhealthy** based on US EPA / WHO 24-hour PM2.5 standards.
- **Direct vs. Thresholded Comparison:** Benchmarking direct classifiers against thresholded regression outputs to identify the most reliable risk-alerting approach.

### 2. Time-Series Feature Engineering & Leakage Prevention

- **Lag Features:** Past PM2.5, PM10, and Aerosol Optical Depth (AOD) values (`t-1`, `t-2`, `t-3`, `t-7`).
- **Rolling Window Statistics:** 3-day, 7-day, and 14-day rolling mean, max, and standard deviation — strictly shifted to prevent future target leakage.
- **Meteorological Features:** Precipitation totals, consecutive dry-spell days, wind speed, boundary layer height, and cyclical wind direction encoding ($\sin\theta, \cos\theta$) to capture Sri Lanka's Northeast/Southwest monsoon effects.
- **Cyclical Calendar Encoding:** Day-of-week (weekday traffic vs. weekend patterns) and $\sin/\cos$ month encoding for annual seasonality.

### 3. Validation Strategy & Baselines

- **Chronological Train / Validation / Test Split:** Strict time-ordered splitting (no random shuffling) so models are evaluated purely on unseen recent periods.
- **TimeSeriesSplit Cross-Validation:** Preserving temporal order during hyperparameter tuning.
- **Strong Benchmarks:** Every ML model is evaluated against a **Persistence Baseline** ($\hat{y}_{t+h} = y_t$) and a **Seasonal / Rolling Average Baseline**.

### 4. Model Families Evaluated

| Task                             | Algorithms                                                                                                                          | Primary Metrics                                                    |
| :------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------- |
| **Regression** (24h / 48h / 72h) | Linear / Ridge Regression, KNN (with StandardScaler), Decision Tree, Random Forest, Gradient Boosting (XGBoost / LightGBM / HistGB) | MAE, RMSE, $R^2$                                                   |
| **Classification** (Risk Levels) | Logistic Regression, Gaussian Naive Bayes, KNN, Decision Tree, Random Forest, Gradient Boosting                                     | **Unhealthy Recall**, **Unhealthy F1**, Macro F1, Confusion Matrix |

### 5. Class Imbalance, Explainability & Error Analysis

- **Cost-Sensitive Learning:** Missing an _Unhealthy_ day (False Negative) poses health risks for vulnerable users. We apply `class_weight="balanced"` and **decision threshold tuning** to prioritize **Unhealthy Recall** without excessive false alarms.
- **Explainable AI (SHAP):** Tree-based SHAP values identify global and per-prediction feature drivers, powering the app's _"Why this forecast?"_ feature.
- **Error Analysis:** Inspecting model residuals during sudden rain washouts and dry-season haze spikes.

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Data Collection & Processing:** `requests`, `pandas`, `numpy`, `pyarrow`
- **Machine Learning & XAI:** `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `joblib`
- **Visualization & EDA:** `plotly`, `matplotlib`, `seaborn`, Jupyter Notebooks
- **Web Application & Deployment:** `streamlit`, Streamlit Community Cloud
- **Data Sources:** [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (CAMS Global) & [Open-Meteo Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 / Forecast)

---

## 📂 Repository Structure

```text
airwise-colombo/
├── data/
│   ├── raw/                  # Raw hourly AQ & Weather datasets from Open-Meteo
│   └── processed/            # Cleaned, feature-engineered datasets
├── notebooks/
│   ├── 01_eda.ipynb          # Missing values, seasonal monsoon patterns & class balance
│   ├── 02_baselines_and_ml.ipynb
│   └── 03_error_analysis_shap.ipynb
├── src/
│   ├── fetch_data.py         # Historical & live Open-Meteo API fetcher
│   ├── features.py           # Leakage-free lag, rolling, weather & cyclical features
│   ├── train.py              # Model training & TimeSeriesSplit CV pipeline
│   ├── evaluate.py           # Benchmark evaluation (MAE, RMSE, R², Unhealthy Recall/F1)
│   └── advice_engine.py      # Multilingual, persona-based health advice generator
├── models/                   # Saved best-performing models (.joblib)
├── reports/figures/          # Saved EDA, evaluation & SHAP plots
├── app.py                    # Streamlit web application
├── setup_project.py          # Automated project scaffolding script
└── requirements.txt          # Python dependencies
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone [https://github.com/dev-kithsara/airwise-colombo.git](https://github.com/dev-kithsara/airwise-colombo.git)
cd airwise-colombo
```

### 2. Set Up Virtual Environment & Dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Initialize Folders & Fetch Historical Data

```bash
python setup_project.py
python src/fetch_data.py
```

### 4. Run the Streamlit App _(once `app.py` is built)_

```bash
streamlit run app.py
```

---

## ⚠️ Data Attribution & Limitations

- **Data Attribution:** Air quality and meteorological data are sourced from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) using Copernicus Atmosphere Monitoring Service (CAMS) and ERA5 reanalysis datasets.
- **Known Limitations:** Because street-level ground monitoring networks in Colombo are limited, Open-Meteo provides satellite/model-based reanalysis estimates rather than hyper-local roadside sensor readings. Future iterations can calibrate predictions against ground-truth monitors (e.g., US Embassy Colombo / Central Environmental Authority stations).
