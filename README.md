# FraudShield — Credit Card Fraud Detection System

End-to-end machine learning pipeline for real-time credit card fraud detection, trained on 284,807 real transactions from a European bank dataset.

---

## Results

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.9766 |
| PR-AUC | 0.8097 |
| Fraud Capture Rate | 83.2% |
| Precision | 51.6% |
| F1 Score | 0.637 |

---

## Tech Stack

| Layer | Tool |
|-------|------|
| Data Processing | Pandas, NumPy |
| Class Imbalance | SMOTE |
| Model | XGBoost |
| Explainability | SHAP |
| Dashboard | Streamlit |

---

## Project Structure

fraud-detector/
├── data/                    # Dataset (download from Kaggle)
├── src/
│   ├── preprocess.py        # Data loading, cleaning, splitting
│   ├── features.py          # Feature engineering
│   ├── train.py             # SMOTE + XGBoost training
│   ├── evaluate.py          # Metrics and evaluation charts
│   ├── explain.py           # SHAP explainability
│   └── risk_engine.py       # Risk scoring and recommendations
├── app/
│   └── streamlit_app.py     # 6-page Streamlit dashboard
├── run_pipeline.py
├── requirements.txt
└── README.md

---

## Setup

1. Clone the repository
git clone https://github.com/Prisha-Binani/Fraud-Detector.git
cd Fraud-Detector

2. Create virtual environment
python -m venv venv
venv\Scripts\activate

3. Install dependencies
pip install -r requirements.txt

4. Download dataset
Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and place it in the data/ folder.

5. Run pipeline
python run_pipeline.py

6. Launch dashboard
streamlit run app/streamlit_app.py

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| Home | KPIs and dataset overview |
| Investigation Panel | Live fraud simulator with 6 scenario presets |
| Batch Analysis | Upload CSV, filter results, download report |
| Fraud Alerts | Manage flagged transactions |
| Model Performance | Confusion matrix, ROC curve, SHAP importance |
| Data Insights | EDA charts and feature breakdown |

---

## Key Decisions

SMOTE — Only 0.17% of transactions are fraud. SMOTE generates synthetic minority samples via feature-space interpolation to balance classes before training.

XGBoost — Gradient boosting builds trees sequentially, each correcting errors of the previous. More effective than Random Forest for detecting subtle fraud patterns in tabular data.

SHAP — Computes exact Shapley values for each prediction, showing which features pushed the fraud probability up or down. Used for per-transaction explainability in the dashboard.

Recall over Accuracy — A model predicting legitimate for every transaction achieves 99.83% accuracy but catches zero fraud. Recall measures actual fraud capture rate.

---

## Dataset

Kaggle Credit Card Fraud Detection
284,807 transactions, 492 fraud cases, 0.17% fraud rate.
Features V1-V28 are PCA-transformed for privacy.
Download: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud