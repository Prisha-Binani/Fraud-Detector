# src/train.py
# Applies SMOTE to handle class imbalance, trains XGBoost, saves artifacts.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import os

def prepare_data():
    df = pd.read_csv("data/creditcard.csv")
    df = df.drop_duplicates()

    # Feature engineering
    df['Hour'] = (df['Time'] / 3600).astype(int) % 24
    df['Is_Night'] = ((df['Hour'] >= 23) | (df['Hour'] <= 5)).astype(int)
    df['Amount_Bin'] = pd.cut(
        df['Amount'],
        bins=[-1, 10, 100, 1000, float('inf')],
        labels=[0, 1, 2, 3]
    ).astype(int)
    df['Amount_Deviation'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()
    df['Is_High_Value'] = (df['Amount'] > 1000).astype(int)
    df['Is_Round_Amount'] = (df['Amount'] % 10 == 0).astype(int)

    # Standardize Amount and Time
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df['Time'] = scaler.fit_transform(df[['Time']])

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Fraud in train: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    return X_train, X_test, y_train, y_test

def apply_smote(X_train, y_train):
    print("\n--- Applying SMOTE ---")
    print(f"Before — Legitimate: {(y_train==0).sum()} | Fraud: {(y_train==1).sum()}")

    # SMOTE synthesizes new minority samples via feature-space interpolation
    # More robust than random oversampling which simply duplicates rows
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    print(f"After  — Legitimate: {(y_res==0).sum()} | Fraud: {(y_res==1).sum()}")
    return X_res, y_res

def train_model(X_res, y_res):
    print("\n--- Training XGBoost ---")

    # XGBoost uses gradient boosting — each tree corrects residual errors
    # of the previous, making it effective at detecting subtle fraud patterns
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )

    model.fit(X_res, y_res)
    print("✅ Model trained.")
    return model

def save_artifacts(model, X_train):
    joblib.dump(model, "models/model.pkl")
    joblib.dump(list(X_train.columns), "models/feature_names.pkl")
    print("✅ Model saved to models/model.pkl")
    print("✅ Feature names saved to models/feature_names.pkl")

def run_training():
    X_train, X_test, y_train, y_test = prepare_data()
    X_res, y_res = apply_smote(X_train, y_train)
    model = train_model(X_res, y_res)
    save_artifacts(model, X_train)

    joblib.dump((X_test, y_test), "models/test_data.pkl")
    print("✅ Test data saved.")
    print("\n🎉 Training pipeline complete.")
    return model, X_test, y_test

if __name__ == "__main__":
    run_training()