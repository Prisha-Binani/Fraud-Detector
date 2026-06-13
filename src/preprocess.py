# src/preprocess.py
# Loads, validates, cleans, and splits the creditcard dataset.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_data():
    df = pd.read_csv("data/creditcard.csv")
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def explore_data(df):
    print("\n--- Data Validation ---")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    
    fraud = df['Class'].value_counts()
    print(f"Class distribution — Legitimate: {fraud[0]} | Fraud: {fraud[1]} ({fraud[1]/len(df)*100:.2f}%)")

def clean_data(df):
    before = len(df)
    df = df.drop_duplicates()
    print(f"\nRemoved {before - len(df)} duplicates. Remaining rows: {len(df)}")
    return df

def preprocess_data(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Standardize Amount and Time — V1-V28 are already PCA-scaled
    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])
    X['Time'] = scaler.fit_transform(X[['Time']])

    # Stratified split preserves the 0.17% fraud ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Fraud in train: {y_train.sum()} | Fraud in test: {y_test.sum()}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to models/scaler.pkl")

    return X_train, X_test, y_train, y_test

def run_preprocessing():
    df = load_data()
    explore_data(df)
    df = clean_data(df)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print("\n✅ Preprocessing complete.")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    run_preprocessing()