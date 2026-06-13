# src/features.py
# Derives fraud-relevant features from raw transaction data.

import pandas as pd
import numpy as np

def create_features(df):
    df = df.copy()

    # Transaction hour derived from elapsed seconds
    # Fraud rates vary significantly by time of day
    df['Hour'] = (df['Time'] / 3600).astype(int) % 24

    # Night flag: transactions between 11PM–5AM carry higher fraud risk
    df['Is_Night'] = ((df['Hour'] >= 23) | (df['Hour'] <= 5)).astype(int)

    # Amount bucketed into risk tiers: tiny / small / medium / large
    df['Amount_Bin'] = pd.cut(
        df['Amount'],
        bins=[-1, 10, 100, 1000, float('inf')],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # Standardized deviation from mean amount
    # High deviation indicates unusual spending behavior
    df['Amount_Deviation'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()

    # Transactions above $1000 flagged as high value
    df['Is_High_Value'] = (df['Amount'] > 1000).astype(int)

    # Round amounts are atypical in genuine purchases
    # Common in card-testing fraud patterns
    df['Is_Round_Amount'] = (df['Amount'] % 10 == 0).astype(int)

    print(f"Features created. Dataset shape: {df.shape}")
    return df

def run_feature_engineering():
    df = pd.read_csv("data/creditcard.csv")
    df = df.drop_duplicates()
    df = create_features(df)
    print("✅ Feature engineering complete.")
    return df

if __name__ == "__main__":
    run_feature_engineering()