# src/explain.py
# Uses SHAP to explain WHY the model flagged a transaction as fraud.
# Turns black-box predictions into human-readable explanations.

import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import pandas as pd

def load_artifacts():
    model = joblib.load("models/model.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    X_test, y_test = joblib.load("models/test_data.pkl")
    print(f"Artifacts loaded. Test set: {len(X_test)} rows")
    return model, feature_names, X_test, y_test

def compute_shap_values(model, X_test):
    """Compute SHAP values for the test set"""
    print("\nComputing SHAP values... (takes 30-60 seconds)")

    # TreeExplainer is optimized for tree-based models like XGBoost
    # It computes exact SHAP values efficiently
    explainer = shap.TreeExplainer(model)

    # Use a sample of 500 rows to keep it fast
    # SHAP on all 56k rows would take too long
    X_sample = X_test.iloc[:500]
    shap_values = explainer.shap_values(X_sample)

    print("✅ SHAP values computed.")
    return explainer, shap_values, X_sample

def plot_global_importance(shap_values, X_sample):
    """
    Global explanation — which features matter most overall?
    Shows average impact of each feature across all predictions.
    """
    print("\nGenerating global feature importance plot...")

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False
    )
    plt.title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig("models/shap_global.png")
    print("✅ Global SHAP plot saved to models/shap_global.png")
    plt.show()

def plot_shap_summary(shap_values, X_sample):
    """
    SHAP dot plot — shows direction of each feature's impact.
    Red = high feature value, Blue = low feature value.
    Right side = pushes toward fraud, Left = pushes toward legitimate.
    """
    print("\nGenerating SHAP summary dot plot...")

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )
    plt.title("SHAP Summary Plot")
    plt.tight_layout()
    plt.savefig("models/shap_summary.png")
    print("✅ SHAP summary plot saved to models/shap_summary.png")
    plt.show()

def explain_single_prediction(model, explainer, X_test, y_test, index=None):
    """
    Local explanation — why was THIS specific transaction flagged?
    Finds a fraud case and explains it in detail.
    """

    # Find a fraud case in the test set to explain
    if index is None:
        fraud_indices = y_test[y_test == 1].index
        index = fraud_indices[0]
        position = X_test.index.get_loc(index)
    else:
        position = index

    transaction = X_test.iloc[[position]]
    fraud_prob = model.predict_proba(transaction)[0][1]

    print(f"\n--- Single Transaction Explanation ---")
    print(f"Transaction index: {index}")
    print(f"Fraud probability: {fraud_prob*100:.1f}%")
    print(f"Actual label: {'FRAUD' if y_test.iloc[position] == 1 else 'LEGITIMATE'}")

    # Compute SHAP values for this one transaction
    shap_values_single = explainer.shap_values(transaction)

    # Get top contributing features
    feature_names = list(X_test.columns)
    shap_vals = shap_values_single[0]
    feature_impacts = list(zip(feature_names, shap_vals))
    feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)

    print(f"\nTop reasons this transaction was flagged:")
    for feature, impact in feature_impacts[:5]:
        direction = "↑ toward fraud" if impact > 0 else "↓ toward legitimate"
        print(f"  {feature:20s}: {impact:+.4f}  {direction}")

    # Generate text explanation like a real fraud system would
    top_fraud_features = [f for f, v in feature_impacts[:3] if v > 0]
    explanation = generate_text_explanation(fraud_prob, top_fraud_features)
    print(f"\nSystem Explanation:")
    print(f"  {explanation}")

    # Waterfall plot for this transaction
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values_single[0],
            base_values=explainer.expected_value,
            data=transaction.iloc[0],
            feature_names=feature_names
        ),
        show=False
    )
    plt.title("Why was this transaction flagged?")
    plt.tight_layout()
    plt.savefig("models/shap_single.png")
    print("\n✅ Single prediction SHAP plot saved to models/shap_single.png")
    plt.show()

    return explanation

def generate_text_explanation(fraud_prob, top_features):
    """
    Generates a human-readable explanation string.
    This is what gets shown in the Streamlit app.
    """
    if fraud_prob >= 0.86:
        risk_level = "Critical fraud risk detected"
    elif fraud_prob >= 0.61:
        risk_level = "High fraud risk detected"
    elif fraud_prob >= 0.31:
        risk_level = "Moderate fraud risk detected"
    else:
        risk_level = "Low fraud risk"

    if top_features:
        features_text = ", ".join(top_features[:3])
        return f"{risk_level}. Key indicators: {features_text}."
    return f"{risk_level}."

def run_explanation():
    model, feature_names, X_test, y_test = load_artifacts()
    explainer, shap_values, X_sample = compute_shap_values(model, X_test)
    plot_global_importance(shap_values, X_sample)
    plot_shap_summary(shap_values, X_sample)
    explain_single_prediction(model, explainer, X_test, y_test)
    print("\n🎉 Explanation pipeline complete.")

if __name__ == "__main__":
    run_explanation()