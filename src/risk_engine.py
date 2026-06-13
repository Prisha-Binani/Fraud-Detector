# src/risk_engine.py
# Converts raw fraud probability into a human-readable risk score,
# category, and recommended action for investigators.

import joblib
import numpy as np

# Risk thresholds — tunable based on business risk appetite
THRESHOLDS = {
    "low":      (0,  30),
    "medium":   (31, 60),
    "high":     (61, 85),
    "critical": (86, 100)
}

ACTIONS = {
    "low":      "✅ Approve Transaction",
    "medium":   "⚠️  Flag for Review",
    "high":     "🔶 Request Additional Verification",
    "critical": "🚨 Block Transaction Immediately"
}

COLORS = {
    "low":      "green",
    "medium":   "orange",
    "high":     "red",
    "critical": "darkred"
}

def probability_to_score(probability):
    """Convert fraud probability (0-1) to risk score (0-100)"""
    return round(probability * 100, 1)

def score_to_category(score):
    """Map risk score to category"""
    if score <= 30:
        return "low"
    elif score <= 60:
        return "medium"
    elif score <= 85:
        return "high"
    else:
        return "critical"

def get_recommendation(category):
    """Return recommended action for a given risk category"""
    return ACTIONS[category]

def get_color(category):
    """Return display color for a given risk category"""
    return COLORS[category]

def generate_risk_report(probability, feature_values=None):
    """
    Takes a fraud probability and returns a complete risk report.
    This is what gets displayed in the Streamlit app.
    """
    score = probability_to_score(probability)
    category = score_to_category(score)
    action = get_recommendation(category)
    color = get_color(category)

    report = {
        "fraud_probability": round(probability * 100, 1),
        "risk_score":        score,
        "risk_category":     category.upper(),
        "recommended_action": action,
        "color":             color
    }

    return report

def print_risk_report(report):
    """Print a formatted risk report to terminal"""
    print("\n" + "="*40)
    print("       FRAUD RISK REPORT")
    print("="*40)
    print(f"  Fraud Probability: {report['fraud_probability']}%")
    print(f"  Risk Score:        {report['risk_score']} / 100")
    print(f"  Risk Category:     {report['risk_category']}")
    print(f"  Action:            {report['recommended_action']}")
    print("="*40)

def run_risk_engine():
    """Demo the risk engine with sample probabilities"""

    print("Risk Engine Demo\n")

    sample_probabilities = [0.05, 0.45, 0.72, 0.95]

    for prob in sample_probabilities:
        report = generate_risk_report(prob)
        print_risk_report(report)

if __name__ == "__main__":
    run_risk_engine()