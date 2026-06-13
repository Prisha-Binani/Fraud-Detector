# src/evaluate.py
# Loads the trained model and test data, evaluates performance
# using metrics that actually matter for fraud detection.

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
import joblib

def load_artifacts():
    model = joblib.load("models/model.pkl")
    X_test, y_test = joblib.load("models/test_data.pkl")
    print(f"Test set loaded: {len(X_test)} rows | Fraud cases: {y_test.sum()}")
    return model, X_test, y_test

def evaluate_model(model, X_test, y_test):
    print("\n--- Model Evaluation ---")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\nConfusion Matrix:")
    print(f"  True Negatives  (correctly caught legitimate): {tn}")
    print(f"  False Positives (legitimate flagged as fraud): {fp}")
    print(f"  False Negatives (fraud missed by model):       {fn}")
    print(f"  True Positives  (fraud correctly caught):      {tp}")

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * (precision * recall) / (precision + recall)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    fraud_capture_rate = recall * 100

    print(f"\nCore Metrics:")
    print(f"  Precision:          {precision:.4f}")
    print(f"  Recall:             {recall:.4f}")
    print(f"  F1 Score:           {f1:.4f}")
    print(f"  ROC-AUC:            {roc_auc:.4f}")
    print(f"  PR-AUC:             {pr_auc:.4f}")
    print(f"  Fraud Capture Rate: {fraud_capture_rate:.1f}%")

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    naive_accuracy = tn / (tn + fp + fn + tp)
    print(f"\nWhy not accuracy?")
    print(f"  Our model accuracy:    {accuracy*100:.2f}%")
    print(f"  Always predict legitimate: {naive_accuracy*100:.2f}%")
    print(f"  A dumb model gets {naive_accuracy*100:.2f}% — accuracy is meaningless here.")

    return y_pred, y_prob

def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Legitimate', 'Fraud'],
        yticklabels=['Legitimate', 'Fraud']
    )
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png")
    print("\n✅ Confusion matrix saved to models/confusion_matrix.png")
    plt.show()

def plot_roc_curve(y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color='blue', label=f'ROC-AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--', label='Random guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/roc_curve.png")
    print("✅ ROC curve saved to models/roc_curve.png")
    plt.show()

def plot_precision_recall_curve(y_test, y_prob):
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, color='green', label=f'PR-AUC = {pr_auc:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/pr_curve.png")
    print("✅ PR curve saved to models/pr_curve.png")
    plt.show()

def run_evaluation():
    model, X_test, y_test = load_artifacts()
    y_pred, y_prob = evaluate_model(model, X_test, y_test)
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob)
    plot_precision_recall_curve(y_test, y_prob)
    print("\n🎉 Evaluation complete.")
    return y_pred, y_prob

if __name__ == "__main__":
    run_evaluation()