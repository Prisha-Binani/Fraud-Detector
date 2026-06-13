# app/streamlit_app.py

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
import sys
import os
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    confusion_matrix
)

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from risk_engine import generate_risk_report

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------------------------
# Load artifacts
# -----------------------------------------------
@st.cache_resource
def load_model():
    model          = joblib.load("models/model.pkl")
    scaler         = joblib.load("models/scaler.pkl")
    feature_names  = joblib.load("models/feature_names.pkl")
    X_test, y_test = joblib.load("models/test_data.pkl")
    return model, scaler, feature_names, X_test, y_test

@st.cache_data
def load_data():
    df = pd.read_csv("data/creditcard.csv").drop_duplicates()
    df['Hour']             = (df['Time'] / 3600).astype(int) % 24
    df['Is_Night']         = ((df['Hour'] >= 23) | (df['Hour'] <= 5)).astype(int)
    df['Amount_Bin']       = pd.cut(
        df['Amount'], bins=[-1, 10, 100, 1000, float('inf')],
        labels=[0, 1, 2, 3]
    ).astype(int)
    df['Amount_Deviation'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()
    df['Is_High_Value']    = (df['Amount'] > 1000).astype(int)
    df['Is_Round_Amount']  = (df['Amount'] % 10 == 0).astype(int)
    return df

@st.cache_data
def load_raw():
    return pd.read_csv("data/creditcard.csv").drop_duplicates().reset_index(drop=True)

@st.cache_data
def compute_metrics():
    model, _, _, X_test, y_test = load_model()
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "roc_auc":       round(roc_auc_score(y_test, y_prob), 4),
        "pr_auc":        round(average_precision_score(y_test, y_prob), 4),
        "recall":        round(recall_score(y_test, y_pred), 4),
        "precision":     round(precision_score(y_test, y_pred), 4),
        "f1":            round(f1_score(y_test, y_pred), 4),
        "fraud_capture": round(recall_score(y_test, y_pred) * 100, 1),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }

@st.cache_data
def build_investigation_queue():
    model, _, feature_names, X_test, y_test = load_model()
    raw      = load_raw()
    common   = raw.index.intersection(X_test.index).tolist()
    X_common = X_test.loc[common][feature_names]
    y_common = y_test.loc[common]
    probs    = model.predict_proba(X_common)[:, 1]
    amounts  = raw.loc[common, 'Amount'].values
    hours    = (raw.loc[common, 'Time'].values / 3600).astype(int) % 24
    actuals  = y_common.values

    queue_df = pd.DataFrame({
        'idx':       common,
        'amount':    amounts,
        'hour':      hours,
        'fraud_prob':(probs * 100).round(1),
        'actual':    actuals
    })
    reports            = [generate_risk_report(p/100) for p in queue_df['fraud_prob']]
    queue_df['risk']   = [r['risk_category'] for r in reports]
    queue_df['action'] = [r['recommended_action'] for r in reports]

    suspicious = queue_df.nlargest(10, 'fraud_prob').reset_index(drop=True)
    borderline = queue_df.iloc[
        (queue_df['fraud_prob'] - 50).abs().argsort()[:10]
    ].reset_index(drop=True)
    high_value = queue_df[
        queue_df['amount'] > 500
    ].nlargest(10, 'fraud_prob').reset_index(drop=True)
    return suspicious, borderline, high_value

@st.cache_data
def get_cluster_profiles():
    model, _, feature_names, X_test, y_test = load_model()
    probs           = model.predict_proba(X_test[feature_names])[:, 1]
    legit_mask      = probs < 0.10
    suspicious_mask = (probs >= 0.40) & (probs <= 0.70)
    fraud_mask      = y_test.values == 1
    high_fraud_mask = probs > 0.90

    base_legit  = X_test[feature_names][legit_mask].mean()
    base_fraud  = X_test[feature_names][fraud_mask].mean()
    base_suspic = (X_test[feature_names][suspicious_mask].mean()
                   if suspicious_mask.sum() > 0 else base_legit)

    return {
        "Normal Customer":   base_legit,
        "Card Testing":      base_fraud * 0.4 + base_legit * 0.6,
        "Stolen Card":       base_fraud * 0.7 + base_legit * 0.3,
        "Account Takeover":  base_fraud * 0.8 + base_legit * 0.2,
        "Money Laundering":  base_suspic,
        "High-Risk User":    base_fraud,
    }

model, scaler, feature_names, X_test, y_test = load_model()
df       = load_data()
raw_df   = load_raw()
metrics  = compute_metrics()
profiles = get_cluster_profiles()

if "alerts" not in st.session_state:
    st.session_state.alerts = []

# -----------------------------------------------
# Preset fraud scenarios
# -----------------------------------------------
PRESETS = {
    "Normal Customer": {
        "amount": 85.0, "hour": 14,
        "desc":   "Typical daytime purchase by a regular customer.",
        "icon":   "🟢"
    },
    "Card Testing": {
        "amount": 1.0, "hour": 3,
        "desc":   "Small amount at 3AM — classic card testing before larger fraud.",
        "icon":   "🟡"
    },
    "Stolen Card": {
        "amount": 899.0, "hour": 2,
        "desc":   "Large purchase at 2AM — stolen card used immediately.",
        "icon":   "🔴"
    },
    "Account Takeover": {
        "amount": 1500.0, "hour": 1,
        "desc":   "Very high value transaction at 1AM — account takeover pattern.",
        "icon":   "🔴"
    },
    "Money Laundering": {
        "amount": 450.0, "hour": 22,
        "desc":   "Structured amount just under $500 threshold, late evening.",
        "icon":   "🟠"
    },
    "High-Risk User": {
        "amount": 250.0, "hour": 4,
        "desc":   "Moderate amount at 4AM from a high-risk behavioral profile.",
        "icon":   "🔴"
    },
}

# -----------------------------------------------
# Global CSS
# -----------------------------------------------
st.markdown("""
<style>
html, body, [class*="css"] { font-size: 14px; }

[data-testid="metric-container"] {
    background-color: #1a1a2e;
    border: 1px solid #2d2d44;
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="metric-container"] label {
    font-size: 11px !important;
    color: #888 !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
[data-testid="metric-container"] [data-testid="metric-value"] {
    font-size: 20px !important;
    font-weight: 600 !important;
}
[data-testid="stDataFrame"]        { font-size: 13px !important; }
[data-testid="stSidebar"]          { background-color: #0d0d1a; }
h1 { font-size: 22px !important; font-weight: 700 !important; }
h2 { font-size: 17px !important; font-weight: 600 !important; }
h3 { font-size: 15px !important; font-weight: 600 !important; }
[data-testid="stAlert"]            { font-size: 13px !important; padding: 8px 14px !important; }
[data-testid="stButton"] button    { font-size: 13px !important; padding: 6px 20px !important; }
[data-testid="stCaptionContainer"] { font-size: 12px !important; color: #888 !important; }
.stTabs [data-baseweb="tab"]       { font-size: 13px !important; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------
# Sidebar
# -----------------------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=48)
st.sidebar.markdown("### Fraud Detector")
st.sidebar.markdown("---")
alert_count = len([a for a in st.session_state.alerts if a['status'] == 'Open'])
page = st.sidebar.radio("", [
    "🏠  Home",
    "🔎  Investigation Panel",
    "📂  Batch Analysis",
    "🚨  Fraud Alerts" + (f"  ({alert_count})" if alert_count > 0 else ""),
    "📊  Model Performance",
    "📈  Data Insights"
])
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size:11px;color:#666;line-height:2'>
XGBoost · SMOTE · SHAP<br>
284,807 transactions<br>
Fraud rate: 0.17%
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------
# Helpers
# -----------------------------------------------
def fmt(val):
    """Format float cleanly — no long decimals."""
    return f"{float(val):.1f}"

def render_gauge(score, level):
    color_map = {
        "critical": "#e74c3c",
        "high":     "#e67e22",
        "medium":   "#f1c40f",
        "low":      "#2ecc71"
    }
    fig = go.Figure(go.Indicator(
        mode   = "gauge+number",
        value  = round(float(score), 1),
        number = {'suffix': " / 100", 'font': {'size': 26, 'color': 'white'},
                  'valueformat': '.1f'},
        title  = {'text': "FRAUD RISK SCORE", 'font': {'size': 10, 'color': '#888'}},
        gauge  = {
            'axis': {
                'range':     [0, 100],
                'tickwidth': 1,
                'tickcolor': '#555',
                'tickfont':  {'size': 9, 'color': '#888'},
                'tickvals':  [0, 30, 60, 85, 100],
                'ticktext':  ['0', '30', '60', '85', '100'],
            },
            'bar': {
                'color':     color_map.get(level, '#2ecc71'),
                'thickness': 0.18
            },
            'bgcolor':     'rgba(0,0,0,0)',
            'borderwidth': 0,
            'steps': [
                {'range': [0,  30], 'color': '#0d2b1a'},
                {'range': [30, 60], 'color': '#2d2000'},
                {'range': [60, 85], 'color': '#2d1200'},
                {'range': [85,100], 'color': '#2d0000'},
            ],
            'threshold': {
                'line':      {'color': "white", 'width': 2},
                'thickness': 0.8,
                'value':     round(float(score), 1)
            }
        }
    ))
    fig.update_layout(
        height        = 210,
        margin        = dict(l=30, r=30, t=30, b=5),
        paper_bgcolor = 'rgba(0,0,0,0)',
        font_color    = 'white'
    )
    return fig

def render_shap(transaction):
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(transaction)
    impacts   = sorted(
        zip(feature_names, shap_vals[0]),
        key=lambda x: abs(x[1]), reverse=True
    )[:8]

    # Better labels for SHAP chart
    label_map = {
        'V1': 'V1 (Behavior Signal)',   'V2': 'V2 (Behavior Signal)',
        'V3': 'V3 (Pattern Signal)',     'V4': 'V4 (Pattern Signal)',
        'V5': 'V5 (Activity Signal)',    'V6': 'V6 (Activity Signal)',
        'V7': 'V7 (Pattern Signal)',     'V8': 'V8 (Pattern Signal)',
        'V9': 'V9 (Risk Signal)',        'V10': 'V10 (Risk Signal)',
        'V11': 'V11 (Risk Signal)',      'V12': 'V12 (PCA Feature)',
        'V13': 'V13 (PCA Feature)',      'V14': 'V14 (PCA Feature)',
        'V15': 'V15 (PCA Feature)',      'V16': 'V16 (PCA Feature)',
        'V17': 'V17 (PCA Feature)',      'V18': 'V18 (PCA Feature)',
        'V19': 'V19 (PCA Feature)',      'V20': 'V20 (PCA Feature)',
        'V21': 'V21 (PCA Feature)',      'V22': 'V22 (PCA Feature)',
        'V23': 'V23 (PCA Feature)',      'V24': 'V24 (PCA Feature)',
        'V25': 'V25 (PCA Feature)',      'V26': 'V26 (PCA Feature)',
        'V27': 'V27 (PCA Feature)',      'V28': 'V28 (PCA Feature)',
        'Amount':           'Transaction Amount',
        'Time':             'Transaction Time',
        'Hour':             'Hour of Day',
        'Is_Night':         'Night Transaction',
        'Amount_Bin':       'Amount Category',
        'Amount_Deviation': 'Amount Deviation',
        'Is_High_Value':    'High Value Flag',
        'Is_Round_Amount':  'Round Amount Flag',
    }

    raw_features    = [i[0] for i in impacts]
    display_labels  = [label_map.get(f, f) for f in raw_features]
    values          = [i[1] for i in impacts]
    colors          = ['#e74c3c' if v > 0 else '#2ecc71' for v in values]

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(display_labels[::-1], values[::-1], color=colors[::-1], height=0.55)
    ax.axvline(0, color='#444', linewidth=0.8)
    ax.set_xlabel("← legitimate   |   fraud →", fontsize=9, color='#888')
    ax.set_facecolor('#0d0d1a')
    fig.patch.set_facecolor('#0d0d1a')
    ax.tick_params(colors='#aaa', labelsize=8)
    ax.xaxis.label.set_color('#888')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#333')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    return impacts

def generate_ai_explanation(fraud_pct, level, amount, hour, impacts):
    """Generate a one-line natural language explanation."""
    fraud_drivers = [f for f, v in impacts if v > 0]
    legit_drivers = [f for f, v in impacts if v < 0]
    is_night      = hour >= 23 or hour <= 5

    label_map = {
        'V14': 'spending pattern', 'V17': 'behavioral pattern',
        'V12': 'transaction pattern', 'V10': 'risk pattern',
        'V4':  'activity pattern', 'Amount': 'transaction amount',
        'Is_Night': 'transaction timing', 'Hour': 'transaction hour',
        'Amount_Deviation': 'unusual amount', 'Is_High_Value': 'high value flag',
        'Is_Round_Amount': 'round amount pattern'
    }

    if level == "low":
        return (
            f"The transaction amount of ${amount:.2f} {'at {hour:02d}:00 ' if not is_night else ''},"
            f" timing, and behavioral pattern closely match normal customer activity, "
            f"resulting in a low fraud risk score of {fraud_pct:.1f}%."
        )
    elif level == "medium":
        top = label_map.get(fraud_drivers[0], 'behavioral signals') if fraud_drivers else 'behavioral signals'
        return (
            f"This transaction shows moderate anomalies in {top}. "
            f"The risk score of {fraud_pct:.1f}% suggests manual review is warranted "
            f"before approving."
        )
    elif level == "high":
        factors = [label_map.get(f, f) for f in fraud_drivers[:2]]
        return (
            f"Significant fraud indicators detected: {' and '.join(factors)}. "
            f"The combination of {'night-time activity, ' if is_night else ''}suspicious patterns "
            f"and a risk score of {fraud_pct:.1f}% requires additional verification."
        )
    else:
        factors = [label_map.get(f, f) for f in fraud_drivers[:2]]
        return (
            f"Critical fraud risk detected. Multiple strong indicators — "
            f"{' and '.join(factors)} — combined with "
            f"{'night-time transaction timing ' if is_night else 'unusual transaction patterns '}"
            f"produce a risk score of {fraud_pct:.1f}%. Block immediately."
        )

def hero_card(fraud_pct, risk_score, level, action):
    """Big centered hero result card."""
    color_map = {
        "low":      ("#0d2b1a", "#2ecc71", "🟢"),
        "medium":   ("#2d2000", "#f1c40f", "🟡"),
        "high":     ("#2d1200", "#e67e22", "🟠"),
        "critical": ("#2d0000", "#e74c3c", "🔴")
    }
    bg, color, icon = color_map.get(level, ("#1a1a2e", "#aaa", "⚪"))

    action_labels = {
        "low":      ("APPROVED",              "Transaction risk is below threshold."),
        "medium":   ("FLAG FOR REVIEW",        "Moderate risk — manual review required."),
        "high":     ("ADDITIONAL VERIFICATION","High risk — verify before proceeding."),
        "critical": ("BLOCKED",                "Critical risk — transaction blocked.")
    }
    label, sublabel = action_labels.get(level, ("UNKNOWN", ""))

    st.markdown(f"""
    <div style='background:{bg};border:2px solid {color};border-radius:14px;
                padding:28px 24px;text-align:center;margin-bottom:20px'>
        <div style='font-size:36px;margin-bottom:6px'>{icon}</div>
        <div style='font-size:28px;font-weight:800;color:{color};
                    letter-spacing:2px;margin-bottom:4px'>{label}</div>
        <div style='font-size:13px;color:#aaa;margin-bottom:20px'>{sublabel}</div>
        <div style='display:flex;justify-content:center;gap:40px;flex-wrap:wrap'>
            <div>
                <div style='font-size:11px;color:#888;text-transform:uppercase;
                            letter-spacing:1px'>Fraud Probability</div>
                <div style='font-size:32px;font-weight:700;color:{color}'>{fraud_pct:.1f}%</div>
            </div>
            <div>
                <div style='font-size:11px;color:#888;text-transform:uppercase;
                            letter-spacing:1px'>Risk Score</div>
                <div style='font-size:32px;font-weight:700;color:{color}'>{risk_score:.1f}<span style='font-size:16px;color:#888'> / 100</span></div>
            </div>
            <div>
                <div style='font-size:11px;color:#888;text-transform:uppercase;
                            letter-spacing:1px'>Risk Level</div>
                <div style='font-size:32px;font-weight:700;color:{color}'>{level.upper()}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def show_results(transaction, amount, hour, true_label, add_to_alerts=False):
    fraud_prob = float(model.predict_proba(transaction)[0][1])
    report     = generate_risk_report(fraud_prob)
    level      = report['risk_category'].lower()
    fraud_pct  = round(fraud_prob * 100, 1)
    risk_score = round(float(report['risk_score']), 1)
    threshold  = 30
    action     = report['recommended_action']

    # HERO CARD — first thing user sees
    hero_card(fraud_pct, risk_score, level, action)

    # Transaction context row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Amount",   f"${amount:.2f}")
    col2.metric("Hour",     f"{hour:02d}:00")
    if true_label:
        col3.metric("Actual Label", true_label)
    else:
        col3.metric("Night Transaction",
                    "Yes ⚠️" if (hour >= 23 or hour <= 5) else "No")
    col4.metric("Amount Category",
                "Tiny (<$10)"     if amount < 10   else
                "Small ($10–100)" if amount < 100  else
                "Medium ($100–1K)" if amount < 1000 else
                "Large (>$1K) ⚠️")

    # Threshold bar
    st.markdown(f"""
    <div style='background:#1a1a2e;border:1px solid #2d2d44;border-radius:8px;
                padding:10px 16px;font-size:12px;color:#aaa;margin:12px 0'>
        📊 Threshold: <b style='color:#f1c40f'>30 / 100</b>
        &nbsp;|&nbsp; Score: <b style='color:{"#e74c3c" if risk_score > 30 else "#2ecc71"}'>{risk_score:.1f} / 100</b>
        &nbsp;|&nbsp; <b style='color:{"#e74c3c" if risk_score > 30 else "#2ecc71"}'>
        {"⚠️ Above threshold — flagged" if risk_score > 30 else "✅ Below threshold — safe"}</b>
        &nbsp;|&nbsp; 🟢 0–30 Low &nbsp; 🟡 31–60 Medium &nbsp; 🟠 61–85 High &nbsp; 🔴 86–100 Critical
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Gauge + SHAP
    col1, col2 = st.columns([1, 1.6])
    with col1:
        st.plotly_chart(render_gauge(risk_score, level), use_container_width=True)
        st.markdown("""
        <div style='font-size:11px;color:#aaa;line-height:2;margin-top:-10px'>
            🟢 0–30 &nbsp; Low — Approve<br>
            🟡 31–60 &nbsp; Medium — Review<br>
            🟠 61–85 &nbsp; High — Verify<br>
            🔴 86–100 &nbsp; Critical — Block
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("**Feature Impact (SHAP)**")
        st.caption("V1–V28 are anonymized PCA components · Red → fraud · Green → legitimate")
        with st.spinner("Computing SHAP..."):
            impacts = render_shap(transaction)

    # AI explanation
    st.markdown("---")
    st.markdown("**Why this decision?**")
    explanation = generate_ai_explanation(fraud_pct, level, amount, hour, impacts)
    st.markdown(f"""
    <div style='background:#1a1a2e;border-left:3px solid #4a90d9;
                border-radius:0 8px 8px 0;padding:12px 16px;
                font-size:13px;color:#ddd;line-height:1.7'>
        {explanation}
    </div>
    """, unsafe_allow_html=True)

    # Top signals summary
    st.markdown("")
    fraud_drivers = [f for f, v in impacts if v > 0][:3]
    legit_drivers = [f for f, v in impacts if v < 0][:3]

    label_map = {
        'V14':'V14 (PCA Feature)','V17':'V17 (PCA Feature)',
        'V12':'V12 (PCA Feature)','V10':'V10 (Risk Signal)',
        'Amount':'Transaction Amount','Is_Night':'Night Transaction',
        'Hour':'Hour of Day','Amount_Deviation':'Amount Deviation',
        'Is_High_Value':'High Value Flag','Is_Round_Amount':'Round Amount'
    }

    col1, col2 = st.columns(2)
    with col1:
        if fraud_drivers:
            st.markdown("**⚠️ Top Fraud Signals**")
            for f in fraud_drivers:
                st.markdown(f"- {label_map.get(f, f)}")
    with col2:
        if legit_drivers:
            st.markdown("**✅ Top Legitimate Signals**")
            for f in legit_drivers:
                st.markdown(f"- {label_map.get(f, f)}")

    # Add to alerts
    if add_to_alerts and level in ["high", "critical"]:
        alert_id = f"TX{np.random.randint(10000, 99999)}"
        st.session_state.alerts.append({
            "id":     alert_id,
            "amount": f"${amount:.2f}",
            "hour":   f"{hour:02d}:00",
            "score":  risk_score,
            "risk":   report['risk_category'],
            "action": action,
            "status": "Open"
        })
        st.warning(f"🚨 Alert **{alert_id}** added to Fraud Alerts.")
    elif add_to_alerts:
        st.info("ℹ️ Alerts only created for HIGH and CRITICAL risk transactions.")

    return report

# -----------------------------------------------
# PAGE 1 — HOME
# -----------------------------------------------
if page == "🏠  Home":
    st.title("🛡️ Credit Card Fraud Detection System")
    st.caption("End-to-end ML pipeline · 284,807 real transactions · European bank dataset")
    st.markdown("---")

    fraud_df        = df[df['Class'] == 1]
    total_fraud_amt = fraud_df['Amount'].sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{len(df):,}")
    col2.metric("Fraud Detected",     f"{int(df['Class'].sum()):,}")
    col3.metric("Fraud Rate",         "0.17%")
    col4.metric("Total Fraud Amount", f"${total_fraud_amt:,.0f}")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        counts = df['Class'].value_counts()
        fig = px.pie(
            values=[counts[0], counts[1]],
            names=['Legitimate', 'Fraud'],
            color_discrete_sequence=['#2ecc71', '#e74c3c'],
            hole=0.5, title="Fraud vs Legitimate"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        hour_data = df.groupby(['Hour', 'Class']).size().reset_index(name='Count')
        fig = px.line(
            hour_data, x='Hour', y='Count', color='Class',
            color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
            title="Transactions by Hour",
            labels={'Class': 'Type'}
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fraud_hour = df[df['Class'] == 1].groupby('Hour').size().reset_index(name='Count')
        fig = px.bar(
            fraud_hour, x='Hour', y='Count',
            color='Count', color_continuous_scale='Reds',
            title="Fraud Cases by Hour of Day"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, coloraxis_showscale=False,
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        bins   = [0, 10, 100, 500, 1000, 5000, 30000]
        labels = ['<$10', '$10–100', '$100–500', '$500–1K', '$1K–5K', '>$5K']
        df['AmtRange'] = pd.cut(df['Amount'], bins=bins, labels=labels)
        fraud_amt = df[df['Class'] == 1].groupby(
            'AmtRange', observed=True
        ).size().reset_index(name='Count')
        fig = px.bar(
            fraud_amt, x='AmtRange', y='Count',
            color='Count', color_continuous_scale='Oranges',
            title="Fraud by Amount Range"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, coloraxis_showscale=False,
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Model Performance")
        st.dataframe(pd.DataFrame({
            "Metric": ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1 Score"],
            "Value":  [str(metrics['roc_auc']), str(metrics['pr_auc']),
                       f"{metrics['fraud_capture']}%",
                       f"{round(metrics['precision']*100, 1)}%",
                       str(metrics['f1'])]
        }), hide_index=True, use_container_width=True)

    with col2:
        st.markdown("#### Pipeline")
        st.dataframe(pd.DataFrame({
            "Step": ["Data Cleaning", "Feature Engineering",
                     "Class Imbalance", "Model", "Explainability", "Deployment"],
            "Tool": ["Pandas", "NumPy", "SMOTE", "XGBoost", "SHAP", "Streamlit"]
        }), hide_index=True, use_container_width=True)

# -----------------------------------------------
# PAGE 2 — INVESTIGATION PANEL
# -----------------------------------------------
elif page == "🔎  Investigation Panel":
    st.title("🔎 Transaction Investigation Panel")
    st.markdown("---")

    tab1, tab2 = st.tabs(["🧪  Live Simulator", "📋  Pre-analyzed Cases"])

    with tab1:
        st.markdown("### Simulate a Transaction")
        st.caption("Select a fraud scenario preset or configure manually, then run a full analysis.")
        st.markdown("---")

        # Preset selector
        st.markdown("**Quick Presets**")
        preset_cols = st.columns(6)
        selected_preset = None
        for i, (name, data) in enumerate(PRESETS.items()):
            with preset_cols[i]:
                if st.button(f"{data['icon']} {name}", use_container_width=True):
                    selected_preset = name

        if selected_preset:
            st.session_state['preset'] = selected_preset

        current_preset = st.session_state.get('preset', None)
        default_amount = PRESETS[current_preset]['amount'] if current_preset else 150.0
        default_hour   = PRESETS[current_preset]['hour']   if current_preset else 14

        if current_preset:
            st.markdown(f"""
            <div style='background:#1a1a2e;border:1px solid #2d2d44;
                        border-radius:8px;padding:8px 14px;
                        font-size:12px;color:#aaa;margin:8px 0'>
                {PRESETS[current_preset]['icon']}
                <b style='color:white'> {current_preset}</b> —
                {PRESETS[current_preset]['desc']}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Transaction Details**")
            amount = st.slider(
                "Transaction Amount ($)", 1.0, 5000.0,
                float(default_amount), step=1.0
            )
            hour = st.slider(
                "Hour of Day", 0, 23, int(default_hour),
                help="0 = midnight · 12 = noon · 23 = 11PM"
            )
            st.markdown(f"""
            <div style='background:#1a1a2e;border:1px solid #2d2d44;
                        border-radius:8px;padding:12px 16px;
                        font-size:12px;color:#aaa;line-height:2;margin-top:8px'>
                <b style='color:white'>Transaction Summary</b><br>
                💰 Amount: <b style='color:white'>${amount:.2f}</b><br>
                🕐 Time: <b style='color:white'>{hour:02d}:00</b><br>
                🌙 Night: <b style='color:white'>{"Yes ⚠️" if (hour>=23 or hour<=5) else "No"}</b><br>
                📊 Category: <b style='color:white'>
                {"Tiny &lt;$10" if amount<10 else
                 "Small $10–100" if amount<100 else
                 "Medium $100–1K" if amount<1000 else
                 "Large &gt;$1K ⚠️"}</b>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("**Behavior Profile**")
            profile_name = st.selectbox(
                "Transaction pattern",
                list(profiles.keys()),
                index=list(profiles.keys()).index(current_preset)
                      if current_preset in profiles else 0
            )
            descs = {
                "Normal Customer":   ("🟢", "Typical legitimate customer. V1–V28 reflect normal spending patterns."),
                "Card Testing":      ("🟡", "Small test transaction — fraudsters verify card works before big purchases."),
                "Stolen Card":       ("🔴", "Large purchase pattern consistent with stolen card usage."),
                "Account Takeover":  ("🔴", "High value transaction consistent with account takeover."),
                "Money Laundering":  ("🟠", "Structured transaction pattern to avoid detection thresholds."),
                "High-Risk User":    ("🔴", "Full fraud behavioral profile from real fraud cases in the dataset.")
            }
            icon, desc = descs.get(profile_name, ("⚪", ""))
            st.markdown(f"""
            <div style='background:#1a1a2e;border:1px solid #2d2d44;
                        border-radius:8px;padding:12px 16px;
                        font-size:12px;color:#aaa;line-height:1.8;margin-top:8px'>
                <b style='color:white;font-size:13px'>{icon} {profile_name}</b>
                <br><br>{desc}
            </div>
            """, unsafe_allow_html=True)
            st.markdown("")
            noise_level = st.select_slider(
                "Add variation",
                options=["None", "Low", "Medium", "High"],
                value="Low",
                help="Adds random variation so each run gives slightly different results"
            )

        st.markdown("---")
        col1, col2 = st.columns(2)
        run_btn   = col1.button("🔍  Run Analysis",        type="primary", use_container_width=True)
        alert_btn = col2.button("🚨  Run & Add to Alerts", use_container_width=True)

        if run_btn or alert_btn:
            base      = profiles[profile_name].copy()
            noise_map = {"None": 0.0, "Low": 0.1, "Medium": 0.3, "High": 0.6}
            noise     = noise_map[noise_level]
            if noise > 0:
                np.random.seed(None)
                base = base + np.random.normal(0, noise, len(base))

            txn = pd.DataFrame([base], columns=feature_names)
            txn['Amount']           = float(scaler.transform([[amount]])[0][0])
            txn['Time']             = float(scaler.transform([[hour * 3600]])[0][0])
            txn['Hour']             = int(hour)
            txn['Is_Night']         = 1 if (hour >= 23 or hour <= 5) else 0
            txn['Amount_Bin']       = int(pd.cut(
                pd.Series([amount]), bins=[-1, 10, 100, 1000, float('inf')],
                labels=[0, 1, 2, 3]).astype(int).values[0])
            txn['Amount_Deviation'] = float((amount - df['Amount'].mean()) / df['Amount'].std())
            txn['Is_High_Value']    = 1 if amount > 1000 else 0
            txn['Is_Round_Amount']  = 1 if amount % 10 == 0 else 0
            txn = txn[feature_names]

            st.markdown("---")
            st.markdown("### 📊 Analysis Results")
            st.markdown("---")
            show_results(txn, amount, hour, None, add_to_alerts=alert_btn)

            st.markdown("---")
            st.markdown("""
            <div style='background:#1a1a2e;border:1px solid #2d2d44;
                        border-radius:8px;padding:12px 16px;font-size:12px;color:#aaa'>
                💡 <b style='color:white'>Try this:</b>
                Click <b style='color:#2ecc71'>Normal Customer</b> preset,
                run analysis, then click <b style='color:#e74c3c'>Stolen Card</b>
                preset and compare the risk scores.
            </div>
            """, unsafe_allow_html=True)

    with tab2:
        st.markdown("### Pre-analyzed Cases")
        st.caption("Real transactions from the test set. Click any row to see full analysis.")
        st.markdown("---")

        suspicious, borderline, high_value = build_investigation_queue()

        case_type = st.radio(
            "Case type",
            ["🚨  Most Suspicious", "⚠️  Borderline Cases", "💰  High Value (>$500)"],
            horizontal=True
        )
        queue_map = {
            "🚨  Most Suspicious":    (suspicious, "Top 10 highest fraud probability from the test set."),
            "⚠️  Borderline Cases":   (borderline, "Model was least certain about these transactions."),
            "💰  High Value (>$500)": (high_value,  "High value transactions ranked by fraud probability.")
        }
        queue, cap = queue_map[case_type]
        st.caption(cap)
        st.markdown("---")

        def risk_badge(r):
            m = {'CRITICAL': '🔴', 'HIGH': '🟠', 'MEDIUM': '🟡', 'LOW': '🟢'}
            return f"{m.get(r, '⚪')} {r}"

        display = pd.DataFrame({
            'Row':     range(len(queue)),
            'Amount':  queue['amount'].apply(lambda x: f"${x:.2f}"),
            'Hour':    queue['hour'].apply(lambda x: f"{int(x):02d}:00"),
            'Fraud %': queue['fraud_prob'].apply(lambda x: f"{x:.1f}%"),
            'Risk':    queue['risk'].apply(risk_badge),
            'Action':  queue['action'],
            'Actual':  queue['actual'].apply(lambda x: "🚨 FRAUD" if x == 1 else "✅ LEGIT"),
        })

        selected = st.dataframe(
            display, hide_index=True, use_container_width=True,
            on_select="rerun", selection_mode="single-row", height=360
        )
        rows = selected.selection.rows
        st.markdown("---")

        if rows:
            row         = queue.iloc[rows[0]]
            txn_index   = row['idx']
            pos         = X_test.index.get_loc(txn_index)
            transaction = X_test.iloc[[pos]][feature_names]
            amount      = float(row['amount'])
            hour        = int(row['hour'])
            true_label  = "🚨 FRAUD" if row['actual'] == 1 else "✅ LEGIT"

            st.markdown(f"### Analysis — {true_label} · ${amount:.2f} · {hour:02d}:00")
            st.markdown("---")
            show_results(transaction, amount, hour, true_label)
        else:
            st.info("👆 Click any row above to analyze that transaction.")

# -----------------------------------------------
# PAGE 3 — BATCH ANALYSIS
# -----------------------------------------------
elif page == "📂  Batch Analysis":
    st.title("📂 Batch Transaction Analysis")
    st.caption("Upload a CSV to screen multiple transactions at once.")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload CSV (same columns as creditcard.csv, without Class column)",
        type=["csv"]
    )

    if uploaded:
        batch = pd.read_csv(uploaded)
        st.success(f"Loaded {len(batch):,} transactions")

        with st.expander("Preview data"):
            st.dataframe(batch.head(10), use_container_width=True)

        if st.button("🔍  Run Batch Analysis", type="primary"):
            with st.spinner("Analyzing all transactions..."):
                batch['Hour']             = (batch['Time'] / 3600).astype(int) % 24
                batch['Is_Night']         = ((batch['Hour'] >= 23) | (batch['Hour'] <= 5)).astype(int)
                batch['Amount_Bin']       = pd.cut(
                    batch['Amount'], bins=[-1, 10, 100, 1000, float('inf')],
                    labels=[0, 1, 2, 3]
                ).astype(int)
                batch['Amount_Deviation'] = (batch['Amount'] - batch['Amount'].mean()) / batch['Amount'].std()
                batch['Is_High_Value']    = (batch['Amount'] > 1000).astype(int)
                batch['Is_Round_Amount']  = (batch['Amount'] % 10 == 0).astype(int)
                batch['Amount']           = scaler.transform(batch[['Amount']])
                batch['Time']             = scaler.transform(batch[['Time']])

                probs   = model.predict_proba(batch[feature_names])[:, 1]
                reports = [generate_risk_report(p) for p in probs]

                batch['Fraud_Probability'] = (probs * 100).round(1)
                batch['Risk_Score']        = [round(float(r['risk_score']), 1) for r in reports]
                batch['Risk_Category']     = [r['risk_category'] for r in reports]
                batch['Action']            = [r['recommended_action'] for r in reports]

            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Analyzed", f"{len(batch):,}")
            col2.metric("Critical Risk",  int(len(batch[batch['Risk_Category'] == 'CRITICAL'])))
            col3.metric("High Risk",      int(len(batch[batch['Risk_Category'] == 'HIGH'])))
            col4.metric("Avg Fraud Prob", f"{round(float((probs*100).mean()), 1)}%")

            st.markdown("---")
            st.markdown("#### Filters")
            col1, col2, col3 = st.columns(3)
            with col1:
                risk_filter = st.multiselect(
                    "Filter by Risk",
                    ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                    default=["CRITICAL", "HIGH", "MEDIUM", "LOW"]
                )
            with col2:
                min_prob = st.slider("Min Fraud Probability (%)", 0, 100, 0)
            with col3:
                fraud_only = st.checkbox("Show flagged only (HIGH + CRITICAL)")

            filtered = batch[batch['Risk_Category'].isin(risk_filter)]
            filtered = filtered[filtered['Fraud_Probability'] >= min_prob]
            if fraud_only:
                filtered = filtered[filtered['Risk_Category'].isin(['HIGH', 'CRITICAL'])]

            st.caption(f"Showing {len(filtered):,} of {len(batch):,} transactions")

            risk_counts = batch['Risk_Category'].value_counts().reset_index()
            risk_counts.columns = ['Category', 'Count']
            fig = px.bar(
                risk_counts, x='Category', y='Count',
                color='Category',
                color_discrete_map={
                    'LOW': '#2ecc71', 'MEDIUM': '#f1c40f',
                    'HIGH': '#e67e22', 'CRITICAL': '#e74c3c'
                },
                title="Risk Category Distribution"
            )
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                              showlegend=False, title_font_size=13)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")
            st.dataframe(
                filtered[['Fraud_Probability', 'Risk_Score', 'Risk_Category', 'Action']],
                use_container_width=True
            )
            csv = filtered.to_csv(index=False)
            st.download_button("⬇️ Download Results", csv, "fraud_results.csv", "text/csv")

    else:
        st.info("Don't have a file? Generate a sample from the dataset.")
        if st.button("Generate 100-row sample CSV"):
            sample = raw_df.sample(100, random_state=42).drop(columns=['Class'])
            st.download_button(
                "⬇️ Download sample CSV",
                sample.to_csv(index=False),
                "sample_transactions.csv",
                "text/csv"
            )

# -----------------------------------------------
# PAGE 4 — FRAUD ALERTS
# -----------------------------------------------
elif "Fraud Alerts" in page:
    st.title("🚨 Fraud Alerts")
    st.caption("High and critical risk transactions flagged during analysis.")
    st.markdown("---")

    if not st.session_state.alerts:
        st.info("No alerts yet. Go to Investigation Panel → Run & Add to Alerts.")
    else:
        open_alerts   = [a for a in st.session_state.alerts if a['status'] == 'Open']
        closed_alerts = [a for a in st.session_state.alerts if a['status'] != 'Open']

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Alerts",           len(st.session_state.alerts))
        col2.metric("Open",                   len(open_alerts))
        col3.metric("Resolved/Investigating", len(closed_alerts))

        st.markdown("---")

        for i, alert in enumerate(st.session_state.alerts):
            color  = "#2d0000" if alert['risk'] == 'CRITICAL' else "#2d1200"
            border = "#e74c3c" if alert['risk'] == 'CRITICAL' else "#e67e22"

            st.markdown(f"""
            <div style='background:{color};border:1px solid {border};
                        border-radius:10px;padding:14px 18px;margin-bottom:10px'>
                <div style='display:flex;justify-content:space-between;align-items:center'>
                    <span style='font-size:13px;font-weight:700;color:white'>{alert['id']}</span>
                    <span style='font-size:11px;color:#aaa'>Status: {alert['status']}</span>
                </div>
                <div style='margin-top:8px;font-size:12px;color:#ccc;line-height:2'>
                    💰 Amount: <b style='color:white'>{alert['amount']}</b> &nbsp;|&nbsp;
                    🕐 Hour: <b style='color:white'>{alert['hour']}</b> &nbsp;|&nbsp;
                    📊 Score: <b style='color:white'>{alert['score']:.1f} / 100</b> &nbsp;|&nbsp;
                    ⚠️ Risk: <b style='color:white'>{alert['risk']}</b><br>
                    🔔 Action: <b style='color:white'>{alert['action']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if alert['status'] == 'Open':
                col1, col2, col3 = st.columns([1, 1, 4])
                if col1.button("Investigating", key=f"inv_{i}"):
                    st.session_state.alerts[i]['status'] = 'Investigating'
                    st.rerun()
                if col2.button("Resolved ✅",   key=f"res_{i}"):
                    st.session_state.alerts[i]['status'] = 'Resolved ✅'
                    st.rerun()

        st.markdown("---")
        if st.button("Clear All Alerts"):
            st.session_state.alerts = []
            st.rerun()

# -----------------------------------------------
# PAGE 5 — MODEL PERFORMANCE
# -----------------------------------------------
elif page == "📊  Model Performance":
    st.title("📊 Model Performance")
    st.caption("Evaluated on 56,746 held-out test transactions never seen during training.")
    st.markdown("---")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC",   metrics['roc_auc'])
    col2.metric("PR-AUC",    metrics['pr_auc'])
    col3.metric("Recall",    f"{metrics['fraud_capture']}%")
    col4.metric("Precision", f"{round(metrics['precision']*100, 1)}%")
    col5.metric("F1 Score",  metrics['f1'])

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists("models/confusion_matrix.png"):
            st.image("models/confusion_matrix.png",
                     caption="Confusion Matrix", use_container_width=True)
    with col2:
        if os.path.exists("models/roc_curve.png"):
            st.image("models/roc_curve.png",
                     caption="ROC Curve", use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists("models/pr_curve.png"):
            st.image("models/pr_curve.png",
                     caption="Precision-Recall Curve", use_container_width=True)
    with col2:
        if os.path.exists("models/shap_global.png"):
            st.image("models/shap_global.png",
                     caption="SHAP Feature Importance", use_container_width=True)

    st.markdown("---")
    st.markdown("#### Confusion Matrix Breakdown")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("True Negatives",  f"{metrics['tn']:,}", help="Legitimate correctly approved")
    col2.metric("False Positives", f"{metrics['fp']:,}", help="Legitimate wrongly flagged")
    col3.metric("False Negatives", f"{metrics['fn']:,}", help="Fraud missed by model")
    col4.metric("True Positives",  f"{metrics['tp']:,}", help="Fraud correctly caught")

# -----------------------------------------------
# PAGE 6 — DATA INSIGHTS
# -----------------------------------------------
elif page == "📈  Data Insights":
    st.title("📈 Data Insights")
    st.caption("Kaggle Credit Card Fraud Detection Dataset — 284,807 real transactions")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows",         f"{len(df):,}")
    col2.metric("Features",           "30 + 6 engineered")
    col3.metric("Missing Values",     "0")
    col4.metric("Duplicates Removed", "1,081")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        counts = df['Class'].value_counts()
        fig = px.pie(
            values=[counts[0], counts[1]],
            names=['Legitimate', 'Fraud'],
            color_discrete_sequence=['#2ecc71', '#e74c3c'],
            hole=0.5, title="Class Distribution"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df[df['Amount'] < 500],
            x='Amount', color='Class', nbins=50,
            barmode='overlay', opacity=0.8,
            color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
            labels={'Class': 'Type'},
            title="Amount Distribution by Class"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fraud_hour = df[df['Class'] == 1].groupby('Hour').size().reset_index(name='Count')
        fig = px.bar(
            fraud_hour, x='Hour', y='Count',
            color='Count', color_continuous_scale='Reds',
            title="Fraud Cases by Hour of Day"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, coloraxis_showscale=False,
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df[df['Amount'] < 500],
            x='Class', y='Amount', color='Class',
            color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
            labels={'Class': 'Type (0=Legit, 1=Fraud)'},
            title="Amount: Fraud vs Legitimate"
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                          title_font_size=13, margin=dict(t=40, b=10),
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Engineered Features")
    st.dataframe(pd.DataFrame({
        "Feature":      ["Hour", "Is_Night", "Amount_Bin",
                         "Amount_Deviation", "Is_High_Value", "Is_Round_Amount"],
        "Description":  [
            "Hour of day (0–23) from Time column",
            "1 if transaction between 11PM–5AM",
            "Amount bucket: 0=tiny / 1=small / 2=medium / 3=large",
            "Standard deviations from mean amount",
            "1 if amount > $1,000",
            "1 if amount divisible by 10"
        ],
        "Fraud Signal": [
            "Night hours carry higher fraud risk",
            "Fraudsters act when cardholders sleep",
            "Tiny amounts indicate card testing",
            "Unusual amounts signal suspicious behavior",
            "Large quick purchases before card blocked",
            "Round test amounts atypical in real purchases"
        ]
    }), hide_index=True, use_container_width=True)