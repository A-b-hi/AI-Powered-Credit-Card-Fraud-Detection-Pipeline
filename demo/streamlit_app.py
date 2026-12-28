"""Public, educational inference demonstration for Abhyudit Singh's saved model."""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "credit-card-fraud-detection" / "models" / "best_model.pkl"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.set_page_config(page_title="Fraud Risk | Model Demo", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_model():
    # Only load the version-controlled project model, never a visitor-supplied pickle.
    classifier = joblib.load(MODEL_PATH)
    booster = classifier.get_booster()
    booster.set_param({"device": "cpu", "nthread": 1})
    if booster.feature_names != FEATURES:
        raise RuntimeError("Unexpected feature schema in saved model.")
    return booster


def evaluate(booster, vector):
    matrix = xgb.DMatrix(np.asarray([vector], dtype=np.float32), feature_names=FEATURES)
    score = float(booster.predict(matrix)[0])
    margin = float(booster.predict(matrix, output_margin=True)[0])
    contributions = np.asarray(booster.predict(matrix, pred_contribs=True)[0], dtype=float)
    if not np.isclose(contributions.sum(), margin, atol=1e-4):
        raise RuntimeError("Model explanation did not reconcile with raw score.")
    return score, contributions[:-1], float(contributions[-1])


st.title("Fraud Risk — XGBoost Model Demo")
st.caption("Portfolio project by Abhyudit Singh | Interactive inference and TreeSHAP explainability")
st.write("Explore how a saved, 30-feature binary classifier responds to hypothetical transformed transactions. "
         "No raw transaction records or payment credentials are requested.")
st.info("Educational demonstration only, not a live fraud-monitoring or banking system. "
        "Inputs are already-transformed model features, not rupees or raw transaction timestamps. "
        "The original training script saved a scaler after refitting it to Time, so this demo avoids claiming "
        "to correctly scale raw Amount values. Retrain with separate fitted scalers before real-world use.")

try:
    model = load_model()
except (OSError, ValueError, RuntimeError, xgb.core.XGBoostError):
    st.error("Cannot load the version-controlled model. Please check the repository and pinned dependencies.")
    st.stop()

# Hand-authored synthetic examples, not presented as real observations or ground truth.
examples = {
    "Centered example (all features zero)": [0.0] * 30,
    "Altered example (hypothetical PCA deviation)": [0.0, -1.5, 2.0, -3.0, 3.0, -1.5, 0.0, -4.0,
        0.0, -2.0, -3.0, 3.0, -4.0, 0.0, -5.0, 0.0, -4.0, -5.0, -1.0, 1.0, 0.0,
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
    "Custom feature vector": None,
}
selected = st.sidebar.selectbox("Select an illustrative input", list(examples))
if selected == "Custom feature vector":
    st.sidebar.caption("Edit standardized Time / Amount and any of the 28 anonymized PCA coordinates.")
    with st.sidebar.expander("Edit all 30 model features", expanded=True):
        vector = [st.number_input(name + (" (standardized)" if name in {"Time", "Amount"} else ""),
            min_value=-40.0, max_value=40.0, value=0.0, step=0.1, key=f"feat_{name}")
            for name in FEATURES]
else:
    vector = examples[selected]

threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, value=0.70, step=0.05)
score, contributions, bias = evaluate(model, vector)
positive = score >= threshold

c1, c2, c3 = st.columns(3)
c1.metric("Model fraud score", f"{score:.2%}")
c2.metric("Decision at selected threshold", "Flag for review" if positive else "Below threshold")
c3.metric("Threshold", f"{threshold:.0%}")
st.caption("The score is the model's sigmoid output, not a calibrated probability of real fraud. Thresholds are illustrative.")

st.subheader("Why did the model produce this score?")
st.write("TreeSHAP feature contributions to the raw log-odds. Positive contributions raise the model score; negative contributions lower it.")
frame = pd.DataFrame({"Feature": FEATURES, "Contribution": contributions})
frame["Magnitude"] = frame["Contribution"].abs()
frame["Direction"] = np.where(frame["Contribution"] >= 0, "Raises score", "Lowers score")
frame = frame.nlargest(10, "Magnitude")
chart = alt.Chart(frame).mark_bar().encode(
    x=alt.X("Contribution:Q", title="TreeSHAP contribution (log-odds)"),
    y=alt.Y("Feature:N", sort=frame["Feature"].tolist(), title=None),
    color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises score", "Lowers score"], range=["#dc6258", "#5484b7"])),
    tooltip=["Feature", alt.Tooltip("Contribution:Q", format=".4f")],
).properties(height=340)
st.altair_chart(chart, width="stretch")
st.caption(f"Baseline raw score: {bias:+.3f}. Baseline + all 30 contributions = {bias + contributions.sum():+.3f} log-odds.")

with st.expander("Inspect the exact input vector"):
    st.dataframe(pd.DataFrame({"Feature": FEATURES, "Value": vector}), hide_index=True, width="stretch")

st.markdown("---")
st.markdown("**Project methodology:** EDA → SMOTE on the training split → classifier comparison → XGBoost inference → explainability.")
st.markdown("[Source code and report](https://github.com/A-b-hi/AI-Powered-Credit-Card-Fraud-Detection-Pipeline) · "
            "[Original dataset information](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
st.caption("Dataset attribution: European Credit Card Fraud dataset, Worldline and the ULB Machine Learning Group (Open Database / Database Contents licenses). The demo uses the checked-in model, distributes no transaction rows, and does not measure live detection accuracy.")
