# AI-Powered Credit Card Fraud Detection Pipeline

[**Live model demo**](https://abhi-fraud-detection.streamlit.app/) · [Academic project report](project%20report%20ml.pdf)

An academic machine-learning project for credit-card fraud detection. The pipeline compares Logistic Regression, Linear SVC, Random Forest and XGBoost on an imbalanced transaction dataset, applies SMOTE to the training split, and evaluates precision, recall and F1-score. The report identifies XGBoost as the strongest model in the comparison. SHAP is used to explain predictions.

## Interactive public demo

The [deployed Streamlit app](https://abhi-fraud-detection.streamlit.app/) runs the version-controlled XGBoost model on CPU. It allows visitors to explore hypothetical 30-feature transformed inputs, change an illustrative decision threshold, and inspect the model's TreeSHAP feature contributions. No real card numbers, transaction records, payment credentials or external API keys are requested. The original training code and report remain separate.

## Run the standalone demo locally

From the repository root, with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

## Repository structure

- `credit-card-fraud-detection/`: original training code, model artifacts and academic Streamlit project.
- `demo/streamlit_app.py`: standalone public inference and explainability demo.
- `demo/requirements.txt`: tested dependency versions for the live demo.
- `project report ml.pdf`: academic evaluation and project methodology.

## Limitations and data attribution

The live demo is educational, not a banking or production fraud-monitoring system. The model score is uncalibrated and the demo uses illustrative inputs and thresholds; the displayed score is not verified real-world fraud probability. The original training script saved a scaler after refitting on Time, so the demo accepts already-transformed features rather than claiming to normalize raw monetary values. To deploy a real decision system, retrain with separate fitted scalers and evaluate calibration and performance on appropriate held-out data.

Original dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Worldline and the ULB Machine Learning Group. The demonstration distributes no transaction rows. Refer to the report for the original evaluation.
