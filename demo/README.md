# Interactive model demo

A portfolio-friendly Streamlit interface for the saved XGBoost model. It uses hypothetical transformed feature vectors (not real transaction records), exposes an adjustable illustrative threshold, and shows native TreeSHAP contributions. The model score is not a calibrated probability of fraud.

## Run locally

From the repository root, use Python 3.12:

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

No Kaggle CSV, credentials, or external API is needed. See the original project report and training code for the academic evaluation and methodology.
