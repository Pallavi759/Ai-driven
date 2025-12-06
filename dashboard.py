import streamlit as st
import pandas as pd
import io
import time
import matplotlib.pyplot as plt

from network_intrusion_pipeline import predict_in_chunks as predict_network, train_and_evaluate_model as train_network
from malware_pipeline import predict_malware, train_malware_model
from log_analysis_pipeline import predict_logs, train_log_model

from report_generator import generate_forensic_report
from attack_classifier import classify_attack


# ====================================================================
# STREAMLIT PAGE CONFIG
# ====================================================================
st.set_page_config(
    page_title="AI Forensic Investigation Dashboard",
    page_icon="🚀",
    layout="wide"
)


# ====================================================================
# DOWNLOAD HELPER
# ====================================================================
def make_downloadable_csv(df):
    """Convert DataFrame → downloadable CSV bytes without using pyarrow."""
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf.getvalue()


st.title("🚀 AI-Driven Digital Forensic Investigation Dashboard")

st.markdown("""
The system performs unified analysis across:

- **Network Intrusion Detection**
- **Malware Classification**
- **Log Anomaly Detection**
- **Attack Type Classification**
- **Full Forensic Report Generation**

""")

with st.sidebar:
    st.header("Model Training")

    model_select = st.radio(
        "Select ML Model:",
        ["Random Forest", "Support Vector Machine", "XGBoost"]
    )

    model_map = {"Random Forest": "RF", "Support Vector Machine": "SVM", "XGBoost": "XGB"}
    model_choice = model_map[model_select]

    pipeline_choice = st.selectbox(
        "Pipeline to train:",
        ["Network Intrusion", "Malware Detection", "Log Analysis", "All"]
    )

    if st.button("▶ Train Model", use_container_width=True):
        with st.spinner("Training..."):
            try:
                if pipeline_choice == "Network Intrusion":
                    train_network(model_choice=model_choice)
                elif pipeline_choice == "Malware Detection":
                    train_malware_model(model_choice=model_choice)
                elif pipeline_choice == "Log Analysis":
                    train_log_model()
                else:
                    train_network(model_choice=model_choice)
                    train_malware_model(model_choice=model_choice)
                    train_log_model()

                st.success("Training completed successfully!")
            except Exception as e:
                st.error("Training failed.")
                st.exception(e)


# ====================================================================
# FILE UPLOAD
# ====================================================================
uploaded = st.file_uploader("Upload Threat Dataset (CSV)", type="csv")

if uploaded is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error("❌ Could not read CSV file.")
    st.exception(e)
    st.stop()


# ====================================================================
# PREVIEW – JSON to avoid pyarrow
# ====================================================================
st.subheader("Preview (First 5 Rows)")

try:
    st.json(df.head(5).to_dict(orient="records"))
except:
    st.text(df.head(5).to_string())


# ====================================================================
# RUN UNIFIED ANALYSIS
# ====================================================================
if not st.button("🕵️ Run Unified Analysis", use_container_width=True):
    st.stop()

st.success("Running unified forensic analysis... This may take a moment.")

results = {}
CHUNK = 50000


# ====================================================================
# NETWORK DETECTION
# ====================================================================
try:
    preds, confs = predict_network(df, chunk_size=CHUNK)
    results["network"] = {
        "predictions": preds,
        "confidences": confs,
        "summary": pd.Series(preds).value_counts().to_dict()
    }
except Exception as e:
    results["network"] = {"error": str(e)}


# ====================================================================
# MALWARE DETECTION
# ====================================================================
try:
    preds, confs = predict_malware(df, chunk_size=CHUNK)
    results["malware"] = {
        "predictions": preds,
        "confidences": confs,
        "summary": pd.Series(preds).value_counts().to_dict()
    }
except Exception as e:
    results["malware"] = {"error": str(e)}


# ====================================================================
# LOG ANOMALY DETECTION
# ====================================================================
try:
    preds, scores = predict_logs(df, chunk_size=CHUNK)
    results["logs"] = {
        "predictions": preds,
        "scores": scores,
        "summary": pd.Series(preds).value_counts().to_dict()
    }
except Exception as e:
    results["logs"] = {"error": str(e)}


# ====================================================================
# BUILD COMBINED RESULTS TABLE
# ====================================================================
combined = df.copy()

if "predictions" in results.get("network", {}):
    combined["network_prediction"] = results["network"]["predictions"]
    combined["network_confidence"] = results["network"]["confidences"]

if "predictions" in results.get("malware", {}):
    combined["malware_prediction"] = results["malware"]["predictions"]
    combined["malware_confidence"] = results["malware"]["confidences"]

if "predictions" in results.get("logs", {}):
    combined["log_prediction"] = results["logs"]["predictions"]
    combined["log_score"] = results["logs"]["scores"]


# ====================================================================
# ATTACK TYPE CLASSIFICATION (AI Logic)
# ====================================================================
combined["attack_type"] = combined.apply(classify_attack, axis=1)


# ====================================================================
# SUMMARY OUTPUT
# ====================================================================
st.subheader("Combined Summary")

summary = {
    "rows_processed": len(df),
    "network_summary": results["network"].get("summary", results["network"].get("error")),
    "malware_summary": results["malware"].get("summary", results["malware"].get("error")),
    "log_summary": results["logs"].get("summary", results["logs"].get("error"))
}

st.json(summary)


# ====================================================================
# SAMPLE PREDICTIONS
# ====================================================================
st.subheader("Sample Predictions (First 50 Rows)")

try:
    st.json(combined.head(50).to_dict(orient="records"))
except:
    st.text(combined.head(50).to_string())


# ====================================================================
# DISTRIBUTION PLOT
# ====================================================================
st.subheader("Attack Distribution")

fig, ax = plt.subplots(figsize=(10, 4))
combined["attack_type"].value_counts().plot(kind="bar", ax=ax)
ax.set_title("Attack Type Distribution")
st.pyplot(fig)


# ====================================================================
# DOWNLOAD BUTTONS
# ====================================================================
st.subheader("Downloads")

csv_data = make_downloadable_csv(combined)
st.download_button("📥 Download Predictions CSV", csv_data, "predictions.csv", "text/csv")


# ====================================================================
# FORENSIC REPORT
# ====================================================================
report_text = generate_forensic_report(
    filename=uploaded.name,
    model_used="Unified Analysis Engine",
    attack_counts=results,
    sample_df=combined
)

st.download_button(
    "📥 Download Forensic Report",
    report_text.encode(),
    "Forensic_Report.txt",
    "text/plain"
)

st.text_area("Report Preview", report_text, height=350)
