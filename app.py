# app.py

import streamlit as st
from model import generate_summary, compute_rouge, get_sample

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="LegalMind AI", layout="wide")

st.title("⚖️ LegalMind AI")
st.subheader("Efficient Legal Document Summarization using LLMs")

# -----------------------------
# Models
# -----------------------------
MODEL_OPTIONS = {
    "FLAN-T5 (Best)": "google/flan-t5-small",
    "BART": "facebook/bart-base",
    "PEGASUS": "google/pegasus-xsum",
    "T5": "t5-small",
    "DistilBART": "sshleifer/distilbart-cnn-12-6",
    "GPT-2": "gpt2"
}

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("⚙️ Settings")

selected_model = st.sidebar.selectbox("Select Model", list(MODEL_OPTIONS.keys()))
model_name = MODEL_OPTIONS[selected_model]

# Dataset sample
sample_index = st.sidebar.slider("Select Dataset Sample", 0, 49, 0)

if st.sidebar.button("Load Sample Data"):
    text, summary = get_sample(sample_index)
    st.session_state["input"] = text
    st.session_state["reference"] = summary

# -----------------------------
# Layout
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    user_input = st.text_area(
        "📄 Legal Document",
        value=st.session_state.get("input", ""),
        height=300
    )

with col2:
    reference = st.text_area(
        "📝 Reference Summary",
        value=st.session_state.get("reference", ""),
        height=300
    )

# -----------------------------
# Button
# -----------------------------
if st.button("🚀 Generate Summary"):
    if user_input.strip() == "":
        st.warning("Please enter text!")
    else:
        with st.spinner("Processing..."):
            summary = generate_summary(model_name, user_input)

        st.subheader("📝 Generated Summary")
        st.success(summary)

        # ROUGE
        if reference.strip() != "":
            scores = compute_rouge(summary, reference)

            st.subheader("📊 ROUGE Scores")
            st.write(f"ROUGE-1: {scores['rouge1']:.4f}")
            st.write(f"ROUGE-2: {scores['rouge2']:.4f}")
            st.write(f"ROUGE-L: {scores['rougeL']:.4f}")
        else:
            st.info("Add reference summary to compute ROUGE.")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("LegalMind AI | Research Project")