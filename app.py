import streamlit as st
from model import load_model, predict

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Sentiment Analyzer")
st.markdown("Type any text below and the AI will classify it as **Positive** or **Negative**.")
st.markdown("---")

# Load model
pipeline = load_model()

if pipeline is None:
    st.error("⚠️ Model not found! Please run `python train.py` first to train the model.")
    st.stop()

# --- Single text prediction ---
st.subheader("Analyze a single text")
user_input = st.text_area("Enter your text here:", placeholder="e.g. This movie was absolutely amazing!", height=150)

if st.button("Analyze Sentiment", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        label, confidence = predict(user_input, pipeline)

        col1, col2 = st.columns(2)
        with col1:
            if label == "Positive":
                st.success(f"**Result: {label}** 😊")
            else:
                st.error(f"**Result: {label}** 😞")
        with col2:
            st.metric("Confidence", f"{confidence}%")

        st.progress(confidence / 100)

st.markdown("---")

# --- Batch analysis ---
st.subheader("Batch analysis")
st.markdown("Enter multiple sentences, one per line:")

batch_input = st.text_area("Batch input:", placeholder="I love this product!\nThis is terrible.\nPretty good experience overall.", height=150)

if st.button("Analyze All", use_container_width=True):
    lines = [line.strip() for line in batch_input.strip().split("\n") if line.strip()]
    if not lines:
        st.warning("Please enter at least one sentence.")
    else:
        results = []
        for line in lines:
            label, confidence = predict(line, pipeline)
            results.append({"Text": line, "Sentiment": label, "Confidence (%)": confidence})

        import pandas as pd
        df = pd.DataFrame(results)

        pos_count = (df["Sentiment"] == "Positive").sum()
        neg_count = (df["Sentiment"] == "Negative").sum()

        c1, c2, c3 = st.columns(3)
        c1.metric("Total", len(df))
        c2.metric("Positive", pos_count)
        c3.metric("Negative", neg_count)

        st.dataframe(df, use_container_width=True)

st.markdown("---")
st.caption("Built with Scikit-learn + Streamlit | Portfolio project by Abhishek")