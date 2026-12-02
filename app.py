
import streamlit as st
import json
import os
import joblib
import numpy as np

from google import genai
from google.genai import types

st.set_page_config(
    page_title="GGShield",
    page_icon="🎮",
    layout="wide"
)

st.title("🎮 GGShield")
st.subheader("AI-Powered Gaming Chat Safety & Toxicity Coach")

st.write(
    "Promoting healthier gaming communities through "
    "Machine Learning and Generative AI."
)

# Load API key securely from Streamlit Cloud Secrets
try:
    api_key = st.secrets.get("GEMINI_API_KEY")
except Exception:
    api_key = None

api_key = api_key or os.environ.get("GEMINI_API_KEY")

# Load saved ML components

@st.cache_resource
def load_models():

    model = joblib.load("ggshield_model.pkl")
    vectorizer = joblib.load("ggshield_tfidf.pkl")

    return model, vectorizer

model, vectorizer = load_models()

# Gemini client

client = genai.Client(api_key=api_key) if api_key else None

GEMINI_MODEL = "gemini-3.5-flash-lite"

# User selection

mode = st.radio(
    "Select User Mode",
    ["Player Mode", "Moderator Mode"],
    horizontal=True
)

st.divider()

message = st.text_area(
    "Enter Gaming Chat Message",
    placeholder="Type a gaming chat message here...",
    height=120
)

def analyze_with_genai(message, ml_label, probability):

    if client is None:
        return None

    prompt = f"""
    You are GGShield, a gaming chat safety assistant.

    Analyse this message:
    {message}

    ML Prediction: {ml_label}
    ML Toxicity Probability: {probability:.3f}

    Return JSON with these fields:
    genai_assessment, toxicity_category, explanation,
    recommended_action, constructive_rewrite.

    Assessment must be Toxic, Non-Toxic or Uncertain.

    Do not assume gameplay criticism is abusive.
    Do not invent context.
    Do not recommend automatic bans.
    For non-toxic messages, recommend No Action.
    For uncertain cases, recommend Human Review.
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json"
        )
    )

    return json.loads(response.text)


if st.button("Analyse Message", type="primary"):

    if not message.strip():

        st.warning("Please enter a gaming chat message.")

    else:

        with st.spinner("Analysing gaming message..."):

            message_vector = vectorizer.transform([message])

            prediction = int(model.predict(message_vector)[0])

            probabilities = model.predict_proba(message_vector)[0]

            ml_label = "Toxic" if prediction == 1 else "Non-Toxic"

            toxic_probability = float(probabilities[1])

            try:
                genai_result = analyze_with_genai(
                    message,
                    ml_label,
                    toxic_probability
                )

            except Exception as e:
                genai_result = None
                st.warning(
                    "GenAI service is temporarily unavailable. "
                    "Showing ML prediction only."
                )

        st.markdown("### ML Classification")

        col1, col2 = st.columns(2)

        col1.metric("ML Prediction", ml_label)

        col2.metric(
            "ML Toxicity Probability",
            f"{toxic_probability * 100:.2f}%"
        )

        if genai_result:

            st.markdown("### GenAI Assessment")

            st.write(
                "**Assessment:**",
                genai_result.get("genai_assessment")
            )

            st.write(
                "**Toxicity Category:**",
                genai_result.get("toxicity_category")
            )

            st.write(
                "**Explanation:**",
                genai_result.get("explanation")
            )

            if mode == "Moderator Mode":

                st.markdown("### Moderator Insights")

                st.info(
                    genai_result.get("recommended_action")
                )

            if mode == "Player Mode":

                st.markdown("### Constructive Communication")

                st.success(
                    genai_result.get("constructive_rewrite")
                    or "Keep communicating positively!"
                )

            else:

                st.markdown("### Constructive Alternative")

                st.write(
                    genai_result.get("constructive_rewrite")
                    or "No rewrite required."
                )

        else:

            st.info(
                "Only the ML prediction is available. "
                "GenAI analysis could not be completed."
            )

st.divider()

st.caption(
    "GGShield is an AI-assisted decision support prototype. "
    "Moderators retain final responsibility for moderation decisions."
)
