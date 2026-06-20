import streamlit as st
import joblib
import pandas as pd
import re

# Page Configuration
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# Sidebar Styling - make sidebar bigger/wider
st.markdown("""
<style>
/* Widen the sidebar */
[data-testid="stSidebar"] {
    min-width: 380px;
    max-width: 380px;
}

/* Bigger sidebar title/markdown text */
[data-testid="stSidebar"] h1 {
    font-size: 30px !important;
}
[data-testid="stSidebar"] h3 {
    font-size: 20px !important;
}

/* Bigger radio nav options */
[data-testid="stSidebar"] .stRadio label {
    font-size: 19px !important;
    padding: 10px 6px;
}

/* Add a bit more spacing between radio items */
[data-testid="stSidebar"] .stRadio > div {
    gap: 10px;
}
</style>
""", unsafe_allow_html=True)

# Load Model
model = joblib.load("models/best_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Sidebar
st.sidebar.markdown("""
# 🤖  Dashboard

### Customer Review
### Sentiment Analysis

---
""")
menu = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Home",
        "📊 Dataset",
        "📈 Model Results",
        "🔍 Live Prediction",
        "ℹ️ About"
    ]
)

# Home Page
if menu == "🏠 Home":

    st.markdown("""
<div style="
padding:40px;
border-radius:20px;
background:linear-gradient(135deg,#2563eb,#7c3aed);
text-align:center;
color:white;
">

<h1>📊 Customer Review Sentiment Analysis</h1>
</div>
""", unsafe_allow_html=True)

    st.subheader("📌 Problem Statement")

    st.write("""
    Businesses receive thousands of customer reviews daily and need
    an automated way to classify whether the sentiment is positive
    or negative.
    """)

    st.subheader("🎯 Objective")

    st.write("""
    Build a sentiment classifier using the Sentiment140 dataset
    and compare multiple machine learning approaches for
    sentiment prediction.
    """)

    st.subheader("🛠 Models Used")

    st.write("""
    ✅ TF-IDF + Logistic Regression

    ✅ TF-IDF + Naive Bayes
    """)

    st.success("🏆 Best Model: Logistic Regression")

# Dataset Page
elif menu == "📊 Dataset":

    st.title("📊 Dataset Information")

    st.write("""
    Dataset Used: Sentiment140

    Total Tweets: 1.6 Million

    Classes:
    - 0 → Negative
    - 1 → Positive
    """)

    st.info("""
    The dataset contains real-world Twitter posts labeled
    with positive and negative sentiment.
    """)

# Model Results Page
elif menu == "📈 Model Results":

    st.title("📈 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Logistic Regression Accuracy",
            value="77.55%"
        )

    with col2:
        st.metric(
            label="Naive Bayes Accuracy",
            value="75.71%"
        )

    st.markdown("---")

    st.subheader("Logistic Regression Confusion Matrix")
    st.image(
    "images/lr_confusion.png",
    use_container_width=True
)

    st.subheader("Naive Bayes Confusion Matrix")

    st.image(
    "images/nb_confusion.png",
    use_container_width=True
)

# Prediction Page
elif menu == "🔍 Live Prediction":

    st.title("🤖 Real-Time Sentiment Analysis")

    review = st.text_area(
        "Enter a customer review"
    )

    if st.button("🚀 Analyze Sentiment"):

        if review.strip() == "":
            st.warning("Please enter some text.")

        else:

            vector = vectorizer.transform([review])

            text = review.lower()

            # Strong standalone negative words/phrases
            negative_phrases = [
                "worst",
                "terrible",
                "waste of money",
                "very bad",
                "bad product",
                "poor quality",
                "hate",
                "disappointed",
                "not recommend",
            ]

            # Catches negation patterns like "not good", "not actually good",
            # "never recommend", "isn't great", etc. — even with a word
            # (or a typo) sitting between the negation and the positive word.
            negation_pattern = re.compile(
                r"\b(not|no|never|n't|hardly|barely|isnt|isn't|wasnt|wasn't)\b"
                r"[\w\s]{0,25}"
                r"\b(good|great|nice|amazing|love|best|excellent|happy|recommend|satisfied|impressed|worth)\b"
            )

            if any(phrase in text for phrase in negative_phrases) or negation_pattern.search(text):
                prediction = 0
            else:
                prediction = model.predict(vector)[0]

            if prediction == 1:

                st.markdown("""
                <div style="
                background:#14532d;
                padding:20px;
                border-radius:15px;
                color:white;
                text-align:center;
                font-size:24px;">
                😊 POSITIVE SENTIMENT
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div style="
                background:#7f1d1d;
                padding:20px;
                border-radius:15px;
                color:white;
                text-align:center;
                font-size:24px;">
                😞 NEGATIVE SENTIMENT
                </div>
                """, unsafe_allow_html=True)
                
# About Page
elif menu == "ℹ️ About":

    st.title("ℹ️ Project Analysis")

    st.write("""
    Logistic Regression achieved better performance
    than Naive Bayes on the Sentiment140 dataset.
    """)

    st.write("""
    Reasons:
    """)

    st.write("""
    • Better handling of sparse TF-IDF features

    • Better generalization on unseen tweets

    • Higher overall accuracy
    """)

    st.success("""
    Final Selected Model:
    Logistic Regression
    """)