import re
import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf.pkl")


def preprocess_review(text):
    # same steps, same order as the training cells in the notebook
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)


st.title("Movie Review Sentiment Prediction")
review = st.text_area("Type a movie review in English")

if st.button("Predict"):
    cleaned = preprocess_review(review)
    X = tfidf.transform([cleaned])
    if X.nnz == 0:
        st.warning("Please type a longer review with meaningful words.")
    else:
        label = model.predict(X)[0]
        confidence = model.predict_proba(X).max()
        show = st.success if label == "positive" else st.error
        show(f"{label.title()} review ({confidence:.0%} confidence)")
