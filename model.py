import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_PATH = "sentiment_model.pkl"

def train_and_save(texts, labels):
    """Train a TF-IDF + Logistic Regression pipeline and save it."""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, C=1.0))
    ])
    pipeline.fit(texts, labels)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to {MODEL_PATH}")
    return pipeline

def load_model():
    """Load saved model from disk."""
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict(text, pipeline):
    """Predict sentiment and return label + confidence score."""
    label = pipeline.predict([text])[0]
    proba = pipeline.predict_proba([text])[0]
    confidence = round(max(proba) * 100, 2)
    return label, confidence