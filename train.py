"""
train.py
Run this ONCE before starting the app:
    python train.py

Uses the built-in IMDB-style sample dataset from sklearn.
You can replace the data with your own CSV later.
"""

from sklearn.datasets import fetch_20newsgroups
from model import train_and_save

def get_sentiment_data():
    """
    We build a binary sentiment dataset from 20newsgroups:
    - 'rec.sport.hockey' and 'sci.space' → mapped as Positive (enthusiastic posts)
    - 'talk.politics.guns' and 'soc.religion.christian' → mapped as Negative (argumentative posts)

    For a real project, replace this with a proper labelled CSV like:
        df = pd.read_csv("data.csv")  # columns: text, label
        return df["text"].tolist(), df["label"].tolist()
    """
    categories_pos = ["rec.sport.hockey", "sci.space"]
    categories_neg = ["talk.politics.guns", "soc.religion.christian"]

    pos_data = fetch_20newsgroups(subset="train", categories=categories_pos, remove=("headers", "footers", "quotes"))
    neg_data = fetch_20newsgroups(subset="train", categories=categories_neg, remove=("headers", "footers", "quotes"))

    texts = pos_data.data + neg_data.data
    labels = ["Positive"] * len(pos_data.data) + ["Negative"] * len(neg_data.data)

    return texts, labels

if __name__ == "__main__":
    print("Loading training data...")
    texts, labels = get_sentiment_data()
    print(f"Training on {len(texts)} samples...")
    pipeline = train_and_save(texts, labels)
    print("Training complete!")
    print(f"  Positive samples: {labels.count('Positive')}")
    print(f"  Negative samples: {labels.count('Negative')}")