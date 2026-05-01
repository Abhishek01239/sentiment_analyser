# 🧠 Sentiment Analyzer

An NLP-based sentiment classifier built with Scikit-learn and Streamlit. Classifies text as Positive or Negative with a confidence score. Supports both single-text and batch analysis.

## Tech Stack
- **Python** — core language
- **Scikit-learn** — TF-IDF vectorizer + Logistic Regression
- **Streamlit** — web UI
- **Pandas** — batch results display

## Features
- Single text sentiment prediction with confidence %
- Batch analysis (multiple sentences at once)
- Visual confidence progress bar
- Summary metrics for batch results

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/sentiment-analyzer
cd sentiment-analyzer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (run once)
python train.py

# 4. Launch the app
streamlit run app.py
```

## Project Structure

```
sentiment-analyzer/
├── app.py              # Streamlit UI
├── model.py            # ML pipeline (TF-IDF + Logistic Regression)
├── train.py            # One-time training script
├── requirements.txt
└── README.md
```

## How It Works

1. `train.py` loads a text dataset and trains a pipeline:
   - **TF-IDF** converts raw text → numerical feature vectors
   - **Logistic Regression** learns to classify Positive vs Negative
   - Model is saved as `sentiment_model.pkl`

2. `app.py` loads the saved model and runs predictions in real time via Streamlit.

## Deploying on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your repo — done!

> Note: Add a `setup.sh` or include `python train.py` in your startup if deploying to cloud (model must be pre-trained or trained on first run).