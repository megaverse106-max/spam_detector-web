"""
model.py - Model training, evaluation, and persistence for spam detection.

Trains Naive Bayes and Logistic Regression classifiers on the SMS Spam
Collection dataset. Compares both models and saves the best one.

Usage:
    python model.py
"""

import os
import io
import sys
import zipfile
import urllib.request
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from utils import preprocess_batch

# ----- Paths -----
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_files")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.pkl")
DATA_PATH = os.path.join(MODEL_DIR, "spam_data.csv")

os.makedirs(MODEL_DIR, exist_ok=True)

# ----- Dataset URLs (tried in order) -----
DATASET_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv",
]

FALLBACK_DATA = {
    "label": ["ham"] * 20 + ["spam"] * 20,
    "text": [
        # Ham messages
        "Hey, are you free this weekend?",
        "I'll be home by 7pm, don't wait for me",
        "Can you pick up some milk on the way?",
        "Happy birthday! Hope you have a great day",
        "Let's catch up soon, it's been too long",
        "The meeting is rescheduled to 3pm tomorrow",
        "Thanks for your help with the project",
        "I'm running late, be there in 10 minutes",
        "Did you watch the game last night?",
        "Please call me when you get a chance",
        "Sounds good, see you then",
        "I'll send you the report by end of day",
        "Can we move the meeting to Monday?",
        "The kids are doing great, thanks for asking",
        "I got stuck in traffic, be there soon",
        "Let me know if you need anything",
        "Great job on the presentation today",
        "I'll check and get back to you",
        "See you at the restaurant at 8",
        "The package arrived this morning",
        # Spam messages
        "WINNER!! You have won a £1000 prize. Call now!",
        "Free entry in 2 a weekly competition to win FA Cup final tickets!",
        "URGENT! Your mobile number has been awarded £2000",
        "Congratulations! You've been selected for a cash prize of $5000",
        "Click here to claim your FREE iPhone now! Limited offer!",
        "You have been pre-approved for a $500,000 loan. Apply now!",
        "Make money fast! Work from home, earn $5000/week",
        "HOT SINGLES in your area! Click here now!",
        "FINAL NOTICE: Your account will be suspended. Verify NOW",
        "Buy cheap medications online! No prescription needed!",
        "You've won! Call 0800XXXXXX to claim your prize NOW",
        "FREE ringtones, FREE wallpapers! txt FREEE to 88888",
        "Earn £500 per day from home! No experience needed",
        "CASH PRIZE: You are our lucky winner! Reply YES to claim",
        "Your number has been selected to receive a FREE holiday",
        "Get Viagra online without prescription! Lowest prices!",
        "You owe money! Pay immediately or face legal action",
        "Double your investment in 24 hours! Guaranteed returns",
        "FREE gift card! Click the link to claim your reward",
        "ALERT: Suspicious login detected. Click to secure account now",
    ],
}


def load_dataset() -> pd.DataFrame:
    """
    Load the SMS Spam Collection dataset.

    Tries to:
    1. Load from local cache
    2. Download from UCI / GitHub
    3. Fall back to embedded sample data

    Returns:
        DataFrame with 'label' and 'text' columns
    """
    # 1. Load from cache
    if os.path.exists(DATA_PATH):
        print("Loading dataset from cache...")
        return pd.read_csv(DATA_PATH)

    # 2. Try downloading
    for url in DATASET_URLS:
        try:
            print(f"Downloading dataset from {url}...")
            if url.endswith(".zip"):
                df = _load_zip(url)
            else:
                df = _load_csv_url(url)
            if df is not None and len(df) > 100:
                df.to_csv(DATA_PATH, index=False)
                print(f"Dataset downloaded: {len(df)} samples")
                return df
        except Exception as e:
            print(f"Download failed ({url}): {e}")
            continue

    # 3. Use fallback
    print("Using embedded fallback dataset (40 samples)...")
    df = pd.DataFrame(FALLBACK_DATA)
    df.to_csv(DATA_PATH, index=False)
    return df


def _load_zip(url: str) -> pd.DataFrame:
    """Download and parse the UCI zip file."""
    with urllib.request.urlopen(url, timeout=15) as resp:
        zip_data = resp.read()
    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        with zf.open("SMSSpamCollection") as f:
            lines = f.read().decode("utf-8").splitlines()
    records = [line.split("\t", 1) for line in lines if "\t" in line]
    df = pd.DataFrame(records, columns=["label", "text"])
    return df


def _load_csv_url(url: str) -> pd.DataFrame:
    """Download and parse a CSV from a URL."""
    with urllib.request.urlopen(url, timeout=15) as resp:
        df = pd.read_csv(resp, encoding="latin-1")
    # Normalize columns
    df = df.rename(columns={df.columns[0]: "label", df.columns[1]: "text"})
    df = df[["label", "text"]]
    df["label"] = df["label"].map({"ham": "ham", "spam": "spam", 0: "ham", 1: "spam"})
    df = df.dropna(subset=["label", "text"])
    return df


def compute_metrics(y_true, y_pred, model_name: str) -> dict:
    """
    Compute classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model

    Returns:
        Dictionary of metric values
    """
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "precision": round(precision_score(y_true, y_pred, pos_label="spam") * 100, 2),
        "recall": round(recall_score(y_true, y_pred, pos_label="spam") * 100, 2),
        "f1": round(f1_score(y_true, y_pred, pos_label="spam") * 100, 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=["ham", "spam"]).tolist(),
    }
    return metrics


def train():
    """
    Main training pipeline.

    1. Loads and preprocesses data
    2. Trains Naive Bayes and Logistic Regression
    3. Compares models and saves the best one
    4. Persists model, vectorizer, and metrics

    Returns:
        Tuple of (best_model, vectorizer, metrics_dict)
    """
    print("=" * 60)
    print("  Spam Email Detector - Model Training")
    print("=" * 60)

    # ----- 1. Load Data -----
    df = load_dataset()
    print(f"\nDataset shape: {df.shape}")

    # Normalize labels
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str)

    spam_count = (df["label"] == "spam").sum()
    ham_count = (df["label"] == "ham").sum()
    print(f"Spam: {spam_count} | Ham: {ham_count}")

    # ----- 2. Preprocess -----
    print("\nPreprocessing texts...")
    df["processed"] = preprocess_batch(df["text"].tolist())

    # ----- 3. Vectorize -----
    X = df["processed"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # ----- 4. Train Models -----
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=42
        ),
    }

    results = {}
    trained_models = {}

    print("\nTraining and evaluating models...")
    print("-" * 60)

    for name, clf in models.items():
        clf.fit(X_train_vec, y_train)
        y_pred = clf.predict(X_test_vec)
        metrics = compute_metrics(y_test, y_pred, name)
        results[name] = metrics
        trained_models[name] = clf

        print(f"\n{name}:")
        print(f"  Accuracy  : {metrics['accuracy']}%")
        print(f"  Precision : {metrics['precision']}%")
        print(f"  Recall    : {metrics['recall']}%")
        print(f"  F1-Score  : {metrics['f1']}%")
        print(f"  Confusion Matrix (ham/spam):")
        cm = metrics["confusion_matrix"]
        print(f"    Predicted Ham  | Predicted Spam")
        print(f"    {cm[0][0]:5d}  (TN)  |  {cm[0][1]:5d}  (FP)   <- Actual Ham")
        print(f"    {cm[1][0]:5d}  (FN)  |  {cm[1][1]:5d}  (TP)   <- Actual Spam")

    # ----- 5. Select Best Model -----
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = trained_models[best_name]
    best_metrics = results[best_name]

    print("\n" + "=" * 60)
    print(f"  Best Model: {best_name} (F1: {best_metrics['f1']}%)")
    print("=" * 60)

    # ----- 6. Save Artifacts -----
    all_metrics = {
        "best_model": best_name,
        "models": results,
        "dataset_size": len(df),
        "spam_count": int(spam_count),
        "ham_count": int(ham_count),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(all_metrics, METRICS_PATH)

    print(f"\nModel saved    : {MODEL_PATH}")
    print(f"Vectorizer saved: {VECTORIZER_PATH}")
    print(f"Metrics saved  : {METRICS_PATH}")

    return best_model, vectorizer, all_metrics


if __name__ == "__main__":
    train()
