"""
app.py - Flask web application for spam email detection.

Routes:
    GET  /           -> Main page with prediction form
    POST /predict    -> JSON API endpoint for prediction
    GET  /metrics    -> JSON endpoint returning model performance metrics
    GET  /health     -> Health check endpoint

Run:
    python app.py
"""

import os
import sys
import json
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# Add current directory to path for local imports
sys.path.insert(0, os.path.dirname(__file__))

from utils import preprocess

# ----- App Setup -----
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "spam-detector-dev-key")

# ----- Paths -----
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_files")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.pkl")

# ----- Load Model -----
model = None
vectorizer = None
metrics_data = None


def load_model():
    """Load the trained model, vectorizer, and metrics from disk."""
    global model, vectorizer, metrics_data

    if not os.path.exists(MODEL_PATH):
        print("No saved model found. Training a new model...")
        try:
            import model as model_module
            model_module.train()
        except Exception as e:
            print(f"Training failed: {e}")
            return False

    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        metrics_data = joblib.load(METRICS_PATH)
        print(f"Model loaded: {metrics_data.get('best_model', 'Unknown')}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


def get_prediction(text: str) -> dict:
    """
    Run spam prediction on input text.

    Args:
        text: Raw input string from user

    Returns:
        Dictionary with prediction result and confidence scores
    """
    if model is None or vectorizer is None:
        raise RuntimeError("Model not loaded")

    # Preprocess
    processed = preprocess(text)

    # Vectorize
    vec = vectorizer.transform([processed])

    # Predict
    prediction = model.predict(vec)[0]

    # Confidence scores
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        classes = model.classes_.tolist()
        spam_idx = classes.index("spam") if "spam" in classes else 1
        ham_idx = classes.index("ham") if "ham" in classes else 0
        spam_confidence = round(float(proba[spam_idx]) * 100, 1)
        ham_confidence = round(float(proba[ham_idx]) * 100, 1)
    else:
        # For models without predict_proba (e.g., SVM)
        spam_confidence = 95.0 if prediction == "spam" else 5.0
        ham_confidence = 100.0 - spam_confidence

    # Determine risk level
    if prediction == "spam":
        if spam_confidence >= 90:
            risk_level = "High"
        elif spam_confidence >= 70:
            risk_level = "Medium"
        else:
            risk_level = "Low"
    else:
        risk_level = "None"

    return {
        "is_spam": prediction == "spam",
        "label": "Spam" if prediction == "spam" else "Not Spam",
        "spam_confidence": spam_confidence,
        "ham_confidence": ham_confidence,
        "risk_level": risk_level,
        "processed_text": processed,
        "word_count": len(text.split()),
    }


# ----- Routes -----

@app.route("/")
def index():
    """Main page with prediction form."""
    model_info = None
    if metrics_data:
        best = metrics_data.get("best_model", "Unknown")
        best_metrics = metrics_data.get("models", {}).get(best, {})
        model_info = {
            "name": best,
            "accuracy": best_metrics.get("accuracy", 0),
            "precision": best_metrics.get("precision", 0),
            "recall": best_metrics.get("recall", 0),
            "f1": best_metrics.get("f1", 0),
            "dataset_size": metrics_data.get("dataset_size", 0),
        }
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["POST"])
def predict():
    """
    API endpoint for spam prediction.

    Accepts JSON: {"text": "your message here"}
    Returns JSON: prediction result with confidence scores
    """
    try:
        # Accept both JSON and form data
        if request.is_json:
            data = request.get_json()
            text = data.get("text", "").strip()
        else:
            text = request.form.get("text", "").strip()

        # Validation
        if not text:
            return jsonify({"error": "No text provided"}), 400

        if len(text) < 3:
            return jsonify({"error": "Text too short (minimum 3 characters)"}), 400

        if len(text) > 5000:
            return jsonify({"error": "Text too long (maximum 5000 characters)"}), 400

        if model is None or vectorizer is None:
            return jsonify({"error": "Model not ready. Please try again later."}), 503

        # Get prediction
        result = get_prediction(text)
        return jsonify({"success": True, "result": result})

    except Exception as e:
        app.logger.error(f"Prediction error: {e}")
        return jsonify({"error": "An internal error occurred. Please try again."}), 500


@app.route("/metrics")
def get_metrics():
    """Return model performance metrics as JSON."""
    if metrics_data is None:
        return jsonify({"error": "Metrics not available"}), 503

    return jsonify({
        "success": True,
        "metrics": {
            "best_model": metrics_data.get("best_model"),
            "dataset_size": metrics_data.get("dataset_size"),
            "spam_count": metrics_data.get("spam_count"),
            "ham_count": metrics_data.get("ham_count"),
            "train_size": metrics_data.get("train_size"),
            "test_size": metrics_data.get("test_size"),
            "models": metrics_data.get("models", {}),
        }
    })


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
    })


# ----- Main -----
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    print("Starting Spam Email Detector...")
    success = load_model()
    if not success:
        print("WARNING: Model could not be loaded. Predictions will fail.")

    app.run(host="0.0.0.0", port=port, debug=False)
else:
    # When run via gunicorn
    load_model()
