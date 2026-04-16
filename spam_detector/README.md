# SpamGuard AI - Spam Email Detector

## Requirements
- Python 3.9+
- pip

## Quick Start

1. Create virtual environment (optional but recommended):
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate

2. Install dependencies:
   pip install -r requirements.txt

3. Train the model (downloads dataset automatically):
   python model.py

4. Run the Flask app:
   python app.py

5. Open in browser: http://localhost:5000

## Project Structure
spam_detector/
├── app.py              # Flask web application
├── model.py            # ML training script
├── utils.py            # NLP preprocessing functions
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Frontend UI
└── static/
    └── style.css       # Styles

## Notes
- The model is automatically trained on first run
- Dataset (SMS Spam Collection, 5574 messages) downloads automatically
- Best model: Naive Bayes (97.94% accuracy, 91.76% F1-score)
- Ctrl+Enter to submit in the text area
