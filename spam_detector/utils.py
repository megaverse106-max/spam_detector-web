"""
utils.py - Text preprocessing utilities for spam detection.
Contains functions for cleaning, tokenizing, and vectorizing text data.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize


def download_nltk_resources():
    """Download required NLTK resources if not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


# Download resources on import
download_nltk_resources()

# Initialize stemmer and stopwords
stemmer = PorterStemmer()
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Clean and normalize raw text.

    Steps:
        1. Convert to lowercase
        2. Remove URLs
        3. Remove email addresses
        4. Remove numbers
        5. Remove punctuation
        6. Remove extra whitespace

    Args:
        text: Raw input string

    Returns:
        Cleaned text string
    """
    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Remove phone numbers (common in spam)
    text = re.sub(r"\b\d[\d\s\-\(\)]{6,}\d\b", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_and_stem(text: str) -> str:
    """
    Tokenize text, remove stopwords, and apply stemming.

    Args:
        text: Pre-cleaned text string

    Returns:
        Processed text string (space-joined stemmed tokens)
    """
    # Tokenize
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    # Remove stopwords and stem
    processed = [
        stemmer.stem(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]

    return " ".join(processed)


def preprocess(text: str) -> str:
    """
    Full preprocessing pipeline: clean → tokenize → stem.

    Args:
        text: Raw input string

    Returns:
        Fully preprocessed text ready for vectorization
    """
    cleaned = clean_text(text)
    processed = tokenize_and_stem(cleaned)
    return processed


def preprocess_batch(texts) -> list:
    """
    Apply full preprocessing pipeline to a list of texts.

    Args:
        texts: Iterable of raw strings

    Returns:
        List of preprocessed strings
    """
    return [preprocess(text) for text in texts]
