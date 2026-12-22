"""Offline document-type classification.

Combines a from-scratch TF-IDF / multinomial Naive Bayes model with a keyword-rule
fallback. Nothing here needs a network connection or an API key.
"""
from __future__ import annotations

from .classifier import (
    DEFAULT_KEYWORD_RULES,
    UNKNOWN_LABEL,
    DocumentClassifier,
    NaiveBayesClassifier,
    Prediction,
    build_default_classifier,
    classify_by_keywords,
)
from .features import (
    NotFittedError,
    TfidfVectorizer,
    cosine_similarity,
    extract_terms,
    ngrams,
    tokenize,
    top_terms,
)
from .seed_corpus import SEED_CORPUS, iter_seed_examples, seed_labels, seed_training_data

__all__ = [
    "DEFAULT_KEYWORD_RULES",
    "DocumentClassifier",
    "NaiveBayesClassifier",
    "NotFittedError",
    "Prediction",
    "SEED_CORPUS",
    "TfidfVectorizer",
    "UNKNOWN_LABEL",
    "build_default_classifier",
    "classify_by_keywords",
    "cosine_similarity",
    "extract_terms",
    "iter_seed_examples",
    "ngrams",
    "seed_labels",
    "seed_training_data",
    "tokenize",
    "top_terms",
]
