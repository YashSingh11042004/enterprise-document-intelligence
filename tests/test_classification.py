"""Tests for backend.classification: tokenization, TF-IDF, Naive Bayes and keyword fallback."""
from __future__ import annotations

import os
import sys
from collections import Counter

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.classification.classifier import (  # noqa: E402
    DEFAULT_KEYWORD_RULES,
    METHOD_KEYWORDS,
    METHOD_NAIVE_BAYES,
    METHOD_NONE,
    UNKNOWN_LABEL,
    DocumentClassifier,
    NaiveBayesClassifier,
    Prediction,
    build_default_classifier,
    classify_by_keywords,
)
from backend.classification.features import (  # noqa: E402
    NUMBER_TOKEN,
    NotFittedError,
    TfidfVectorizer,
    cosine_similarity,
    extract_terms,
    ngrams,
    tokenize,
    top_terms,
)
from backend.classification.seed_corpus import (  # noqa: E402
    SEED_CORPUS,
    iter_seed_examples,
    seed_labels,
    seed_training_data,
)

EXPECTED_LABELS = {
    "invoice",
    "receipt",
    "contract",
    "bank_statement",
    "resume",
    "purchase_order",
    "id_document",
    "report",
}

SPAM_TEXTS = [
    "buy cheap pills now and save big",
    "cheap pills discount offer today",
    "limited offer buy now cheap",
    "meeting agenda for tomorrow morning",
    "project status update and meeting notes",
    "agenda for the quarterly project review",
]
SPAM_LABELS = ["spam", "spam", "spam", "ham", "ham", "ham"]


# ---------------------------------------------------------------------------
# tokenization and n-grams
# ---------------------------------------------------------------------------

def test_tokenize_lowercases_drops_stopwords_and_maps_numbers() -> None:
    assert tokenize("Invoice No: 12345 & Tax!") == ["invoice", NUMBER_TOKEN, "tax"]


def test_tokenize_folds_accents() -> None:
    assert tokenize("Müller café") == ["muller", "cafe"]


def test_tokenize_can_keep_numbers_and_short_tokens() -> None:
    assert tokenize("A 2024 b", map_numbers=False, drop_stopwords=False) == ["2024"]
    assert tokenize("tax 12 ok", min_length=3, drop_stopwords=False) == ["tax", NUMBER_TOKEN]


def test_tokenize_empty_and_invalid_inputs() -> None:
    assert tokenize("") == []
    assert tokenize("!!! ...") == []
    with pytest.raises(TypeError):
        tokenize(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tokenize("text", min_length=0)


def test_ngrams_basic_and_edge_cases() -> None:
    assert ngrams(["a", "b", "c"], 2) == ["a b", "b c"]
    assert ngrams(["a"], 2) == []
    assert ngrams([], 1) == []
    with pytest.raises(ValueError):
        ngrams(["a"], 0)


def test_extract_terms_counts_unigrams_and_bigrams() -> None:
    terms = extract_terms("invoice invoice total")
    assert terms["invoice"] == 2
    assert terms["total"] == 1
    assert terms["invoice invoice"] == 1
    assert terms["invoice total"] == 1
    assert isinstance(terms, Counter)
    unigrams_only = extract_terms("invoice invoice total", use_bigrams=False)
    assert "invoice total" not in unigrams_only


# ---------------------------------------------------------------------------
# TF-IDF vectorizer
# ---------------------------------------------------------------------------

CORPUS = [
    "apple banana fruit basket",
    "apple cherry fruit",
    "dog cat animal pet",
]


def test_tfidf_fit_builds_sorted_vocabulary_and_idf() -> None:
    vectorizer = TfidfVectorizer(use_bigrams=False).fit(CORPUS)
    vocabulary = vectorizer.vocabulary
    assert vectorizer.is_fitted
    assert vectorizer.n_documents == 3
    assert sorted(vocabulary, key=vocabulary.get) == sorted(vocabulary)
    idf = vectorizer.idf
    assert idf["apple"] < idf["banana"]


def test_tfidf_vectors_are_l2_normalized() -> None:
    vectors = TfidfVectorizer().fit_transform(CORPUS)
    for vector in vectors:
        norm = sum(weight * weight for weight in vector.values()) ** 0.5
        assert norm == pytest.approx(1.0, rel=1e-9)


def test_tfidf_similarity_reflects_shared_terms() -> None:
    vectors = TfidfVectorizer(use_bigrams=False).fit_transform(CORPUS)
    assert cosine_similarity(vectors[0], vectors[1]) > 0.1
    assert cosine_similarity(vectors[0], vectors[2]) == 0.0


def test_tfidf_ignores_unknown_terms_and_returns_empty_vector() -> None:
    vectorizer = TfidfVectorizer().fit(CORPUS)
    assert vectorizer.transform_one("zebra quasar") == {}
    assert vectorizer.transform_one("") == {}


def test_tfidf_min_and_max_document_frequency_filters() -> None:
    vectorizer = TfidfVectorizer(min_df=2, use_bigrams=False).fit(CORPUS)
    assert set(vectorizer.vocabulary) == {"apple", "fruit"}
    # max_df=0.5 of three documents allows at most one document per term.
    capped = TfidfVectorizer(max_df=0.5, use_bigrams=False).fit(CORPUS)
    assert "apple" not in capped.vocabulary
    assert "fruit" not in capped.vocabulary
    assert "animal" in capped.vocabulary


def test_tfidf_transform_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        TfidfVectorizer().transform(["x"])
    with pytest.raises(NotFittedError):
        TfidfVectorizer().transform_one("x")


def test_tfidf_rejects_invalid_configuration_and_corpora() -> None:
    with pytest.raises(ValueError):
        TfidfVectorizer(min_df=0)
    with pytest.raises(ValueError):
        TfidfVectorizer(max_df=0.0)
    with pytest.raises(ValueError):
        TfidfVectorizer().fit([])
    with pytest.raises(ValueError):
        TfidfVectorizer(min_df=5).fit(CORPUS)


def test_tfidf_sublinear_tf_damps_repetition() -> None:
    texts = ["alpha alpha alpha beta", "gamma delta"]
    sublinear = TfidfVectorizer(use_bigrams=False, sublinear_tf=True).fit_transform(texts)[0]
    linear = TfidfVectorizer(use_bigrams=False, sublinear_tf=False).fit_transform(texts)[0]
    assert sublinear["alpha"] / sublinear["beta"] < linear["alpha"] / linear["beta"]


def test_cosine_similarity_edge_cases() -> None:
    assert cosine_similarity({"a": 1.0}, {"a": 1.0}) == pytest.approx(1.0)
    assert cosine_similarity({"a": 1.0}, {"b": 1.0}) == 0.0
    assert cosine_similarity({}, {"a": 1.0}) == 0.0
    assert cosine_similarity({"a": 0.0}, {"a": 1.0}) == 0.0


def test_top_terms_orders_by_weight_then_name() -> None:
    ranked = top_terms({"b": 0.5, "a": 0.5, "c": 0.9}, n=2)
    assert ranked == [("c", 0.9), ("a", 0.5)]
    assert top_terms({"x": 1.0}, n=0) == []
    with pytest.raises(ValueError):
        top_terms({}, n=-1)


# ---------------------------------------------------------------------------
# Naive Bayes
# ---------------------------------------------------------------------------

def test_naive_bayes_rejects_bad_training_inputs() -> None:
    with pytest.raises(ValueError):
        NaiveBayesClassifier(alpha=0)
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(["a"], ["x", "y"])
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit([], [])
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(["a", "b"], ["x", "x"])
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(["a", "b"], ["x", "  "])
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(["!!!", "???"], ["x", "y"])


def test_naive_bayes_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        NaiveBayesClassifier().predict("hello")
    with pytest.raises(NotFittedError):
        NaiveBayesClassifier().predict_proba("hello")


def test_naive_bayes_classifies_training_style_text() -> None:
    model = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS)
    assert model.labels == ("ham", "spam")
    spam = model.predict("cheap offer pills now")
    assert spam.label == "spam"
    assert spam.method == METHOD_NAIVE_BAYES
    assert spam.confidence > 0.5
    assert spam.top_terms and spam.top_terms[0][1] > 0
    ham = model.predict("agenda for the project meeting")
    assert ham.label == "ham"


def test_naive_bayes_probabilities_sum_to_one() -> None:
    model = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS)
    probabilities = model.predict_proba("cheap meeting notes")
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert set(probabilities) == {"ham", "spam"}


def test_naive_bayes_unseen_terms_fall_back_to_prior() -> None:
    model = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS)
    prediction = model.predict("zyxwvut qponm")
    assert prediction == Prediction(UNKNOWN_LABEL, 0.0, METHOD_NONE)
    priors = model.predict_proba("zyxwvut qponm")
    assert priors["spam"] == pytest.approx(0.5, abs=1e-5)


def test_naive_bayes_empty_text_is_unknown() -> None:
    model = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS)
    prediction = model.predict("")
    assert prediction.is_unknown
    assert prediction.confidence == 0.0
    assert prediction.scores == {}
    assert model.predict("   ").is_unknown


def test_naive_bayes_top_k_controls_explanation_length() -> None:
    model = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS)
    assert model.predict("cheap pills offer buy", top_k=0).top_terms == ()
    assert len(model.predict("cheap pills offer buy", top_k=1).top_terms) <= 1
    with pytest.raises(ValueError):
        model.predict("cheap", top_k=-1)


def test_naive_bayes_rejects_non_string_prediction_input() -> None:
    model = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS)
    with pytest.raises(TypeError):
        model.predict(42)  # type: ignore[arg-type]


def test_naive_bayes_is_deterministic() -> None:
    first = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS).predict("cheap meeting")
    second = NaiveBayesClassifier().fit(SPAM_TEXTS, SPAM_LABELS).predict("cheap meeting")
    assert first == second


# ---------------------------------------------------------------------------
# seed corpus
# ---------------------------------------------------------------------------

def test_seed_corpus_covers_every_expected_label() -> None:
    assert set(SEED_CORPUS) == EXPECTED_LABELS
    assert set(seed_labels()) == EXPECTED_LABELS
    assert list(seed_labels()) == sorted(seed_labels())


def test_seed_corpus_has_four_to_six_examples_per_label() -> None:
    for label, texts in SEED_CORPUS.items():
        assert 4 <= len(texts) <= 6, label
        assert all(text.strip() for text in texts), label


def test_seed_training_data_is_parallel_and_ordered() -> None:
    texts, labels = seed_training_data()
    assert len(texts) == len(labels) == sum(len(v) for v in SEED_CORPUS.values())
    pairs = list(iter_seed_examples())
    assert pairs[0][1] == seed_labels()[0]
    assert [text for text, _ in pairs] == texts


# ---------------------------------------------------------------------------
# keyword fallback
# ---------------------------------------------------------------------------

def test_keyword_rules_identify_invoices() -> None:
    text = "TAX INVOICE\nBill To: Acme\nSubtotal 900.00\nAmount due 990.00"
    prediction = classify_by_keywords(text)
    assert prediction.label == "invoice"
    assert prediction.method == METHOD_KEYWORDS
    assert 0.0 < prediction.confidence <= 1.0
    assert sum(prediction.scores.values()) == pytest.approx(1.0, abs=1e-4)


def test_keyword_rules_identify_id_documents_and_reports() -> None:
    assert classify_by_keywords("Passport. Nationality: Indian. Date of birth 1990").label == "id_document"
    assert classify_by_keywords("Executive summary. Findings and recommendations").label == "report"


def test_keyword_rules_match_whole_words_only() -> None:
    assert classify_by_keywords("experiences and skillset").is_unknown


def test_keyword_rules_weight_multiword_phrases_higher() -> None:
    rules = {"alpha": ("bill to",), "beta": ("bill",)}
    prediction = classify_by_keywords("bill to here", rules)
    assert prediction.label == "alpha"
    assert prediction.top_terms == (("bill to", 2.0),)


def test_keyword_rules_empty_and_no_match_inputs() -> None:
    empty = classify_by_keywords("")
    assert empty.label == UNKNOWN_LABEL and empty.method == METHOD_NONE
    no_match = classify_by_keywords("lorem ipsum dolor sit amet")
    assert no_match.is_unknown and no_match.confidence == 0.0


def test_keyword_rules_validate_configuration() -> None:
    with pytest.raises(ValueError):
        classify_by_keywords("x", {})
    with pytest.raises(ValueError):
        classify_by_keywords("x", {"label": []})
    with pytest.raises(TypeError):
        classify_by_keywords("x", {"label": "not-a-sequence"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        classify_by_keywords("x", {"   ": ("x",)})
    with pytest.raises(TypeError):
        classify_by_keywords(None, DEFAULT_KEYWORD_RULES)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# DocumentClassifier (model first, rules as fallback)
# ---------------------------------------------------------------------------

def test_untrained_classifier_uses_keyword_rules() -> None:
    classifier = DocumentClassifier()
    assert classifier.is_trained is False
    prediction = classifier.predict("Purchase order for supplier Delta. Delivery date 5 May.")
    assert prediction.label == "purchase_order"
    assert prediction.method == METHOD_KEYWORDS


def test_untrained_classifier_returns_unknown_for_unrelated_text() -> None:
    prediction = DocumentClassifier().predict("the sky was grey all day")
    assert prediction.is_unknown
    assert prediction.method == METHOD_NONE


def test_trained_default_classifier_uses_model() -> None:
    classifier = build_default_classifier()
    assert classifier.is_trained
    prediction = classifier.predict("Pay the amount due by the due date. Subtotal and GST shown below.")
    assert prediction.method == METHOD_NAIVE_BAYES
    assert prediction.label == "invoice"


def test_default_classifier_is_consistent_on_seed_texts() -> None:
    classifier = build_default_classifier()
    correct = 0
    total = 0
    for text, label in iter_seed_examples():
        total += 1
        if classifier.predict(text).label == label:
            correct += 1
    assert correct / total >= 0.9


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Receipt. Cashier Mia. Cash tendered 50.00, change due 4.00.", "receipt"),
        ("This Agreement is governed by the laws of Texas. The Licensee shall pay fees.", "contract"),
        ("Account statement. Opening balance 1,000.00. Closing balance 850.00.", "bank_statement"),
        ("Curriculum vitae. Skills: Java, SQL. Education: MSc statistics.", "resume"),
        ("Purchase order number 4411. Ship to the central warehouse.", "purchase_order"),
        ("Passport number P7654321. Date of birth 02 Feb 1985. Nationality Irish.", "id_document"),
        ("Methodology and findings are summarised in the appendix and conclusion.", "report"),
    ],
)
def test_default_classifier_on_held_out_documents(text: str, expected: str) -> None:
    assert build_default_classifier().predict(text).label == expected


def test_document_classifier_falls_back_on_low_confidence() -> None:
    rules = {"x": ("alpha",), "y": ("gamma",)}
    classifier = DocumentClassifier(rules=rules, min_confidence=0.9)
    classifier.train(["alpha beta", "gamma delta"], ["x", "y"])
    prediction = classifier.predict("alpha gamma")
    assert prediction.method == METHOD_KEYWORDS
    assert prediction.label == "x"


def test_document_classifier_uses_model_when_confident_enough() -> None:
    classifier = DocumentClassifier(min_confidence=0.5)
    classifier.train(SPAM_TEXTS, SPAM_LABELS)
    assert classifier.predict("cheap pills offer").method == METHOD_NAIVE_BAYES


def test_document_classifier_validates_configuration() -> None:
    with pytest.raises(ValueError):
        DocumentClassifier(min_confidence=1.5)
    with pytest.raises(ValueError):
        DocumentClassifier(rules={})
    assert DocumentClassifier().rule_labels == tuple(sorted(DEFAULT_KEYWORD_RULES))


def test_document_classifier_retrain_replaces_model() -> None:
    classifier = DocumentClassifier()
    classifier.train(SPAM_TEXTS, SPAM_LABELS)
    first = classifier.predict("cheap pills").label
    classifier.train(["alpha", "beta"], ["one", "two"])
    assert classifier.predict("alpha").label == "one"
    assert first == "spam"


def test_document_classifier_empty_input_is_unknown() -> None:
    classifier = build_default_classifier()
    prediction = classifier.predict("")
    assert prediction.is_unknown
    assert prediction.confidence == 0.0
