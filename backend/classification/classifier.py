"""Document-type classification: multinomial Naive Bayes with a keyword-rule fallback.

Model
    :class:`NaiveBayesClassifier` is a multinomial Naive Bayes model over unigram and
    bigram counts with Laplace (add-alpha) smoothing. ``predict`` returns the label,
    a posterior confidence, and the terms that most support the chosen label
    (computed as the log-likelihood ratio against the average of the other labels).

Fallback
    :func:`classify_by_keywords` scores documents with weighted phrase rules.
    :class:`DocumentClassifier` uses the model when it is trained and confident
    enough, and otherwise falls back to the rules, so the service still returns a
    sensible answer before any training data is available.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .features import NotFittedError, extract_terms, tokenize
from .seed_corpus import seed_training_data

logger = logging.getLogger(__name__)

UNKNOWN_LABEL = "unknown"
METHOD_NAIVE_BAYES = "naive_bayes"
METHOD_KEYWORDS = "keyword_rules"
METHOD_NONE = "none"

DEFAULT_KEYWORD_RULES: Mapping[str, tuple[str, ...]] = {
    "invoice": (
        "invoice", "tax invoice", "bill to", "invoice number", "amount due",
        "due date", "subtotal", "gst", "payment terms",
    ),
    "receipt": (
        "receipt", "cashier", "change due", "cash tendered", "thank you for your purchase",
        "card ending", "paid by",
    ),
    "contract": (
        "agreement", "hereinafter", "parties", "governing law", "termination",
        "indemnify", "witnesseth", "whereas", "lessor", "lessee", "licensor",
    ),
    "bank_statement": (
        "statement period", "opening balance", "closing balance", "account statement",
        "debit", "credit", "running balance", "ifsc", "transaction history",
    ),
    "resume": (
        "experience", "education", "skills", "curriculum vitae", "objective",
        "references available", "linkedin", "certifications",
    ),
    "purchase_order": (
        "purchase order", "po number", "ship to", "supplier", "requested by",
        "delivery date", "order quantity", "vendor",
    ),
    "id_document": (
        "passport", "date of birth", "nationality", "driving licence", "driving license",
        "aadhaar", "permanent account number", "identity", "date of expiry", "voter",
    ),
    "report": (
        "executive summary", "findings", "methodology", "conclusion", "introduction",
        "recommendations", "appendix", "annual report",
    ),
}


@dataclass(frozen=True)
class Prediction:
    """The outcome of classifying one document.

    Attributes:
        label: Predicted label, or ``"unknown"`` when there is no evidence.
        confidence: Probability-like score in [0, 1] for ``label``.
        method: ``"naive_bayes"``, ``"keyword_rules"`` or ``"none"``.
        scores: Confidence for every known label.
        top_terms: Terms that support ``label`` with their weights, strongest first.
    """

    label: str
    confidence: float
    method: str
    scores: dict[str, float] = field(default_factory=dict)
    top_terms: tuple[tuple[str, float], ...] = ()

    @property
    def is_unknown(self) -> bool:
        """True when the classifier had no evidence for any label."""
        return self.label == UNKNOWN_LABEL


class NaiveBayesClassifier:
    """Multinomial Naive Bayes over unigram and bigram counts.

    Args:
        alpha: Laplace smoothing constant. Must be positive.
        use_bigrams: Include bigram features in training and prediction.
    """

    def __init__(self, *, alpha: float = 1.0, use_bigrams: bool = True) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive for Laplace smoothing")
        self._alpha = float(alpha)
        self._use_bigrams = use_bigrams
        self._labels: tuple[str, ...] = ()
        self._log_priors: dict[str, float] = {}
        self._term_counts: dict[str, Counter[str]] = {}
        self._denominators: dict[str, float] = {}
        self._vocabulary: frozenset[str] = frozenset()
        self._trained = False

    @property
    def is_trained(self) -> bool:
        """True after a successful :meth:`fit`."""
        return self._trained

    @property
    def labels(self) -> tuple[str, ...]:
        """Labels seen in training, sorted alphabetically."""
        return self._labels

    @property
    def alpha(self) -> float:
        """The Laplace smoothing constant."""
        return self._alpha

    @property
    def vocabulary_size(self) -> int:
        """Number of distinct features seen during training."""
        return len(self._vocabulary)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> NaiveBayesClassifier:
        """Train on parallel sequences of texts and labels.

        Raises:
            ValueError: If the sequences differ in length, are empty, contain a
                blank label, have fewer than two distinct labels, or contain no
                tokens at all.
        """
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("at least one training example is required")

        document_counts: Counter[str] = Counter()
        term_counts: dict[str, Counter[str]] = {}
        vocabulary: set[str] = set()
        for text, raw_label in zip(texts, labels):
            if not isinstance(raw_label, str) or not raw_label.strip():
                raise ValueError("labels must be non-empty strings")
            label = raw_label.strip()
            terms = extract_terms(text, use_bigrams=self._use_bigrams)
            document_counts[label] += 1
            term_counts.setdefault(label, Counter()).update(terms)
            vocabulary.update(terms)

        if len(document_counts) < 2:
            raise ValueError("training requires at least two distinct labels")
        if not vocabulary:
            raise ValueError("training texts contain no usable tokens")

        total_documents = sum(document_counts.values())
        self._labels = tuple(sorted(document_counts))
        self._log_priors = {
            label: math.log(document_counts[label] / total_documents) for label in self._labels
        }
        self._term_counts = term_counts
        self._vocabulary = frozenset(vocabulary)
        self._denominators = {
            label: sum(term_counts[label].values()) + self._alpha * len(vocabulary)
            for label in self._labels
        }
        self._trained = True
        logger.info(
            "trained Naive Bayes on %d documents, %d labels, %d features",
            total_documents,
            len(self._labels),
            len(self._vocabulary),
        )
        return self

    def _require_trained(self) -> None:
        if not self._trained:
            raise NotFittedError("NaiveBayesClassifier.fit() must be called first")

    def _log_likelihood(self, term: str, label: str) -> float:
        """Smoothed log P(term | label)."""
        count = self._term_counts[label].get(term, 0)
        return math.log((count + self._alpha) / self._denominators[label])

    def _joint_scores(self, known: Mapping[str, int]) -> dict[str, float]:
        """Unnormalized log posterior for each label given known term counts."""
        scores: dict[str, float] = {}
        for label in self._labels:
            total = self._log_priors[label]
            for term, count in known.items():
                total += count * self._log_likelihood(term, label)
            scores[label] = total
        return scores

    @staticmethod
    def _softmax(scores: Mapping[str, float]) -> dict[str, float]:
        """Convert log scores to probabilities in a numerically stable way."""
        peak = max(scores.values())
        exponentials = {label: math.exp(value - peak) for label, value in scores.items()}
        normalizer = sum(exponentials.values())
        return {label: value / normalizer for label, value in exponentials.items()}

    def _known_terms(self, text: str) -> dict[str, int]:
        terms = extract_terms(text, use_bigrams=self._use_bigrams)
        return {term: count for term, count in terms.items() if term in self._vocabulary}

    def predict_proba(self, text: str) -> dict[str, float]:
        """Posterior probability of every label for ``text``.

        Text with no known features returns the class priors.
        """
        self._require_trained()
        return {
            label: round(prob, 6)
            for label, prob in self._softmax(self._joint_scores(self._known_terms(text))).items()
        }

    def _explain(self, known: Mapping[str, int], label: str) -> list[tuple[str, float]]:
        """Terms whose evidence favours ``label`` over the average of the other labels."""
        others = [other for other in self._labels if other != label]
        contributions: list[tuple[str, float]] = []
        for term, count in known.items():
            own = self._log_likelihood(term, label)
            baseline = sum(self._log_likelihood(term, other) for other in others) / len(others)
            gain = count * (own - baseline)
            if gain > 0:
                contributions.append((term, round(gain, 6)))
        contributions.sort(key=lambda item: (-item[1], item[0]))
        return contributions

    def predict(self, text: str, *, top_k: int = 5) -> Prediction:
        """Classify ``text``.

        Empty text, or text made only of unseen features, returns an ``unknown``
        prediction with confidence 0.0 and method ``"none"``.

        Raises:
            NotFittedError: If the model has not been trained.
            TypeError: If ``text`` is not a string.
            ValueError: If ``top_k`` is negative.
        """
        self._require_trained()
        if not isinstance(text, str):
            raise TypeError(f"expected str, got {type(text).__name__}")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        known = self._known_terms(text)
        if not known:
            return Prediction(UNKNOWN_LABEL, 0.0, METHOD_NONE)
        probabilities = self._softmax(self._joint_scores(known))
        best = min(self._labels, key=lambda label: (-probabilities[label], label))
        explanation = tuple(self._explain(known, best)[:top_k])
        return Prediction(
            label=best,
            confidence=round(probabilities[best], 6),
            method=METHOD_NAIVE_BAYES,
            scores={label: round(prob, 6) for label, prob in probabilities.items()},
            top_terms=explanation,
        )


def _normalize_phrase(phrase: str) -> str:
    """Canonical token form of a rule phrase, so matching ignores case and punctuation."""
    return " ".join(tokenize(phrase, drop_stopwords=False, map_numbers=False, min_length=1))


def _validate_rules(rules: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Check keyword rules and return an immutable copy."""
    if not rules:
        raise ValueError("at least one keyword rule label is required")
    validated: dict[str, tuple[str, ...]] = {}
    for label, phrases in rules.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("rule labels must be non-empty strings")
        if isinstance(phrases, str):
            raise TypeError(f"phrases for {label!r} must be a sequence, not a string")
        cleaned = tuple(phrase for phrase in phrases if _normalize_phrase(phrase))
        if not cleaned:
            raise ValueError(f"label {label!r} has no usable phrases")
        validated[label.strip()] = cleaned
    return validated


def classify_by_keywords(
    text: str,
    rules: Mapping[str, Sequence[str]] = DEFAULT_KEYWORD_RULES,
) -> Prediction:
    """Score ``text`` with weighted phrase rules.

    Each whole-word occurrence of a phrase counts up to three times. Multi-word
    phrases weigh twice as much as single words because they are more specific.
    The label with the largest total wins, and its confidence is its share of all
    rule hits.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``rules`` is empty or a label has no usable phrase.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    validated = _validate_rules(rules)
    haystack = " ".join(tokenize(text, drop_stopwords=False, map_numbers=False, min_length=1))
    if not haystack:
        return Prediction(UNKNOWN_LABEL, 0.0, METHOD_NONE)

    label_scores: dict[str, float] = {}
    hits: dict[str, list[tuple[str, float]]] = {}
    for label, phrases in validated.items():
        for phrase in phrases:
            normalized = _normalize_phrase(phrase)
            pattern = r"(?<!\S)" + re.escape(normalized) + r"(?!\S)"
            occurrences = len(re.findall(pattern, haystack))
            if not occurrences:
                continue
            weight = 2.0 if " " in normalized else 1.0
            contribution = weight * min(occurrences, 3)
            label_scores[label] = label_scores.get(label, 0.0) + contribution
            hits.setdefault(label, []).append((normalized, contribution))

    if not label_scores:
        return Prediction(UNKNOWN_LABEL, 0.0, METHOD_NONE)
    total = sum(label_scores.values())
    best = min(label_scores, key=lambda label: (-label_scores[label], label))
    scores = {label: round(label_scores.get(label, 0.0) / total, 6) for label in validated}
    top = tuple(sorted(hits[best], key=lambda item: (-item[1], item[0])))
    return Prediction(
        label=best,
        confidence=round(label_scores[best] / total, 6),
        method=METHOD_KEYWORDS,
        scores=scores,
        top_terms=top,
    )


class DocumentClassifier:
    """Model-first classifier that falls back to keyword rules.

    Args:
        rules: Keyword rules used when the model is untrained or abstains. Defaults
            to :data:`DEFAULT_KEYWORD_RULES`.
        alpha: Laplace smoothing constant for the Naive Bayes model.
        min_confidence: Minimum model confidence required to accept its label.
            Below this threshold the keyword rules decide instead.
    """

    def __init__(
        self,
        *,
        rules: Mapping[str, Sequence[str]] | None = None,
        alpha: float = 1.0,
        min_confidence: float = 0.0,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self._rules = _validate_rules(rules if rules is not None else DEFAULT_KEYWORD_RULES)
        self._alpha = alpha
        self._min_confidence = min_confidence
        self._model: NaiveBayesClassifier | None = None

    @property
    def is_trained(self) -> bool:
        """True when a Naive Bayes model has been trained."""
        return self._model is not None and self._model.is_trained

    @property
    def rule_labels(self) -> tuple[str, ...]:
        """Labels that the keyword rules can produce, sorted."""
        return tuple(sorted(self._rules))

    def train(self, texts: Sequence[str], labels: Sequence[str]) -> DocumentClassifier:
        """Train the Naive Bayes model, replacing any previous model."""
        self._model = NaiveBayesClassifier(alpha=self._alpha).fit(texts, labels)
        return self

    def predict(self, text: str, *, top_k: int = 5) -> Prediction:
        """Classify ``text`` with the model when it is confident, otherwise with rules."""
        if self.is_trained and self._model is not None:
            prediction = self._model.predict(text, top_k=top_k)
            if not prediction.is_unknown and prediction.confidence >= self._min_confidence:
                return prediction
            logger.debug(
                "model abstained (label=%s, confidence=%.3f); using keyword rules",
                prediction.label,
                prediction.confidence,
            )
        return classify_by_keywords(text, self._rules)


def build_default_classifier(*, train: bool = True) -> DocumentClassifier:
    """Create a classifier, trained on the bundled seed corpus unless ``train`` is False."""
    classifier = DocumentClassifier()
    if train:
        texts, labels = seed_training_data()
        classifier.train(texts, labels)
    return classifier


__all__ = [
    "DEFAULT_KEYWORD_RULES",
    "DocumentClassifier",
    "METHOD_KEYWORDS",
    "METHOD_NAIVE_BAYES",
    "METHOD_NONE",
    "NaiveBayesClassifier",
    "Prediction",
    "UNKNOWN_LABEL",
    "build_default_classifier",
    "classify_by_keywords",
]
