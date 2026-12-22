"""Feature extraction for document text: tokens, n-grams and a from-scratch TF-IDF vectorizer.

The pipeline is: accent folding, lower-casing, regex tokenization, optional
stopword removal, optional digit mapping (every pure number becomes ``<num>`` so
that invoice amounts do not create a separate feature per value), and finally
unigram plus bigram counts.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from ..normalization.text import fold_accents

logger = logging.getLogger(__name__)

NUMBER_TOKEN = "<num>"

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
        "this", "to", "was", "were", "will", "with", "you", "your", "we", "our",
        "they", "their", "he", "she", "his", "her", "not", "no", "if", "than",
        "so", "such", "into", "over", "under", "also", "can", "may", "any", "all",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class NotFittedError(RuntimeError):
    """Raised when a vectorizer or model is used before it has been trained."""


def tokenize(
    text: str,
    *,
    drop_stopwords: bool = True,
    map_numbers: bool = True,
    min_length: int = 2,
) -> list[str]:
    """Split ``text`` into lower-case tokens.

    Args:
        text: Source text. Accents are folded, so ``"Müller"`` tokenizes as ``muller``.
        drop_stopwords: Remove tokens listed in :data:`STOPWORDS`.
        map_numbers: Replace all-digit tokens with :data:`NUMBER_TOKEN`.
        min_length: Drop alphanumeric tokens shorter than this many characters.

    Returns:
        The token list in document order. Empty text gives an empty list.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``min_length`` is less than 1.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    if min_length < 1:
        raise ValueError("min_length must be at least 1")
    folded = fold_accents(text).lower()
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(folded):
        if raw.isdigit():
            if map_numbers:
                tokens.append(NUMBER_TOKEN)
            elif len(raw) >= min_length:
                tokens.append(raw)
            continue
        if len(raw) < min_length:
            continue
        if drop_stopwords and raw in STOPWORDS:
            continue
        tokens.append(raw)
    return tokens


def ngrams(tokens: Sequence[str], n: int) -> list[str]:
    """Return space-joined n-grams of ``tokens``.

    Sequences shorter than ``n`` produce no n-grams.

    Raises:
        ValueError: If ``n`` is less than 1.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if len(tokens) < n:
        return []
    return [" ".join(tokens[start:start + n]) for start in range(len(tokens) - n + 1)]


def extract_terms(text: str, *, use_bigrams: bool = True) -> Counter[str]:
    """Count unigram and (optionally) bigram occurrences in ``text``."""
    tokens = tokenize(text)
    terms: Counter[str] = Counter(tokens)
    if use_bigrams:
        terms.update(ngrams(tokens, 2))
    return terms


class TfidfVectorizer:
    """A TF-IDF vectorizer over unigrams and optionally bigrams.

    The IDF weight uses the smoothed form ``ln((1 + n) / (1 + df)) + 1``. Vectors
    are L2-normalized so that cosine similarity reduces to a dot product.

    Args:
        min_df: Keep terms that appear in at least this many training documents.
        max_df: Keep terms that appear in at most this fraction of documents.
        use_bigrams: Include bigrams as features.
        sublinear_tf: Use ``1 + ln(count)`` instead of the raw count.
    """

    def __init__(
        self,
        *,
        min_df: int = 1,
        max_df: float = 1.0,
        use_bigrams: bool = True,
        sublinear_tf: bool = True,
    ) -> None:
        if isinstance(min_df, bool) or min_df < 1:
            raise ValueError("min_df must be a positive integer")
        if not 0.0 < max_df <= 1.0:
            raise ValueError("max_df must be in the interval (0, 1]")
        self._min_df = min_df
        self._max_df = max_df
        self._use_bigrams = use_bigrams
        self._sublinear_tf = sublinear_tf
        self._vocabulary: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._n_documents = 0

    @property
    def is_fitted(self) -> bool:
        """True once :meth:`fit` has produced a non-empty vocabulary."""
        return bool(self._vocabulary)

    @property
    def vocabulary(self) -> dict[str, int]:
        """Mapping of term to column index. Returns a copy."""
        return dict(self._vocabulary)

    @property
    def idf(self) -> dict[str, float]:
        """Inverse document frequency per term. Returns a copy."""
        return dict(self._idf)

    @property
    def n_documents(self) -> int:
        """Number of documents seen during :meth:`fit`."""
        return self._n_documents

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError("TfidfVectorizer.fit() must be called first")

    def fit(self, texts: Iterable[str]) -> TfidfVectorizer:
        """Learn the vocabulary and IDF weights from ``texts``.

        Raises:
            ValueError: If the corpus is empty or filtering removes every term.
        """
        doc_freq: Counter[str] = Counter()
        count = 0
        for text in texts:
            doc_freq.update(extract_terms(text, use_bigrams=self._use_bigrams).keys())
            count += 1
        if count == 0:
            raise ValueError("cannot fit TF-IDF on an empty corpus")
        max_documents = self._max_df * count
        kept = sorted(
            term
            for term, freq in doc_freq.items()
            if freq >= self._min_df and freq <= max_documents
        )
        if not kept:
            raise ValueError("no terms remain after min_df/max_df filtering")
        self._vocabulary = {term: index for index, term in enumerate(kept)}
        self._idf = {
            term: math.log((1 + count) / (1 + doc_freq[term])) + 1.0 for term in kept
        }
        self._n_documents = count
        logger.debug("fitted TF-IDF vocabulary of %d terms over %d documents", len(kept), count)
        return self

    def transform_one(self, text: str) -> dict[str, float]:
        """Return the L2-normalized sparse TF-IDF vector of one text.

        Terms outside the fitted vocabulary are ignored. A text with no known terms
        gives an empty dict.
        """
        self._require_fitted()
        terms = extract_terms(text, use_bigrams=self._use_bigrams)
        weights: dict[str, float] = {}
        for term, count in terms.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = 1.0 + math.log(count) if self._sublinear_tf else float(count)
            weights[term] = tf * idf
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        if norm == 0.0:
            return {}
        return {term: weight / norm for term, weight in weights.items()}

    def transform(self, texts: Iterable[str]) -> list[dict[str, float]]:
        """Vectorize several texts. Raises :class:`NotFittedError` if unfitted."""
        self._require_fitted()
        return [self.transform_one(text) for text in texts]

    def fit_transform(self, texts: Iterable[str]) -> list[dict[str, float]]:
        """Fit on ``texts`` and return their vectors."""
        materialized = list(texts)
        self.fit(materialized)
        return self.transform(materialized)


def cosine_similarity(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Cosine similarity of two sparse vectors, in the range [-1, 1].

    Returns 0.0 when either vector is empty or has zero norm.
    """
    if not left or not right:
        return 0.0
    small, large = (left, right) if len(left) <= len(right) else (right, left)
    dot = sum(weight * large.get(term, 0.0) for term, weight in small.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def top_terms(vector: Mapping[str, float], n: int = 10) -> list[tuple[str, float]]:
    """Return the ``n`` heaviest terms, ties broken alphabetically.

    Raises:
        ValueError: If ``n`` is negative.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    ranked = sorted(vector.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:n]


__all__ = [
    "NUMBER_TOKEN",
    "NotFittedError",
    "STOPWORDS",
    "TfidfVectorizer",
    "cosine_similarity",
    "extract_terms",
    "ngrams",
    "tokenize",
    "top_terms",
]
