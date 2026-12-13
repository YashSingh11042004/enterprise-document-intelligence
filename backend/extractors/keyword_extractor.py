"""Extract keywords, entities, and language statistics from text."""
import re
from collections import Counter
from typing import Any


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "this", "that",
    "these", "those", "it", "its", "as", "if", "so", "not", "no", "nor",
    "yet", "both", "either", "neither", "each", "few", "more", "most",
    "other", "some", "such", "than", "too", "very", "just", "about",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any",
}


def extract_keywords(text: str, top_n: int = 20) -> list[dict[str, Any]]:
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    filtered = [w for w in words if w not in STOPWORDS]
    counter = Counter(filtered)
    return [
        {"keyword": word, "count": count, "frequency": round(count / max(len(filtered), 1), 4)}
        for word, count in counter.most_common(top_n)
    ]


def extract_entities(text: str) -> dict[str, list[str]]:
    """Simple rule-based named entity extraction."""
    emails = list(set(re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text)))
    urls = list(set(re.findall(r"https?://[^\s<>\"{}|\\^`\[\]]+", text)))
    dates = list(set(re.findall(
        r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
        r"\d{4}-\d{2}-\d{2})\b",
        text,
    )))
    money = list(set(re.findall(r"\$\s*[\d,]+(?:\.\d{2})?|\b\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:USD|EUR|GBP|INR)\b", text)))
    phone = list(set(re.findall(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", text)))
    # Capitalized multi-word sequences (likely proper nouns)
    proper_nouns = list(set(re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text)))[:20]
    return {
        "emails": emails[:10],
        "urls": urls[:10],
        "dates": dates[:10],
        "monetary_values": money[:10],
        "phone_numbers": phone[:10],
        "proper_nouns": proper_nouns,
    }


def compute_text_stats(text: str) -> dict[str, Any]:
    words = text.split()
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    unique_words = set(w.lower() for w in words)
    avg_word_len = round(sum(len(w) for w in words) / max(len(words), 1), 2)
    avg_sentence_len = round(len(words) / max(len(sentences), 1), 2)
    # Flesch Reading Ease estimate
    syllables = sum(max(1, len(re.findall(r"[aeiou]", w.lower()))) for w in words)
    flesch = 206.835 - 1.015 * (len(words) / max(len(sentences), 1)) - 84.6 * (syllables / max(len(words), 1))
    return {
        "char_count": len(text),
        "word_count": len(words),
        "unique_word_count": len(unique_words),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
        "avg_word_length": avg_word_len,
        "avg_sentence_length_words": avg_sentence_len,
        "readability_score": round(max(0, min(100, flesch)), 1),
        "vocabulary_richness": round(len(unique_words) / max(len(words), 1), 4),
    }
