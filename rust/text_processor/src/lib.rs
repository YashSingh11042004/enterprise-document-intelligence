//! Text analysis library — word frequency, sentence detection, readability, entities.

use std::collections::HashMap;

pub mod analyzer;
pub mod extractor;
pub mod stats;

pub use analyzer::analyze_text;
pub use extractor::extract_entities;
pub use stats::TextStats;

/// Full analysis result returned as JSON.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct AnalysisResult {
    pub stats: stats::TextStats,
    pub keywords: Vec<KeywordEntry>,
    pub entities: extractor::Entities,
    pub sentences: Vec<String>,
    pub language_hint: String,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct KeywordEntry {
    pub word: String,
    pub count: usize,
    pub tf: f64,
}

pub fn run_full_analysis(text: &str, top_n: usize) -> AnalysisResult {
    let stats = stats::compute_stats(text);
    let keywords = top_keywords(text, top_n);
    let entities = extractor::extract_entities(text);
    let sentences = split_sentences(text, 5);
    let language_hint = detect_language_hint(text);

    AnalysisResult { stats, keywords, entities, sentences, language_hint }
}

pub fn top_keywords(text: &str, top_n: usize) -> Vec<KeywordEntry> {
    const STOPWORDS: &[&str] = &[
        "the","a","an","is","are","was","were","in","on","at","to","for","of",
        "with","by","and","or","but","not","this","that","it","its","as","if",
        "be","been","being","have","has","had","do","does","did","will","would",
        "could","should","from","into","through","about","their","they","we",
        "our","your","my","his","her","its","also","than","then","there","these",
        "those","when","where","which","who","whom","what","how","why","can",
    ];

    let mut freq: HashMap<String, usize> = HashMap::new();
    for word in text.split_whitespace() {
        let clean: String = word.chars()
            .filter(|c| c.is_alphabetic())
            .collect::<String>()
            .to_lowercase();
        if clean.len() >= 3 && !STOPWORDS.contains(&clean.as_str()) {
            *freq.entry(clean).or_insert(0) += 1;
        }
    }

    let total_words = freq.values().sum::<usize>().max(1);
    let mut sorted: Vec<(String, usize)> = freq.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1));
    sorted.truncate(top_n);

    sorted.into_iter().map(|(word, count)| KeywordEntry {
        tf: (count as f64) / (total_words as f64),
        word,
        count,
    }).collect()
}

pub fn split_sentences(text: &str, max: usize) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut buf = String::new();

    for ch in text.chars() {
        buf.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let s = buf.trim().to_string();
            if !s.is_empty() {
                sentences.push(s);
                if sentences.len() >= max { break; }
            }
            buf.clear();
        }
    }
    sentences
}

pub fn detect_language_hint(text: &str) -> String {
    // Simple heuristic — count common English vs other patterns
    let english_patterns = ["the ", "and ", "is ", "are ", "was "];
    let en_count: usize = english_patterns.iter()
        .map(|p| text.to_lowercase().matches(p).count())
        .sum();
    if en_count > 5 { "en".to_string() } else { "unknown".to_string() }
}
