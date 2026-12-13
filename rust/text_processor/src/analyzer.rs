//! High-level text analysis orchestration.

use crate::{run_full_analysis, AnalysisResult};

/// Analyze text and return a structured result.
/// Called by main.rs and usable as a library function.
pub fn analyze_text(text: &str, top_n: usize) -> AnalysisResult {
    run_full_analysis(text, top_n)
}

/// Compute TF-IDF-like scores for a collection of documents.
/// Returns keyword → score mapping for each document.
pub fn tfidf_keywords(documents: &[&str], top_n: usize) -> Vec<Vec<(String, f64)>> {
    use std::collections::HashMap;

    let doc_count = documents.len() as f64;
    if doc_count == 0.0 { return vec![]; }

    // Count document frequency for each term
    let mut df: HashMap<String, usize> = HashMap::new();
    let term_freqs: Vec<HashMap<String, usize>> = documents.iter().map(|doc| {
        let mut tf = HashMap::new();
        for word in doc.split_whitespace() {
            let w: String = word.chars().filter(|c| c.is_alphabetic()).collect::<String>().to_lowercase();
            if w.len() >= 3 {
                *tf.entry(w).or_insert(0) += 1;
            }
        }
        for term in tf.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
        tf
    }).collect();

    term_freqs.iter().map(|tf| {
        let total_terms = tf.values().sum::<usize>().max(1) as f64;
        let mut scores: Vec<(String, f64)> = tf.iter().map(|(term, &count)| {
            let term_tf = count as f64 / total_terms;
            let idf = (doc_count / (*df.get(term).unwrap_or(&1) as f64)).ln() + 1.0;
            (term.clone(), term_tf * idf)
        }).collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(top_n);
        scores
    }).collect()
}

/// Detect potential document type from content patterns.
pub fn classify_document_type(text: &str) -> &'static str {
    let lower = text.to_lowercase();
    if lower.contains("invoice") || lower.contains("bill to") || lower.contains("total amount") {
        "invoice"
    } else if lower.contains("agreement") || lower.contains("hereby") || lower.contains("parties") {
        "contract"
    } else if lower.contains("abstract") || lower.contains("methodology") || lower.contains("conclusion") {
        "research_paper"
    } else if lower.contains("dear") && lower.contains("sincerely") {
        "letter"
    } else if lower.contains("resume") || lower.contains("curriculum vitae") || lower.contains("work experience") {
        "resume"
    } else if lower.contains("executive summary") || lower.contains("findings") || lower.contains("recommendations") {
        "report"
    } else {
        "document"
    }
}
