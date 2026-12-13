//! Text statistics: char count, word count, sentence count, readability.

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct TextStats {
    pub char_count: usize,
    pub word_count: usize,
    pub sentence_count: usize,
    pub paragraph_count: usize,
    pub unique_word_count: usize,
    pub avg_word_length: f64,
    pub avg_sentence_length_words: f64,
    pub flesch_reading_ease: f64,
    pub flesch_kincaid_grade: f64,
    pub vocabulary_richness: f64,
}

pub fn compute_stats(text: &str) -> TextStats {
    let chars: Vec<char> = text.chars().collect();
    let char_count = chars.len();

    let words: Vec<&str> = text.split_whitespace().collect();
    let word_count = words.len();

    let sentences: Vec<&str> = text
        .split(|c| matches!(c, '.' | '!' | '?'))
        .filter(|s| !s.trim().is_empty())
        .collect();
    let sentence_count = sentences.len().max(1);

    let paragraphs: Vec<&str> = text
        .split("\n\n")
        .filter(|s| !s.trim().is_empty())
        .collect();
    let paragraph_count = paragraphs.len();

    let unique_words: std::collections::HashSet<String> = words
        .iter()
        .map(|w| w.to_lowercase().trim_matches(|c: char| !c.is_alphabetic()).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    let unique_word_count = unique_words.len();

    let total_word_chars: usize = words.iter().map(|w| w.len()).sum();
    let avg_word_length = if word_count > 0 {
        total_word_chars as f64 / word_count as f64
    } else {
        0.0
    };

    let avg_sentence_length_words = word_count as f64 / sentence_count as f64;

    // Syllable estimation (English heuristic)
    let syllables: usize = words.iter().map(|w| estimate_syllables(w)).sum();
    let syllables_per_word = if word_count > 0 {
        syllables as f64 / word_count as f64
    } else {
        1.0
    };

    // Flesch Reading Ease: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
    let flesch = 206.835
        - 1.015 * avg_sentence_length_words
        - 84.6 * syllables_per_word;
    let flesch_reading_ease = flesch.clamp(0.0, 100.0);

    // Flesch-Kincaid Grade Level: 0.39*(words/sentences) + 11.8*(syllables/words) - 15.59
    let fk_grade = 0.39 * avg_sentence_length_words
        + 11.8 * syllables_per_word
        - 15.59;
    let flesch_kincaid_grade = fk_grade.clamp(0.0, 20.0);

    let vocabulary_richness = if word_count > 0 {
        unique_word_count as f64 / word_count as f64
    } else {
        0.0
    };

    TextStats {
        char_count,
        word_count,
        sentence_count,
        paragraph_count,
        unique_word_count,
        avg_word_length: round2(avg_word_length),
        avg_sentence_length_words: round2(avg_sentence_length_words),
        flesch_reading_ease: round2(flesch_reading_ease),
        flesch_kincaid_grade: round2(flesch_kincaid_grade),
        vocabulary_richness: round4(vocabulary_richness),
    }
}

fn estimate_syllables(word: &str) -> usize {
    let lower = word.to_lowercase();
    let clean: String = lower.chars().filter(|c| c.is_alphabetic()).collect();
    if clean.is_empty() { return 1; }

    let vowels = "aeiou";
    let mut count = 0usize;
    let mut prev_vowel = false;

    for ch in clean.chars() {
        let is_vowel = vowels.contains(ch);
        if is_vowel && !prev_vowel {
            count += 1;
        }
        prev_vowel = is_vowel;
    }

    // Silent 'e' rule
    if clean.ends_with('e') && count > 1 {
        count = count.saturating_sub(1);
    }

    count.max(1)
}

fn round2(v: f64) -> f64 { (v * 100.0).round() / 100.0 }
fn round4(v: f64) -> f64 { (v * 10000.0).round() / 10000.0 }
