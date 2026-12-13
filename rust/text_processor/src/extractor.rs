//! Named entity extraction using rule-based pattern matching.

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct Entities {
    pub emails: Vec<String>,
    pub urls: Vec<String>,
    pub dates: Vec<String>,
    pub monetary_values: Vec<String>,
    pub phone_numbers: Vec<String>,
    pub proper_nouns: Vec<String>,
    pub numbers: Vec<String>,
}

pub fn extract_entities(text: &str) -> Entities {
    Entities {
        emails: extract_emails(text),
        urls: extract_urls(text),
        dates: extract_dates(text),
        monetary_values: extract_money(text),
        phone_numbers: extract_phones(text),
        proper_nouns: extract_proper_nouns(text),
        numbers: extract_numbers(text),
    }
}

fn extract_emails(text: &str) -> Vec<String> {
    let mut results = std::collections::HashSet::new();
    for token in text.split_whitespace() {
        let clean = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '@' && c != '.' && c != '_' && c != '-');
        if clean.contains('@') && clean.contains('.') {
            let parts: Vec<&str> = clean.split('@').collect();
            if parts.len() == 2 && !parts[0].is_empty() && parts[1].contains('.') {
                results.insert(clean.to_lowercase());
            }
        }
    }
    let mut v: Vec<String> = results.into_iter().collect();
    v.truncate(10);
    v
}

fn extract_urls(text: &str) -> Vec<String> {
    let mut results = Vec::new();
    for token in text.split_whitespace() {
        if token.starts_with("http://") || token.starts_with("https://") || token.starts_with("www.") {
            let url = token.trim_matches(|c: char| matches!(c, ',' | '.' | ')' | ']' | '>'));
            results.push(url.to_string());
            if results.len() >= 10 { break; }
        }
    }
    results
}

fn extract_dates(text: &str) -> Vec<String> {
    // Simple pattern: look for common date formats
    let mut dates = std::collections::HashSet::new();
    let months = ["january","february","march","april","may","june","july",
                  "august","september","october","november","december",
                  "jan","feb","mar","apr","jun","jul","aug","sep","oct","nov","dec"];

    let words: Vec<&str> = text.split_whitespace().collect();
    for (i, word) in words.iter().enumerate() {
        let lower = word.to_lowercase().trim_matches(|c: char| !c.is_alphabetic()).to_string();
        if months.contains(&lower.as_str()) && i + 1 < words.len() {
            let next = words[i + 1].trim_matches(|c: char| !c.is_alphanumeric());
            if next.chars().all(|c| c.is_ascii_digit() || c == ',') {
                let date = if i + 2 < words.len() {
                    let year = words[i + 2].trim_matches(|c: char| !c.is_ascii_digit());
                    format!("{} {} {}", word, next, year)
                } else {
                    format!("{} {}", word, next)
                };
                dates.insert(date);
            }
        }
        // Numeric dates: MM/DD/YYYY or YYYY-MM-DD
        if word.contains('/') || word.contains('-') {
            let parts: Vec<&str> = word.split(|c| c == '/' || c == '-').collect();
            if parts.len() == 3 && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())) {
                dates.insert(word.to_string());
            }
        }
    }
    let mut v: Vec<String> = dates.into_iter().collect();
    v.truncate(10);
    v
}

fn extract_money(text: &str) -> Vec<String> {
    let mut results = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '$' || ch == '€' || ch == '£' || ch == '₹' {
            let mut amount = ch.to_string();
            while let Some(&next) = chars.peek() {
                if next.is_ascii_digit() || next == ',' || next == '.' {
                    amount.push(next);
                    chars.next();
                } else { break; }
            }
            if amount.len() > 1 { results.push(amount); }
        }
        if results.len() >= 10 { break; }
    }
    results
}

fn extract_phones(text: &str) -> Vec<String> {
    let mut results = Vec::new();
    for token in text.split_whitespace() {
        let digits: String = token.chars().filter(|c| c.is_ascii_digit()).collect();
        if (digits.len() == 10 || digits.len() == 11)
            && (token.contains('-') || token.contains('(') || token.contains('+'))
        {
            results.push(token.trim_matches(|c: char| !c.is_ascii_digit() && c != '+').to_string());
            if results.len() >= 5 { break; }
        }
    }
    results
}

fn extract_proper_nouns(text: &str) -> Vec<String> {
    let mut results = std::collections::HashSet::new();
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut i = 0;
    while i < words.len() {
        let w = words[i].trim_matches(|c: char| !c.is_alphabetic());
        if w.len() >= 2 && w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
            let mut phrase = w.to_string();
            let mut j = i + 1;
            while j < words.len() {
                let next = words[j].trim_matches(|c: char| !c.is_alphabetic());
                if next.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) && next.len() >= 2 {
                    phrase.push(' ');
                    phrase.push_str(next);
                    j += 1;
                } else { break; }
            }
            if phrase.split_whitespace().count() >= 2 {
                results.insert(phrase);
            }
            i = j;
        } else { i += 1; }
    }
    let mut v: Vec<String> = results.into_iter().collect();
    v.truncate(20);
    v
}

fn extract_numbers(text: &str) -> Vec<String> {
    let mut results = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() || (ch == '.' && !current.is_empty()) {
            current.push(ch);
        } else {
            if current.len() >= 2 {
                results.push(current.clone());
                if results.len() >= 20 { break; }
            }
            current.clear();
        }
    }
    results
}
