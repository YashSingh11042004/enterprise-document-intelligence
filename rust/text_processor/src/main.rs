//! Enterprise Document Intelligence — Rust Text Processor CLI
//!
//! Usage:
//!   echo "text here" | text_processor [--top-n N] [--mode MODE]
//!   text_processor --file path/to/text.txt --top-n 20 --mode full
//!
//! Modes: full | stats | keywords | entities | classify
//! Output: JSON to stdout

use std::io::{self, Read};
use text_processor_lib::{
    analyzer::{analyze_text, classify_document_type},
    top_keywords,
    stats::compute_stats,
    extractor::extract_entities,
};

#[derive(Debug)]
struct Args {
    mode: String,
    top_n: usize,
    file: Option<String>,
    pretty: bool,
}

fn parse_args() -> Args {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "full".to_string();
    let mut top_n = 20usize;
    let mut file = None;
    let mut pretty = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" | "-m" => { i += 1; if i < args.len() { mode = args[i].clone(); } }
            "--top-n" | "-n" => { i += 1; if i < args.len() { top_n = args[i].parse().unwrap_or(20); } }
            "--file" | "-f" => { i += 1; if i < args.len() { file = Some(args[i].clone()); } }
            "--pretty" | "-p" => { pretty = true; }
            "--help" | "-h" => { print_help(); std::process::exit(0); }
            _ => {}
        }
        i += 1;
    }
    Args { mode, top_n, file, pretty }
}

fn print_help() {
    eprintln!(
        "text_processor — Enterprise Document Intelligence Text Analyzer\n\
         \n\
         USAGE:\n\
         \  echo 'text' | text_processor [OPTIONS]\n\
         \  text_processor --file doc.txt [OPTIONS]\n\
         \n\
         OPTIONS:\n\
         \  --mode, -m    Analysis mode: full|stats|keywords|entities|classify  [default: full]\n\
         \  --top-n, -n   Number of top keywords to return                      [default: 20]\n\
         \  --file, -f    Read input from file instead of stdin\n\
         \  --pretty, -p  Pretty-print JSON output\n\
         \  --help, -h    Show this message"
    );
}

fn read_input(file: Option<&str>) -> Result<String, io::Error> {
    match file {
        Some(path) => std::fs::read_to_string(path),
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
    }
}

fn main() {
    let args = parse_args();

    let text = match read_input(args.file.as_deref()) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Error reading input: {e}");
            std::process::exit(1);
        }
    };

    let result: serde_json::Value = match args.mode.as_str() {
        "stats" => {
            let s = compute_stats(&text);
            serde_json::to_value(s).unwrap()
        }
        "keywords" => {
            let kw = top_keywords(&text, args.top_n);
            serde_json::json!({ "keywords": kw, "top_n": args.top_n })
        }
        "entities" => {
            let ent = extract_entities(&text);
            serde_json::to_value(ent).unwrap()
        }
        "classify" => {
            let doc_type = classify_document_type(&text);
            serde_json::json!({ "document_type": doc_type })
        }
        "full" | _ => {
            let analysis = analyze_text(&text, args.top_n);
            let doc_type = classify_document_type(&text);
            let mut v = serde_json::to_value(analysis).unwrap();
            v["document_type"] = serde_json::Value::String(doc_type.to_string());
            v
        }
    };

    let output = if args.pretty {
        serde_json::to_string_pretty(&result).unwrap()
    } else {
        serde_json::to_string(&result).unwrap()
    };

    println!("{output}");
}
