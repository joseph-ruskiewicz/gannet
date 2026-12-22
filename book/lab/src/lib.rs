use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

#[path = "../../components/topcoat_prompt/highlight.rs"]
mod prompt;

#[wasm_bindgen]
pub fn highlight(language: &str, source: &str) -> String {
    prompt::highlight(language, source).unwrap()
}

type Answer = Result<Value, Box<dyn std::error::Error>>;

include!("../target/examples.rs");

#[wasm_bindgen]
pub fn run(key: &str, dataset: &str, params: &[f64]) -> String {
    calculate(key, dataset, params)
        .unwrap_or_else(|e| json!({"error": e.to_string()}))
        .to_string()
}
