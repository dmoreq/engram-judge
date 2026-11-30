//! BPE tokenizer wrapper for BERT-style bi-encoder sequences.

use std::path::Path;

use tokenizers::Tokenizer;

use crate::config::EncoderConfig;
use crate::error::{Error, Result};

pub struct PromptTokenizer {
    inner: Tokenizer,
    pub cls_id: u32,
    pub sep_id: u32,
}

impl PromptTokenizer {
    pub fn load(dir: &Path, cfg: &EncoderConfig) -> Result<Self> {
        let path = dir.join("tokenizer").join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        // `tokenizer_config.json` is authoritative: it maps `cls_token` to `<bos>` and
        // `sep_token` to `<eos>` on the mmBERT/Gemma tokenizer, while `encoder/config.json`
        // advertises 1/1.
        let specials = SpecialTokens::load(dir)?;
        let cls_id = specials
            .cls
            .as_deref()
            .and_then(|name| inner.token_to_id(name))
            .or_else(|| inner.token_to_id("<cls>"))
            .or_else(|| inner.token_to_id("[CLS]"))
            .or_else(|| inner.token_to_id("<bos>"))
            .or(cfg.cls_token_id)
            .unwrap_or(1);
        let sep_id = specials
            .sep
            .as_deref()
            .and_then(|name| inner.token_to_id(name))
            .or_else(|| inner.token_to_id("<sep>"))
            .or_else(|| inner.token_to_id("[SEP]"))
            .or_else(|| inner.token_to_id("<eos>"))
            .or(cfg.sep_token_id)
            .unwrap_or(cls_id);
        Ok(Self {
            inner,
            cls_id,
            sep_id,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self.inner.encode(text, false)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// BERT-style encoding for the bi-encoder path: `[CLS] tokens [SEP]`, truncated to `max_len`.
    pub fn encode_with_specials(&self, text: &str, max_len: usize) -> Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        ids.truncate(max_len.saturating_sub(2).max(1));
        let mut out = Vec::with_capacity(ids.len() + 2);
        out.push(self.cls_id);
        out.extend(ids);
        out.push(self.sep_id);
        out.truncate(max_len);
        Ok(out)
    }
}

/// The special-token names declared by `tokenizer/tokenizer_config.json`.
struct SpecialTokens {
    cls: Option<String>,
    sep: Option<String>,
}

impl SpecialTokens {
    fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer").join("tokenizer_config.json");
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(_) => {
                return Ok(Self {
                    cls: None,
                    sep: None,
                })
            }
        };
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        Ok(Self {
            cls: field(&value, "cls_token"),
            sep: field(&value, "sep_token"),
        })
    }
}

fn field(value: &serde_json::Value, key: &str) -> Option<String> {
    let entry = value.get(key)?;
    if let Some(text) = entry.as_str() {
        return Some(text.to_string());
    }
    entry
        .get("content")
        .and_then(|content| content.as_str())
        .map(str::to_string)
}
