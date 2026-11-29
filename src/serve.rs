//! Persistent stdio coprocess for the MCP server path: the checkpoint loads
//! once and every request line answers in place, removing the per-call
//! process spawn and Metal warm-up from multi-call sessions.
//!
//! Protocol: one NDJSON request per stdin line (`{"text_a": "...",
//! "text_b": "..."}`), one NDJSON verdict line per request on stdout, flushed
//! immediately. EOF ends the session with exit 0. A malformed line answers
//! with a `decision: "error"` verdict and keeps the session alive — one bad
//! request must never kill the pipe for the callers behind it.

use std::io::{BufRead, Write};

use serde_json::json;

use crate::bi_encoder::BiEncoder;
use crate::error::{Error, Result};

/// Upper bound on one request line. Lines beyond it answer `error` instead of
/// growing memory without bound.
const MAX_LINE_BYTES: usize = 256 * 1024;

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum ServeRequest {
    Similarity { text_a: String, text_b: String },
    Embed { text: String },
}

/// Parse and validate one request line without touching the model: pure
/// protocol handling, testable without a checkpoint.
pub fn parse_request(line: &str) -> Result<ServeRequest> {
    if line.is_empty() {
        return Err(Error::Input("empty request line".into()));
    }
    if line.len() > MAX_LINE_BYTES {
        return Err(Error::Input(format!(
            "request line exceeds the {}-byte cap",
            MAX_LINE_BYTES
        )));
    }
    let request: ServeRequest =
        serde_json::from_str(line).map_err(|e| Error::Input(format!("request line: {e}")))?;
    match &request {
        ServeRequest::Similarity { text_a, text_b } => {
            if text_a.trim().is_empty() {
                return Err(Error::Input("the first text is empty".into()));
            }
            if text_b.trim().is_empty() {
                return Err(Error::Input("the second text is empty".into()));
            }
        }
        ServeRequest::Embed { text } => {
            if text.trim().is_empty() {
                return Err(Error::Input("the text is empty".into()));
            }
        }
    }
    Ok(request)
}

/// Run the serve loop. Returns when stdin closes or a fatal I/O error occurs;
/// per-request failures answer as error verdicts and never break the session.
/// The per-side token cap is fixed at encoder construction.
pub fn run(encoder: &mut BiEncoder) -> Result<()> {
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut raw = Vec::new();
    loop {
        raw.clear();
        let read = read_line_capped(&mut reader, &mut raw)?;
        if read == 0 {
            return Ok(());
        }
        let line = String::from_utf8_lossy(&raw);
        let verdict = match parse_request(line.trim()) {
            Ok(ServeRequest::Similarity { text_a, text_b }) => {
                serde_json::to_value(encoder.similarity(&text_a, &text_b)?)?
            }
            Ok(ServeRequest::Embed { text }) => {
                serde_json::to_value(encoder.embed_verdict(&text, None)?)?
            }
            Err(err) => json!({
                "decision": "error",
                "error": err.to_string(),
            }),
        };
        writeln!(out, "{verdict}")?;
        out.flush()?;
    }
}

/// Read one line with a byte cap: past the cap the line is consumed and
/// returned truncated rather than growing the buffer without limit.
fn read_line_capped(reader: &mut impl BufRead, bytes: &mut Vec<u8>) -> std::io::Result<usize> {
    let mut read = 0usize;
    bytes.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(read);
        }
        match available.iter().position(|&b| b == b'\n') {
            Some(newline) => {
                read += newline + 1;
                if read <= MAX_LINE_BYTES {
                    bytes.extend_from_slice(&available[..newline]);
                }
                reader.consume(newline + 1);
                return Ok(read);
            }
            None => {
                read += available.len();
                if read <= MAX_LINE_BYTES {
                    bytes.extend_from_slice(available);
                }
                let len = available.len();
                reader.consume(len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_line_is_rejected() {
        let err = parse_request("").unwrap_err();
        assert!(err.to_string().contains("empty request line"), "{err}");
    }

    #[test]
    fn malformed_json_names_the_problem() {
        let err = parse_request("not json").unwrap_err();
        assert!(err.to_string().contains("request line"), "{err}");
    }

    #[test]
    fn incomplete_request_is_rejected() {
        let err = parse_request("{\"text_a\":\"a\"}").unwrap_err();
        assert!(err.to_string().contains("request line"), "{err}");
    }

    #[test]
    fn blank_texts_are_rejected_like_the_one_shot_paths() {
        let err = parse_request("{\"text_a\":\" \",\"text_b\":\"b\"}").unwrap_err();
        assert!(err.to_string().contains("first text is empty"), "{err}");
        let err = parse_request("{\"text_a\":\"a\",\"text_b\":\"\"}").unwrap_err();
        assert!(err.to_string().contains("second text is empty"), "{err}");
        let err = parse_request("{\"text\":\"  \"}").unwrap_err();
        assert!(err.to_string().contains("the text is empty"), "{err}");
    }

    #[test]
    fn valid_request_parses_both_sides() {
        let request = parse_request("{\"text_a\":\"a1\",\"text_b\":\"b1\"}").unwrap();
        match request {
            ServeRequest::Similarity { text_a, text_b } => {
                assert_eq!(text_a, "a1");
                assert_eq!(text_b, "b1");
            }
            ServeRequest::Embed { .. } => panic!("expected Similarity"),
        }
    }

    #[test]
    fn valid_embed_request_parses() {
        let request = parse_request("{\"text\":\"hello\"}").unwrap();
        match request {
            ServeRequest::Embed { text } => assert_eq!(text, "hello"),
            ServeRequest::Similarity { .. } => panic!("expected Embed"),
        }
    }
}
