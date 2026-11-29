//! NDJSON batch input for `--stdin`: one pair per line, validated before the
//! model loads so a malformed request never pays the checkpoint cost.

use serde::Deserialize;

use crate::error::{Error, Result};

/// Hard cap on one stdin payload. A 1 MiB NDJSON document covers the largest
/// batch the callers send and bounds memory for hostile input.
pub const MAX_STDIN_BYTES: usize = 1024 * 1024;

/// One generic pair: the caller maps `a`/`b` onto its own field names.
#[derive(Debug)]
pub struct PairInput {
    pub a: String,
    pub b: String,
}

#[derive(Deserialize)]
struct RawPair {
    code_a: Option<String>,
    code_b: Option<String>,
    old_note: Option<String>,
    new_note: Option<String>,
    text_a: Option<String>,
    text_b: Option<String>,
}

#[derive(Deserialize)]
struct RawText {
    text: Option<String>,
}

/// Read stdin and parse every non-empty line as one pair for `kind`
/// (`code`, `note`, or `text`). Line numbers in errors are 1-based.
pub fn read_stdin_pairs(kind: &str) -> Result<Vec<PairInput>> {
    let buffer = read_stdin_capped()?;
    parse_pairs(&buffer, kind)
}

/// Read stdin and parse every non-empty line as `{"text": "..."}`.
/// Line numbers in errors are 1-based.
pub fn read_stdin_texts() -> Result<Vec<String>> {
    let buffer = read_stdin_capped()?;
    parse_texts(&buffer)
}

fn read_stdin_capped() -> Result<String> {
    use std::io::Read;
    let mut bytes = Vec::new();
    {
        let handle = std::io::stdin().lock();
        handle
            .take((MAX_STDIN_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::Input(format!("stdin: {e}")))?;
    }
    if bytes.len() > MAX_STDIN_BYTES {
        return Err(Error::Input("stdin exceeds the 1 MiB cap".to_string()));
    }
    String::from_utf8(bytes).map_err(|e| Error::Input(format!("stdin: {e}")))
}

fn parse_pairs(buffer: &str, kind: &str) -> Result<Vec<PairInput>> {
    let mut pairs = Vec::new();
    for (offset, line) in buffer.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let number = offset + 1;
        let raw: RawPair =
            serde_json::from_str(line).map_err(|e| Error::Input(format!("line {number}: {e}")))?;
        let (a, b, a_field, b_field) = match kind {
            "code" => (raw.code_a, raw.code_b, "code_a", "code_b"),
            "note" => (raw.old_note, raw.new_note, "old_note", "new_note"),
            _ => (raw.text_a, raw.text_b, "text_a", "text_b"),
        };
        let Some(a) = a else {
            return Err(Error::Input(format!(
                "line {number}: missing field '{a_field}'"
            )));
        };
        let Some(b) = b else {
            return Err(Error::Input(format!(
                "line {number}: missing field '{b_field}'"
            )));
        };
        pairs.push(PairInput { a, b });
    }
    if pairs.is_empty() {
        return Err(Error::Input("no pairs on stdin".to_string()));
    }
    Ok(pairs)
}

fn parse_texts(buffer: &str) -> Result<Vec<String>> {
    let mut texts = Vec::new();
    for (offset, line) in buffer.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let number = offset + 1;
        let raw: RawText =
            serde_json::from_str(line).map_err(|e| Error::Input(format!("line {number}: {e}")))?;
        let Some(text) = raw.text else {
            return Err(Error::Input(format!("line {number}: missing field 'text'")));
        };
        if text.trim().is_empty() {
            return Err(Error::Input(format!("line {number}: the text is empty")));
        }
        texts.push(text);
    }
    if texts.is_empty() {
        return Err(Error::Input("no texts on stdin".to_string()));
    }
    Ok(texts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_pairs_parse_in_order() {
        let buffer =
            "{\"text_a\":\"a1\",\"text_b\":\"b1\"}\n\n{\"text_a\":\"a2\",\"text_b\":\"b2\"}\n";
        let pairs = parse_pairs(buffer, "text").unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].a, "a1");
        assert_eq!(pairs[1].b, "b2");
    }

    #[test]
    fn note_pairs_parse_old_and_new() {
        let buffer = "{\"old_note\":\"o\",\"new_note\":\"n\"}\n";
        let pairs = parse_pairs(buffer, "note").unwrap();
        assert_eq!(pairs[0].a, "o");
        assert_eq!(pairs[0].b, "n");
    }

    #[test]
    fn wrong_shape_reports_the_line_and_field() {
        let err = parse_pairs("{\"code_a\":\"a\"}\n", "text").unwrap_err();
        assert!(
            err.to_string().contains("line 1: missing field 'text_a'"),
            "{err}"
        );
    }

    #[test]
    fn malformed_json_reports_the_line() {
        let err = parse_pairs("not json\n", "code").unwrap_err();
        assert!(err.to_string().contains("line 1"), "{err}");
    }

    #[test]
    fn empty_input_is_an_error() {
        let err = parse_pairs("\n \n", "code").unwrap_err();
        assert!(err.to_string().contains("no pairs on stdin"), "{err}");
    }

    #[test]
    fn texts_parse_in_order() {
        let buffer = "{\"text\":\"first\"}\n\n{\"text\":\"second\"}\n";
        let texts = parse_texts(buffer).unwrap();
        assert_eq!(texts, vec!["first", "second"]);
    }

    #[test]
    fn texts_reject_missing_field_and_blank_text() {
        let err = parse_texts("{\"text_a\":\"a\"}\n").unwrap_err();
        assert!(
            err.to_string().contains("line 1: missing field 'text'"),
            "{err}"
        );
        let err = parse_texts("{\"text\":\"  \"}\n").unwrap_err();
        assert!(
            err.to_string().contains("line 1: the text is empty"),
            "{err}"
        );
        let err = parse_texts("\n \n").unwrap_err();
        assert!(err.to_string().contains("no texts on stdin"), "{err}");
    }
}
