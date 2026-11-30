//! NDJSON batch input for `--stdin`: one pair or text per line, validated before
//! the model loads so a malformed request never pays the checkpoint cost.

use std::io::BufRead;

use serde::Deserialize;

use crate::error::{Error, Result};

/// Hard cap on one stdin payload. A 1 MiB NDJSON document covers the largest
/// batch the callers send and bounds memory for hostile input.
pub const MAX_STDIN_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
pub struct PairPayload {
    pub text_a: String,
    pub text_b: String,
}

#[derive(Debug, Deserialize)]
pub struct TextPayload {
    pub text: String,
}

#[derive(Deserialize)]
struct RawPair {
    text_a: Option<String>,
    text_b: Option<String>,
}

#[derive(Deserialize)]
struct RawText {
    text: Option<String>,
}

/// Reject blank pair sides with consistent error wording across CLI, `--stdin`, and `serve`.
pub fn validate_pair(first: &str, second: &str) -> Result<()> {
    if first.trim().is_empty() {
        return Err(Error::Input("the first text is empty".to_string()));
    }
    if second.trim().is_empty() {
        return Err(Error::Input("the second text is empty".to_string()));
    }
    Ok(())
}

/// Reject blank single-text input with consistent error wording across CLI, `--stdin`, and `serve`.
pub fn validate_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(Error::Input("the text is empty".to_string()));
    }
    Ok(())
}

/// Read bytes from `reader` up to `delimiter` (or EOF when `None`), storing at
/// most `cap` bytes into `out`. Returns `(bytes_read, exceeded_cap)`.
pub fn read_bounded(
    reader: &mut impl BufRead,
    delimiter: Option<u8>,
    cap: usize,
    out: &mut Vec<u8>,
) -> std::io::Result<(usize, bool)> {
    let mut read = 0usize;
    out.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok((read, read > cap));
        }
        let hit = delimiter.and_then(|d| available.iter().position(|&b| b == d));
        let chunk_len = hit.unwrap_or(available.len());
        let consume_len = hit.map_or(available.len(), |pos| pos + 1);
        read += consume_len;
        if out.len() + chunk_len <= cap {
            out.extend_from_slice(&available[..chunk_len]);
        } else if delimiter.is_none() {
            reader.consume(consume_len);
            return Ok((read, true));
        }
        reader.consume(consume_len);
        if hit.is_some() {
            return Ok((read, read > cap));
        }
    }
}

/// Read stdin up to `MAX_STDIN_BYTES` as UTF-8.
pub fn read_stdin_capped() -> Result<String> {
    let mut bytes = Vec::new();
    let mut reader = std::io::stdin().lock();
    let (_, exceeded) = read_bounded(&mut reader, None, MAX_STDIN_BYTES, &mut bytes)
        .map_err(|e| Error::Input(format!("stdin: {e}")))?;
    if exceeded {
        return Err(Error::Input("stdin exceeds the 1 MiB cap".to_string()));
    }
    String::from_utf8(bytes).map_err(|e| Error::Input(format!("stdin: {e}")))
}

/// Read stdin and parse every non-empty line as `{"text_a": "...", "text_b": "..."}`.
/// Line numbers in errors are 1-based.
pub fn read_stdin_pairs() -> Result<Vec<PairPayload>> {
    let buffer = read_stdin_capped()?;
    parse_pairs(&buffer)
}

/// Read stdin and parse every non-empty line as `{"text": "..."}`.
/// Line numbers in errors are 1-based.
pub fn read_stdin_texts() -> Result<Vec<String>> {
    let buffer = read_stdin_capped()?;
    parse_texts(&buffer)
}

fn parse_pairs(buffer: &str) -> Result<Vec<PairPayload>> {
    let mut pairs = Vec::new();
    for (offset, line) in buffer.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let number = offset + 1;
        let raw: RawPair =
            serde_json::from_str(line).map_err(|e| Error::Input(format!("line {number}: {e}")))?;
        let Some(text_a) = raw.text_a else {
            return Err(Error::Input(format!(
                "line {number}: missing field 'text_a'"
            )));
        };
        let Some(text_b) = raw.text_b else {
            return Err(Error::Input(format!(
                "line {number}: missing field 'text_b'"
            )));
        };
        validate_pair(&text_a, &text_b).map_err(|e| Error::Input(format!("line {number}: {e}")))?;
        pairs.push(PairPayload { text_a, text_b });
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
        validate_text(&text)
            .map_err(|_| Error::Input(format!("line {number}: the text is empty")))?;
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
    use std::io::Cursor;

    #[test]
    fn text_pairs_parse_in_order() {
        let buffer =
            "{\"text_a\":\"a1\",\"text_b\":\"b1\"}\n\n{\"text_a\":\"a2\",\"text_b\":\"b2\"}\n";
        let pairs = parse_pairs(buffer).unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].text_a, "a1");
        assert_eq!(pairs[1].text_b, "b2");
    }

    #[test]
    fn wrong_shape_reports_the_line_and_field() {
        let err = parse_pairs("{\"code_a\":\"a\"}\n").unwrap_err();
        assert!(
            err.to_string().contains("line 1: missing field 'text_a'"),
            "{err}"
        );
    }

    #[test]
    fn malformed_json_reports_the_line() {
        let err = parse_pairs("not json\n").unwrap_err();
        assert!(err.to_string().contains("line 1"), "{err}");
    }

    #[test]
    fn empty_input_is_an_error() {
        let err = parse_pairs("\n \n").unwrap_err();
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

    #[test]
    fn bounded_line_reader_consumes_oversized_line_and_flags_cap() {
        let mut cursor = Cursor::new(b"abcdef\nok\n");
        let mut out = Vec::new();
        let (read, exceeded) = read_bounded(&mut cursor, Some(b'\n'), 4, &mut out).unwrap();
        assert_eq!(read, 7);
        assert!(exceeded);
        let (read2, exceeded2) = read_bounded(&mut cursor, Some(b'\n'), 4, &mut out).unwrap();
        assert_eq!(read2, 3);
        assert!(!exceeded2);
        assert_eq!(out, b"ok");
    }
}
