//! CLI contract: exit codes and the single-line JSON shape.
//!
//! Only paths that do not need a checkpoint run here, so the suite stays fast and
//! green on a clean clone.

use std::io::Write;
use std::process::{Command, Stdio};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_eg-judge")
}

#[test]
fn help_lists_bi_encoder_subcommands() {
    let output = Command::new(binary()).arg("--help").output().expect("run");
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("similarity"), "{text}");
    assert!(text.contains("embed"), "{text}");
    assert!(text.contains("serve"), "{text}");
    assert!(text.contains("device-info"), "{text}");
    assert!(!text.contains("bench"), "{text}");
    assert!(!text.contains("--device-info"), "{text}");
    assert!(text.contains("[default: f16]"), "{text}");
    assert!(!text.contains("judge-duplicate"), "{text}");
    assert!(!text.contains("judge-supersede"), "{text}");
}

#[test]
fn missing_model_exits_six() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--text-a",
            "fn a() {}",
            "--text-b",
            "fn b() {}",
        ])
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn empty_stdin_exits_one() {
    let output = Command::new(binary())
        .args(["similarity", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn")
        .wait_with_output()
        .expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid input"), "{stderr}");
}

/// `--stdin` must be a real flag: a valid NDJSON batch parses before the model
/// loads, so a missing checkpoint surfaces as exit 6, not a usage error.
#[test]
fn similarity_stdin_batch_reaches_model_load() {
    let mut child = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"text_a\":\"a\",\"text_b\":\"b\"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn malformed_stdin_batch_exits_one_before_model_load() {
    let mut child = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"not json\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("line 1"), "{stderr}");
}

/// The similarity stdin shape is `{"text_a","text_b"}`; legacy shapes must be rejected.
#[test]
fn similarity_stdin_rejects_non_text_shape() {
    let mut child = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"old_note\":\"o\",\"new_note\":\"n\"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("missing field 'text_a'"), "{stderr}");
}

#[test]
fn empty_batch_stdin_exits_one() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--stdin",
            "--model",
            "/nonexistent/eg-judge-model",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn")
        .wait_with_output()
        .expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("no pairs on stdin"), "{stderr}");
}

#[test]
fn bad_device_is_usage_error() {
    let output = Command::new(binary())
        .args(["device-info", "--device", "tpu"])
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(2));
}

#[test]
fn bad_threshold_is_input_error() {
    let output = Command::new(binary())
        .args([
            "similarity",
            "--text-a",
            "a",
            "--text-b",
            "b",
            "--threshold",
            "1.5",
        ])
        .arg("--model")
        .arg("/nonexistent/eg-judge-model")
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(1));
}

#[test]
fn embed_stdin_batch_reaches_model_load() {
    let mut child = Command::new(binary())
        .args(["embed", "--stdin", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"text\":\"hello\"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(6));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("model error"), "{stderr}");
}

#[test]
fn embed_stdin_malformed_and_empty_exit_one_before_model_load() {
    let mut child = Command::new(binary())
        .args(["embed", "--stdin", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"{\"text\":\"  \"}\n")
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("the text is empty"), "{stderr}");

    let empty = Command::new(binary())
        .args(["embed", "--stdin", "--model", "/nonexistent/eg-judge-model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn")
        .wait_with_output()
        .expect("wait");
    assert_eq!(empty.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&empty.stderr);
    assert!(stderr.contains("no texts on stdin"), "{stderr}");
}

#[test]
fn embed_stdin_conflicts_with_text() {
    let output = Command::new(binary())
        .args(["embed", "--stdin", "--text", "hi"])
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(2));
}
