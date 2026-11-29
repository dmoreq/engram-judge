//! Subcommand execution: resolve inputs, load once, print one JSON line.
//!
//! `--stdin` switches to an NDJSON batch: one pair per line, one verdict line
//! per pair, a single model load for the whole batch.

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::batch::{self, PairInput};
use crate::bench;
use crate::bi_encoder::BiEncoder;
use crate::cli::{Cli, Command};
use crate::corpus;
use crate::device::DevicePreference;
use crate::error::{Error, Result};
use crate::judge::{DuplicateRequest, Judge, Question, SupersedeRequest, TextRequest, Verdict};
use crate::recipe::Recipe;

pub fn run(cli: Cli) -> Result<()> {
    let preference = DevicePreference::parse(&cli.device).ok_or_else(|| {
        Error::Input(format!(
            "unknown device {:?}; expected auto, cpu or metal",
            cli.device
        ))
    })?;
    let dtype = match cli.dtype.as_str() {
        "f32" => candle_core::DType::F32,
        "f16" => candle_core::DType::F16,
        other => {
            return Err(Error::Input(format!(
                "unknown dtype {other:?}; expected f32 or f16"
            )))
        }
    };
    let model_dir = resolve_model_dir(cli.model)?;
    let mut recipe = match cli.recipe.as_deref() {
        Some(path) => Recipe::load(path)?,
        None => Recipe::default(),
    };
    match &cli.command {
        Command::DeviceInfo => return device_info(&model_dir, preference, &recipe),
        Command::JudgeDuplicate { threshold, .. } | Command::JudgeSupersede { threshold, .. } => {
            if let Some(value) = threshold {
                recipe.threshold = Some(*value);
            }
        }
        Command::Similarity { threshold, .. } => {
            let threshold = threshold.or(recipe.threshold).unwrap_or(0.5);
            return similarity_command(&model_dir, preference, dtype, &cli.command, threshold);
        }
        Command::Embed { .. } => {
            return embed_command(&model_dir, preference, dtype, &cli.command);
        }
        Command::Serve { max_len } => {
            let threshold = recipe.threshold.unwrap_or(0.5);
            let mut encoder = BiEncoder::load(&model_dir, preference, dtype, threshold, *max_len)?;
            return crate::serve::run(&mut encoder);
        }
        Command::Bench { threshold, .. } => {
            // The head path classifies with this threshold without loading it through
            // the validated judge/encoder constructors, so check it here.
            if let Some(value) = threshold {
                if !(0.0..=1.0).contains(value) {
                    return Err(Error::Input(format!(
                        "threshold must be in [0, 1], got {value}"
                    )));
                }
            }
        }
    }
    // Read and validate caller input before touching the checkpoint: a malformed
    // request must exit 1 without paying the load cost.
    let batch = batch_input(&cli.command)?;
    let prepared = if batch.is_some() {
        None
    } else {
        match &cli.command {
            Command::DeviceInfo | Command::Bench { .. } => None,
            _ => Some(judge_inputs(&cli.command)?),
        }
    };
    let mut judge = Judge::load(&model_dir, preference, &recipe, dtype)?;
    if cli.device_info {
        eprintln!(
            "{}",
            json!({
                "device": judge.device_name(),
                "checkpoint": judge.checkpoint(),
                "hidden_size": judge.hidden_size(),
                "temperature": judge.temperature(),
                "threshold": judge.threshold(),
            })
        );
    }
    if let Command::Bench {
        corpus,
        iterations,
        threshold,
        max_len,
        out,
    } = &cli.command
    {
        let pairs = corpus::load(corpus)?;
        let report = if judge.has_head() {
            bench::run(&mut judge, &pairs, *iterations, *threshold)?
        } else {
            let mut encoder = BiEncoder::load(
                &model_dir,
                preference,
                dtype,
                threshold.or(recipe.threshold).unwrap_or(0.5),
                *max_len,
            )?;
            bench::run_bi(&mut encoder, &pairs, *iterations, *threshold)?
        };
        let line = serde_json::to_string(&report)?;
        if let Some(path) = out {
            crate::cli_out::write_json(path, &line)?;
        }
        println!("{line}");
        return Ok(());
    }
    if let Some((question, pairs, with_logits)) = batch {
        let multi = pairs.len() > 1;
        for (index, pair) in pairs.iter().enumerate() {
            let mut verdict = judge.judge(question, &pair.a, &pair.b)?;
            if multi {
                verdict.index = Some(index);
            }
            if !with_logits {
                verdict.logits = None;
            }
            print_verdict(&verdict)?;
        }
        return Ok(());
    }
    let (question, first, second, with_logits) =
        prepared.expect("judge commands always prepare their input");
    let mut verdict = judge.judge(question, &first, &second)?;
    if !with_logits {
        verdict.logits = None;
    }
    print_verdict(&verdict)
}

/// Parse `--stdin` NDJSON for the head-path subcommands. `similarity` handles
/// its own batch inside `similarity_command` because it loads the bi-encoder.
fn batch_input(command: &Command) -> Result<Option<(Question, Vec<PairInput>, bool)>> {
    let (question, kind, with_logits) = match command {
        Command::JudgeDuplicate {
            stdin: true,
            with_logits,
            ..
        } => (Question::Duplicate, "code", *with_logits),
        Command::JudgeSupersede {
            stdin: true,
            with_logits,
            ..
        } => (Question::Supersede, "note", *with_logits),
        _ => return Ok(None),
    };
    let pairs = batch::read_stdin_pairs(kind)?;
    for pair in &pairs {
        checked(&pair.a, &pair.b)?;
    }
    Ok(Some((question, pairs, with_logits)))
}

fn judge_inputs(command: &Command) -> Result<(Question, String, String, bool)> {
    match command {
        Command::JudgeDuplicate {
            code_a,
            code_b,
            code_a_file,
            code_b_file,
            with_logits,
            ..
        } => {
            let (first, second) = read_pair(
                code_a,
                code_b,
                code_a_file,
                code_b_file,
                "--code-a/--code-b",
                "code",
            )?;
            checked(&first, &second)?;
            Ok((Question::Duplicate, first, second, *with_logits))
        }
        Command::JudgeSupersede {
            old_note,
            new_note,
            old_note_file,
            new_note_file,
            with_logits,
            ..
        } => {
            let (first, second) = read_pair(
                old_note,
                new_note,
                old_note_file,
                new_note_file,
                "--old-note/--new-note",
                "note",
            )?;
            checked(&first, &second)?;
            Ok((Question::Supersede, first, second, *with_logits))
        }
        Command::DeviceInfo
        | Command::Bench { .. }
        | Command::Similarity { .. }
        | Command::Embed { .. }
        | Command::Serve { .. } => {
            unreachable!("not a judge command")
        }
    }
}

fn similarity_command(
    dir: &Path,
    preference: DevicePreference,
    dtype: candle_core::DType,
    command: &Command,
    threshold: f32,
) -> Result<()> {
    let Command::Similarity {
        text_a,
        text_b,
        text_a_file,
        text_b_file,
        stdin,
        max_len,
        ..
    } = command
    else {
        unreachable!("similarity_command called with another subcommand")
    };
    if *stdin {
        let pairs = batch::read_stdin_pairs("text")?;
        for pair in &pairs {
            checked(&pair.a, &pair.b)?;
        }
        let mut encoder = BiEncoder::load(dir, preference, dtype, threshold, *max_len)?;
        let multi = pairs.len() > 1;
        for (index, pair) in pairs.iter().enumerate() {
            let mut verdict = encoder.similarity(&pair.a, &pair.b)?;
            if multi {
                verdict.index = Some(index);
            }
            println!("{}", serde_json::to_string(&verdict)?);
        }
        return Ok(());
    }
    let (first, second) = read_pair(
        text_a,
        text_b,
        text_a_file,
        text_b_file,
        "--text-a/--text-b",
        "text",
    )?;
    checked(&first, &second)?;
    let mut encoder = BiEncoder::load(dir, preference, dtype, threshold, *max_len)?;
    let verdict = encoder.similarity(&first, &second)?;
    println!("{}", serde_json::to_string(&verdict)?);
    Ok(())
}

fn embed_command(
    dir: &Path,
    preference: DevicePreference,
    dtype: candle_core::DType,
    command: &Command,
) -> Result<()> {
    let Command::Embed {
        text,
        text_file,
        stdin,
        max_len,
    } = command
    else {
        unreachable!("embed_command called with another subcommand")
    };
    if *stdin {
        let texts = batch::read_stdin_texts()?;
        let mut encoder = BiEncoder::load(dir, preference, dtype, 0.5, *max_len)?;
        let multi = texts.len() > 1;
        for (index, value) in texts.iter().enumerate() {
            let verdict = encoder.embed_verdict(value, multi.then_some(index))?;
            println!("{}", serde_json::to_string(&verdict)?);
        }
        return Ok(());
    }
    let value = read_one(text, text_file, "text")?;
    if value.trim().is_empty() {
        return Err(Error::Input("the text is empty".to_string()));
    }
    let mut encoder = BiEncoder::load(dir, preference, dtype, 0.5, *max_len)?;
    let verdict = encoder.embed_verdict(&value, None)?;
    println!("{}", serde_json::to_string(&verdict)?);
    Ok(())
}

fn device_info(dir: &Path, preference: DevicePreference, recipe: &Recipe) -> Result<()> {
    let choice = crate::device::DeviceChoice::select(preference)?;
    println!(
        "{}",
        json!({
            "device": choice.name,
            "model": dir.display().to_string(),
            "recipe_threshold": recipe.threshold,
            "recipe_temperature": recipe.temperature,
        })
    );
    Ok(())
}

fn print_verdict(verdict: &Verdict) -> Result<()> {
    let line = serde_json::to_string(verdict)?;
    println!("{line}");
    Ok(())
}

fn resolve_model_dir(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir);
    }
    if let Ok(dir) = std::env::var("EG_JUDGE_MODEL") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    let home = std::env::var("HOME")
        .map_err(|_| Error::Input("HOME is unset; pass --model".to_string()))?;
    Ok(PathBuf::from(home)
        .join(".engram")
        .join("judge")
        .join("model"))
}

/// Resolve inline flags, `*-file` flags, or (as the last resort) a single JSON
/// pair on stdin. `--stdin` batches go through `batch::read_stdin_pairs`.
fn read_pair(
    first_inline: &Option<String>,
    second_inline: &Option<String>,
    first_file: &Option<PathBuf>,
    second_file: &Option<PathBuf>,
    flags: &str,
    kind: &str,
) -> Result<(String, String)> {
    if first_inline.is_none()
        && second_inline.is_none()
        && first_file.is_none()
        && second_file.is_none()
    {
        let mut buffer = String::new();
        std::io::stdin()
            .read_to_string(&mut buffer)
            .map_err(|e| Error::Input(format!("stdin: {e}")))?;
        if buffer.trim().is_empty() {
            return Err(Error::Input(format!(
                "no input: pass {flags}, their *-file forms, or JSON on stdin"
            )));
        }
        return match kind {
            "code" => {
                let request: DuplicateRequest = serde_json::from_str(&buffer)?;
                Ok((request.code_a, request.code_b))
            }
            "note" => {
                let request: SupersedeRequest = serde_json::from_str(&buffer)?;
                Ok((request.old_note, request.new_note))
            }
            _ => {
                let request: TextRequest = serde_json::from_str(&buffer)?;
                Ok((request.text_a, request.text_b))
            }
        };
    }
    let first = read_one(first_inline, first_file, first_label(kind))?;
    let second = read_one(second_inline, second_file, second_label(kind))?;
    Ok((first, second))
}

fn first_label(kind: &str) -> &'static str {
    match kind {
        "code" => "snippet A",
        "note" => "old note",
        _ => "first text",
    }
}

fn second_label(kind: &str) -> &'static str {
    match kind {
        "code" => "snippet B",
        "note" => "new note",
        _ => "second text",
    }
}

fn read_one(inline: &Option<String>, file: &Option<PathBuf>, label: &str) -> Result<String> {
    if let Some(text) = inline {
        return Ok(text.clone());
    }
    if let Some(path) = file {
        return std::fs::read_to_string(path)
            .map_err(|e| Error::Input(format!("{}: {e}", path.display())));
    }
    Err(Error::Input(format!(
        "missing {label}: pass the inline flag or its *-file form"
    )))
}

fn checked<'a>(first: &'a str, second: &'a str) -> Result<(&'a str, &'a str)> {
    if first.trim().is_empty() {
        return Err(Error::Input("the first text is empty".to_string()));
    }
    if second.trim().is_empty() {
        return Err(Error::Input("the second text is empty".to_string()));
    }
    Ok((first, second))
}
