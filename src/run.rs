//! Subcommand execution: resolve inputs, load once, print one JSON line.
//!
//! `--stdin` switches to an NDJSON batch: one pair or text per line, one
//! verdict line per item, a single model load for the whole batch.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::json;

use crate::batch;
use crate::bench;
use crate::bi_encoder::BiEncoder;
use crate::cli::{Cli, Command};
use crate::corpus;
use crate::device::DevicePreference;
use crate::error::{Error, Result};
use crate::recipe::Recipe;

#[derive(Deserialize)]
struct TextRequest {
    text_a: String,
    text_b: String,
}

struct LoadConfig {
    model_dir: PathBuf,
    preference: DevicePreference,
    dtype: candle_core::DType,
    recipe: Recipe,
    show_device_info: bool,
}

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
    let recipe = match cli.recipe.as_deref() {
        Some(path) => Recipe::load(path)?,
        None => Recipe::default(),
    };
    let cfg = LoadConfig {
        model_dir,
        preference,
        dtype,
        recipe,
        show_device_info: cli.device_info,
    };
    dispatch(&cfg, &cli.command)
}

fn dispatch(cfg: &LoadConfig, command: &Command) -> Result<()> {
    match command {
        Command::DeviceInfo => device_info(&cfg.model_dir, cfg.preference, &cfg.recipe),
        Command::Similarity { .. } => similarity_command(cfg, command),
        Command::Embed { .. } => embed_command(cfg, command),
        Command::Bench { .. } => bench_command(cfg, command),
        Command::Serve { max_len } => {
            let threshold = cfg.recipe.threshold.unwrap_or(0.5);
            let mut encoder = BiEncoder::load(
                &cfg.model_dir,
                cfg.preference,
                cfg.dtype,
                threshold,
                *max_len,
            )?;
            maybe_print_device_info(cfg.show_device_info, &encoder);
            crate::serve::run(&mut encoder)
        }
    }
}

fn similarity_command(cfg: &LoadConfig, command: &Command) -> Result<()> {
    let Command::Similarity {
        text_a,
        text_b,
        text_a_file,
        text_b_file,
        stdin,
        threshold,
        max_len,
    } = command
    else {
        unreachable!("similarity_command called with another subcommand")
    };
    let threshold = threshold.or(cfg.recipe.threshold).unwrap_or(0.5);
    if *stdin {
        let pairs = batch::read_stdin_pairs()?;
        for pair in &pairs {
            checked(&pair.a, &pair.b)?;
        }
        let mut encoder = BiEncoder::load(
            &cfg.model_dir,
            cfg.preference,
            cfg.dtype,
            threshold,
            *max_len,
        )?;
        maybe_print_device_info(cfg.show_device_info, &encoder);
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
    let (first, second) = read_pair(text_a, text_b, text_a_file, text_b_file)?;
    checked(&first, &second)?;
    let mut encoder = BiEncoder::load(
        &cfg.model_dir,
        cfg.preference,
        cfg.dtype,
        threshold,
        *max_len,
    )?;
    maybe_print_device_info(cfg.show_device_info, &encoder);
    let verdict = encoder.similarity(&first, &second)?;
    println!("{}", serde_json::to_string(&verdict)?);
    Ok(())
}

fn embed_command(cfg: &LoadConfig, command: &Command) -> Result<()> {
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
        let mut encoder =
            BiEncoder::load(&cfg.model_dir, cfg.preference, cfg.dtype, 0.5, *max_len)?;
        maybe_print_device_info(cfg.show_device_info, &encoder);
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
    let mut encoder = BiEncoder::load(&cfg.model_dir, cfg.preference, cfg.dtype, 0.5, *max_len)?;
    maybe_print_device_info(cfg.show_device_info, &encoder);
    let verdict = encoder.embed_verdict(&value, None)?;
    println!("{}", serde_json::to_string(&verdict)?);
    Ok(())
}

fn bench_command(cfg: &LoadConfig, command: &Command) -> Result<()> {
    let Command::Bench {
        corpus,
        iterations,
        threshold,
        max_len,
        out,
    } = command
    else {
        unreachable!("bench_command called with another subcommand")
    };
    let pairs = corpus::load(corpus)?;
    let effective_threshold = threshold.or(cfg.recipe.threshold).unwrap_or(0.5);
    let mut encoder = BiEncoder::load(
        &cfg.model_dir,
        cfg.preference,
        cfg.dtype,
        effective_threshold,
        *max_len,
    )?;
    maybe_print_device_info(cfg.show_device_info, &encoder);
    let report = bench::run(&mut encoder, &pairs, *iterations, *threshold)?;
    let line = serde_json::to_string(&report)?;
    if let Some(path) = out {
        crate::cli_out::write_json(path, &line)?;
    }
    println!("{line}");
    Ok(())
}

fn maybe_print_device_info(enabled: bool, encoder: &BiEncoder) {
    if enabled {
        eprintln!(
            "{}",
            json!({
                "device": encoder.device_name(),
                "checkpoint": encoder.checkpoint(),
                "threshold": encoder.threshold(),
            })
        );
    }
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
    text_a: &Option<String>,
    text_b: &Option<String>,
    text_a_file: &Option<PathBuf>,
    text_b_file: &Option<PathBuf>,
) -> Result<(String, String)> {
    if text_a.is_none() && text_b.is_none() && text_a_file.is_none() && text_b_file.is_none() {
        let buffer = batch::read_stdin_capped()?;
        if buffer.trim().is_empty() {
            return Err(Error::Input(
                "no input: pass --text-a/--text-b, their *-file forms, or JSON on stdin"
                    .to_string(),
            ));
        }
        let request: TextRequest = serde_json::from_str(&buffer)?;
        return Ok((request.text_a, request.text_b));
    }
    let first = read_one(text_a, text_a_file, "first text")?;
    let second = read_one(text_b, text_b_file, "second text")?;
    Ok((first, second))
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
