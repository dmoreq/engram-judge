//! Subcommand execution: resolve inputs, load once, print one JSON line.
//!
//! `--stdin` switches to an NDJSON batch: one pair or text per line, one
//! verdict line per item, a single model load for the whole batch.

use std::path::{Path, PathBuf};

use serde_json::json;

use crate::batch::{self, validate_pair, validate_text, PairPayload};
use crate::bi_encoder::BiEncoder;
use crate::cli::{Cli, Command};
use crate::device::DevicePreference;
use crate::error::{Error, Result};
use crate::recipe::Recipe;

struct LoadConfig {
    model_dir: PathBuf,
    preference: DevicePreference,
    dtype: candle_core::DType,
    recipe: Recipe,
}

impl LoadConfig {
    fn load_encoder(&self, threshold: Option<f32>, max_len: usize) -> Result<BiEncoder> {
        let effective = threshold.or(self.recipe.threshold).unwrap_or(0.5);
        BiEncoder::load(
            &self.model_dir,
            self.preference,
            self.dtype,
            effective,
            max_len,
        )
    }
}

pub fn run(cli: Cli) -> Result<()> {
    let model_dir = resolve_model_dir(cli.model)?;
    let recipe = match cli.recipe.as_deref() {
        Some(path) => Recipe::load(path)?,
        None => Recipe::default(),
    };
    let cfg = LoadConfig {
        model_dir,
        preference: cli.device,
        dtype: cli.dtype.to_candle(),
        recipe,
    };
    dispatch(&cfg, &cli.command)
}

fn dispatch(cfg: &LoadConfig, command: &Command) -> Result<()> {
    match command {
        Command::DeviceInfo => device_info(&cfg.model_dir, cfg.preference, &cfg.recipe),
        Command::Similarity { .. } => similarity_command(cfg, command),
        Command::Embed { .. } => embed_command(cfg, command),
        Command::Serve { max_len } => {
            let mut encoder = cfg.load_encoder(None, *max_len)?;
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
    if *stdin {
        let pairs = batch::read_stdin_pairs()?;
        let mut encoder = cfg.load_encoder(*threshold, *max_len)?;
        let multi = pairs.len() > 1;
        for (index, pair) in pairs.iter().enumerate() {
            let mut verdict = encoder.similarity(&pair.text_a, &pair.text_b)?;
            if multi {
                verdict.index = Some(index);
            }
            println!("{}", serde_json::to_string(&verdict)?);
        }
        return Ok(());
    }
    let pair = read_pair(text_a, text_b, text_a_file, text_b_file)?;
    validate_pair(&pair.text_a, &pair.text_b)?;
    let mut encoder = cfg.load_encoder(*threshold, *max_len)?;
    let verdict = encoder.similarity(&pair.text_a, &pair.text_b)?;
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
        let mut encoder = cfg.load_encoder(None, *max_len)?;
        let multi = texts.len() > 1;
        for (index, value) in texts.iter().enumerate() {
            let verdict = encoder.embed_verdict(value, multi.then_some(index))?;
            println!("{}", serde_json::to_string(&verdict)?);
        }
        return Ok(());
    }
    let value = read_one(text, text_file, "text")?;
    validate_text(&value)?;
    let mut encoder = cfg.load_encoder(None, *max_len)?;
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
) -> Result<PairPayload> {
    if text_a.is_none() && text_b.is_none() && text_a_file.is_none() && text_b_file.is_none() {
        let buffer = batch::read_stdin_capped()?;
        if buffer.trim().is_empty() {
            return Err(Error::Input(
                "no input: pass --text-a/--text-b, their *-file forms, or JSON on stdin"
                    .to_string(),
            ));
        }
        return Ok(serde_json::from_str(&buffer)?);
    }
    let text_a = read_one(text_a, text_a_file, "first text")?;
    let text_b = read_one(text_b, text_b_file, "second text")?;
    Ok(PairPayload { text_a, text_b })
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
