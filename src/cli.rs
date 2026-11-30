//! Command line surface.

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use crate::device::DevicePreference;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum WeightDtype {
    F32,
    F16,
}

impl WeightDtype {
    pub fn to_candle(self) -> candle_core::DType {
        match self {
            Self::F32 => candle_core::DType::F32,
            Self::F16 => candle_core::DType::F16,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "eg-judge",
    version,
    about = "Offline semantic judge for engram anti-reinvention and memory verdicts"
)]
pub struct Cli {
    /// Checkpoint directory (default: $EG_JUDGE_MODEL, else ~/.engram/judge/model)
    #[arg(long, global = true, value_name = "DIR", env = "EG_JUDGE_MODEL")]
    pub model: Option<PathBuf>,
    /// Execution device
    #[arg(long, global = true, value_enum, default_value_t = DevicePreference::Auto)]
    pub device: DevicePreference,
    /// Weight dtype: f16 halves resident memory, f32 keeps reference numerics
    #[arg(long, global = true, value_enum, default_value_t = WeightDtype::F16)]
    pub dtype: WeightDtype,
    /// Calibration recipe with "threshold"
    #[arg(long, global = true, value_name = "FILE")]
    pub recipe: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Compare two texts with a bi-encoder checkpoint (cosine similarity)
    Similarity {
        /// First text passed inline
        #[arg(long, value_name = "TEXT", conflicts_with = "text_a_file")]
        text_a: Option<String>,
        /// Second text passed inline
        #[arg(long, value_name = "TEXT", conflicts_with = "text_b_file")]
        text_b: Option<String>,
        /// Read the first text from a file
        #[arg(long, value_name = "FILE")]
        text_a_file: Option<PathBuf>,
        /// Read the second text from a file
        #[arg(long, value_name = "FILE")]
        text_b_file: Option<PathBuf>,
        /// Read NDJSON pairs from stdin (one pair per line)
        #[arg(
            long,
            conflicts_with_all = ["text_a", "text_b", "text_a_file", "text_b_file"]
        )]
        stdin: bool,
        /// Cosine threshold for the duplicate call
        #[arg(long, value_name = "P")]
        threshold: Option<f32>,
        /// Token cap per side
        #[arg(long, default_value_t = crate::bi_encoder::DEFAULT_BI_MAX_LEN)]
        max_len: usize,
    },
    /// Print the pooled, L2-normalised embedding of one text or an NDJSON --stdin batch
    Embed {
        /// Text passed inline
        #[arg(long, value_name = "TEXT", conflicts_with = "text_file")]
        text: Option<String>,
        /// Read the text from a file
        #[arg(long, value_name = "FILE")]
        text_file: Option<PathBuf>,
        /// Read NDJSON texts from stdin (one `{"text": "..."}` object per line)
        #[arg(long, conflicts_with_all = ["text", "text_file"])]
        stdin: bool,
        /// Token cap
        #[arg(long, default_value_t = crate::bi_encoder::DEFAULT_BI_MAX_LEN)]
        max_len: usize,
    },
    /// Serve verdicts over a persistent stdio pipe (one request line, one
    /// verdict line, repeated until EOF)
    Serve {
        /// Token cap per side
        #[arg(long, default_value_t = crate::bi_encoder::DEFAULT_BI_MAX_LEN)]
        max_len: usize,
    },
    /// Report the selected device and recipe without loading weights
    DeviceInfo,
}
