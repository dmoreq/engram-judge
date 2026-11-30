//! `eg-judge`: offline semantic judge for engram backed by a local bi-encoder checkpoint.

pub mod batch;
pub mod bench;
pub mod bi_encoder;
pub mod cli;
pub mod cli_out;
pub mod config;
pub mod corpus;
pub mod device;
pub mod error;
pub mod model;
pub mod recipe;
pub mod run;
pub mod serve;
pub mod tokenizer;

pub use error::{Error, Result};
