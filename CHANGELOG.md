# Changelog

All notable changes to `engram-judge` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.1.0] - 2026-11-30

### Added
- Persistent NDJSON coprocess (`eg-judge serve --model DIR [--dtype f16|f32]`) supporting both `{"text_a","text_b"}` similarity verdicts and `{"text"}` L2-normalized embeddings in one warm model session.
- `eg-judge embed --stdin` batch mode (1 MiB bounded input, ordered JSON output with `"index"`).
- Deterministic length-tier and distinct-token syntax penalty (`bi_encoder::syntax_factor`) for code similarity scoring.
- `recipe.json` threshold calibration support alongside the `owl-int4` model directory.
- Repository conventions ([AGENTS.md](AGENTS.md)) and updated [MODEL_CARD.md](MODEL_CARD.md) / [README.md](README.md).

### Changed
- Standardized bi-encoder CLI (`similarity`, `embed`, `serve`, `bench`, `device-info`) with `--dtype f16` support on Metal/CPU and shared bounded NDJSON reader (`batch::read_bounded`).
- Deduplicated `bench` command execution so the checkpoint loads once per run.

### Removed
- Sunset the experimental Laya (`noul`) head path, `judge` subcommand, and legacy Laya fixtures/training scripts.
- Removed unused `embedding` field from `SimilarityVerdict`.

## [1.0.1] - 2026-11-14

### Added
- `owl-int4` INT4 group-64 ModernBERT bi-encoder (`similarity`, `embed`, `bench`, `device-info`).
- Initial `similarity --stdin` NDJSON batch support.
