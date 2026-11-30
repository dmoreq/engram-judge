# Repository Agent Rules (`eg-judge` / `engram-judge`)

Binding repository conventions for `eg-judge` (`engram-judge`): an offline-first ModernBERT bi-encoder for semantic code similarity and embedding generation.

## 1. Architecture & Safety Invariants (Non-Negotiable)

- **Local-First & Zero Outbound Network**:
  - Zero outbound network access, zero background daemons, and zero Python at runtime.
  - Model weights, tokenizer, and config are loaded strictly from local disk (`--model DIR` or `$EG_JUDGE_MODEL`, defaulting to `~/.engram/judge/model`).
- **Zero Filesystem Writes (Except `bench --out`)**:
  - Runtime writes are confined strictly to `src/cli_out.rs` for explicit `bench --out FILE`.
  - Files under `src/` must never reference agent-configuration tokens (`AGENTS.md`, `CLAUDE.md`, `.claude`, `.codex`, `settings.json`, `keychain`, `credentials`, `hook_file`, `pre-commit`). Enforced by [`tests/scripts/write_path_check.sh`](tests/scripts/write_path_check.sh).
- **Rust & Dependency Discipline**:
  - Maintain MSRV `1.90` (`edition = "2021"`).
  - Zero `unsafe` code anywhere in `src/` or `tests/`.
  - Keep [`tests/scripts/allowlist.txt`](tests/scripts/allowlist.txt) synchronized with `Cargo.lock` (`bash tests/scripts/allowlist_check.sh Cargo.lock`).
  - Hard 500 LOC limit per `.rs` file, zero personal paths/secrets, and zero emojis/sparklines. Enforced by [`tests/scripts/hygiene_check.sh`](tests/scripts/hygiene_check.sh).

## 2. Codebase Layout

| Subsystem | Files | Responsibility |
|---|---|---|
| CLI & Entrypoint | [`src/cli.rs`](src/cli.rs), [`src/main.rs`](src/main.rs), [`src/run.rs`](src/run.rs), [`src/error.rs`](src/error.rs) | `clap` subcommands (`similarity`, `embed`, `serve`, `bench`, `device-info`), input validation, exit-code mapping |
| Model & Tokenizer | [`src/model/mod.rs`](src/model/mod.rs), [`src/model/encoder.rs`](src/model/encoder.rs), [`src/model/norm.rs`](src/model/norm.rs), [`src/config.rs`](src/config.rs), [`src/tokenizer.rs`](src/tokenizer.rs) | SafeTensor loading, INT8/INT4 dequantisation, ModernBERT forward pass, BERT-style tokenization |
| Bi-Encoder & Batch | [`src/bi_encoder.rs`](src/bi_encoder.rs), [`src/batch.rs`](src/batch.rs), [`src/serve.rs`](src/serve.rs), [`src/recipe.rs`](src/recipe.rs) | L2-normalised embeddings, cosine similarity, `syntax_factor`, bounded NDJSON `--stdin` and persistent `serve` loop |
| Benchmark & Output | [`src/bench.rs`](src/bench.rs), [`src/corpus.rs`](src/corpus.rs), [`src/cli_out.rs`](src/cli_out.rs), [`src/device.rs`](src/device.rs) | Latency percentiles, F1, RSS measurement, Metal/CPU selection |
| Offline Scripts & Tests | [`scripts/`](scripts/), [`tests/cli.rs`](tests/cli.rs), [`tests/corpus/`](tests/corpus/), [`tests/scripts/`](tests/scripts/) | Offline quantisation/eval scripts, CLI contract tests, static invariant gates |

## 3. Verification Commands

Run all gates before committing runtime changes:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
bash tests/scripts/allowlist_check.sh Cargo.lock
bash tests/scripts/write_path_check.sh
bash tests/scripts/hygiene_check.sh
```
