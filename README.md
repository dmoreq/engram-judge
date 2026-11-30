# engram-judge

Offline semantic judge for `engram`'s gray-zone code similarity and embedding tasks.

The binary, `eg-judge`, runs a local ModernBERT bi-encoder on Metal or the CPU, with no network,
no daemon, and no Python at runtime. One JSON line per call.

## Shipping artifact

`.models/owl-int4`: a 12-layer ModernBERT bi-encoder quantised to INT4 group-64. Published at
[huggingface.co/DMoreQ/owl-int4](https://huggingface.co/DMoreQ/owl-int4).

| Property | Value |
| --- | --- |
| Disk | 85.4 MB |
| BigCloneBench F1 | 0.9592 (F32 baseline 0.9618) |
| Embedding cosine to F32 | 0.9569 |
| p50 | 40 ms short pair / 133 ms at BigCloneBench length |
| Peak RSS | ~1.6 GB (Metal unified with `--dtype f16`, load-time dequant) |

The reports under `docs/reports/` record how it was selected.

## Quick start

```sh
# from the Hub, or use the local .models/owl-int4
hf download DMoreQ/owl-int4 --local-dir ~/.engram/judge/model
export EG_JUDGE_MODEL=~/.engram/judge/model

cargo run --release -- similarity \
    --text-a "fn total(x: &[i32]) -> i32 { x.iter().sum() }" \
    --text-b "fn sum_all(arr: &[i32]) -> i32 { let mut s = 0; for v in arr { s += v; } s }"
```

```json
{"decision":"duplicate","similarity":0.868,"threshold":0.5,"latency_ms":72.3,"device":"metal"}
```

Subcommands:

- `similarity`: compares `--text-a`/`--text-b`, their `-file` forms, or `{"text_a": ..., "text_b": ...}` on stdin.
- `embed`: prints the pooled, L2-normalised embedding for `--text`, `--text-file`, or `--stdin`.
- `serve`: persistent NDJSON pipe for `similarity` and `embed` requests.
- `bench`: runs a labelled JSONL `--corpus FILE` and reports F1, latency percentiles, and RSS.
- `device-info`: prints the selected device (`metal` or `cpu`), model directory, and loaded recipe fields without loading weights.

## Persistent serve pipe

`serve --model DIR` loads the checkpoint once and answers one NDJSON request line per verdict
line until stdin closes:
- `{"text_a": "...", "text_b": "..."}` for similarity
- `{"text": "..."}` for embeddings

Each request line is capped at 256 KiB. A malformed or over-cap line answers
`{"decision":"error","error":...}` and keeps the session alive — one bad request never kills the
pipe for the callers behind it. This is the transport `eg mcp` uses for its coprocess session.

## Syntax penalty

The decision similarity is the raw cosine times a deterministic shape factor
(`bi_encoder::syntax_factor`): pairs of very short snippets or keyword-repetitive boilerplate sit
on an inflated cosine baseline (unrelated one-liners score ~0.7), so the factor scales the raw
cosine down — never up — by length tier and distinct-token ratio. `embed` output is unaffected.

## Stdin batch (`--stdin`)

`similarity` and `embed` accept `--stdin`: read newline-delimited JSON, one item per line, and
print one verdict or embedding line in the same order. Shapes: `{"text_a","text_b"}` for
`similarity`, and `{"text"}` for `embed`. With more than one item, every output line carries
`"index"`. The stdin payload is capped at 1 MiB. One invocation loads the checkpoint once, so a
batch of N items pays the cold start cost one time.

## Contract

| item | value |
| --- | --- |
| stdout | one JSON line per item (one without `--stdin`) |
| exit `0` | verdict produced |
| exit `1` | malformed input (empty text, bad JSON, bad recipe or device, stdin over 1 MiB) |
| exit `2` | invalid CLI usage (clap) |
| exit `6` | model, tokenizer, I/O or device failure |
| network | none |
| writes | none, except `bench --out FILE` |

- `--device auto|cpu|metal` selects the backend; a Metal failure warns on stderr and falls back to CPU.
- `--dtype f32|f16` picks the weight dtype (default `f32`; pass `--dtype f16` for the F16 resident memory floor).
- `--max-len` caps tokens per side (default `512`).
- `--device-info` prints selected device, checkpoint name, and threshold to stderr before output.

## Calibration

The shipped `owl-int4` checkpoint carries `recipe.json` (arbiter cosine threshold `0.55` with the
syntax penalty, fitted on `pairs.jsonl` + `bigclonebench_400.jsonl`: precision 0.684, duplicate
recall 0.927, F1 0.787, 35/481 true duplicates below threshold; max-F1 0.475 at F1 0.798).

`eg-judge` does not auto-load `recipe.json` from the model directory; pass `--recipe FILE`
explicitly (when `engram` invokes `eg-judge`, it automatically passes the sibling `recipe.json` if
present). Without `--recipe` or `--threshold`, the default threshold is `0.5`.

## Measured results

| arm | BigCloneBench F1 | near-miss F1 | p50 BCB | p50 short | weights |
| --- | ---: | ---: | ---: | ---: | ---: |
| `owl-int4` bi-encoder | 0.9592 | 0.7139 | 133.0 ms | 39.9 ms | 85.4 MB |
| `owl` F32 bi-encoder | 0.9618 | 0.7130 | 140.0 ms | 41.6 ms | 606.7 MB |
| normalised-token fingerprint | 0.6813 | 0.8203 | 0.90 ms | 0.03 ms | 0 MB |

Quantisation keeps BigCloneBench F1 within -0.0026 of the F32 baseline.

## Verification

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
bash tests/scripts/allowlist_check.sh Cargo.lock
bash tests/scripts/write_path_check.sh
bash tests/scripts/hygiene_check.sh
```

## Layout

```
src/
  model/encoder.rs   ModernBERT forward: embeddings, RoPE, GeGLU, global + sliding attention
  model/norm.rs      fused layer norm for bias-free checkpoints
  model/mod.rs       checkpoint loader, INT8/INT4 dequant, forward, embedding
  tokenizer.rs       BPE tokenizer wrapper, BERT-style encode
  bi_encoder.rs      pooled embedding, cosine similarity, syntax penalty
  batch.rs           bounded reader and --stdin NDJSON parser
  bench.rs           latency percentiles, throughput, RSS, F1
  corpus.rs          labelled pair corpus loader
  recipe.rs          optional calibration recipe loader
  serve.rs           persistent stdio request/verdict loop
  run.rs, cli.rs     subcommands, stdin/file inputs, exit codes
scripts/
  quantize_owl.py    FP16 / INT8 / INT4 variants
  eval_owl.py        bi-encoder reference evaluation
  eval_token_diff.py deterministic tier-0 baseline
  fetch_bigclonebench.py  reproducible BigCloneBench slice
  publish_model.sh   upload the shipping checkpoint to the Hub
tests/
  cli.rs             exit codes and command surface
  corpus/            near-miss pairs and tracked BigCloneBench slice
  scripts/           allowlist, write-path, and hygiene checks
```

## Limits

- The bi-encoder loses single-token differences: near-miss F1 is 0.71 against 0.96 for real clones.
  `engram`'s deterministic detectors and its code graph resolve most of that band.
- The first Metal call compiles kernels: a cold `similarity` takes ~9 s, warm calls ~40 ms.
- Batch size is one; the encoder skips padding masks.
- INT4 shrinks the file, not the arithmetic: weights are dequantised at load to the selected
  `--dtype` (`f32` by default; pass `--dtype f16` to hold the F16 resident floor).
