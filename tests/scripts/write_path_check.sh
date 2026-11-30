#!/usr/bin/env bash
# Write-path invariant: no agent-config references and zero runtime filesystem writes in src/.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../.." && pwd)/src"
FORBIDDEN='(\.claude|\.codex|AGENTS\.md|CLAUDE\.md|settings\.json|keychain|credentials|hook_file|pre-commit)'
if grep -rnE "$FORBIDDEN" "$SRC" >/dev/null 2>&1; then
  echo "write-path: FORBIDDEN agent-config reference found:" >&2
  grep -rnE "$FORBIDDEN" "$SRC" >&2
  exit 1
fi
check() { # dir -> prints violations
  python3 - "$1" <<'PY'
import pathlib, re, sys
src = pathlib.Path(sys.argv[1])
prim = re.compile(r"fs::write|fs::rename|OpenOptions|File::create|File::create_new|File::options|fs::copy|remove_file|remove_dir|create_dir|create_dir_all")
bad = []
for p in sorted(src.rglob("*.rs")):
    text = p.read_text()
    for n, line in enumerate(text.splitlines(), 1):
        if prim.search(line):
            bad.append(f"{p}:{n}:{line.strip()}")
print("\n".join(bad))
PY
}
VIOLATIONS="$(check "$SRC")"
if [ -n "$VIOLATIONS" ]; then
  echo "write-path: writes found in src/:" >&2
  echo "$VIOLATIONS" >&2
  exit 1
fi
probe="$(mktemp -d)"; trap 'rm -rf "$probe"' EXIT
cp -R "$SRC" "$probe/src"
printf 'fn evil() { let _ = std::fs::File::create("/tmp/eg-judge-write-probe"); }\n' > "$probe/src/evil.rs"
mkdir -p "$probe/src/nested"
printf 'fn nested_evil() { let _ = std::fs::write("/tmp/eg-judge-write-probe", b"x"); }\n' > "$probe/src/nested/evil.rs"
printf 'fn t() { std::fs::File::options().write(true).create(true).open("/tmp/y").unwrap(); }\n' >> "$probe/src/run.rs"
probe_bad="$(check "$probe/src")"
if ! echo "$probe_bad" | grep -q "src/run.rs:.*File::options"; then
  echo "write-path: negative control missed File::options" >&2; exit 1
fi
if ! echo "$probe_bad" | grep -q "src/evil.rs"; then
  echo "write-path: negative control missed evil.rs" >&2; exit 1
fi
if ! echo "$probe_bad" | grep -q "src/nested/evil.rs"; then
  echo "write-path: negative control missed a nested subdirectory write" >&2; exit 1
fi
echo "write-path: zero runtime writes in src/ (controls caught) — PASS"
