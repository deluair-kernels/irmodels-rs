#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.github/workflows/.*\.ya?ml|\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.log|.*\.dta|target/.*|__pycache__/.*)$'; then
    echo 'Forbidden tracked files' >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
unset PYTHONOPTIMIZE
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --bins --locked
case "$(uname -m)" in
    arm64|aarch64) native=-mcpu=native ;;
    *) native=-march=native ;;
esac
clang -O3 "$native" -std=c11 -pthread -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
python=/tmp/sota-venv/bin/python
if [[ ! -x "$python" ]]; then
    python="$(command -v python3)"
fi
if "$python" -c 'import numpy, scipy' 2>/dev/null; then
    "$python" benchmarks/check.py
else
    uv run --no-project --with numpy --with scipy python benchmarks/check.py
fi
git diff --check
git diff --cached --check
