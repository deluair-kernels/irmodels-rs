#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.github/workflows/.*\.ya?ml|\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|target/.*|__pycache__/.*)$'; then
    echo 'Forbidden tracked files' >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --bins --locked
clang -O3 -std=c11 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
if [[ -n "${VIRTUAL_ENV:-}" ]] && "$VIRTUAL_ENV/bin/python" -c 'import numpy, scipy' 2>/dev/null; then
    uv --no-cache run --no-project --python "$VIRTUAL_ENV/bin/python" python benchmarks/check.py
else
    uv run --no-project --with numpy --with scipy python benchmarks/check.py
fi
git diff --check
