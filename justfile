# Rust (`plong-core`) + Python 3.14 task runner (`just`)
# Bypasses `sccache` so Cargo incremental compilation works seamlessly on host and in agent sandboxes.

export RUSTC_WRAPPER := ""
export CARGO_TERM_COLOR := "never"

# Default: Rust + Python formatting check, lint, audit, typecheck, and architectural invariants
default: rust-fmt-check rust-lint audit lint arch

# Fast 1-line-per-diagnostic Rust typecheck
check:
    cargo qcheck

# Strict Rust Clippy (`-D warnings`; cross-checks `x86_64` on Apple Silicon when target is installed)
rust-lint:
    cargo qlint
    if [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] && rustup target list --installed | grep -qx x86_64-apple-darwin; then \
        cargo clippy --manifest-path rust/Cargo.toml --target x86_64-apple-darwin --all-targets --quiet --message-format=short -- -D warnings; \
    fi

# Run `plong-core` Rust test suite via `cargo-nextest` (`agent` profile)
rust-test *ARGS:
    cargo nextest run --manifest-path rust/Cargo.toml --profile agent --cargo-quiet --cargo-message-format=short {{ARGS}}

# Rust format check / apply
rust-fmt-check:
    cargo fmt --manifest-path rust/Cargo.toml --all -- --check

rust-fmt:
    cargo fmt --manifest-path rust/Cargo.toml --all

# Sub-second unused-dependency (`cargo-shear`) and license/ban (`cargo-deny`) checks
audit:
    cd rust && cargo shear
    cargo deny --manifest-path rust/Cargo.toml -L error check --hide-inclusion-graph licenses bans sources

# Build release `cdylib` and install atomically into `src/plong/_native/`
build-simd:
    cargo build --release --manifest-path rust/Cargo.toml --quiet --message-format=short
    if [ "$(uname -s)" = "Darwin" ]; then \
        cp rust/target/release/libplong_core.dylib src/plong/_native/_plong_core.dylib.tmp && \
        mv -f src/plong/_native/_plong_core.dylib.tmp src/plong/_native/_plong_core.dylib; \
    else \
        cp rust/target/release/libplong_core.so src/plong/_native/_plong_core.so.tmp && \
        mv -f src/plong/_native/_plong_core.so.tmp src/plong/_native/_plong_core.so; \
    fi

# Format Rust + Python sources, tests, scripts, and benchmarks
fmt: rust-fmt
    .venv/bin/ruff format src tests scripts benchmarks
    .venv/bin/ruff check --fix src tests scripts benchmarks

# Check Python formatting without modifying files
fmt-check:
    .venv/bin/ruff format --check --no-cache src tests scripts benchmarks

# Run Ruff format check, Ruff linter, and ty static typechecker
lint:
    .venv/bin/ruff format --check --no-cache src tests scripts benchmarks
    .venv/bin/ruff check --no-cache src tests scripts benchmarks
    .venv/bin/ty check src tests scripts benchmarks

# Enforce LOC budgets, zero-byte `__init__.py`, Rust 2024 layout, FFI liveness, and `ast-grep` rules
arch:
    .venv/bin/python scripts/check_architecture.py

# Strict documentation build check (`zensical build --clean --strict`)
docs-check:
    .venv/bin/zensical build --clean --strict

# Serve documentation locally with live reload
docs-serve:
    .venv/bin/zensical serve

# Run pytest test suite
test *ARGS:
    .venv/bin/python -m pytest {{ARGS}}

# Launch interactive `bacon` watcher (writes `.bacon-locations` automatically)
bacon job="clippy-all":
    CARGO_TERM_COLOR=always bacon {{job}}

# Run pytest-benchmark suite and export benchmark JSON/CSV assets for docs
bench *ARGS:
    mkdir -p docs/assets/benchmarks
    .venv/bin/python -m pytest -n 0 benchmarks/test_benchmarks.py --benchmark-only --benchmark-json=docs/assets/benchmarks/pytest_benchmark.json {{ARGS}}
    .venv/bin/python benchmarks/bench_pling.py --export-assets

# Run pling paper comparison CLI directly (e.g. `just bench-pling --json` or `--fetch-figshare`)
bench-pling *ARGS:
    .venv/bin/python benchmarks/bench_pling.py {{ARGS}}

# Full local CI verification gate
ci: rust-fmt-check rust-lint rust-test audit build-simd lint arch docs-check test
