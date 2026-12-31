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

# Prepend a git-cliff release entry to CHANGELOG.md and sync fallback version (no commit or tag)
changelog version:
    #!/usr/bin/env bash
    set -euo pipefail
    ver="{{version}}"
    ver="${ver#v}"
    if [[ ! "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
        echo "ERROR: Invalid semantic version '$ver'." >&2
        exit 1
    fi
    if grep -Eq "^## \[${ver//./\\.}\]" CHANGELOG.md; then
        echo "ERROR: CHANGELOG.md already contains a section for '[$ver]'." >&2
        exit 1
    fi
    python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    pyp = Path("pyproject.toml")
    text, n = re.subn(
        r'^(fallback-version\s*=\s*")[^"]+(")',
        rf'\g<1>{ver}\g<2>',
        pyp.read_text(encoding="utf-8"),
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        sys.exit("ERROR: Expected one fallback-version entry in pyproject.toml.")
    pyp.write_text(text, encoding="utf-8")

    cargo = Path("rust/Cargo.toml")
    if cargo.is_file():
        ctext, cn = re.subn(
            r'^(version\s*=\s*")[^"]+(")',
            rf'\g<1>{ver}\g<2>',
            cargo.read_text(encoding="utf-8"),
            count=1,
            flags=re.MULTILINE,
        )
        if cn != 1:
            sys.exit("ERROR: Expected a package version entry in rust/Cargo.toml.")
        cargo.write_text(ctext, encoding="utf-8")
    PY
    if [ -f rust/Cargo.toml ]; then
        cargo metadata --manifest-path rust/Cargo.toml --format-version 1 >/dev/null
    fi
    uvx git-cliff --config cliff.toml --unreleased --tag "v$ver" --prepend CHANGELOG.md
    python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    text = Path("CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(
        rf"^## \[{re.escape(ver)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if m is None or not m.group(1).strip():
        sys.exit(f"ERROR: git-cliff produced no entries for '## [{ver}]'. Ensure unreleased conventional commits exist.")
    if not text.endswith("\n"):
        Path("CHANGELOG.md").write_text(text + "\n", encoding="utf-8")
    PY

# Validate CHANGELOG.md, commit chore(release): v<version>, and create annotated tag v<version> locally (no push)
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    ver="{{version}}"
    ver="${ver#v}"
    if [[ ! "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
        echo "ERROR: Invalid semantic version '$ver'." >&2
        exit 1
    fi
    if git rev-parse -q --verify "refs/tags/v$ver" >/dev/null; then
        echo "ERROR: Git tag 'v$ver' already exists." >&2
        exit 1
    fi
    python3 - <<'PY'
    import subprocess, sys

    allowed = {"CHANGELOG.md", "pyproject.toml", "rust/Cargo.toml", "rust/Cargo.lock"}
    out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True)
    dirty = [line[3:].strip() for line in out.splitlines() if line.strip() and line[3:].strip() not in allowed]
    if dirty:
        sys.exit(f"ERROR: Working tree has unrelated modified tracked files: {', '.join(dirty)}")
    PY
    if ! grep -Eq "^## \[${ver//./\\.}\]" CHANGELOG.md; then
        just changelog "$ver"
    else
        python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    pyp = Path("pyproject.toml")
    text, n = re.subn(
        r'^(fallback-version\s*=\s*")[^"]+(")',
        rf'\g<1>{ver}\g<2>',
        pyp.read_text(encoding="utf-8"),
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        sys.exit("ERROR: Expected one fallback-version entry in pyproject.toml.")
    pyp.write_text(text, encoding="utf-8")

    cargo = Path("rust/Cargo.toml")
    if cargo.is_file():
        ctext, cn = re.subn(
            r'^(version\s*=\s*")[^"]+(")',
            rf'\g<1>{ver}\g<2>',
            cargo.read_text(encoding="utf-8"),
            count=1,
            flags=re.MULTILINE,
        )
        if cn != 1:
            sys.exit("ERROR: Expected a package version entry in rust/Cargo.toml.")
        cargo.write_text(ctext, encoding="utf-8")
    PY
        if [ -f rust/Cargo.toml ]; then
            cargo metadata --manifest-path rust/Cargo.toml --format-version 1 >/dev/null
        fi
    fi
    python3 - "$ver" <<'PY'
    import re, sys
    from pathlib import Path

    ver = sys.argv[1]
    text = Path("CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(
        rf"^## \[{re.escape(ver)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if m is None or not m.group(1).strip():
        sys.exit(f"ERROR: CHANGELOG.md is missing a non-empty '## [{ver}]' section.")
    PY
    files=(CHANGELOG.md pyproject.toml)
    [ -f rust/Cargo.toml ] && files+=(rust/Cargo.toml)
    [ -f rust/Cargo.lock ] && files+=(rust/Cargo.lock)
    git add "${files[@]}"
    if ! git diff --cached --quiet; then
        git commit -m "chore(release): v$ver"
    fi
    git tag -a "v$ver" -m "Release v$ver"
    echo "Created commit and tag v$ver. Review with 'git show v$ver', then publish with 'git push origin main --follow-tags'."
