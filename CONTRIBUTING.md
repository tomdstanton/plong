# Contributing to `plong`

Contributions to **`plong`** are welcome!

## Local Development Setup

`plong` requires Python `3.14+`, [`uv`](https://docs.astral.sh/uv/), [`just`](https://github.com/casey/just), and [`ast-grep`](https://ast-grep.github.io/).

```bash
git clone https://github.com/tomdstanton/plong.git
cd plong
uv sync
uv run prek install
```

## Quality Checks & Testing

Before opening a pull request, run the full verification suite via `just`:

```bash
just lint
just arch
just docs-check
just test
```

Or run everything in one command:

```bash
just ci
```

## Architectural Guidelines

- Keep every module in `src/plong/` `100%` class-encapsulated (zero floating functions, zero module-level globals, zero function-local imports, zero `if TYPE_CHECKING:` blocks).
- Keep all `__init__.py` files empty (`0` bytes) and enforce file-size caps via `just arch` (`src/plong/**/*.py <= 1,100` LOC, `tests/**/*.py <= 350` LOC, and `ast-grep scan` via `sgconfig.yml`).
