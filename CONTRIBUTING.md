# Contributing to plong

Contributions to plong are welcome.

## Local Development Setup

plong requires Python 3.14+, [uv](https://docs.astral.sh/uv/), [just](https://github.com/casey/just), [prek](https://prek.j178.dev/), and [ast-grep](https://ast-grep.github.io/).

```bash
git clone https://github.com/tomdstanton/plong.git
cd plong
uv sync
uv run prek install
```

## Quality Checks and Testing

Before opening a pull request, run the full verification suite:

```bash
just ci
```

Or run individual checks directly:

```bash
just lint        # ruff format --check, ruff check, and ty check
just arch        # file-size budgets, empty __init__.py, and ast-grep scan
just docs-check  # strict Zensical documentation build
just test        # pytest test suite
```

## Architectural Guidelines

- Keep every module in `src/plong/` class-encapsulated (no module-level functions, module globals, function-local imports, or `if TYPE_CHECKING:` blocks).
- Keep all `__init__.py` files empty (0 bytes) and stay within the file-size caps enforced by `just arch` (1,100 lines for `src/plong/**/*.py`, 350 lines for `tests/**/*.py`, and structural AST rules in `sgconfig.yml`).
