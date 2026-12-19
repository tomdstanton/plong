"""Mechanical enforcement of `plong` file-size budgets, zero-byte `__init__.py`, and `ast-grep` AST invariants."""

import shutil
import subprocess
import sys
from pathlib import Path

PYTHON_MAX_LOC = 1100
TEST_MAX_LOC = 350


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def check_architecture(root: Path = Path(".")) -> int:
    """Validate LOC caps, zero-byte `__init__.py`, and `ast-grep scan` rules."""
    errors: list[str] = []

    for py_file in sorted((root / "src/plong").rglob("*.py")):
        if py_file.name == "_version.py":
            continue
        if py_file.name == "__init__.py":
            size = py_file.stat().st_size
            if size != 0:
                errors.append(f"{py_file}: `__init__.py` must be 0 bytes (found {size} bytes)")
            continue
        loc = _count_lines(py_file)
        if loc > PYTHON_MAX_LOC:
            errors.append(f"{py_file}: {loc} LOC exceeds Python module limit ({PYTHON_MAX_LOC} LOC)")

    for test_file in sorted((root / "tests").rglob("*.py")):
        if "benchmarks" in test_file.relative_to(root / "tests").parts:
            continue
        loc = _count_lines(test_file)
        if loc > TEST_MAX_LOC:
            errors.append(f"{test_file}: {loc} LOC exceeds test module limit ({TEST_MAX_LOC} LOC)")

    ast_grep = shutil.which("ast-grep")
    if ast_grep is None:
        errors.append("ast-grep CLI not found on PATH; install `ast-grep` to verify AST invariants")
    else:
        proc = subprocess.run([ast_grep, "scan"], cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            diag = (proc.stdout + proc.stderr).strip()
            errors.append(f"`ast-grep scan` failed:\n{diag}")

    if errors:
        for err in errors:
            print(f"arch-error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(check_architecture())
