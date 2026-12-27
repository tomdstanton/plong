"""Mechanical enforcement of `plong` LOC budgets, zero-byte `__init__.py`, Rust 2024 layout, FFI liveness, and `ast-grep` rules."""

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

RUST_MAX_LOC = 1000
PYTHON_MAX_LOC = 1100
TEST_MAX_LOC = 350

_RUST_EXTERN_RE = re.compile(r'extern\s+"C"\s+fn\s+(pl_[a-z0-9_]+)\b')


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def _count_rust_code_lines(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    code_lines = 0
    in_block_doc = False
    for line in lines:
        stripped = line.strip()
        if in_block_doc:
            if "*/" in stripped:
                in_block_doc = False
                if stripped.split("*/", 1)[1].strip():
                    code_lines += 1
            continue
        if stripped.startswith(("///", "//!")):
            continue
        if (stripped.startswith("/**") and not stripped.startswith("/**/")) or stripped.startswith("/*!"):
            body = stripped[3:]
            if "*/" in body:
                if body.split("*/", 1)[1].strip():
                    code_lines += 1
            else:
                in_block_doc = True
            continue
        code_lines += 1
    return code_lines


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _has_dataclass_decorator(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Name) and target.id == "dataclass") or (
            isinstance(target, ast.Attribute) and target.attr == "dataclass"
        ):
            return True
    return False


def _check_ffi_and_struct_invariants(root: Path, errors: list[str]) -> None:
    rust_exports: dict[str, Path] = {}
    rust_src = root / "rust/src"
    if rust_src.is_dir():
        for rs_file in sorted(rust_src.rglob("*.rs")):
            text = rs_file.read_text(encoding="utf-8")
            for match in _RUST_EXTERN_RE.finditer(text):
                rust_exports[match.group(1)] = rs_file

    native_pl_calls: set[str] = set()
    native_pl_specs: dict[str, Path] = {}
    native_methods: list[tuple[Path, str, str, int]] = []
    all_attr_refs: set[str] = set()
    class_defs: list[tuple[Path, str, tuple[str, ...], bool, int]] = []

    for py_file in sorted((root / "src/plong").rglob("*.py")):
        if py_file.name in ("_version.py", "__init__.py"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        is_native = py_file.parent == (root / "src/plong/_native")

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                all_attr_refs.add(node.attr)
                if is_native and node.attr.startswith("pl_"):
                    native_pl_calls.add(node.attr)
            elif is_native and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith("pl_"):
                    native_pl_specs[node.value] = py_file

        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases = tuple(b for base in node.bases if (b := _base_name(base)) is not None)
            class_defs.append((py_file, node.name, bases, _has_dataclass_decorator(node), node.lineno))
            if is_native and node.name.startswith("Native") and node.name != "Native":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                        native_methods.append((py_file, node.name, item.name, item.lineno))

    for sym, rs_file in sorted(rust_exports.items()):
        if sym not in native_pl_calls:
            errors.append(f"{rs_file}: Rust FFI export `{sym}` has 0 callers in `src/plong/_native/*.py`")

    for sym, py_file in sorted(native_pl_specs.items()):
        if sym not in rust_exports:
            errors.append(f"{py_file}: bound C-ABI symbol `{sym}` does not exist in `rust/src/**/*.rs`")
        elif sym not in native_pl_calls:
            errors.append(f"{py_file}: bound C-ABI symbol `{sym}` is never invoked in `src/plong/_native/*.py`")

    for py_file, cls_name, method_name, lineno in native_methods:
        if method_name not in all_attr_refs:
            errors.append(f"{py_file}:{lineno}: `{cls_name}.{method_name}` has 0 callers across `src/plong/`")

    struct_classes: set[str] = {"Struct", "Batch", "RaggedBatch", "Tool", "Pipeline", "Graphs"}
    changed = True
    while changed:
        changed = False
        for _pf, cname, bases, _has_dc, _ln in class_defs:
            if cname not in struct_classes and any(b in struct_classes for b in bases):
                struct_classes.add(cname)
                changed = True

    for py_file, cname, _bases, has_dc, lineno in class_defs:
        if has_dc and cname in struct_classes:
            errors.append(f"{py_file}:{lineno}: `{cname}` inherits from `Struct` and must not carry `@dataclass`")


def check_architecture(root: Path = Path(".")) -> int:
    """Validate LOC caps, zero-byte `__init__.py`, Rust 2024 layout, FFI liveness, and `ast-grep scan` rules."""
    errors: list[str] = []

    rust_src = root / "rust/src"
    if rust_src.is_dir():
        for mod_rs in sorted(rust_src.rglob("mod.rs")):
            errors.append(f"{mod_rs}: `mod.rs` is forbidden; use Rust 2024 `parent.rs` + `parent/child.rs` layout")
        for rs_file in sorted(rust_src.rglob("*.rs")):
            loc = _count_rust_code_lines(rs_file)
            if loc > RUST_MAX_LOC:
                errors.append(f"{rs_file}: {loc} code LOC exceeds Rust limit ({RUST_MAX_LOC} LOC)")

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

    _check_ffi_and_struct_invariants(root, errors)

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
