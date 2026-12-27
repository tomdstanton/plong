---
trigger: always_on
description: Strict plong 100% class-encapsulated, SoA Batch/RaggedBatch/View/BitPacked, Types.*, and DAG architectural invariants.
---
<!-- --8<-- [start:docs] -->

# `plong` Architectural Invariants

- **100% class-encapsulated modules — zero floating functions or module globals**:
  - Every function, helper, command, lookup table, and constant in `src/plong/` (excluding `hatch-vcs` `_version.py`) MUST live inside a class (`Struct`, `Batch`, `RaggedBatch`, `View`, `BitPacked`, `@dataclass(frozen=True, slots=True)`, or a `@final` static namespace class).
  - Never emit module-level `def`s, module-level variable assignments/LUTs, or `global`-mutating callback hooks.
  - Own static constants and lookup tables as `ClassVar` attributes directly on their owning class.
- **Use `baclib` Structure-of-Arrays (SoA) & `Types.*` directly**:
  - Annotate NumPy arrays directly with `Types.UInt8Array`, `Types.Int32Array`, `Types.UInt32Array`, `Types.UInt64Array`, `Types.Float32Array`, `Types.Float64Array`, `Types.BoolArray`, `Types.BytesArray`, etc. Never define module-local shorthand aliases such as `type _U8 = Types.UInt8Array`.
  - Subclass or alias `Struct`, `Batch`, `RaggedBatch`, `Graphs`, `View`, and `BitPacked` + `BitField` from `baclib` rather than inventing ad-hoc parallel-array wrapper dataclasses.
  - Keep `View` subclasses strictly zero-copy cursor projections (`__init__`, slice properties, and `Column` descriptors only).
- **API-first `pyclio` (`from clio.cli import Cli`) CLI**:
  - Domain logic lives in `src/plong/` domain classes, never coupled to CLI I/O.
  - CLI subcommands live in `src/plong/cli.py` as `@dataclass(frozen=True, slots=True)` / `Command` classes registered on `@final class App` (`enable_agent_flags=True`). Never introduce `argparse`, `click`, or `typer`.
- **Compiled kernels live in Rust (`rust/src/`) via `@final class Native*` FFI — zero `numba` / `llvmlite`**:
  - Never import `numba` or `llvmlite` anywhere in `src/plong/` or `tests/`.
  - Implement compute-intensive parallel graph and sequence kernels in `plong-core` (`rust/src/`, Rust 2024 `parent.rs` + `parent/child.rs` layout, zero `mod.rs`, `<= 1,000` code LOC per `.rs` file) routed through `crate::soa::pool::*` and `PlBuf` zero-copy ownership transfer.
  - Expose every `#[unsafe(no_mangle)] extern "C" fn pl_*` symbol strictly through `@final class Native*` namespaces in `src/plong/_native/`; domain modules outside `src/plong/_native/` must never touch `ctypes` or raw `Pl*` buffers. Zero dead `pl_*` exports or `Native*` methods are permitted (`just arch`).
- **Module DAG, structural linting, & file budgets**:
  - Keep all `__init__.py` files `0` bytes (zero `__all__`, shims, or re-exports), zero `if TYPE_CHECKING:` blocks, and zero function-local imports.
  - Keep every `src/plong/**/*.py <= 1,100` LOC and every `tests/**/*.py <= 350` LOC (after `ruff format`).
  - Enforce all file budgets and `sgconfig.yml` AST rules via `just arch` (`scripts/check_architecture.py` + `ast-grep scan`) and `just ci`.
