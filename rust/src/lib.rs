//! Native Rust acceleration kernels for `plong` (`plong-core`).
//!
//! Exposes zero-copy C-ABI kernels via `PlBuf` and `crate::soa::pool::*` for:
//! - Multi-hop pan-gene synteny transition and directional pole-entropy precomputation (`prior`).
//! - Cross-contig read pole linking, repeat-corridor search, capacitated physical contig-end
//!   matching, and parallel walk sequence contraction (`assemble`).

pub mod assemble;
pub mod prior;
pub mod soa;
