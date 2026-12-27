//! Work-stealing `rayon` execution pool (`PLONG_THREADS`-aware) and pointer wrappers.

use rayon::prelude::*;
use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::thread;

enum ExecBackend {
    Seq,
    Global(usize),
    Custom(rayon::ThreadPool),
}

impl ExecBackend {
    fn get() -> &'static Self {
        static BACKEND: OnceLock<ExecBackend> = OnceLock::new();
        BACKEND.get_or_init(|| {
            let env_threads = std::env::var("PLONG_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 1);
            let hw = thread::available_parallelism()
                .map(NonZeroUsize::get)
                .unwrap_or(4);
            let n_threads = env_threads.unwrap_or(hw).clamp(1, 256);
            if n_threads == 1 {
                return Self::Seq;
            }
            if rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build_global()
                .is_ok()
                || rayon::current_num_threads() == n_threads
            {
                Self::Global(n_threads)
            } else {
                match rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                {
                    Ok(pool) => Self::Custom(pool),
                    Err(_) => Self::Global(rayon::current_num_threads().max(1)),
                }
            }
        })
    }

    #[inline]
    fn num_threads(&self) -> usize {
        match self {
            Self::Seq => 1,
            Self::Global(n) => *n,
            Self::Custom(pool) => pool.current_num_threads(),
        }
    }
}

#[inline]
pub fn num_threads() -> usize {
    ExecBackend::get().num_threads()
}

#[inline]
pub fn install<OP, R>(op: OP) -> R
where
    OP: FnOnce() -> R + Send,
    R: Send,
{
    match ExecBackend::get() {
        ExecBackend::Seq | ExecBackend::Global(_) => op(),
        ExecBackend::Custom(pool) => pool.install(op),
    }
}

#[inline]
pub fn chunk_plan(total: usize, min_grain: usize) -> (usize, usize) {
    if total == 0 {
        return (0, 1);
    }
    let nt = num_threads();
    let eff_grain = min_grain.max(1).max(total.div_ceil(nt * 4));
    (total.div_ceil(eff_grain), eff_grain)
}

pub fn parallel_for<F>(total: usize, min_grain: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let (n_chunks, eff_grain) = chunk_plan(total, min_grain);
    if n_chunks == 0 {
        return;
    }
    if num_threads() <= 1 || n_chunks <= 1 {
        f(0, total);
        return;
    }
    install(|| {
        (0..n_chunks).into_par_iter().for_each(|chunk_id| {
            let start = chunk_id * eff_grain;
            let end = (start + eff_grain).min(total);
            if start < end {
                f(start, end);
            }
        });
    });
}

pub fn parallel_map<T, F>(count: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if count == 0 {
        return Vec::new();
    }
    if num_threads() <= 1 || count == 1 {
        return (0..count).map(&f).collect();
    }
    install(|| (0..count).into_par_iter().map(&f).collect())
}

pub fn parallel_fold_reduce<S, Init, Step, Reduce>(
    total: usize,
    min_grain: usize,
    init: Init,
    step: Step,
    reduce: Reduce,
) -> S
where
    S: Send,
    Init: Fn() -> S + Sync + Send,
    Step: Fn(&mut S, usize, usize) + Sync,
    Reduce: Fn(S, S) -> S + Sync,
{
    let (n_chunks, eff_grain) = chunk_plan(total, min_grain);
    if n_chunks == 0 {
        return init();
    }
    if num_threads() <= 1 || n_chunks == 1 {
        let mut acc = init();
        step(&mut acc, 0, total);
        return acc;
    }
    install(|| {
        (0..n_chunks)
            .into_par_iter()
            .fold(&init, |mut acc, cid| {
                let start = cid * eff_grain;
                let end = (start + eff_grain).min(total);
                if start < end {
                    step(&mut acc, start, end);
                }
                acc
            })
            .reduce(&init, &reduce)
    })
}

pub struct SendMutPtr<T>(pub *mut T);
impl<T> Copy for SendMutPtr<T> {}
impl<T> Clone for SendMutPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline(always)]
    pub const fn ptr(self) -> *mut T {
        self.0
    }
}
