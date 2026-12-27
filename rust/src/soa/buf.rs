//! Zero-copy C-ABI owned vector buffer (`PlBuf`) and borrowed Structure-of-Arrays views.

use std::alloc::{Layout, dealloc};
use std::mem::{ManuallyDrop, align_of, size_of};
use std::ptr;
use std::slice;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PlBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
    pub elem_size: usize,
    pub elem_align: usize,
}

impl PlBuf {
    #[inline]
    pub const fn empty<T>() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: size_of::<T>(),
            elem_align: align_of::<T>(),
        }
    }

    #[inline]
    pub fn from_vec<T: Copy>(v: Vec<T>) -> Self {
        let elem_size = size_of::<T>();
        let elem_align = align_of::<T>();
        if v.capacity() == 0 || elem_size == 0 {
            return Self::empty::<T>();
        }
        let mut md = ManuallyDrop::new(v);
        Self {
            ptr: md.as_mut_ptr() as *mut u8,
            len: md.len(),
            cap: md.capacity(),
            elem_size,
            elem_align,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_free_buf(buf: *mut PlBuf) {
    if buf.is_null() {
        return;
    }
    let b = unsafe { &mut *buf };
    if !b.ptr.is_null()
        && b.cap > 0
        && b.elem_size > 0
        && let Some(byte_cap) = b.cap.checked_mul(b.elem_size)
        && let Ok(layout) = Layout::from_size_align(byte_cap, b.elem_align)
    {
        unsafe {
            dealloc(b.ptr, layout);
        }
    }
    b.ptr = ptr::null_mut();
    b.len = 0;
    b.cap = 0;
}

#[inline]
pub unsafe fn slice_or_empty<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlSeqsView {
    pub seqs: *const u8,
    pub seqs_len: usize,
    pub offsets: *const i32,
    pub lengths: *const i32,
    pub n_seqs: usize,
}

unsafe impl Sync for PlSeqsView {}
unsafe impl Send for PlSeqsView {}

impl PlSeqsView {
    #[inline]
    pub unsafe fn seq_len(&self, idx: usize) -> usize {
        if idx >= self.n_seqs || self.lengths.is_null() {
            return 0;
        }
        unsafe { *self.lengths.add(idx) }.max(0) as usize
    }

    #[inline]
    pub unsafe fn seq_slice(&self, idx: usize) -> &[u8] {
        if idx >= self.n_seqs
            || self.seqs.is_null()
            || self.offsets.is_null()
            || self.lengths.is_null()
        {
            return &[];
        }
        let off = unsafe { *self.offsets.add(idx) }.max(0) as usize;
        let len = unsafe { *self.lengths.add(idx) }.max(0) as usize;
        let end = off.saturating_add(len).min(self.seqs_len);
        if off >= end {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.seqs.add(off), end - off) }
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlIntervalsView {
    pub starts: *const i32,
    pub ends: *const i32,
    pub strands: *const i8,
    pub len: usize,
}

unsafe impl Sync for PlIntervalsView {}
unsafe impl Send for PlIntervalsView {}

#[inline]
pub fn reverse_complement_slice(src: &[u8], dst: &mut [u8], comp_lut: &[u8; 256]) {
    let n = src.len().min(dst.len());
    for i in 0..n {
        dst[i] = comp_lut[src[n - 1 - i] as usize];
    }
}
