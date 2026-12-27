//! Parallel zero-scratch partial walk contraction for `Assemblies` graphs.

use crate::soa::buf::{PlBuf, PlSeqsView, reverse_complement_slice, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlContractInputView {
    pub contigs: PlSeqsView,
    pub depths: *const f32,
    pub kmer_counts: *const u32,
    pub n_nodes: usize,
    // Auxiliary inline fill sequences (addressed as unitig_id = -1 - fill_idx)
    pub fills: PlSeqsView,
    // Resolved chains/cycles to contract into new unitigs
    pub n_chains: usize,
    pub chain_unitigs: *const i32,
    pub chain_revs: *const u8,
    pub chain_ovs: *const i32,
    pub chain_offsets: *const i32,
    pub chain_lengths: *const i32,
    pub chain_is_circular: *const u8,
    pub chain_close_ovs: *const i32,
    pub n_chain_steps: usize,
    // Original graph nodes consumed by contracted chains
    pub consumed: *const u8,
    pub comp_lut: *const u8,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlContractResult {
    pub n_out: usize,
    pub seqs: PlBuf,
    pub offsets: PlBuf,
    pub lengths: PlBuf,
    pub depths: PlBuf,
    pub kmer_counts: PlBuf,
    pub is_circular: PlBuf,
    pub rem_old_nodes: PlBuf,
}

impl PlContractResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_out: 0,
            seqs: PlBuf::empty::<u8>(),
            offsets: PlBuf::empty::<i32>(),
            lengths: PlBuf::empty::<i32>(),
            depths: PlBuf::empty::<f32>(),
            kmer_counts: PlBuf::empty::<u32>(),
            is_circular: PlBuf::empty::<u8>(),
            rem_old_nodes: PlBuf::empty::<i32>(),
        }
    }
}

#[inline]
unsafe fn step_seq<'a>(contigs: &'a PlSeqsView, fills: &'a PlSeqsView, u: i32) -> &'a [u8] {
    if u >= 0 {
        unsafe { contigs.seq_slice(u as usize) }
    } else {
        unsafe { fills.seq_slice((-1 - u) as usize) }
    }
}

#[inline]
unsafe fn step_len(contigs: &PlSeqsView, fills: &PlSeqsView, u: i32) -> usize {
    if u >= 0 {
        unsafe { contigs.seq_len(u as usize) }
    } else {
        unsafe { fills.seq_len((-1 - u) as usize) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_assemble_contract_walks(
    view_ptr: *const PlContractInputView,
    out: *mut PlContractResult,
) {
    if out.is_null() {
        return;
    }
    if view_ptr.is_null() {
        unsafe {
            *out = PlContractResult::empty();
        }
        return;
    }
    let inp = unsafe { *view_ptr };
    if inp.n_nodes == 0 || inp.comp_lut.is_null() {
        unsafe {
            *out = PlContractResult::empty();
        }
        return;
    }
    let depths = unsafe { slice_or_empty(inp.depths, inp.n_nodes) };
    let kcs = unsafe { slice_or_empty(inp.kmer_counts, inp.n_nodes) };
    let c_units = unsafe { slice_or_empty(inp.chain_unitigs, inp.n_chain_steps) };
    let c_revs = unsafe { slice_or_empty(inp.chain_revs, inp.n_chain_steps) };
    let c_ovs = unsafe { slice_or_empty(inp.chain_ovs, inp.n_chain_steps) };
    let c_offs = unsafe { slice_or_empty(inp.chain_offsets, inp.n_chains) };
    let c_lens = unsafe { slice_or_empty(inp.chain_lengths, inp.n_chains) };
    let c_circ = unsafe { slice_or_empty(inp.chain_is_circular, inp.n_chains) };
    let c_close = unsafe { slice_or_empty(inp.chain_close_ovs, inp.n_chains) };
    let consumed = unsafe { slice_or_empty(inp.consumed, inp.n_nodes) };
    let comp_lut: &[u8; 256] = unsafe { &*(inp.comp_lut as *const [u8; 256]) };

    let mut rem_nodes: Vec<i32> = Vec::new();
    for u in 0..inp.n_nodes {
        if u >= consumed.len() || consumed[u] == 0 {
            rem_nodes.push(u as i32);
        }
    }
    let n_chains = inp.n_chains;
    let n_out = n_chains + rem_nodes.len();
    if n_out == 0 {
        unsafe {
            *out = PlContractResult::empty();
        }
        return;
    }

    let mut out_lens = vec![0i32; n_out];
    let mut out_depths = vec![1.0f32; n_out];
    let mut out_kcs = vec![0u32; n_out];
    let mut out_circ = vec![0u8; n_out];

    // Pass 1: exact lengths, length-weighted depths, and summed kmer counts.
    for ci in 0..n_chains {
        let off = c_offs[ci].max(0) as usize;
        let m = c_lens[ci].max(0) as usize;
        if m == 0 || off + m > c_units.len() {
            continue;
        }
        let mut total_bp = 0usize;
        let mut d_num = 0.0f64;
        let mut d_den = 0.0f64;
        let mut kc_sum = 0u64;
        for step in 0..m {
            let u = c_units[off + step];
            let slen = unsafe { step_len(&inp.contigs, &inp.fills, u) };
            let ov = if step == 0 {
                0
            } else {
                c_ovs[off + step].max(0) as usize
            };
            total_bp += slen.saturating_sub(ov.min(slen));
            if u >= 0 && (u as usize) < depths.len() {
                let lf = slen as f64;
                d_num += (depths[u as usize] as f64) * lf;
                d_den += lf;
            }
            if u >= 0 && (u as usize) < kcs.len() {
                kc_sum += kcs[u as usize] as u64;
            }
        }
        let is_c = ci < c_circ.len() && c_circ[ci] != 0;
        if is_c && ci < c_close.len() {
            let close_ov = c_close[ci].max(0) as usize;
            if close_ov > 0 && total_bp > close_ov {
                total_bp -= close_ov;
            }
        }
        out_lens[ci] = total_bp as i32;
        out_depths[ci] = if d_den > 0.0 {
            (d_num / d_den) as f32
        } else {
            1.0
        };
        out_kcs[ci] = kc_sum.min(u32::MAX as u64) as u32;
        out_circ[ci] = u8::from(is_c);
    }

    for (ri, &old_u) in rem_nodes.iter().enumerate() {
        let idx = n_chains + ri;
        let u = old_u as usize;
        out_lens[idx] = unsafe { inp.contigs.seq_len(u) } as i32;
        out_depths[idx] = if u < depths.len() { depths[u] } else { 1.0 };
        out_kcs[idx] = if u < kcs.len() { kcs[u] } else { 0 };
    }

    let mut out_offs = vec![0i32; n_out];
    let mut total_bytes = 0usize;
    for i in 0..n_out {
        out_offs[i] = total_bytes as i32;
        total_bytes += out_lens[i].max(0) as usize;
    }
    let mut out_seqs = vec![0u8; total_bytes];

    // Pass 2: parallel zero-scratch sequence materialization.
    let seqs_ptr = SendMutPtr(out_seqs.as_mut_ptr());
    let contigs_v = inp.contigs;
    let fills_v = inp.fills;
    let out_offs_ref = &out_offs;
    let out_lens_ref = &out_lens;
    let rem_ref = &rem_nodes;

    parallel_for(n_out, 32, |ws, we| {
        for idx in ws..we {
            let target_len = out_lens_ref[idx].max(0) as usize;
            if target_len == 0 {
                continue;
            }
            let dst_base = out_offs_ref[idx] as usize;
            if idx >= n_chains {
                let u = rem_ref[idx - n_chains] as usize;
                let raw = unsafe { contigs_v.seq_slice(u) };
                let take = raw.len().min(target_len);
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(seqs_ptr.ptr().add(dst_base), take) };
                dst.copy_from_slice(&raw[..take]);
                continue;
            }
            let off = c_offs[idx].max(0) as usize;
            let m = c_lens[idx].max(0) as usize;
            let mut written = 0usize;
            for step in 0..m {
                if written >= target_len {
                    break;
                }
                let u = c_units[off + step];
                let rev = c_revs[off + step] != 0;
                let raw = unsafe { step_seq(&contigs_v, &fills_v, u) };
                let ov = if step == 0 {
                    0
                } else {
                    (c_ovs[off + step].max(0) as usize).min(raw.len())
                };
                let avail = raw.len().saturating_sub(ov);
                let take = avail.min(target_len - written);
                if take > 0 {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(seqs_ptr.ptr().add(dst_base + written), take)
                    };
                    if !rev {
                        dst.copy_from_slice(&raw[ov..ov + take]);
                    } else {
                        let src_end = avail;
                        let src_start = avail - take;
                        reverse_complement_slice(&raw[src_start..src_end], dst, comp_lut);
                    }
                    written += take;
                }
            }
        }
    });

    unsafe {
        *out = PlContractResult {
            n_out,
            seqs: PlBuf::from_vec(out_seqs),
            offsets: PlBuf::from_vec(out_offs),
            lengths: PlBuf::from_vec(out_lens),
            depths: PlBuf::from_vec(out_depths),
            kmer_counts: PlBuf::from_vec(out_kcs),
            is_circular: PlBuf::from_vec(out_circ),
            rem_old_nodes: PlBuf::from_vec(rem_nodes),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soa::buf::pl_free_buf;

    unsafe fn take_vec<T: Copy>(mut buf: PlBuf) -> Vec<T> {
        let out = if buf.ptr.is_null() || buf.len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(buf.ptr as *const T, buf.len) }.to_vec()
        };
        unsafe {
            pl_free_buf(&mut buf);
        }
        out
    }

    #[test]
    fn contracts_circular_chain_with_overlap_and_rc() {
        // u0 = "AAACCC" (len 6), u1 = "TTTGGG" -> RC(u1) = "CCCAAA" (len 6).
        // Chain: u0(+) -> u1(-) with ov=3 ("CCC"), circular close_ov=3 ("AAA") => "AAACCC" (len 6)!
        let mut comp_lut = [b'N'; 256];
        comp_lut[b'A' as usize] = b'T';
        comp_lut[b'T' as usize] = b'A';
        comp_lut[b'C' as usize] = b'G';
        comp_lut[b'G' as usize] = b'C';

        let raw_seqs = b"AAACCCTTTGGG";
        let offs = [0i32, 6];
        let lens = [6i32, 6];
        let depths = [20.0f32, 40.0];
        let kcs = [10u32, 20];
        let c_units = [0i32, 1];
        let c_revs = [0u8, 1];
        let c_ovs = [0i32, 3];
        let c_offs = [0i32];
        let c_lens = [2i32];
        let c_circ = [1u8];
        let c_close = [3i32];
        let consumed = [1u8, 1];

        let inp = PlContractInputView {
            contigs: PlSeqsView {
                seqs: raw_seqs.as_ptr(),
                seqs_len: raw_seqs.len(),
                offsets: offs.as_ptr(),
                lengths: lens.as_ptr(),
                n_seqs: 2,
            },
            depths: depths.as_ptr(),
            kmer_counts: kcs.as_ptr(),
            n_nodes: 2,
            fills: PlSeqsView {
                seqs: std::ptr::null(),
                seqs_len: 0,
                offsets: std::ptr::null(),
                lengths: std::ptr::null(),
                n_seqs: 0,
            },
            n_chains: 1,
            chain_unitigs: c_units.as_ptr(),
            chain_revs: c_revs.as_ptr(),
            chain_ovs: c_ovs.as_ptr(),
            chain_offsets: c_offs.as_ptr(),
            chain_lengths: c_lens.as_ptr(),
            chain_is_circular: c_circ.as_ptr(),
            chain_close_ovs: c_close.as_ptr(),
            n_chain_steps: 2,
            consumed: consumed.as_ptr(),
            comp_lut: comp_lut.as_ptr(),
        };
        let mut res = PlContractResult::empty();
        unsafe {
            pl_assemble_contract_walks(&inp, &mut res);
        }
        let seqs: Vec<u8> = unsafe { take_vec(res.seqs) };
        let roffs: Vec<i32> = unsafe { take_vec(res.offsets) };
        let rlens: Vec<i32> = unsafe { take_vec(res.lengths) };
        let rdp: Vec<f32> = unsafe { take_vec(res.depths) };
        let _rkc: Vec<u32> = unsafe { take_vec(res.kmer_counts) };
        let rcirc: Vec<u8> = unsafe { take_vec(res.is_circular) };
        let rrem: Vec<i32> = unsafe { take_vec(res.rem_old_nodes) };

        assert_eq!(res.n_out, 1);
        assert_eq!(roffs, vec![0]);
        assert_eq!(rlens, vec![6]);
        assert_eq!(&seqs, b"AAACCC");
        assert!((rdp[0] - 30.0).abs() < 1e-4);
        assert_eq!(rcirc, vec![1]);
        assert!(rrem.is_empty());
    }
}
