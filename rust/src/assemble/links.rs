//! Cross-contig physical-end link extraction from paired-end short reads and split long reads.

use std::collections::HashMap;

use crate::soa::buf::{PlBuf, slice_or_empty};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlReadLinksInputView {
    pub query_indices: *const u32,
    pub target_indices: *const u32,
    pub pair_ids: *const u32,
    pub query_starts: *const i32,
    pub query_ends: *const i32,
    pub target_starts: *const i32,
    pub target_ends: *const i32,
    pub strands: *const i8,
    pub is_primary: *const u8,
    pub n_mappings: usize,
    pub contig_lengths: *const i32,
    pub n_contigs: usize,
    pub max_tip_bp: i32,
    pub max_gap_bp: i32,
    pub min_align_bp: i32,
    pub is_long_mode: u8,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlReadLinksResult {
    pub n_links: usize,
    pub end_x: PlBuf,
    pub end_y: PlBuf,
    pub support: PlBuf,
    pub mean_gap_bp: PlBuf,
    pub std_gap_bp: PlBuf,
}

impl PlReadLinksResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_links: 0,
            end_x: PlBuf::empty::<u32>(),
            end_y: PlBuf::empty::<u32>(),
            support: PlBuf::empty::<u32>(),
            mean_gap_bp: PlBuf::empty::<f32>(),
            std_gap_bp: PlBuf::empty::<f32>(),
        }
    }
}

#[derive(Default)]
struct LinkAcc {
    gaps: Vec<i32>,
}

fn finalize_links(acc: HashMap<u64, LinkAcc>, min_support: usize) -> PlReadLinksResult {
    let mut rows: Vec<(u32, u32, u32, f32, f32)> = Vec::with_capacity(acc.len());
    for (k, mut la) in acc {
        if la.gaps.len() < min_support {
            continue;
        }
        la.gaps.sort_unstable();
        let n = la.gaps.len();
        let med = la.gaps[n / 2] as f64;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut cnt = 0usize;
        // Robust trimmed mean/std around median to reject chimeric outlier spans.
        for &g in &la.gaps {
            let gf = g as f64;
            if (gf - med).abs() <= 4_000.0 || n < 4 {
                sum += gf;
                sum_sq += gf * gf;
                cnt += 1;
            }
        }
        let mean = if cnt > 0 { sum / (cnt as f64) } else { med };
        let var = if cnt > 1 {
            (sum_sq / (cnt as f64) - mean * mean).max(0.0)
        } else {
            0.0
        };
        rows.push((
            (k >> 32) as u32,
            (k & 0xFFFF_FFFF) as u32,
            n as u32,
            mean as f32,
            var.sqrt() as f32,
        ));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let n_links = rows.len();
    let mut end_x = Vec::with_capacity(n_links);
    let mut end_y = Vec::with_capacity(n_links);
    let mut support = Vec::with_capacity(n_links);
    let mut mean_gap_bp = Vec::with_capacity(n_links);
    let mut std_gap_bp = Vec::with_capacity(n_links);
    for (x, y, s, m, sd) in rows {
        end_x.push(x);
        end_y.push(y);
        support.push(s);
        mean_gap_bp.push(m);
        std_gap_bp.push(sd);
    }
    PlReadLinksResult {
        n_links,
        end_x: PlBuf::from_vec(end_x),
        end_y: PlBuf::from_vec(end_y),
        support: PlBuf::from_vec(support),
        mean_gap_bp: PlBuf::from_vec(mean_gap_bp),
        std_gap_bp: PlBuf::from_vec(std_gap_bp),
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_pe_links(
    target_indices: &[u32],
    pair_ids: &[u32],
    target_starts: &[i32],
    target_ends: &[i32],
    strands: &[i8],
    is_primary: &[u8],
    contig_lengths: &[i32],
    max_tip_bp: i32,
    max_gap_bp: i32,
    min_align_bp: i32,
) -> PlReadLinksResult {
    let n = target_indices
        .len()
        .min(pair_ids.len())
        .min(target_starts.len())
        .min(target_ends.len())
        .min(strands.len());
    if n < 2 || contig_lengths.is_empty() {
        return PlReadLinksResult::empty();
    }
    let mut by_pair: HashMap<u32, (usize, usize)> = HashMap::with_capacity(n / 2);
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n / 2);
    for i in 0..n {
        if i < is_primary.len() && is_primary[i] == 0 {
            continue;
        }
        let pid = pair_ids[i];
        if pid == 0 {
            continue;
        }
        let aln_len = target_ends[i] - target_starts[i];
        if aln_len < min_align_bp {
            continue;
        }
        if let Some(&(first_idx, count)) = by_pair.get(&pid) {
            if count == 1 {
                pairs.push((first_idx, i));
                by_pair.insert(pid, (first_idx, 2));
            }
        } else {
            by_pair.insert(pid, (i, 1));
        }
    }
    if pairs.is_empty() {
        return PlReadLinksResult::empty();
    }

    // Estimate empirical inward FR insert size from concordant same-contig pairs.
    let mut inserts: Vec<i32> = Vec::new();
    for &(ia, ib) in &pairs {
        let u = target_indices[ia] as usize;
        let v = target_indices[ib] as usize;
        if u != v || u >= contig_lengths.len() || strands[ia] == strands[ib] {
            continue;
        }
        let (f_i, r_i) = if strands[ia] > 0 { (ia, ib) } else { (ib, ia) };
        let span = target_ends[r_i] - target_starts[f_i];
        if span > 0 && span <= max_gap_bp.max(2_000) {
            inserts.push(span);
        }
    }
    let med_insert = if inserts.is_empty() {
        350
    } else {
        inserts.sort_unstable();
        inserts[inserts.len() / 2]
    };
    let eff_tip = max_tip_bp.max(med_insert * 2);

    let mut acc: HashMap<u64, LinkAcc> = HashMap::new();
    for &(ia, ib) in &pairs {
        let u = target_indices[ia] as usize;
        let v = target_indices[ib] as usize;
        if u >= contig_lengths.len() || v >= contig_lengths.len() {
            continue;
        }
        let sa = strands[ia] > 0;
        let sb = strands[ib] > 0;
        let end_a = (u as u32) * 2 + u32::from(sa);
        let end_b = (v as u32) * 2 + u32::from(sb);
        if end_a == end_b {
            continue;
        }
        let da = if sa {
            contig_lengths[u] - target_ends[ia]
        } else {
            target_starts[ia]
        };
        let db = if sb {
            contig_lengths[v] - target_ends[ib]
        } else {
            target_starts[ib]
        };
        if da < 0 || db < 0 || da > eff_tip || db > eff_tip {
            continue;
        }
        // Reject normal internal same-contig inward pairs (not wrapping circularly).
        if u == v {
            let (f_i, r_i) = if sa { (ia, ib) } else { (ib, ia) };
            let internal_span = target_ends[r_i] - target_starts[f_i];
            if internal_span > 0 && internal_span <= eff_tip * 2 {
                continue;
            }
        }
        let la = target_ends[ia] - target_starts[ia];
        let lb = target_ends[ib] - target_starts[ib];
        let est_gap = med_insert - la - lb - da - db;
        if est_gap < -1_000 || est_gap > max_gap_bp {
            continue;
        }
        let (lo, hi) = if end_a < end_b {
            (end_a, end_b)
        } else {
            (end_b, end_a)
        };
        let key = ((lo as u64) << 32) | (hi as u64);
        acc.entry(key).or_default().gaps.push(est_gap);
    }
    finalize_links(acc, 1)
}

#[allow(clippy::too_many_arguments)]
fn extract_long_links(
    query_indices: &[u32],
    target_indices: &[u32],
    query_starts: &[i32],
    query_ends: &[i32],
    target_starts: &[i32],
    target_ends: &[i32],
    strands: &[i8],
    contig_lengths: &[i32],
    max_tip_bp: i32,
    max_gap_bp: i32,
    min_align_bp: i32,
) -> PlReadLinksResult {
    let n = query_indices
        .len()
        .min(target_indices.len())
        .min(query_starts.len())
        .min(query_ends.len())
        .min(target_starts.len())
        .min(target_ends.len())
        .min(strands.len());
    if n < 2 || contig_lengths.is_empty() {
        return PlReadLinksResult::empty();
    }
    let mut order: Vec<usize> = (0..n)
        .filter(|&i| {
            (target_indices[i] as usize) < contig_lengths.len()
                && (query_ends[i] - query_starts[i]) >= min_align_bp
        })
        .collect();
    if order.len() < 2 {
        return PlReadLinksResult::empty();
    }
    order.sort_unstable_by(|&a, &b| {
        query_indices[a]
            .cmp(&query_indices[b])
            .then_with(|| query_starts[a].cmp(&query_starts[b]))
    });

    let mut acc: HashMap<u64, LinkAcc> = HashMap::new();
    let mut pos = 0usize;
    while pos < order.len() {
        let cur_q = query_indices[order[pos]];
        let mut end_p = pos + 1;
        while end_p < order.len() && query_indices[order[end_p]] == cur_q {
            end_p += 1;
        }
        if end_p - pos >= 2 {
            for a_i in pos..(end_p - 1) {
                let ia = order[a_i];
                let ib = order[a_i + 1];
                let u = target_indices[ia] as usize;
                let v = target_indices[ib] as usize;
                let ur = u32::from(strands[ia] < 0);
                let vr = u32::from(strands[ib] < 0);
                if u == v && ur == vr && target_starts[ib] > target_starts[ia] {
                    continue;
                }
                let q_gap = query_starts[ib] - query_ends[ia];
                if q_gap < -1_500 || q_gap > max_gap_bp {
                    continue;
                }
                let u_tail = if ur != 0 {
                    target_starts[ia]
                } else {
                    contig_lengths[u] - target_ends[ia]
                };
                let v_head = if vr != 0 {
                    contig_lengths[v] - target_ends[ib]
                } else {
                    target_starts[ib]
                };
                if u_tail < 0 || v_head < 0 || u_tail > max_tip_bp || v_head > max_tip_bp {
                    continue;
                }
                let est_gap = q_gap - u_tail - v_head;
                if est_gap < -2_000 || est_gap > max_gap_bp {
                    continue;
                }
                let end_a = (u as u32) * 2 + (1 - ur);
                let end_b = (v as u32) * 2 + vr;
                if end_a == end_b {
                    continue;
                }
                let (lo, hi) = if end_a < end_b {
                    (end_a, end_b)
                } else {
                    (end_b, end_a)
                };
                let key = ((lo as u64) << 32) | (hi as u64);
                acc.entry(key).or_default().gaps.push(est_gap);
            }
        }
        pos = end_p;
    }
    finalize_links(acc, 1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_assemble_read_pole_links(
    view_ptr: *const PlReadLinksInputView,
    out: *mut PlReadLinksResult,
) {
    if out.is_null() {
        return;
    }
    if view_ptr.is_null() {
        unsafe {
            *out = PlReadLinksResult::empty();
        }
        return;
    }
    let inp = unsafe { *view_ptr };
    if inp.n_mappings < 2 || inp.n_contigs == 0 {
        unsafe {
            *out = PlReadLinksResult::empty();
        }
        return;
    }
    let q_idx = unsafe { slice_or_empty(inp.query_indices, inp.n_mappings) };
    let t_idx = unsafe { slice_or_empty(inp.target_indices, inp.n_mappings) };
    let p_ids = unsafe { slice_or_empty(inp.pair_ids, inp.n_mappings) };
    let q_s = unsafe { slice_or_empty(inp.query_starts, inp.n_mappings) };
    let q_e = unsafe { slice_or_empty(inp.query_ends, inp.n_mappings) };
    let t_s = unsafe { slice_or_empty(inp.target_starts, inp.n_mappings) };
    let t_e = unsafe { slice_or_empty(inp.target_ends, inp.n_mappings) };
    let strands = unsafe { slice_or_empty(inp.strands, inp.n_mappings) };
    let is_prim = unsafe { slice_or_empty(inp.is_primary, inp.n_mappings) };
    let c_lens = unsafe { slice_or_empty(inp.contig_lengths, inp.n_contigs) };

    let res = if inp.is_long_mode != 0 {
        extract_long_links(
            q_idx,
            t_idx,
            q_s,
            q_e,
            t_s,
            t_e,
            strands,
            c_lens,
            inp.max_tip_bp,
            inp.max_gap_bp,
            inp.min_align_bp,
        )
    } else {
        extract_pe_links(
            t_idx,
            p_ids,
            t_s,
            t_e,
            strands,
            is_prim,
            c_lens,
            inp.max_tip_bp,
            inp.max_gap_bp,
            inp.min_align_bp,
        )
    };
    unsafe {
        *out = res;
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
    fn pe_inward_pairs_link_physical_ends() {
        // Two contigs of 1000 bp linked (0, +) -> (1, +), gap 50 bp.
        // Concordant internal pair on c0 gives insert = 300 bp.
        // Bridging pair: mate 1 on c0 '+' at [850, 970] (d=30), mate 2 on c1 '-' at [20, 140] (d=20).
        let t_idx = [0u32, 0, 0, 1, 0, 1];
        let p_ids = [1u32, 1, 2, 2, 3, 3];
        let t_s = [100i32, 280, 850, 20, 860, 10];
        let t_e = [220i32, 400, 970, 140, 980, 130];
        let strands = [1i8, -1, 1, -1, 1, -1];
        let prim = [1u8; 6];
        let c_lens = [1000i32, 1000];

        let res = extract_pe_links(
            &t_idx, &p_ids, &t_s, &t_e, &strands, &prim, &c_lens, 800, 2_000, 50,
        );
        let ex: Vec<u32> = unsafe { take_vec(res.end_x) };
        let ey: Vec<u32> = unsafe { take_vec(res.end_y) };
        let sup: Vec<u32> = unsafe { take_vec(res.support) };
        let mg: Vec<f32> = unsafe { take_vec(res.mean_gap_bp) };
        let _sd: Vec<f32> = unsafe { take_vec(res.std_gap_bp) };
        assert_eq!(ex, vec![1]); // 3' end of contig 0
        assert_eq!(ey, vec![2]); // 5' end of contig 1
        assert_eq!(sup, vec![2]);
        assert!(mg[0] >= -50.0 && mg[0] <= 100.0);
    }
}
