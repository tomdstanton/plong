//! Parallel multi-hop pan-gene synteny transition and directional pole-entropy builder.

use std::collections::HashMap;
use std::ops::{BitAnd, BitOr, BitOrAssign};

use crate::soa::buf::{PlBuf, PlIntervalsView, slice_or_empty};
use crate::soa::pool::parallel_fold_reduce;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlPriorInputView {
    pub node_offsets: *const u32,
    pub n_plasmids: usize,
    pub circular: *const u8,
    pub lengths_bp: *const i64,
    pub contig_indices: *const u32,
    pub intervals: PlIntervalsView,
    pub family_ids: *const u32,
    pub n_nodes: usize,
    pub n_families: usize,
    pub plasmid_counts: *const u32,
    pub copy_counts: *const u32,
    pub max_hops: usize,
    pub hop_decay: f64,
    pub inv_discount: f64,
    pub shrinkage_tau: f64,
    pub max_transitions_per_pole: usize,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlPriorBuildResult {
    pub entropy_5p: PlBuf,
    pub entropy_3p: PlBuf,
    pub specificity_5p: PlBuf,
    pub specificity_3p: PlBuf,
    pub edges: PlBuf,
    pub collinear_scores: PlBuf,
    pub inverted_scores: PlBuf,
    pub mean_gaps_bp: PlBuf,
    pub std_gaps_bp: PlBuf,
    pub offsets: PlBuf,
    pub lengths: PlBuf,
}

impl PlPriorBuildResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            entropy_5p: PlBuf::empty::<f32>(),
            entropy_3p: PlBuf::empty::<f32>(),
            specificity_5p: PlBuf::empty::<f32>(),
            specificity_3p: PlBuf::empty::<f32>(),
            edges: PlBuf::empty::<u32>(),
            collinear_scores: PlBuf::empty::<f32>(),
            inverted_scores: PlBuf::empty::<f32>(),
            mean_gaps_bp: PlBuf::empty::<f32>(),
            std_gaps_bp: PlBuf::empty::<f32>(),
            offsets: PlBuf::empty::<i32>(),
            lengths: PlBuf::empty::<i32>(),
        }
    }
}

/// 32-bit packed prior transition word matching `plong.prior.PriorEdge`:
/// `TARGET_FAMILY[0..30]`, `SRC_3P[30]`, `TGT_3P[31]`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct PriorEdge(pub u32);

impl PriorEdge {
    pub const TARGET_FAMILY_MASK: u32 = 0x3FFF_FFFF;
    pub const SRC_3P_BIT: u32 = 1 << 30;
    pub const TGT_3P_BIT: u32 = 1 << 31;

    #[inline]
    pub const fn pack(target_family: u32, src_3p: u8, tgt_3p: u8) -> Self {
        let mut word = target_family & Self::TARGET_FAMILY_MASK;
        if (src_3p & 1) != 0 {
            word |= Self::SRC_3P_BIT;
        }
        if (tgt_3p & 1) != 0 {
            word |= Self::TGT_3P_BIT;
        }
        Self(word)
    }

    #[inline]
    pub const fn target_family(self) -> u32 {
        self.0 & Self::TARGET_FAMILY_MASK
    }

    #[inline]
    pub const fn src_3p(self) -> u8 {
        ((self.0 & Self::SRC_3P_BIT) != 0) as u8
    }

    #[inline]
    pub const fn tgt_3p(self) -> u8 {
        ((self.0 & Self::TGT_3P_BIT) != 0) as u8
    }
}

impl BitOr for PriorEdge {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOr<u32> for PriorEdge {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: u32) -> Self {
        Self(self.0 | rhs)
    }
}

impl BitOrAssign<u32> for PriorEdge {
    #[inline]
    fn bitor_assign(&mut self, rhs: u32) {
        self.0 |= rhs;
    }
}

impl BitAnd<u32> for PriorEdge {
    type Output = u32;

    #[inline]
    fn bitand(self, rhs: u32) -> u32 {
        self.0 & rhs
    }
}

#[derive(Default, Clone, Copy)]
struct TransAcc {
    w_all: f64,
    w_hop1: f64,
    w_gap: f64,
    w_gap_sq: f64,
}

impl TransAcc {
    #[inline]
    fn add(&mut self, w: f64, is_hop1: bool, gap_bp: f64) {
        self.w_all += w;
        if is_hop1 {
            self.w_hop1 += w;
        }
        self.w_gap += w * gap_bp;
        self.w_gap_sq += w * gap_bp * gap_bp;
    }

    #[inline]
    fn merge(&mut self, other: &Self) {
        self.w_all += other.w_all;
        self.w_hop1 += other.w_hop1;
        self.w_gap += other.w_gap;
        self.w_gap_sq += other.w_gap_sq;
    }
}

#[inline]
fn pack_pole_pair(src_pole: u32, tgt_pole: u32) -> u64 {
    ((src_pole as u64) << 32) | (tgt_pole as u64)
}

#[allow(clippy::too_many_arguments)]
fn build_transitions_core(
    node_offsets: &[u32],
    circular: &[u8],
    lengths_bp: &[i64],
    contig_indices: &[u32],
    starts: &[i32],
    ends: &[i32],
    strands: &[i8],
    family_ids: &[u32],
    n_families: usize,
    plasmid_counts: &[u32],
    copy_counts: &[u32],
    max_hops: usize,
    hop_decay: f64,
    inv_discount: f64,
    shrinkage_tau: f64,
    max_trans_per_pole: usize,
) -> PlPriorBuildResult {
    let n_plasmids = node_offsets.len().saturating_sub(1);
    if n_families == 0 {
        return PlPriorBuildResult::empty();
    }
    let eff_hops = max_hops.max(1);
    let eff_decay = hop_decay.clamp(0.05, 1.0);
    let eff_inv = inv_discount.clamp(0.0, 1.0);
    let eff_tau = shrinkage_tau.max(0.0);
    let max_keep = max_trans_per_pole.max(1);

    let mut hop_weights = vec![1.0f64; eff_hops + 1];
    for h in 2..=eff_hops {
        hop_weights[h] = hop_weights[h - 1] * eff_decay;
    }
    let base_off = node_offsets.first().copied().unwrap_or(0) as usize;

    let merged: HashMap<u64, TransAcc> = parallel_fold_reduce(
        n_plasmids,
        64,
        HashMap::<u64, TransAcc>::new,
        |acc, p_start, p_end| {
            for g in p_start..p_end {
                let ns = (node_offsets[g] as usize).saturating_sub(base_off);
                let ne = (node_offsets[g + 1] as usize)
                    .saturating_sub(base_off)
                    .min(family_ids.len());
                if ne <= ns + 1 {
                    continue;
                }
                let is_circ_g = g < circular.len() && circular[g] != 0;
                let len_g = if g < lengths_bp.len() {
                    lengths_bp[g].max(0)
                } else {
                    0
                };

                // Check whether all nodes in plasmid `g` share a single contig (eligible for wrap).
                let first_c = if ns < contig_indices.len() {
                    contig_indices[ns]
                } else {
                    0
                };
                let mut single_contig = true;
                let mut run_start = ns;
                while run_start < ne {
                    let c_id = if run_start < contig_indices.len() {
                        contig_indices[run_start]
                    } else {
                        0
                    };
                    if c_id != first_c {
                        single_contig = false;
                    }
                    let mut run_end = run_start + 1;
                    while run_end < ne
                        && run_end < contig_indices.len()
                        && contig_indices[run_end] == c_id
                    {
                        run_end += 1;
                    }
                    let run_len = run_end - run_start;
                    let wrap = is_circ_g && single_contig && run_start == ns && run_end == ne;
                    let lim_h = eff_hops.min(run_len.saturating_sub(1));

                    for loc_i in 0..run_len {
                        let i = run_start + loc_i;
                        let fi = family_ids[i] as usize;
                        if fi >= n_families {
                            continue;
                        }
                        let end_i = u32::from(i < strands.len() && strands[i] >= 0);
                        let p_src = (fi as u32) * 2 + end_i;
                        let end_bp_i = if i < ends.len() { ends[i] as i64 } else { 0 };

                        for h in 1..=lim_h {
                            let (loc_j, wrapped) = if loc_i + h < run_len {
                                (loc_i + h, false)
                            } else if wrap {
                                ((loc_i + h) % run_len, true)
                            } else {
                                break;
                            };
                            let j = run_start + loc_j;
                            if i == j {
                                continue;
                            }
                            let fj = family_ids[j] as usize;
                            if fj >= n_families {
                                continue;
                            }
                            let end_j = u32::from(j < strands.len() && strands[j] < 0);
                            let p_tgt = (fj as u32) * 2 + end_j;
                            let start_bp_j = if j < starts.len() {
                                starts[j] as i64
                            } else {
                                0
                            };
                            let gap_bp = if !wrapped {
                                (start_bp_j - end_bp_i) as f64
                            } else {
                                (len_g - end_bp_i + start_bp_j).max(0) as f64
                            };
                            let w = hop_weights[h];
                            let is_h1 = h == 1;
                            let k_fwd = pack_pole_pair(p_src, p_tgt);
                            acc.entry(k_fwd).or_default().add(w, is_h1, gap_bp);
                            let k_rev = pack_pole_pair(p_tgt, p_src);
                            if k_rev != k_fwd {
                                acc.entry(k_rev).or_default().add(w, is_h1, gap_bp);
                            }
                        }
                    }
                    run_start = run_end;
                }
            }
        },
        |mut a, mut b| {
            if b.len() > a.len() {
                std::mem::swap(&mut a, &mut b);
            }
            for (k, v) in b {
                a.entry(k).or_default().merge(&v);
            }
            a
        },
    );

    let n_poles = 2 * n_families;
    let mut pole_edges: Vec<Vec<(u32, TransAcc)>> = vec![Vec::new(); n_poles];
    let mut pole_out_all = vec![0.0f64; n_poles];
    let mut pole_out_h1 = vec![0.0f64; n_poles];
    let mut pole_in_all = vec![0.0f64; n_poles];
    let mut total_w = 0.0f64;

    for (k, v) in merged {
        let sp = (k >> 32) as usize;
        let tp = (k & 0xFFFF_FFFF) as usize;
        if sp < n_poles && tp < n_poles && v.w_all > 0.0 {
            pole_out_all[sp] += v.w_all;
            pole_out_h1[sp] += v.w_hop1;
            pole_in_all[tp] += v.w_all;
            total_w += v.w_all;
            pole_edges[sp].push((tp as u32, v));
        }
    }

    let mut entropy_5p = vec![0.0f32; n_families];
    let mut entropy_3p = vec![0.0f32; n_families];
    let mut spec_pole = vec![0.0f64; n_poles];

    for f in 0..n_families {
        let n_pl = if f < plasmid_counts.len() {
            plasmid_counts[f] as f64
        } else {
            1.0
        };
        let n_cp = if f < copy_counts.len() {
            copy_counts[f] as f64
        } else {
            n_pl.max(1.0)
        };
        let copy_mult = (n_cp / n_pl.max(1.0)).max(1.0);
        let shrink = if eff_tau > 0.0 {
            n_pl / (n_pl + eff_tau)
        } else {
            1.0
        };

        for e in 0..2usize {
            let p = 2 * f + e;
            let h1_tot = pole_out_h1[p];
            let mut ent = 0.0f64;
            if h1_tot > 0.0 {
                for &(_, acc) in &pole_edges[p] {
                    if acc.w_hop1 > 0.0 {
                        let q = acc.w_hop1 / h1_tot;
                        ent -= q * q.ln();
                    }
                }
            }
            let ent_clamped = ent.max(0.0);
            if e == 0 {
                entropy_5p[f] = ent_clamped as f32;
            } else {
                entropy_3p[f] = ent_clamped as f32;
            }
            spec_pole[p] = (1.0 / (1.0 + ent_clamped)) * shrink / copy_mult.sqrt();
        }
    }

    let mut specificity_5p = vec![0.0f32; n_families];
    let mut specificity_3p = vec![0.0f32; n_families];
    for f in 0..n_families {
        specificity_5p[f] = spec_pole[2 * f] as f32;
        specificity_3p[f] = spec_pole[2 * f + 1] as f32;
    }

    let eps = 1e-9f64;
    let mut edges_out: Vec<u32> = Vec::new();
    let mut col_scores_out: Vec<f32> = Vec::new();
    let mut inv_scores_out: Vec<f32> = Vec::new();
    let mut mean_gaps_out: Vec<f32> = Vec::new();
    let mut std_gaps_out: Vec<f32> = Vec::new();
    let mut offsets = vec![0i32; n_families];
    let mut lengths = vec![0i32; n_families];

    for f in 0..n_families {
        offsets[f] = edges_out.len() as i32;
        for e in 0..2u8 {
            let p = 2 * f + (e as usize);
            let out_tot = pole_out_all[p];
            if out_tot <= 0.0 || total_w <= 0.0 || pole_edges[p].is_empty() {
                continue;
            }
            let mut col_map: HashMap<u32, (f64, f64, f64)> =
                HashMap::with_capacity(pole_edges[p].len());
            for &(tp, acc) in &pole_edges[p] {
                let p_cond = acc.w_all / out_tot;
                let pi_t = pole_in_all[tp as usize] / total_w;
                let lo = ((p_cond + eps) / (pi_t + eps)).ln();
                let s_col = (spec_pole[p] * spec_pole[tp as usize]).sqrt() * lo.max(0.0);
                let mean_g = acc.w_gap / acc.w_all;
                let var_g = (acc.w_gap_sq / acc.w_all - mean_g * mean_g).max(0.0);
                col_map.insert(tp, (s_col, mean_g, var_g.sqrt()));
            }

            let mut cands: Vec<(f32, u32, u8, f32, f32, f32, f32)> =
                Vec::with_capacity(col_map.len());
            for (&tp, &(s_col, mean_g, std_g)) in &col_map {
                let flipped = tp ^ 1;
                let s_inv = (eff_inv * s_col).max(
                    col_map
                        .get(&flipped)
                        .map_or(0.0, |&(sc_flip, _, _)| sc_flip),
                );
                let best = s_col.max(s_inv);
                if best > 0.05 {
                    cands.push((
                        best as f32,
                        tp / 2,
                        (tp & 1) as u8,
                        s_col as f32,
                        s_inv as f32,
                        mean_g as f32,
                        std_g as f32,
                    ));
                }
            }
            cands.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            cands.truncate(max_keep);
            for &(_, tf, te, sc, si, mg, sg) in &cands {
                edges_out.push(PriorEdge::pack(tf, e, te).0);
                col_scores_out.push(sc);
                inv_scores_out.push(si);
                mean_gaps_out.push(mg);
                std_gaps_out.push(sg);
            }
        }
        lengths[f] = (edges_out.len() as i32) - offsets[f];
    }

    PlPriorBuildResult {
        entropy_5p: PlBuf::from_vec(entropy_5p),
        entropy_3p: PlBuf::from_vec(entropy_3p),
        specificity_5p: PlBuf::from_vec(specificity_5p),
        specificity_3p: PlBuf::from_vec(specificity_3p),
        edges: PlBuf::from_vec(edges_out),
        collinear_scores: PlBuf::from_vec(col_scores_out),
        inverted_scores: PlBuf::from_vec(inv_scores_out),
        mean_gaps_bp: PlBuf::from_vec(mean_gaps_out),
        std_gaps_bp: PlBuf::from_vec(std_gaps_out),
        offsets: PlBuf::from_vec(offsets),
        lengths: PlBuf::from_vec(lengths),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_prior_build_transitions(
    view_ptr: *const PlPriorInputView,
    out: *mut PlPriorBuildResult,
) {
    if out.is_null() {
        return;
    }
    if view_ptr.is_null() {
        unsafe {
            *out = PlPriorBuildResult::empty();
        }
        return;
    }
    let inp = unsafe { *view_ptr };
    if inp.n_families == 0 || inp.n_plasmids == 0 || inp.n_nodes == 0 {
        unsafe {
            *out = PlPriorBuildResult::empty();
        }
        return;
    }
    let node_offsets = unsafe { slice_or_empty(inp.node_offsets, inp.n_plasmids + 1) };
    let circular = unsafe { slice_or_empty(inp.circular, inp.n_plasmids) };
    let lengths_bp = unsafe { slice_or_empty(inp.lengths_bp, inp.n_plasmids) };
    let contig_indices = unsafe { slice_or_empty(inp.contig_indices, inp.n_nodes) };
    let starts = unsafe { slice_or_empty(inp.intervals.starts, inp.intervals.len) };
    let ends = unsafe { slice_or_empty(inp.intervals.ends, inp.intervals.len) };
    let strands = unsafe { slice_or_empty(inp.intervals.strands, inp.intervals.len) };
    let family_ids = unsafe { slice_or_empty(inp.family_ids, inp.n_nodes) };
    let plasmid_counts = unsafe { slice_or_empty(inp.plasmid_counts, inp.n_families) };
    let copy_counts = unsafe { slice_or_empty(inp.copy_counts, inp.n_families) };

    let res = build_transitions_core(
        node_offsets,
        circular,
        lengths_bp,
        contig_indices,
        starts,
        ends,
        strands,
        family_ids,
        inp.n_families,
        plasmid_counts,
        copy_counts,
        inp.max_hops,
        inp.hop_decay,
        inp.inv_discount,
        inp.shrinkage_tau,
        inp.max_transitions_per_pole,
    );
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
    fn circular_wrap_and_entropy_downweight() {
        // 3 plasmids:
        // P0 (circular, 4000bp): fam 0(+) -> fam 1(+) -> fam 2(+) -> fam 3(+) (wraps 3 -> 0)
        // P1 (linear):           fam 0(+) -> fam 1(+) -> fam 4(+) -> fam 5(+)
        // P2 (linear):           fam 6(+) -> fam 4(+) -> fam 7(+) (fam 4 is promiscuous hub)
        let node_offsets = [0u32, 4, 8, 11];
        let circular = [1u8, 0, 0];
        let lengths_bp = [4000i64, 4000, 3000];
        let contig_indices = [0u32; 11];
        let starts = [
            100, 1100, 2100, 3100, 100, 1100, 2100, 3100, 100, 1100, 2100,
        ];
        let ends = [
            900, 1900, 2900, 3900, 900, 1900, 2900, 3900, 900, 1900, 2900,
        ];
        let strands = [1i8; 11];
        let family_ids = [0u32, 1, 2, 3, 0, 1, 4, 5, 6, 4, 7];
        let plasmid_counts = [2u32, 2, 1, 1, 2, 1, 1, 1];
        let copy_counts = [2u32, 2, 1, 1, 4, 1, 1, 1];

        let res = build_transitions_core(
            &node_offsets,
            &circular,
            &lengths_bp,
            &contig_indices,
            &starts,
            &ends,
            &strands,
            &family_ids,
            8,
            &plasmid_counts,
            &copy_counts,
            3,
            0.65,
            0.45,
            1.5,
            32,
        );
        let e5: Vec<f32> = unsafe { take_vec(res.entropy_5p) };
        let e3: Vec<f32> = unsafe { take_vec(res.entropy_3p) };
        let s5: Vec<f32> = unsafe { take_vec(res.specificity_5p) };
        let s3: Vec<f32> = unsafe { take_vec(res.specificity_3p) };
        let edges: Vec<u32> = unsafe { take_vec(res.edges) };
        let cs: Vec<f32> = unsafe { take_vec(res.collinear_scores) };
        let inv_s: Vec<f32> = unsafe { take_vec(res.inverted_scores) };
        let mg: Vec<f32> = unsafe { take_vec(res.mean_gaps_bp) };
        let _sg: Vec<f32> = unsafe { take_vec(res.std_gaps_bp) };
        let offs: Vec<i32> = unsafe { take_vec(res.offsets) };
        let lens: Vec<i32> = unsafe { take_vec(res.lengths) };

        // Conserved 0(3') -> 1(5') has zero 1-hop entropy and higher specificity than hub 4(3')
        assert!(e3[0] < e3[4]);
        assert!(s3[0] > s3[4]);
        assert!(e5[4] > 0.0 && s5[0] > 0.0);

        // Circular wrap 3(3') -> 0(5') must be present with gap = 4000 - 3900 + 100 = 200bp
        let o3 = offs[3] as usize;
        let l3 = lens[3] as usize;
        let wrap_idx = (o3..o3 + l3)
            .find(|&k| {
                let edge = PriorEdge(edges[k]);
                edge.src_3p() == 1 && edge.target_family() == 0 && edge.tgt_3p() == 0
            })
            .expect("missing circular wrap 3(3') -> 0(5')");
        assert!(cs[wrap_idx] > 0.0);
        assert!(inv_s[wrap_idx] > 0.0 && inv_s[wrap_idx] < cs[wrap_idx]);
        assert!((mg[wrap_idx] - 200.0).abs() < 1.0);

        let mut e = PriorEdge(5);
        e |= PriorEdge::SRC_3P_BIT;
        assert_eq!(e & PriorEdge::TARGET_FAMILY_MASK, 5);
        assert_eq!(e | PriorEdge::TGT_3P_BIT, PriorEdge::pack(5, 1, 1));
        assert_eq!(
            e | PriorEdge(PriorEdge::TGT_3P_BIT),
            PriorEdge::pack(5, 1, 1)
        );
    }
}
