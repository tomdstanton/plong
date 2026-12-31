//! Parallel repeat-corridor Dijkstra search between anchor physical contig ends.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::BitAnd;

use crate::prior::PriorEdge;
use crate::soa::buf::{PlBuf, slice_or_empty};
use crate::soa::pool::parallel_map;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlCorridorInputView {
    pub n_nodes: usize,
    pub contig_lengths: *const i32,
    pub edge_indptr: *const u32,
    pub edge_targets: *const u32,
    pub edge_types: *const u32,
    pub edge_overlaps: *const i32,
    pub n_edges: usize,
    pub is_anchor: *const u8,
    pub is_chr_arm: *const u8,
    pub max_corridor_bp: i32,
    pub max_hops: usize,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlCorridorResult {
    pub n_corridors: usize,
    pub end_x: PlBuf,
    pub end_y: PlBuf,
    pub net_gap_bp: PlBuf,
    pub step_unitigs: PlBuf,
    pub step_revs: PlBuf,
    pub step_ovs: PlBuf,
    pub close_ovs: PlBuf,
    pub offsets: PlBuf,
    pub lengths: PlBuf,
}

impl PlCorridorResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_corridors: 0,
            end_x: PlBuf::empty::<u32>(),
            end_y: PlBuf::empty::<u32>(),
            net_gap_bp: PlBuf::empty::<i32>(),
            step_unitigs: PlBuf::empty::<i32>(),
            step_revs: PlBuf::empty::<u8>(),
            step_ovs: PlBuf::empty::<i32>(),
            close_ovs: PlBuf::empty::<i32>(),
            offsets: PlBuf::empty::<i32>(),
            lengths: PlBuf::empty::<i32>(),
        }
    }
}

/// 32-bit packed `baclib.seq.assembly.ContigEdge` word: `SRC_REV[1]`, `TGT_REV[2]`.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq)]
struct ContigEdgeWord(u32);

impl ContigEdgeWord {
    const SRC_REV_BIT: u32 = 1 << 1;
    const TGT_REV_BIT: u32 = 1 << 2;

    #[inline]
    fn src_rev(self) -> usize {
        ((self & Self::SRC_REV_BIT) != 0) as usize
    }

    #[inline]
    fn tgt_rev(self) -> u8 {
        ((self & Self::TGT_REV_BIT) != 0) as u8
    }
}

impl BitAnd<u32> for ContigEdgeWord {
    type Output = u32;

    #[inline]
    fn bitand(self, rhs: u32) -> u32 {
        self.0 & rhs
    }
}

struct CorridorRow {
    end_x: u32,
    end_y: u32,
    net_gap_bp: i32,
    steps: Vec<(i32, u8, i32)>,
    close_ov: i32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn find_corridors_core(
    n_nodes: usize,
    contig_lengths: &[i32],
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
    edge_overlaps: &[i32],
    is_anchor: &[u8],
    is_chr_arm: &[u8],
    max_corridor_bp: i32,
    max_hops: usize,
) -> PlCorridorResult {
    if n_nodes == 0 || edge_indptr.len() < n_nodes + 1 {
        return PlCorridorResult::empty();
    }
    let mut adj: Vec<Vec<(usize, u8, i32)>> = vec![Vec::new(); 2 * n_nodes];
    for u in 0..n_nodes {
        let es = edge_indptr[u] as usize;
        let ee = (edge_indptr[u + 1] as usize).min(edge_targets.len());
        for e in es..ee {
            let v = edge_targets[e] as usize;
            if v >= n_nodes {
                continue;
            }
            let ew = ContigEdgeWord(edge_types[e]);
            let sr = ew.src_rev();
            let tr = ew.tgt_rev();
            let ov = if e < edge_overlaps.len() {
                edge_overlaps[e].max(0)
            } else {
                0
            };
            adj[2 * u + sr].push((v, tr, ov));
        }
    }

    let eff_hops = max_hops.max(1);
    let eff_bp = max_corridor_bp.max(0);
    let per_end = parallel_map(2 * n_nodes, |x| -> Vec<CorridorRow> {
        let u = x / 2;
        if is_anchor[u] == 0 || is_chr_arm[u] != 0 {
            return Vec::new();
        }
        // Exiting physical end `x` corresponds to traversing `u` with orientation `ur = 1 - (x & 1)`.
        let ur = 1 - (x & 1);
        let start_state = 2 * u + ur;
        let mut out: Vec<CorridorRow> = Vec::new();
        let mut best_for_y: HashMap<u32, i32> = HashMap::new();
        let mut best_state: HashMap<usize, i32> = HashMap::new();
        let mut heap: BinaryHeap<Reverse<(i32, usize, usize, Vec<(i32, u8, i32)>)>> =
            BinaryHeap::new();

        for &(nxt, nxt_rev, ov) in &adj[start_state] {
            if is_chr_arm[nxt] != 0 {
                continue;
            }
            if is_anchor[nxt] != 0 {
                let y = (nxt as u32) * 2 + (nxt_rev as u32);
                if (x as u32) < y {
                    let gap = -ov;
                    let entry = best_for_y.entry(y).or_insert(i32::MAX);
                    if gap < *entry {
                        *entry = gap;
                        out.push(CorridorRow {
                            end_x: x as u32,
                            end_y: y,
                            net_gap_bp: gap,
                            steps: Vec::new(),
                            close_ov: ov,
                        });
                    }
                }
                continue;
            }
            let step_len = (contig_lengths[nxt] - ov).max(0);
            if step_len <= eff_bp {
                heap.push(Reverse((
                    step_len,
                    1,
                    2 * nxt + (nxt_rev as usize),
                    vec![(nxt as i32, nxt_rev, ov)],
                )));
            }
        }

        while let Some(Reverse((cur_len, hops, state, path))) = heap.pop() {
            if hops >= eff_hops {
                continue;
            }
            if let Some(&prev) = best_state.get(&state)
                && prev <= cur_len
            {
                continue;
            }
            best_state.insert(state, cur_len);

            for &(nxt, nxt_rev, ov) in &adj[state] {
                if is_chr_arm[nxt] != 0 {
                    continue;
                }
                if is_anchor[nxt] != 0 {
                    let y = (nxt as u32) * 2 + (nxt_rev as u32);
                    if (x as u32) < y {
                        let gap = cur_len - ov;
                        let entry = best_for_y.entry(y).or_insert(i32::MAX);
                        if gap < *entry {
                            *entry = gap;
                            out.push(CorridorRow {
                                end_x: x as u32,
                                end_y: y,
                                net_gap_bp: gap,
                                steps: path.clone(),
                                close_ov: ov,
                            });
                        }
                    }
                    continue;
                }
                // Avoid revisiting the same repeat state inside a single corridor.
                if path
                    .iter()
                    .any(|&(pu, pr, _)| pu == nxt as i32 && pr == nxt_rev)
                {
                    continue;
                }
                let new_len = cur_len + (contig_lengths[nxt] - ov).max(0);
                if new_len <= eff_bp {
                    let mut next_path = path.clone();
                    next_path.push((nxt as i32, nxt_rev, ov));
                    heap.push(Reverse((
                        new_len,
                        hops + 1,
                        2 * nxt + (nxt_rev as usize),
                        next_path,
                    )));
                }
            }
        }
        // Keep only the single best corridor per (x, y) pair.
        let mut dedup: HashMap<u32, CorridorRow> = HashMap::with_capacity(best_for_y.len());
        for row in out {
            match dedup.get(&row.end_y) {
                Some(prev) if prev.net_gap_bp <= row.net_gap_bp => {}
                _ => {
                    dedup.insert(row.end_y, row);
                }
            }
        }
        let mut final_rows: Vec<CorridorRow> = dedup.into_values().collect();
        final_rows.sort_by_key(|r| r.end_y);
        final_rows
    });

    let mut end_x: Vec<u32> = Vec::new();
    let mut end_y: Vec<u32> = Vec::new();
    let mut net_gap_bp: Vec<i32> = Vec::new();
    let mut step_unitigs: Vec<i32> = Vec::new();
    let mut step_revs: Vec<u8> = Vec::new();
    let mut step_ovs: Vec<i32> = Vec::new();
    let mut close_ovs: Vec<i32> = Vec::new();
    let mut offsets: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::new();

    for bucket in per_end {
        for row in bucket {
            end_x.push(row.end_x);
            end_y.push(row.end_y);
            net_gap_bp.push(row.net_gap_bp);
            close_ovs.push(row.close_ov);
            offsets.push(step_unitigs.len() as i32);
            lengths.push(row.steps.len() as i32);
            for (u_i, r_i, ov_i) in row.steps {
                step_unitigs.push(u_i);
                step_revs.push(r_i);
                step_ovs.push(ov_i);
            }
        }
    }

    PlCorridorResult {
        n_corridors: end_x.len(),
        end_x: PlBuf::from_vec(end_x),
        end_y: PlBuf::from_vec(end_y),
        net_gap_bp: PlBuf::from_vec(net_gap_bp),
        step_unitigs: PlBuf::from_vec(step_unitigs),
        step_revs: PlBuf::from_vec(step_revs),
        step_ovs: PlBuf::from_vec(step_ovs),
        close_ovs: PlBuf::from_vec(close_ovs),
        offsets: PlBuf::from_vec(offsets),
        lengths: PlBuf::from_vec(lengths),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_assemble_corridor_paths(
    view_ptr: *const PlCorridorInputView,
    out: *mut PlCorridorResult,
) {
    if out.is_null() {
        return;
    }
    if view_ptr.is_null() {
        unsafe {
            *out = PlCorridorResult::empty();
        }
        return;
    }
    let inp = unsafe { *view_ptr };
    if inp.n_nodes == 0 {
        unsafe {
            *out = PlCorridorResult::empty();
        }
        return;
    }
    let contig_lengths = unsafe { slice_or_empty(inp.contig_lengths, inp.n_nodes) };
    let edge_indptr = unsafe { slice_or_empty(inp.edge_indptr, inp.n_nodes + 1) };
    let edge_targets = unsafe { slice_or_empty(inp.edge_targets, inp.n_edges) };
    let edge_types = unsafe { slice_or_empty(inp.edge_types, inp.n_edges) };
    let edge_overlaps = unsafe { slice_or_empty(inp.edge_overlaps, inp.n_edges) };
    let is_anchor = unsafe { slice_or_empty(inp.is_anchor, inp.n_nodes) };
    let is_chr_arm = unsafe { slice_or_empty(inp.is_chr_arm, inp.n_nodes) };

    let res = find_corridors_core(
        inp.n_nodes,
        contig_lengths,
        edge_indptr,
        edge_targets,
        edge_types,
        edge_overlaps,
        is_anchor,
        is_chr_arm,
        inp.max_corridor_bp,
        inp.max_hops,
    );
    unsafe {
        *out = res;
    }
}

pub(crate) struct SynView<'a> {
    pub wk: usize,
    pub n_families: usize,
    pub n_prior_edges: usize,
    pub max_gap_bp: i32,
    pub tip_fams: &'a [i32],
    pub tip_poles: &'a [u8],
    pub tip_margins: &'a [i32],
    pub tip_sims: &'a [f32],
    pub p_offs: &'a [i32],
    pub p_lens: &'a [i32],
    pub p_edges: &'a [u32],
    pub p_col: &'a [f32],
    pub p_inv: &'a [f32],
    pub p_mg: &'a [f32],
    pub p_sg: &'a [f32],
}

#[derive(Copy, Clone)]
struct CorDagNode {
    in_end: usize,
    out_end: usize,
    start_bp: i32,
    end_bp: i32,
}

const STEP_MIN_HOP_SYN: f32 = 0.15;

pub(crate) fn score_end_pair_synteny(
    sv: &SynView<'_>,
    end_a: usize,
    end_b: usize,
    known_gap: Option<f32>,
) -> (f32, f32, f32) {
    let wk = sv.wk;
    if wk == 0 || sv.n_families == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut syn_best_1 = 0.0f32;
    let mut syn_best_2 = 0.0f32;
    let mut syn_est_gap = 0.0f32;
    let mut syn_gap_w = 0.0f32;
    for sa in 0..wk {
        let fa = sv.tip_fams[end_a * wk + sa];
        if fa < 0 || (fa as usize) >= sv.n_families {
            continue;
        }
        let pa = sv.tip_poles[end_a * wk + sa];
        let ma = sv.tip_margins[end_a * wk + sa] as f32;
        if ma > 12_000.0 {
            continue;
        }
        let sim_a = sv.tip_sims[end_a * wk + sa];
        let o = sv.p_offs[fa as usize] as usize;
        let l = sv.p_lens[fa as usize] as usize;
        let slot_decay_a = 0.85f32.powi(sa as i32);

        for sb in 0..wk {
            let fb = sv.tip_fams[end_b * wk + sb];
            if fb < 0 || (fb as usize) >= sv.n_families {
                continue;
            }
            let pb = sv.tip_poles[end_b * wk + sb];
            let mb = sv.tip_margins[end_b * wk + sb] as f32;
            if mb > 12_000.0 {
                continue;
            }
            let sim_b = sv.tip_sims[end_b * wk + sb];
            let slot_decay_b = 0.85f32.powi(sb as i32);

            let mut best_ab = 0.0f32;
            let mut best_gap_ab = 0.0f32;
            for ei in o..(o + l).min(sv.n_prior_edges) {
                let edge = PriorEdge(sv.p_edges[ei]);
                if edge.src_3p() != pa || edge.target_family() != (fb as u32) {
                    continue;
                }
                let raw_s = if edge.tgt_3p() == pb {
                    sv.p_col[ei]
                } else {
                    sv.p_inv[ei]
                };
                if raw_s <= 0.0 {
                    continue;
                }
                let mu = sv.p_mg[ei];
                let sd = sv.p_sg[ei].max(1_500.0);
                let dist_w = if let Some(kg) = known_gap {
                    let diff = (ma + kg + mb - mu).abs() - 400.0;
                    if diff <= 0.0 {
                        1.0
                    } else {
                        (-0.5 * (diff / sd).powi(2)).exp().max(0.15)
                    }
                } else {
                    let implied_gap = mu - ma - mb;
                    if implied_gap < -1_500.0 || implied_gap > sv.max_gap_bp as f32 {
                        continue;
                    }
                    1.0
                };
                let sc = raw_s * sim_a * sim_b * slot_decay_a * slot_decay_b * dist_w;
                if sc > best_ab {
                    best_ab = sc;
                    best_gap_ab = mu - ma - mb;
                }
            }
            if best_ab > 0.0 {
                syn_est_gap += best_ab * best_gap_ab;
                syn_gap_w += best_ab;
                if best_ab > syn_best_1 {
                    syn_best_2 = syn_best_1;
                    syn_best_1 = best_ab;
                } else if best_ab > syn_best_2 {
                    syn_best_2 = best_ab;
                }
            }
        }
    }
    (syn_best_1 + 0.5 * syn_best_2, syn_est_gap, syn_gap_w)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_corridor_stepping_stones(
    sv: &SynView<'_>,
    ci: usize,
    n_nodes: usize,
    contig_lengths: &[i32],
    cor_ex: &[u32],
    cor_ey: &[u32],
    cor_steps: &[i32],
    cor_revs: &[u8],
    cor_sovs: &[i32],
    cor_covs: &[i32],
    cor_offs: &[i32],
    cor_lens: &[i32],
) -> f32 {
    if sv.wk == 0
        || sv.n_families == 0
        || ci >= cor_offs.len()
        || ci >= cor_lens.len()
        || ci >= cor_covs.len()
    {
        return 0.0;
    }
    let so = cor_offs[ci].max(0) as usize;
    let sl = cor_lens[ci].max(0) as usize;
    if sl == 0 || so + sl > cor_steps.len() || so + sl > cor_revs.len() || so + sl > cor_sovs.len()
    {
        return 0.0;
    }
    let start_end = cor_ex[ci] as usize;
    let end_end = cor_ey[ci] as usize;
    let wk = sv.wk;

    let mut nodes: Vec<CorDagNode> = Vec::with_capacity(sl + 2);
    nodes.push(CorDagNode {
        in_end: start_end,
        out_end: start_end,
        start_bp: 0,
        end_bp: 0,
    });
    let mut pos: i32 = 0;
    for k in 0..sl {
        let su = cor_steps[so + k];
        if su < 0 || (su as usize) >= n_nodes {
            continue;
        }
        let u_k = su as usize;
        let r_k = (cor_revs[so + k] & 1) as usize;
        let ov_k = cor_sovs[so + k].max(0);
        let step_start_bp = pos - ov_k;
        let step_end_bp = step_start_bp + contig_lengths[u_k];
        pos = step_end_bp;
        let has_gene = sv.tip_fams[(2 * u_k) * wk] >= 0 || sv.tip_fams[(2 * u_k + 1) * wk] >= 0;
        if has_gene {
            nodes.push(CorDagNode {
                in_end: 2 * u_k + r_k,
                out_end: 2 * u_k + (1 - r_k),
                start_bp: step_start_bp,
                end_bp: step_end_bp,
            });
        }
    }
    if nodes.len() <= 1 {
        return 0.0;
    }
    let end_start_bp = pos - cor_covs[ci].max(0);
    nodes.push(CorDagNode {
        in_end: end_end,
        out_end: end_end,
        start_bp: end_start_bp,
        end_bp: end_start_bp,
    });

    let n_dag = nodes.len();
    let mut dp: Vec<Option<(f32, f32, usize, f32)>> = vec![None; n_dag];
    dp[0] = Some((f32::INFINITY, 0.0, 0, f32::INFINITY));

    for p in 0..(n_dag - 1) {
        let Some((p_min, p_sum, p_hops, _)) = dp[p] else {
            continue;
        };
        for q in (p + 1)..n_dag {
            if p == 0 && q == n_dag - 1 {
                continue;
            }
            let seg_gap = nodes[q].start_bp - nodes[p].end_bp;
            if seg_gap < -1_500 || seg_gap > sv.max_gap_bp {
                continue;
            }
            let (w_pq, _, _) =
                score_end_pair_synteny(sv, nodes[p].out_end, nodes[q].in_end, Some(seg_gap as f32));
            if w_pq < STEP_MIN_HOP_SYN {
                continue;
            }
            let n_min = p_min.min(w_pq);
            let n_sum = p_sum + w_pq;
            let n_h = p_hops + 1;
            let obj = 0.92f32.powi((n_h - 1) as i32) * (0.65 * (n_sum / n_h as f32) + 0.35 * n_min);
            if dp[q].is_none_or(|(_, _, _, prev)| obj > prev) {
                dp[q] = Some((n_min, n_sum, n_h, obj));
            }
        }
    }
    dp[n_dag - 1].map_or(0.0, |(_, _, _, obj)| obj)
}

#[derive(Clone)]
pub(crate) struct CandEdge {
    pub end_x: u32,
    pub end_y: u32,
    pub base_no_comm: f32,
    pub score: f32,
    pub corridor_idx: i32,
    pub est_gap_bp: i32,
    pub pe_support: u32,
    pub long_support: u32,
    pub syn_score: f32,
    pub c_dot: f32,
    pub both_comm: bool,
    pub is_phys: bool,
}

#[derive(Copy, Clone)]
pub(crate) struct AcceptedMatch {
    pub edge_idx: usize,
    pub margin: f32,
    pub can_stitch: u8,
}

#[inline]
pub(crate) fn is_backed(c: &CandEdge) -> bool {
    c.syn_score > 0.05
        || c.pe_support >= 2
        || c.long_support >= 2
        || (c.corridor_idx >= 0 && c.both_comm && c.c_dot >= 0.50 && c.est_gap_bp <= 3_500)
}

#[inline]
pub(crate) fn corridor_cap_ok(
    corridor_idx: i32,
    cor_offs: &[i32],
    cor_lens: &[i32],
    cor_steps: &[i32],
    rem_cap: &[i32],
) -> bool {
    if corridor_idx < 0 {
        return true;
    }
    let ci = corridor_idx as usize;
    let so = cor_offs[ci].max(0) as usize;
    let sl = cor_lens[ci].max(0) as usize;
    let slice = &cor_steps[so..(so + sl).min(cor_steps.len())];
    for &su in slice {
        if su >= 0 && (su as usize) < rem_cap.len() {
            let need = slice.iter().filter(|&&x| x == su).count() as i32;
            if rem_cap[su as usize] < need {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(crate) fn adjust_corridor_cap(
    corridor_idx: i32,
    cor_offs: &[i32],
    cor_lens: &[i32],
    cor_steps: &[i32],
    rem_cap: &mut [i32],
    delta: i32,
) {
    if corridor_idx < 0 {
        return;
    }
    let ci = corridor_idx as usize;
    let so = cor_offs[ci].max(0) as usize;
    let sl = cor_lens[ci].max(0) as usize;
    for &su in &cor_steps[so..(so + sl).min(cor_steps.len())] {
        if su >= 0 && (su as usize) < rem_cap.len() {
            rem_cap[su as usize] += delta;
        }
    }
}

pub(crate) fn corridor_pair_fits_with_refund(
    c1: i32,
    c2: i32,
    c_refund: i32,
    cor_offs: &[i32],
    cor_lens: &[i32],
    cor_steps: &[i32],
    rem_cap: &[i32],
) -> bool {
    if c1 < 0 && c2 < 0 {
        return true;
    }
    let mut deltas: Vec<(usize, i32)> = Vec::new();
    let mut add = |ci: i32, d: i32| {
        if ci < 0 {
            return;
        }
        let idx = ci as usize;
        let so = cor_offs[idx].max(0) as usize;
        let sl = cor_lens[idx].max(0) as usize;
        for &su in &cor_steps[so..(so + sl).min(cor_steps.len())] {
            if su < 0 || (su as usize) >= rem_cap.len() {
                continue;
            }
            let ru = su as usize;
            if let Some((_, v)) = deltas.iter_mut().find(|(k, _)| *k == ru) {
                *v += d;
            } else {
                deltas.push((ru, d));
            }
        }
    };
    add(c_refund, 1);
    add(c1, -1);
    add(c2, -1);
    deltas.iter().all(|&(ru, d)| rem_cap[ru] + d >= 0)
}

#[inline]
pub(crate) fn eval_comm_term(
    u: usize,
    v: usize,
    contig_lengths: &[i32],
    comm_ids: &[i32],
    comm_weights: &[f32],
    width: usize,
) -> (f32, f32, bool) {
    if u == v {
        return (0.5, 1.0, true);
    }
    if width == 0 {
        return (0.0, 0.0, false);
    }
    let (su, sv) = (u * width, v * width);
    let (mut u_has, mut v_has, mut dot) = (false, false, 0.0f32);
    for a in 0..width {
        let cu = comm_ids[su + a];
        if cu < 0 {
            continue;
        }
        u_has = true;
        let wu = comm_weights[su + a];
        for b in 0..width {
            let cv = comm_ids[sv + b];
            if cv < 0 {
                continue;
            }
            v_has = true;
            if cu == cv {
                dot += wu * comm_weights[sv + b];
            }
        }
    }
    if !v_has {
        v_has = (0..width).any(|b| comm_ids[sv + b] >= 0);
    }
    if !(u_has && v_has) {
        return (0.0, 0.0, false);
    }
    if dot > 0.0 {
        (1.6 * dot, dot, true)
    } else {
        let scale =
            (contig_lengths[u].min(contig_lengths[v]).max(1) as f32 / 4_000.0).clamp(0.25, 1.0);
        (-1.2 * scale, 0.0, true)
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_chain_comms(
    n_nodes: usize,
    width: usize,
    contig_lengths: &[i32],
    orig_cids: &[i32],
    orig_cwts: &[f32],
    accepted: &[AcceptedMatch],
    scored: &mut [CandEdge],
    matched_flag: &[bool],
    live_cids: &mut [i32],
    live_cwts: &mut [f32],
) {
    if width == 0 {
        return;
    }
    live_cids.copy_from_slice(orig_cids);
    live_cwts.copy_from_slice(orig_cwts);
    let mut parent: Vec<usize> = (0..n_nodes).collect();
    for m in accepted {
        let c = &scored[m.edge_idx];
        let (ru, rv) = (
            uf_find(&mut parent, (c.end_x / 2) as usize),
            uf_find(&mut parent, (c.end_y / 2) as usize),
        );
        if ru != rv {
            parent[ru] = rv;
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for u in 0..n_nodes {
        groups.entry(uf_find(&mut parent, u)).or_default().push(u);
    }
    for members in groups.values() {
        if members.len() < 2 {
            continue;
        }
        let mut acc: HashMap<i32, f32> = HashMap::new();
        for &m in members {
            let l_w = contig_lengths[m].max(1) as f32;
            for sl in 0..width {
                let cid = orig_cids[m * width + sl];
                if cid >= 0 {
                    *acc.entry(cid).or_insert(0.0) += l_w * orig_cwts[m * width + sl];
                }
            }
        }
        let mut items: Vec<(i32, f32)> = acc.into_iter().collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(width);
        let norm: f32 = items.iter().map(|(_, w)| w * w).sum::<f32>().sqrt();
        if norm <= 0.0 {
            continue;
        }
        for &m in members {
            for sl in 0..width {
                let (id, wt) = if sl < items.len() {
                    (items[sl].0, items[sl].1 / norm)
                } else {
                    (-1, 0.0)
                };
                live_cids[m * width + sl] = id;
                live_cwts[m * width + sl] = wt;
            }
        }
    }
    for (idx, c) in scored.iter_mut().enumerate() {
        if matched_flag[idx] {
            continue;
        }
        let (ct, cd, bc) = eval_comm_term(
            (c.end_x / 2) as usize,
            (c.end_y / 2) as usize,
            contig_lengths,
            live_cids,
            live_cwts,
            width,
        );
        c.c_dot = cd;
        c.both_comm = bc;
        c.score = c.base_no_comm + ct;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn augment_one_to_two(
    n_ends: usize,
    scored: &[CandEdge],
    cor_offs: &[i32],
    cor_lens: &[i32],
    cor_steps: &[i32],
    min_stitch_score: f32,
    min_stitch_margin: f32,
    max_gap_bp: i32,
    used_end: &mut [bool],
    matched_flag: &mut [bool],
    rem_cap: &mut [i32],
    accepted: &mut Vec<AcceptedMatch>,
) -> bool {
    let mut any_aug = false;
    for _ in 0..8 {
        let mut inc: Vec<Vec<usize>> = vec![Vec::new(); n_ends];
        for (idx, c) in scored.iter().enumerate() {
            if matched_flag[idx]
                || !is_backed(c)
                || c.score < min_stitch_score
                || (!c.is_phys && (c.est_gap_bp < -1_000 || c.est_gap_bp > max_gap_bp))
            {
                continue;
            }
            inc[c.end_x as usize].push(idx);
            inc[c.end_y as usize].push(idx);
        }
        let mut best_swap: Option<(usize, usize, usize, f32)> = None;
        for (mi, m) in accepted.iter().enumerate() {
            if m.can_stitch == 0 {
                continue;
            }
            let cm = &scored[m.edge_idx];
            let (x, y) = (cm.end_x as usize, cm.end_y as usize);
            for &i1 in &inc[x] {
                let c1 = &scored[i1];
                let z = if c1.end_x as usize == x {
                    c1.end_y as usize
                } else {
                    c1.end_x as usize
                };
                if used_end[z] {
                    continue;
                }
                for &i2 in &inc[y] {
                    if i2 == i1 {
                        continue;
                    }
                    let c2 = &scored[i2];
                    let w = if c2.end_x as usize == y {
                        c2.end_y as usize
                    } else {
                        c2.end_x as usize
                    };
                    if used_end[w] || w == z {
                        continue;
                    }
                    let gain = c1.score + c2.score - cm.score;
                    if gain <= 1.0 || best_swap.is_some_and(|(_, _, _, bg)| gain <= bg) {
                        continue;
                    }
                    if corridor_pair_fits_with_refund(
                        c1.corridor_idx,
                        c2.corridor_idx,
                        cm.corridor_idx,
                        cor_offs,
                        cor_lens,
                        cor_steps,
                        rem_cap,
                    ) {
                        best_swap = Some((mi, i1, i2, gain));
                    }
                }
            }
        }
        let Some((mi, i1, i2, _)) = best_swap else {
            break;
        };
        let old_m = accepted.swap_remove(mi);
        matched_flag[old_m.edge_idx] = false;
        adjust_corridor_cap(
            scored[old_m.edge_idx].corridor_idx,
            cor_offs,
            cor_lens,
            cor_steps,
            rem_cap,
            1,
        );
        for &ni in &[i1, i2] {
            let cn = &scored[ni];
            matched_flag[ni] = true;
            used_end[cn.end_x as usize] = true;
            used_end[cn.end_y as usize] = true;
            adjust_corridor_cap(cn.corridor_idx, cor_offs, cor_lens, cor_steps, rem_cap, -1);
            accepted.push(AcceptedMatch {
                edge_idx: ni,
                margin: cn.score.max(min_stitch_margin),
                can_stitch: 1u8,
            });
        }
        any_aug = true;
    }
    any_aug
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
    fn corridor_finds_repeat_bridge() {
        // Anchor 0 (+) -> Repeat 1 (+) -> Anchor 2 (+), overlaps 30 bp.
        let lens = [2000i32, 500, 2000];
        let ip = [0u32, 1, 3, 4];
        let tg = [1u32, 2, 0, 1];
        let et = [1u32, 1, 1 | (1 << 1) | (1 << 2), 1 | (1 << 1) | (1 << 2)];
        let ov = [30i32, 30, 30, 30];
        let is_anc = [1u8, 0, 1];
        let is_chr = [0u8, 0, 0];

        let res = find_corridors_core(
            lens.len(),
            &lens,
            &ip,
            &tg,
            &et,
            &ov,
            &is_anc,
            &is_chr,
            5000,
            6,
        );
        let ex: Vec<u32> = unsafe { take_vec(res.end_x) };
        let ey: Vec<u32> = unsafe { take_vec(res.end_y) };
        let ng: Vec<i32> = unsafe { take_vec(res.net_gap_bp) };
        let su: Vec<i32> = unsafe { take_vec(res.step_unitigs) };
        let _sr: Vec<u8> = unsafe { take_vec(res.step_revs) };
        let _so: Vec<i32> = unsafe { take_vec(res.step_ovs) };
        let _co: Vec<i32> = unsafe { take_vec(res.close_ovs) };
        let _of: Vec<i32> = unsafe { take_vec(res.offsets) };
        let _ln: Vec<i32> = unsafe { take_vec(res.lengths) };
        assert_eq!(ex, vec![1]);
        assert_eq!(ey, vec![4]);
        assert_eq!(ng, vec![440]);
        assert_eq!(su, vec![1]);
    }
}
