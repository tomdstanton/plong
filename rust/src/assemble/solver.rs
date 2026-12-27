//! Parallel repeat-corridor Dijkstra and capacitated 2V physical contig-end matching solver.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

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

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlSolveInputView {
    pub n_nodes: usize,
    pub contig_lengths: *const i32,
    pub depths: *const f32,
    pub gc: *const f32,
    pub is_anchor: *const u8,
    pub is_chr_arm: *const u8,
    pub repeat_caps: *const i32,
    pub comm_ids: *const i32,
    pub comm_weights: *const f32,
    pub comm_width: usize,
    // Terminal ORF windows per physical end (2*n_nodes * win_k)
    pub win_k: usize,
    pub tip_fams: *const i32,
    pub tip_poles: *const u8,
    pub tip_margins: *const i32,
    pub tip_sims: *const f32,
    // PanPriors transition table
    pub n_families: usize,
    pub prior_offsets: *const i32,
    pub prior_lengths: *const i32,
    pub prior_src_ends: *const u8,
    pub prior_tgt_fams: *const u32,
    pub prior_tgt_ends: *const u8,
    pub prior_col_scores: *const f32,
    pub prior_inv_scores: *const f32,
    pub prior_mean_gaps: *const f32,
    pub prior_std_gaps: *const f32,
    pub n_prior_edges: usize,
    // Corridors
    pub n_corridors: usize,
    pub cor_end_x: *const u32,
    pub cor_end_y: *const u32,
    pub cor_net_gap: *const i32,
    pub cor_step_unitigs: *const i32,
    pub cor_offsets: *const i32,
    pub cor_lengths: *const i32,
    pub n_cor_steps: usize,
    // PE links
    pub n_pe_links: usize,
    pub pe_end_x: *const u32,
    pub pe_end_y: *const u32,
    pub pe_support: *const u32,
    pub pe_mean_gap: *const f32,
    // Long-read links
    pub n_long_links: usize,
    pub long_end_x: *const u32,
    pub long_end_y: *const u32,
    pub long_support: *const u32,
    pub long_mean_gap: *const f32,
    // Hyperparameters
    pub max_gap_bp: i32,
    pub min_stitch_score: f32,
    pub min_stitch_margin: f32,
    pub min_link_score: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlSolveResult {
    pub n_matched: usize,
    pub m_end_x: PlBuf,
    pub m_end_y: PlBuf,
    pub m_score: PlBuf,
    pub m_margin: PlBuf,
    pub m_corridor_idx: PlBuf,
    pub m_est_gap_bp: PlBuf,
    pub m_pe_support: PlBuf,
    pub m_long_support: PlBuf,
    pub m_can_stitch: PlBuf,
    pub n_ambig: usize,
    pub a_end_x: PlBuf,
    pub a_end_y: PlBuf,
    pub a_score: PlBuf,
    pub a_corridor_idx: PlBuf,
}

impl PlSolveResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_matched: 0,
            m_end_x: PlBuf::empty::<u32>(),
            m_end_y: PlBuf::empty::<u32>(),
            m_score: PlBuf::empty::<f32>(),
            m_margin: PlBuf::empty::<f32>(),
            m_corridor_idx: PlBuf::empty::<i32>(),
            m_est_gap_bp: PlBuf::empty::<i32>(),
            m_pe_support: PlBuf::empty::<u32>(),
            m_long_support: PlBuf::empty::<u32>(),
            m_can_stitch: PlBuf::empty::<u8>(),
            n_ambig: 0,
            a_end_x: PlBuf::empty::<u32>(),
            a_end_y: PlBuf::empty::<u32>(),
            a_score: PlBuf::empty::<f32>(),
            a_corridor_idx: PlBuf::empty::<i32>(),
        }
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
fn find_corridors_core(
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
            let et = edge_types[e];
            let sr = ((et >> 1) & 1) as usize;
            let tr = ((et >> 2) & 1) as u8;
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

#[derive(Clone)]
struct CandEdge {
    end_x: u32,
    end_y: u32,
    score: f32,
    corridor_idx: i32,
    est_gap_bp: i32,
    pe_support: u32,
    long_support: u32,
    syn_score: f32,
    is_phys: bool,
}

#[inline]
fn comm_dot(
    u: usize,
    v: usize,
    comm_ids: &[i32],
    comm_weights: &[f32],
    width: usize,
) -> (f32, bool) {
    if width == 0 {
        return (0.0, false);
    }
    let su = u * width;
    let sv = v * width;
    let mut u_has = false;
    let mut v_has = false;
    let mut dot = 0.0f32;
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
        for b in 0..width {
            if comm_ids[sv + b] >= 0 {
                v_has = true;
                break;
            }
        }
    }
    (dot, u_has && v_has)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_assemble_solve_stitching(
    view_ptr: *const PlSolveInputView,
    out: *mut PlSolveResult,
) {
    if out.is_null() {
        return;
    }
    let Some(inp) = (unsafe { view_ptr.as_ref().copied() }).filter(|v| v.n_nodes > 0) else {
        unsafe { *out = PlSolveResult::empty() };
        return;
    };
    let n_nodes = inp.n_nodes;
    let n_ends = 2 * n_nodes;
    let depths = unsafe { slice_or_empty(inp.depths, n_nodes) };
    let gc = unsafe { slice_or_empty(inp.gc, n_nodes) };
    let is_anchor = unsafe { slice_or_empty(inp.is_anchor, n_nodes) };
    let is_chr_arm = unsafe { slice_or_empty(inp.is_chr_arm, n_nodes) };
    let repeat_caps = unsafe { slice_or_empty(inp.repeat_caps, n_nodes) };
    let comm_ids = unsafe { slice_or_empty(inp.comm_ids, n_nodes * inp.comm_width) };
    let comm_weights = unsafe { slice_or_empty(inp.comm_weights, n_nodes * inp.comm_width) };

    let wk = inp.win_k;
    let tip_fams = unsafe { slice_or_empty(inp.tip_fams, n_ends * wk) };
    let tip_poles = unsafe { slice_or_empty(inp.tip_poles, n_ends * wk) };
    let tip_margins = unsafe { slice_or_empty(inp.tip_margins, n_ends * wk) };
    let tip_sims = unsafe { slice_or_empty(inp.tip_sims, n_ends * wk) };

    let p_offs = unsafe { slice_or_empty(inp.prior_offsets, inp.n_families) };
    let p_lens = unsafe { slice_or_empty(inp.prior_lengths, inp.n_families) };
    let p_se = unsafe { slice_or_empty(inp.prior_src_ends, inp.n_prior_edges) };
    let p_tf = unsafe { slice_or_empty(inp.prior_tgt_fams, inp.n_prior_edges) };
    let p_te = unsafe { slice_or_empty(inp.prior_tgt_ends, inp.n_prior_edges) };
    let p_col = unsafe { slice_or_empty(inp.prior_col_scores, inp.n_prior_edges) };
    let p_inv = unsafe { slice_or_empty(inp.prior_inv_scores, inp.n_prior_edges) };
    let p_mg = unsafe { slice_or_empty(inp.prior_mean_gaps, inp.n_prior_edges) };
    let p_sg = unsafe { slice_or_empty(inp.prior_std_gaps, inp.n_prior_edges) };

    let cor_ex = unsafe { slice_or_empty(inp.cor_end_x, inp.n_corridors) };
    let cor_ey = unsafe { slice_or_empty(inp.cor_end_y, inp.n_corridors) };
    let cor_gap = unsafe { slice_or_empty(inp.cor_net_gap, inp.n_corridors) };
    let cor_steps = unsafe { slice_or_empty(inp.cor_step_unitigs, inp.n_cor_steps) };
    let cor_offs = unsafe { slice_or_empty(inp.cor_offsets, inp.n_corridors) };
    let cor_lens = unsafe { slice_or_empty(inp.cor_lengths, inp.n_corridors) };

    let pe_ex = unsafe { slice_or_empty(inp.pe_end_x, inp.n_pe_links) };
    let pe_ey = unsafe { slice_or_empty(inp.pe_end_y, inp.n_pe_links) };
    let pe_sup = unsafe { slice_or_empty(inp.pe_support, inp.n_pe_links) };
    let pe_gap = unsafe { slice_or_empty(inp.pe_mean_gap, inp.n_pe_links) };

    let lr_ex = unsafe { slice_or_empty(inp.long_end_x, inp.n_long_links) };
    let lr_ey = unsafe { slice_or_empty(inp.long_end_y, inp.n_long_links) };
    let lr_sup = unsafe { slice_or_empty(inp.long_support, inp.n_long_links) };
    let lr_gap = unsafe { slice_or_empty(inp.long_mean_gap, inp.n_long_links) };

    // Index corridors, PE links, and long-read links by canonical key (lo, hi).
    let mut cand_meta: HashMap<u64, (i32, i32, u32, f32, u32, f32)> = HashMap::new();
    for ci in 0..inp.n_corridors {
        let (lo, hi) = (cor_ex[ci].min(cor_ey[ci]), cor_ex[ci].max(cor_ey[ci]));
        if lo == hi {
            continue;
        }
        let e = cand_meta
            .entry(((lo as u64) << 32) | (hi as u64))
            .or_insert((-1, 0, 0, 0.0, 0, 0.0));
        if e.0 < 0 || cor_gap[ci] < e.1 {
            e.0 = ci as i32;
            e.1 = cor_gap[ci];
        }
    }
    for (is_lr, exs, eys, sups, gaps) in [
        (false, pe_ex, pe_ey, pe_sup, pe_gap),
        (true, lr_ex, lr_ey, lr_sup, lr_gap),
    ] {
        for i in 0..exs.len() {
            let (lo, hi) = (exs[i].min(eys[i]), exs[i].max(eys[i]));
            let (u, v) = ((lo / 2) as usize, (hi / 2) as usize);
            if lo == hi || u >= n_nodes || v >= n_nodes || is_anchor[u] == 0 || is_anchor[v] == 0 {
                continue;
            }
            let e = cand_meta
                .entry(((lo as u64) << 32) | (hi as u64))
                .or_insert((-1, 0, 0, 0.0, 0, 0.0));
            if is_lr {
                e.4 = e.4.saturating_add(sups[i]);
                e.5 = gaps[i];
            } else {
                e.2 = e.2.saturating_add(sups[i]);
                e.3 = gaps[i];
            }
        }
    }

    // Build inverted index from family -> anchor physical ends carrying that family in terminal K window.
    let mut fam_to_ends: HashMap<u32, Vec<u32>> = HashMap::new();
    if wk > 0 && inp.n_families > 0 {
        for x in 0..n_ends {
            let u = x / 2;
            if is_anchor[u] == 0 || is_chr_arm[u] != 0 {
                continue;
            }
            for slot in 0..wk {
                let fid = tip_fams[x * wk + slot];
                if fid >= 0 && (fid as usize) < inp.n_families {
                    fam_to_ends.entry(fid as u32).or_default().push(x as u32);
                }
            }
        }
        for vec in fam_to_ends.values_mut() {
            vec.sort_unstable();
            vec.dedup();
        }
        // Discover disconnected syntenic candidate pairs via PanPriors transitions.
        for x in 0..n_ends {
            let u = x / 2;
            if is_anchor[u] == 0 || is_chr_arm[u] != 0 {
                continue;
            }
            for slot in 0..wk {
                let fid = tip_fams[x * wk + slot];
                if fid < 0 || (fid as usize) >= inp.n_families {
                    continue;
                }
                let pole_a = tip_poles[x * wk + slot];
                let o = p_offs[fid as usize] as usize;
                let l = p_lens[fid as usize] as usize;
                for ei in o..(o + l).min(inp.n_prior_edges) {
                    if p_se[ei] != pole_a {
                        continue;
                    }
                    let tf = p_tf[ei];
                    if let Some(targets) = fam_to_ends.get(&tf) {
                        for &y in targets {
                            if (x as u32) < y {
                                let key = ((x as u64) << 32) | (y as u64);
                                cand_meta.entry(key).or_insert((-1, 0, 0, 0.0, 0, 0.0));
                            }
                        }
                    }
                }
            }
        }
    }

    // Score every candidate physical-end pair {x, y}.
    let mut scored: Vec<CandEdge> = Vec::with_capacity(cand_meta.len());
    for (key, (c_idx, c_gap, pe_s, pe_g, lr_s, lr_g)) in cand_meta {
        let (x, y) = ((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize);
        let (u, v) = (x / 2, y / 2);
        if is_anchor[u] == 0 || is_anchor[v] == 0 || is_chr_arm[u] != 0 || is_chr_arm[v] != 0 {
            continue;
        }
        let has_cor = c_idx >= 0;
        let known_gap: Option<f32> = if has_cor {
            Some(c_gap as f32)
        } else if lr_s > 0 {
            Some(lr_g)
        } else if pe_s > 0 {
            Some(pe_g)
        } else {
            None
        };

        // 1. Local multi-hop pan-synteny score over KxK terminal ORF windows.
        let mut syn_best_1 = 0.0f32;
        let mut syn_best_2 = 0.0f32;
        let mut syn_est_gap = 0.0f32;
        let mut syn_gap_w = 0.0f32;
        if wk > 0 && inp.n_families > 0 {
            for sa in 0..wk {
                let fa = tip_fams[x * wk + sa];
                if fa < 0 || (fa as usize) >= inp.n_families {
                    continue;
                }
                let pa = tip_poles[x * wk + sa];
                let ma = tip_margins[x * wk + sa] as f32;
                if ma > 12_000.0 {
                    continue;
                }
                let sim_a = tip_sims[x * wk + sa];
                let o = p_offs[fa as usize] as usize;
                let l = p_lens[fa as usize] as usize;
                let slot_decay_a = 0.85f32.powi(sa as i32);

                for sb in 0..wk {
                    let fb = tip_fams[y * wk + sb];
                    if fb < 0 || (fb as usize) >= inp.n_families {
                        continue;
                    }
                    let pb = tip_poles[y * wk + sb];
                    let mb = tip_margins[y * wk + sb] as f32;
                    if mb > 12_000.0 {
                        continue;
                    }
                    let sim_b = tip_sims[y * wk + sb];
                    let slot_decay_b = 0.85f32.powi(sb as i32);

                    let mut best_ab = 0.0f32;
                    let mut best_gap_ab = 0.0f32;
                    for ei in o..(o + l).min(inp.n_prior_edges) {
                        if p_se[ei] != pa || p_tf[ei] != (fb as u32) {
                            continue;
                        }
                        let raw_s = if p_te[ei] == pb { p_col[ei] } else { p_inv[ei] };
                        if raw_s <= 0.0 {
                            continue;
                        }
                        let mu = p_mg[ei];
                        let sd = p_sg[ei].max(1_500.0);
                        let dist_w = if let Some(kg) = known_gap {
                            let diff = (ma + kg + mb - mu).abs() - 400.0;
                            if diff <= 0.0 {
                                1.0
                            } else {
                                (-0.5 * (diff / sd).powi(2)).exp().max(0.15)
                            }
                        } else {
                            let implied_gap = mu - ma - mb;
                            if implied_gap < -1_500.0 || implied_gap > inp.max_gap_bp as f32 {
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
        }
        let syn_score = syn_best_1 + 0.5 * syn_best_2;

        // 2. Global pan-community affinity.
        let (c_dot, both_comm) = comm_dot(u, v, comm_ids, comm_weights, inp.comm_width);
        let comm_term = if u == v {
            0.5
        } else if both_comm {
            if c_dot > 0.0 { 1.6 * c_dot } else { -1.2 }
        } else {
            0.0
        };

        // 3. Physical cDBG corridor & read-link likelihoods.
        let path_term = if has_cor {
            let base = if c_gap <= 0 {
                1.4
            } else {
                1.1 / (1.0 + (c_gap as f32) / 6_000.0)
            };
            if lr_s >= 2 && ((c_gap as f32) - lr_g).abs() > 4_000.0 {
                base - 1.5
            } else {
                base
            }
        } else {
            0.0
        };
        let pe_term = if pe_s > 0 {
            1.15 * (1.0 + pe_s as f32).ln()
        } else {
            0.0
        };
        let lr_term = if lr_s > 0 {
            2.1 * (1.0 + 2.0 * (lr_s as f32)).ln()
        } else {
            0.0
        };

        // 4. Coverage depth and GC continuity.
        let depth_pen = -0.85 * (depths[u].max(1.0) / depths[v].max(1.0)).ln().abs();
        let gc_diff = (gc[u] - gc[v]).abs();
        let gc_pen = if gc_diff > 0.04 {
            -4.5 * (gc_diff - 0.04)
        } else {
            0.0
        };

        // Require at least one local signal (synteny, corridor, PE, or long-read).
        if syn_score <= 0.0 && !has_cor && pe_s == 0 && lr_s == 0 {
            continue;
        }
        let total =
            2.2 * syn_score + comm_term + path_term + pe_term + lr_term + depth_pen + gc_pen;
        if total < inp.min_link_score {
            continue;
        }
        let est_gap = if has_cor {
            c_gap
        } else if lr_s > 0 {
            lr_g.round() as i32
        } else if pe_s > 0 {
            pe_g.round() as i32
        } else if syn_gap_w > 0.0 {
            (syn_est_gap / syn_gap_w).round() as i32
        } else {
            0
        };
        scored.push(CandEdge {
            end_x: x as u32,
            end_y: y as u32,
            score: total,
            corridor_idx: c_idx,
            est_gap_bp: est_gap,
            pe_support: pe_s,
            long_support: lr_s,
            syn_score,
            is_phys: has_cor || lr_s >= 2 || pe_s >= 2,
        });
    }

    let (mut best1, mut best2) = (vec![0.0f32; n_ends], vec![0.0f32; n_ends]);
    let (mut best1_p, mut best2_p) = (vec![0.0f32; n_ends], vec![0.0f32; n_ends]);
    let update_top2 = |b1: &mut [f32], b2: &mut [f32], e: usize, s: f32| {
        if s > b1[e] {
            b2[e] = b1[e];
            b1[e] = s;
        } else if s > b2[e] {
            b2[e] = s;
        }
    };
    for c in &scored {
        for &e in &[c.end_x as usize, c.end_y as usize] {
            update_top2(&mut best1, &mut best2, e, c.score);
            if c.is_phys {
                update_top2(&mut best1_p, &mut best2_p, e, c.score);
            }
        }
    }

    scored.sort_by(|a, b| {
        b.is_phys
            .cmp(&a.is_phys)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.end_x.cmp(&b.end_x))
            .then_with(|| a.end_y.cmp(&b.end_y))
    });

    let mut used_end = vec![false; n_ends];
    let mut rem_cap: Vec<i32> = repeat_caps.iter().map(|&c| c.max(1)).collect();
    let (mut m_end_x, mut m_end_y, mut m_score, mut m_margin) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut m_cor_idx, mut m_est_gap, mut m_pe, mut m_lr, mut m_can_stitch) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a_end_x, mut a_end_y, mut a_score, mut a_cor_idx) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for c in &scored {
        let (ex, ey) = (c.end_x as usize, c.end_y as usize);
        let (b1, b2) = if c.is_phys {
            (&best1_p, &best2_p)
        } else {
            (&best1, &best2)
        };
        let comp = |e: usize| {
            if (c.score - b1[e]).abs() < 1e-6 {
                b2[e]
            } else {
                b1[e]
            }
        };
        let margin = c.score - comp(ex).max(comp(ey));

        if used_end[ex] || used_end[ey] {
            if c.corridor_idx >= 0 && c.score >= inp.min_link_score && margin >= -0.5 {
                a_end_x.push(c.end_x);
                a_end_y.push(c.end_y);
                a_score.push(c.score);
                a_cor_idx.push(c.corridor_idx);
            }
            continue;
        }
        if !c.is_phys
            && (c.score < inp.min_stitch_score
                || margin < inp.min_stitch_margin
                || c.est_gap_bp < -1_000
                || c.est_gap_bp > inp.max_gap_bp)
        {
            continue;
        }
        // Check repeat capacities along corridor steps.
        let mut cap_ok = true;
        if c.corridor_idx >= 0 {
            let ci = c.corridor_idx as usize;
            let so = cor_offs[ci] as usize;
            let sl = cor_lens[ci] as usize;
            for si in so..(so + sl).min(cor_steps.len()) {
                let ru = cor_steps[si] as usize;
                if ru < rem_cap.len() && rem_cap[ru] <= 0 {
                    cap_ok = false;
                    break;
                }
            }
        }
        if !cap_ok {
            continue;
        }
        // Require substantive evidence beyond mere corridor existence for stitching.
        let backed = c.syn_score > 0.05 || c.pe_support >= 2 || c.long_support >= 2;
        let pass_gate = backed
            && c.score >= inp.min_stitch_score
            && (margin >= inp.min_stitch_margin || (c.long_support >= 3 && margin >= 0.1));

        used_end[ex] = true;
        used_end[ey] = true;
        if c.corridor_idx >= 0 {
            let ci = c.corridor_idx as usize;
            let so = cor_offs[ci] as usize;
            let sl = cor_lens[ci] as usize;
            for si in so..(so + sl).min(cor_steps.len()) {
                let ru = cor_steps[si] as usize;
                if ru < rem_cap.len() {
                    rem_cap[ru] -= 1;
                }
            }
        }
        m_end_x.push(c.end_x);
        m_end_y.push(c.end_y);
        m_score.push(c.score);
        m_margin.push(margin);
        m_cor_idx.push(c.corridor_idx);
        m_est_gap.push(c.est_gap_bp);
        m_pe.push(c.pe_support);
        m_lr.push(c.long_support);
        m_can_stitch.push(u8::from(pass_gate));
    }

    unsafe {
        *out = PlSolveResult {
            n_matched: m_end_x.len(),
            m_end_x: PlBuf::from_vec(m_end_x),
            m_end_y: PlBuf::from_vec(m_end_y),
            m_score: PlBuf::from_vec(m_score),
            m_margin: PlBuf::from_vec(m_margin),
            m_corridor_idx: PlBuf::from_vec(m_cor_idx),
            m_est_gap_bp: PlBuf::from_vec(m_est_gap),
            m_pe_support: PlBuf::from_vec(m_pe),
            m_long_support: PlBuf::from_vec(m_lr),
            m_can_stitch: PlBuf::from_vec(m_can_stitch),
            n_ambig: a_end_x.len(),
            a_end_x: PlBuf::from_vec(a_end_x),
            a_end_y: PlBuf::from_vec(a_end_y),
            a_score: PlBuf::from_vec(a_score),
            a_corridor_idx: PlBuf::from_vec(a_cor_idx),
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
    fn corridor_finds_repeat_bridge() {
        // Anchor 0 (+) -> Repeat 1 (+) -> Anchor 2 (+), overlaps 30 bp.
        // Edges (twin-expanded):
        // 0: (0,+) -> (1,+)  [sr=0,tr=0]
        // 1: (1,+) -> (2,+)  [sr=0,tr=0]
        // 1: (1,-) -> (0,-)  [sr=1,tr=1]
        // 2: (2,-) -> (1,-)  [sr=1,tr=1]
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
        assert_eq!(ex, vec![1]); // 3' of anchor 0
        assert_eq!(ey, vec![4]); // 5' of anchor 2
        assert_eq!(ng, vec![440]); // 500 - 30 - 30
        assert_eq!(su, vec![1]);
    }
}
