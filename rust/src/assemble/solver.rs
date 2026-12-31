//! Capacitated 2V physical contig-end matching solver with stepping-stone corridor synteny,
//! iterative dynamic peeling, community propagation, and 2-opt augmenting switches.

use std::collections::HashMap;

use super::corridor::{
    AcceptedMatch, CandEdge, SynView, adjust_corridor_cap, augment_one_to_two, corridor_cap_ok,
    eval_comm_term, is_backed, propagate_chain_comms, score_corridor_stepping_stones,
    score_end_pair_synteny,
};
use crate::soa::buf::{PlBuf, slice_or_empty};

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
    pub win_k: usize,
    pub tip_fams: *const i32,
    pub tip_poles: *const u8,
    pub tip_margins: *const i32,
    pub tip_sims: *const f32,
    pub n_families: usize,
    pub prior_offsets: *const i32,
    pub prior_lengths: *const i32,
    pub prior_edges: *const u32,
    pub prior_col_scores: *const f32,
    pub prior_inv_scores: *const f32,
    pub prior_mean_gaps: *const f32,
    pub prior_std_gaps: *const f32,
    pub n_prior_edges: usize,
    pub n_corridors: usize,
    pub cor_end_x: *const u32,
    pub cor_end_y: *const u32,
    pub cor_net_gap: *const i32,
    pub cor_step_unitigs: *const i32,
    pub cor_step_revs: *const u8,
    pub cor_step_ovs: *const i32,
    pub cor_close_ovs: *const i32,
    pub cor_offsets: *const i32,
    pub cor_lengths: *const i32,
    pub n_cor_steps: usize,
    pub n_pe_links: usize,
    pub pe_end_x: *const u32,
    pub pe_end_y: *const u32,
    pub pe_support: *const u32,
    pub pe_mean_gap: *const f32,
    pub n_long_links: usize,
    pub long_end_x: *const u32,
    pub long_end_y: *const u32,
    pub long_support: *const u32,
    pub long_mean_gap: *const f32,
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

const PEEL_WAVES: usize = 6;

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
    let contig_lengths = unsafe { slice_or_empty(inp.contig_lengths, n_nodes) };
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
    let p_edges = unsafe { slice_or_empty(inp.prior_edges, inp.n_prior_edges) };
    let p_col = unsafe { slice_or_empty(inp.prior_col_scores, inp.n_prior_edges) };
    let p_inv = unsafe { slice_or_empty(inp.prior_inv_scores, inp.n_prior_edges) };
    let p_mg = unsafe { slice_or_empty(inp.prior_mean_gaps, inp.n_prior_edges) };
    let p_sg = unsafe { slice_or_empty(inp.prior_std_gaps, inp.n_prior_edges) };

    let syn_view = SynView {
        wk,
        n_families: inp.n_families,
        n_prior_edges: inp.n_prior_edges,
        max_gap_bp: inp.max_gap_bp,
        tip_fams,
        tip_poles,
        tip_margins,
        tip_sims,
        p_offs,
        p_lens,
        p_edges,
        p_col,
        p_inv,
        p_mg,
        p_sg,
    };

    let cor_ex = unsafe { slice_or_empty(inp.cor_end_x, inp.n_corridors) };
    let cor_ey = unsafe { slice_or_empty(inp.cor_end_y, inp.n_corridors) };
    let cor_gap = unsafe { slice_or_empty(inp.cor_net_gap, inp.n_corridors) };
    let cor_steps = unsafe { slice_or_empty(inp.cor_step_unitigs, inp.n_cor_steps) };
    let cor_revs = unsafe { slice_or_empty(inp.cor_step_revs, inp.n_cor_steps) };
    let cor_sovs = unsafe { slice_or_empty(inp.cor_step_ovs, inp.n_cor_steps) };
    let cor_covs = unsafe { slice_or_empty(inp.cor_close_ovs, inp.n_corridors) };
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
                    let edge = crate::prior::PriorEdge(p_edges[ei]);
                    if edge.src_3p() != pole_a {
                        continue;
                    }
                    let tgt_fam = edge.target_family();
                    if let Some(targets) = fam_to_ends.get(&tgt_fam) {
                        for &y in targets {
                            if (x as u32) < y {
                                cand_meta
                                    .entry(((x as u64) << 32) | (y as u64))
                                    .or_insert((-1, 0, 0, 0.0, 0, 0.0));
                            }
                        }
                    }
                }
            }
        }
    }

    let mut scored: Vec<CandEdge> = Vec::with_capacity(cand_meta.len());
    for (key, (c_idx, c_gap, pe_s, pe_g, lr_s, lr_g)) in cand_meta {
        let (x, y) = ((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize);
        let (u, v) = (x / 2, y / 2);
        if is_anchor[u] == 0 || is_anchor[v] == 0 || is_chr_arm[u] != 0 || is_chr_arm[v] != 0 {
            continue;
        }
        let has_cor = c_idx >= 0;
        let known_gap = if has_cor {
            Some(c_gap as f32)
        } else if lr_s > 0 {
            Some(lr_g)
        } else if pe_s > 0 {
            Some(pe_g)
        } else {
            None
        };

        let (mut syn_score, syn_est_gap, syn_gap_w) =
            score_end_pair_synteny(&syn_view, x, y, known_gap);
        if has_cor {
            let step_syn = score_corridor_stepping_stones(
                &syn_view,
                c_idx as usize,
                n_nodes,
                contig_lengths,
                cor_ex,
                cor_ey,
                cor_steps,
                cor_revs,
                cor_sovs,
                cor_covs,
                cor_offs,
                cor_lens,
            );
            syn_score = syn_score.max(step_syn);
        }

        let (comm_term, c_dot, both_comm) =
            eval_comm_term(u, v, contig_lengths, comm_ids, comm_weights, inp.comm_width);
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
        let depth_pen = -0.85 * (depths[u].max(1.0) / depths[v].max(1.0)).ln().abs();
        let gc_diff = (gc[u] - gc[v]).abs();
        let gc_pen = if gc_diff > 0.04 {
            -4.5 * (gc_diff - 0.04)
        } else {
            0.0
        };

        if syn_score <= 0.0 && !has_cor && pe_s == 0 && lr_s == 0 {
            continue;
        }
        let base_no_comm = 2.2 * syn_score + path_term + pe_term + lr_term + depth_pen + gc_pen;
        let total = base_no_comm + comm_term;
        if total < inp.min_link_score && base_no_comm + 1.6 < inp.min_link_score {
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
            base_no_comm,
            score: total,
            corridor_idx: c_idx,
            est_gap_bp: est_gap,
            pe_support: pe_s,
            long_support: lr_s,
            syn_score,
            c_dot,
            both_comm,
            is_phys: has_cor || lr_s >= 2 || pe_s >= 2,
        });
    }

    let mut order: Vec<usize> = (0..scored.len()).collect();
    let sort_order = |ord: &mut [usize], sc: &[CandEdge]| {
        ord.sort_by(|&a, &b| {
            sc[b]
                .is_phys
                .cmp(&sc[a].is_phys)
                .then_with(|| sc[b].score.total_cmp(&sc[a].score))
                .then_with(|| sc[a].end_x.cmp(&sc[b].end_x))
                .then_with(|| sc[a].end_y.cmp(&sc[b].end_y))
        });
    };
    sort_order(&mut order, &scored);

    let mut used_end = vec![false; n_ends];
    let mut matched_flag = vec![false; scored.len()];
    let mut rem_cap: Vec<i32> = repeat_caps.iter().map(|&c| c.max(1)).collect();
    let mut accepted: Vec<AcceptedMatch> = Vec::new();
    let mut live_cids = comm_ids.to_vec();
    let mut live_cwts = comm_weights.to_vec();
    let (mut best1, mut best2) = (vec![0.0f32; n_ends], vec![0.0f32; n_ends]);
    let (mut best1_p, mut best2_p) = (vec![0.0f32; n_ends], vec![0.0f32; n_ends]);

    let run_peel_wave = |sc: &[CandEdge],
                         ord: &[usize],
                         used: &mut [bool],
                         mflag: &mut [bool],
                         caps: &mut [i32],
                         acc: &mut Vec<AcceptedMatch>,
                         b1: &mut [f32],
                         b2: &mut [f32],
                         b1p: &mut [f32],
                         b2p: &mut [f32]|
     -> usize {
        b1.fill(0.0);
        b2.fill(0.0);
        b1p.fill(0.0);
        b2p.fill(0.0);
        let upd = |t1: &mut [f32], t2: &mut [f32], e: usize, s: f32| {
            if s > t1[e] {
                t2[e] = t1[e];
                t1[e] = s;
            } else if s > t2[e] {
                t2[e] = s;
            }
        };
        for c in sc {
            let (ex, ey) = (c.end_x as usize, c.end_y as usize);
            if c.score < inp.min_link_score
                || used[ex]
                || used[ey]
                || !corridor_cap_ok(c.corridor_idx, cor_offs, cor_lens, cor_steps, caps)
            {
                continue;
            }
            for &e in &[ex, ey] {
                upd(b1, b2, e, c.score);
                if c.is_phys {
                    upd(b1p, b2p, e, c.score);
                }
            }
        }
        let mut added = 0usize;
        for &idx in ord {
            if mflag[idx] {
                continue;
            }
            let c = &sc[idx];
            let (ex, ey) = (c.end_x as usize, c.end_y as usize);
            if used[ex]
                || used[ey]
                || !corridor_cap_ok(c.corridor_idx, cor_offs, cor_lens, cor_steps, caps)
            {
                continue;
            }
            let (t1, t2) = if c.is_phys {
                (&*b1p, &*b2p)
            } else {
                (&*b1, &*b2)
            };
            let comp = |e: usize| {
                if (c.score - t1[e]).abs() < 1e-6 {
                    t2[e]
                } else {
                    t1[e]
                }
            };
            let margin = c.score - comp(ex).max(comp(ey));
            if !c.is_phys
                && (c.score < inp.min_stitch_score
                    || margin < inp.min_stitch_margin
                    || c.est_gap_bp < -1_000
                    || c.est_gap_bp > inp.max_gap_bp)
            {
                continue;
            }
            let pass_gate = is_backed(c)
                && c.score >= inp.min_stitch_score
                && (margin >= inp.min_stitch_margin || (c.long_support >= 3 && margin >= 0.1));
            if !pass_gate {
                continue;
            }
            mflag[idx] = true;
            used[ex] = true;
            used[ey] = true;
            adjust_corridor_cap(c.corridor_idx, cor_offs, cor_lens, cor_steps, caps, -1);
            acc.push(AcceptedMatch {
                edge_idx: idx,
                margin,
                can_stitch: 1u8,
            });
            added += 1;
        }
        added
    };

    for _wave in 0..PEEL_WAVES {
        let added = run_peel_wave(
            &scored,
            &order,
            &mut used_end,
            &mut matched_flag,
            &mut rem_cap,
            &mut accepted,
            &mut best1,
            &mut best2,
            &mut best1_p,
            &mut best2_p,
        );
        if added == 0 {
            break;
        }
        propagate_chain_comms(
            n_nodes,
            inp.comm_width,
            contig_lengths,
            comm_ids,
            comm_weights,
            &accepted,
            &mut scored,
            &matched_flag,
            &mut live_cids,
            &mut live_cwts,
        );
        sort_order(&mut order, &scored);
    }

    let any_aug = augment_one_to_two(
        n_ends,
        &scored,
        cor_offs,
        cor_lens,
        cor_steps,
        inp.min_stitch_score,
        inp.min_stitch_margin,
        inp.max_gap_bp,
        &mut used_end,
        &mut matched_flag,
        &mut rem_cap,
        &mut accepted,
    );

    if any_aug {
        propagate_chain_comms(
            n_nodes,
            inp.comm_width,
            contig_lengths,
            comm_ids,
            comm_weights,
            &accepted,
            &mut scored,
            &matched_flag,
            &mut live_cids,
            &mut live_cwts,
        );
        sort_order(&mut order, &scored);
        for _ in 0..2 {
            if run_peel_wave(
                &scored,
                &order,
                &mut used_end,
                &mut matched_flag,
                &mut rem_cap,
                &mut accepted,
                &mut best1,
                &mut best2,
                &mut best1_p,
                &mut best2_p,
            ) == 0
            {
                break;
            }
            propagate_chain_comms(
                n_nodes,
                inp.comm_width,
                contig_lengths,
                comm_ids,
                comm_weights,
                &accepted,
                &mut scored,
                &matched_flag,
                &mut live_cids,
                &mut live_cwts,
            );
            sort_order(&mut order, &scored);
        }
    }

    // Final pass: accept remaining feasible physical scaffold-only candidates (`can_stitch = 0`).
    best1_p.fill(0.0);
    best2_p.fill(0.0);
    for c in &scored {
        let (ex, ey) = (c.end_x as usize, c.end_y as usize);
        if !c.is_phys
            || c.score < inp.min_link_score
            || used_end[ex]
            || used_end[ey]
            || !corridor_cap_ok(c.corridor_idx, cor_offs, cor_lens, cor_steps, &rem_cap)
        {
            continue;
        }
        for &e in &[ex, ey] {
            if c.score > best1_p[e] {
                best2_p[e] = best1_p[e];
                best1_p[e] = c.score;
            } else if c.score > best2_p[e] {
                best2_p[e] = c.score;
            }
        }
    }
    for &idx in &order {
        if matched_flag[idx] || !scored[idx].is_phys {
            continue;
        }
        let c = &scored[idx];
        let (ex, ey) = (c.end_x as usize, c.end_y as usize);
        if used_end[ex]
            || used_end[ey]
            || !corridor_cap_ok(c.corridor_idx, cor_offs, cor_lens, cor_steps, &rem_cap)
        {
            continue;
        }
        let comp = |e: usize| {
            if (c.score - best1_p[e]).abs() < 1e-6 {
                best2_p[e]
            } else {
                best1_p[e]
            }
        };
        let margin = c.score - comp(ex).max(comp(ey));
        if c.score < inp.min_stitch_score || margin < inp.min_stitch_margin {
            continue;
        }
        matched_flag[idx] = true;
        used_end[ex] = true;
        used_end[ey] = true;
        adjust_corridor_cap(
            c.corridor_idx,
            cor_offs,
            cor_lens,
            cor_steps,
            &mut rem_cap,
            -1,
        );
        accepted.push(AcceptedMatch {
            edge_idx: idx,
            margin,
            can_stitch: 0u8,
        });
    }

    let (mut m_end_x, mut m_end_y, mut m_score, mut m_margin) = (
        Vec::with_capacity(accepted.len()),
        Vec::with_capacity(accepted.len()),
        Vec::with_capacity(accepted.len()),
        Vec::with_capacity(accepted.len()),
    );
    let (mut m_cor_idx, mut m_est_gap, mut m_pe, mut m_lr) = (
        Vec::with_capacity(accepted.len()),
        Vec::with_capacity(accepted.len()),
        Vec::with_capacity(accepted.len()),
        Vec::with_capacity(accepted.len()),
    );
    let mut m_can_stitch: Vec<u8> = Vec::with_capacity(accepted.len());
    for m in &accepted {
        let c = &scored[m.edge_idx];
        m_end_x.push(c.end_x);
        m_end_y.push(c.end_y);
        m_score.push(c.score);
        m_margin.push(m.margin);
        m_cor_idx.push(c.corridor_idx);
        m_est_gap.push(c.est_gap_bp);
        m_pe.push(c.pe_support);
        m_lr.push(c.long_support);
        m_can_stitch.push(m.can_stitch);
    }

    let (mut a_end_x, mut a_end_y, mut a_score, mut a_cor_idx) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &idx in &order {
        let c = &scored[idx];
        if matched_flag[idx] || c.corridor_idx < 0 || c.score < inp.min_link_score {
            continue;
        }
        if used_end[c.end_x as usize] || used_end[c.end_y as usize] {
            a_end_x.push(c.end_x);
            a_end_y.push(c.end_y);
            a_score.push(c.score);
            a_cor_idx.push(c.corridor_idx);
        }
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
        unsafe { pl_free_buf(&mut buf) };
        out
    }

    fn free_all(mut res: PlSolveResult) -> (Vec<(u32, u32, u8)>, Vec<f32>) {
        let (mx, my, ms, mcan): (Vec<u32>, Vec<u32>, Vec<f32>, Vec<u8>) = unsafe {
            let r = (
                take_vec(res.m_end_x),
                take_vec(res.m_end_y),
                take_vec(res.m_score),
                take_vec(res.m_can_stitch),
            );
            for b in [
                &mut res.m_margin,
                &mut res.m_corridor_idx,
                &mut res.m_est_gap_bp,
                &mut res.m_pe_support,
                &mut res.m_long_support,
                &mut res.a_end_x,
                &mut res.a_end_y,
                &mut res.a_score,
                &mut res.a_corridor_idx,
            ] {
                pl_free_buf(b);
            }
            r
        };
        (
            mx.into_iter()
                .zip(my)
                .zip(mcan)
                .map(|((x, y), c)| (x, y, c))
                .collect(),
            ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_solve(
        lens: &[i32],
        depths: &[f32],
        is_anc: &[u8],
        caps: &[i32],
        comm_ids: &[i32],
        comm_wts: &[f32],
        tip_fams: &[i32],
        tip_poles: &[u8],
        p_offs: &[i32],
        p_lens: &[i32],
        p_se: &[u8],
        p_tf: &[u32],
        p_te: &[u8],
        p_col: &[f32],
        p_mg: &[f32],
        cor_ex: &[u32],
        cor_ey: &[u32],
        cor_gap: &[i32],
        cor_su: &[i32],
        cor_offs: &[i32],
        cor_lens: &[i32],
    ) -> (Vec<(u32, u32, u8)>, Vec<f32>) {
        let n = lens.len();
        let (gc, is_chr, tm, ts) = (
            vec![0.50f32; n],
            vec![0u8; n],
            vec![80i32; 2 * n],
            vec![1.0f32; 2 * n],
        );
        let (p_inv, p_sg) = (vec![0.0f32; p_col.len()], vec![1500.0f32; p_col.len()]);
        let p_edges: Vec<u32> = (0..p_col.len())
            .map(|i| crate::prior::PriorEdge::pack(p_tf[i], p_se[i], p_te[i]).0)
            .collect();
        let (cor_sr, cor_so, cor_co) = (
            vec![0u8; cor_su.len()],
            vec![30i32; cor_su.len()],
            vec![30i32; cor_ex.len()],
        );
        let view = PlSolveInputView {
            n_nodes: n,
            contig_lengths: lens.as_ptr(),
            depths: depths.as_ptr(),
            gc: gc.as_ptr(),
            is_anchor: is_anc.as_ptr(),
            is_chr_arm: is_chr.as_ptr(),
            repeat_caps: caps.as_ptr(),
            comm_ids: comm_ids.as_ptr(),
            comm_weights: comm_wts.as_ptr(),
            comm_width: 1,
            win_k: 1,
            tip_fams: tip_fams.as_ptr(),
            tip_poles: tip_poles.as_ptr(),
            tip_margins: tm.as_ptr(),
            tip_sims: ts.as_ptr(),
            n_families: p_offs.len(),
            prior_offsets: p_offs.as_ptr(),
            prior_lengths: p_lens.as_ptr(),
            prior_edges: p_edges.as_ptr(),
            prior_col_scores: p_col.as_ptr(),
            prior_inv_scores: p_inv.as_ptr(),
            prior_mean_gaps: p_mg.as_ptr(),
            prior_std_gaps: p_sg.as_ptr(),
            n_prior_edges: p_col.len(),
            n_corridors: cor_ex.len(),
            cor_end_x: cor_ex.as_ptr(),
            cor_end_y: cor_ey.as_ptr(),
            cor_net_gap: cor_gap.as_ptr(),
            cor_step_unitigs: cor_su.as_ptr(),
            cor_step_revs: cor_sr.as_ptr(),
            cor_step_ovs: cor_so.as_ptr(),
            cor_close_ovs: cor_co.as_ptr(),
            cor_offsets: cor_offs.as_ptr(),
            cor_lengths: cor_lens.as_ptr(),
            n_cor_steps: cor_su.len(),
            n_pe_links: 0,
            pe_end_x: std::ptr::null(),
            pe_end_y: std::ptr::null(),
            pe_support: std::ptr::null(),
            pe_mean_gap: std::ptr::null(),
            n_long_links: 0,
            long_end_x: std::ptr::null(),
            long_end_y: std::ptr::null(),
            long_support: std::ptr::null(),
            long_mean_gap: std::ptr::null(),
            max_gap_bp: 25_000,
            min_stitch_score: 1.6,
            min_stitch_margin: 0.35,
            min_link_score: 0.6,
        };
        let mut res = PlSolveResult::empty();
        unsafe { pl_assemble_solve_stitching(&view, &mut res) };
        free_all(res)
    }

    #[test]
    fn dynamic_peeling_resolves_two_copy_repeat() {
        let mut tf = vec![-1i32; 10];
        let mut tp = vec![0u8; 10];
        (tf[1], tp[1], tf[2], tp[2]) = (0, 1, 1, 0);
        (tf[5], tp[5], tf[6], tp[6]) = (2, 1, 3, 0);
        let (pairs, _) = run_solve(
            &[3000, 3000, 3000, 3000, 1000],
            &[30.0, 30.0, 30.0, 30.0, 60.0],
            &[1, 1, 1, 1, 0],
            &[1, 1, 1, 1, 2],
            &[7, 7, 7, 7, -1],
            &[1.0, 1.0, 1.0, 1.0, 0.0],
            &tf,
            &tp,
            &[0, 1, 1, 2],
            &[1, 0, 1, 0],
            &[1, 1],
            &[1, 3],
            &[0, 0],
            &[0.90, 0.12],
            &[1200.0, 1200.0],
            &[1, 1, 2, 5],
            &[2, 6, 5, 6],
            &[940; 4],
            &[4; 4],
            &[0, 1, 2, 3],
            &[1; 4],
        );
        assert_eq!(pairs, vec![(1, 2, 1), (5, 6, 1)]);
    }

    #[test]
    fn stepping_stone_and_two_opt_augmenting_switch() {
        // Part 1: stepping-stone corridor across intermediate unitig 2 (no direct fam 0 -> fam 3).
        let mut tf = vec![-1i32; 6];
        let mut tp = vec![0u8; 6];
        (tf[1], tp[1], tf[4], tp[4], tf[5], tp[5], tf[2], tp[2]) = (0, 1, 1, 0, 2, 1, 3, 0);
        let (pairs, ms) = run_solve(
            &[3000, 3000, 2500],
            &[30.0, 30.0, 55.0],
            &[1, 1, 0],
            &[1, 1, 2],
            &[-1; 3],
            &[0.0; 3],
            &tf,
            &tp,
            &[0, 1, 1, 2],
            &[1, 0, 1, 0],
            &[1, 1],
            &[1, 3],
            &[0, 0],
            &[0.85, 0.85],
            &[130.0, 130.0],
            &[1],
            &[2],
            &[2440],
            &[2],
            &[0],
            &[1],
        );
        assert_eq!(pairs, vec![(1, 2, 1)]);
        assert!(ms[0] > 2.2);

        // Part 2: 2-opt augmentation replaces greedy trap (1, 2) [score ~4.8] with (1, 4) + (2, 7) [sum ~7.6].
        let mut tf2 = vec![-1i32; 10];
        let mut tp2 = vec![0u8; 10];
        (tf2[1], tp2[1], tf2[2], tp2[2]) = (0, 1, 1, 0);
        (tf2[4], tp2[4], tf2[7], tp2[7]) = (2, 0, 3, 1);
        let (mut p2, _) = run_solve(
            &[3000, 3000, 3000, 3000, 800],
            &[30.0, 30.0, 30.0, 30.0, 60.0],
            &[1, 1, 1, 1, 0],
            &[1, 1, 1, 1, 2],
            &[7, 7, 7, 7, -1],
            &[1.0, 1.0, 1.0, 1.0, 0.0],
            &tf2,
            &tp2,
            &[0, 2, 2, 2],
            &[2, 0, 0, 1],
            &[1, 1, 1],
            &[1, 2, 1],
            &[0, 0, 0],
            &[1.00, 0.60, 0.60],
            &[900.0; 3],
            &[1, 1, 2],
            &[2, 4, 7],
            &[740; 3],
            &[4; 3],
            &[0, 1, 2],
            &[1; 3],
        );
        p2.sort_unstable();
        assert_eq!(p2, vec![(1, 4, 1), (2, 7, 1)]);
    }
}
