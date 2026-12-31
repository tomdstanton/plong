//! Overlap-layout-consensus (OLC) bidirectional string-graph kernel for noisy long reads.
//!
//! Performs coverage-trough chimera clipping, containment filtering, symmetric dovetail overlap
//! graph construction, Myers (2005) transitive reduction, weak-branch / dead-end tip / bounded
//! superbubble simplification, and unitig chain & cycle spelling.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

use crate::soa::buf::{PlBuf, PlSeqsView, reverse_complement_slice, slice_or_empty};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlOlcInputView {
    pub reads: PlSeqsView,
    pub n_reads: usize,
    pub query_indices: *const u32,
    pub target_indices: *const u32,
    pub query_starts: *const i32,
    pub query_ends: *const i32,
    pub target_starts: *const i32,
    pub target_ends: *const i32,
    pub strands: *const i8,
    pub n_chains: usize,
    pub comp_lut: *const u8,
    pub min_cov_span_bp: i32,
    pub min_trimmed_bp: i32,
    pub min_ov_bp: i32,
    pub max_hang_bp: i32,
    pub max_tip_bp: i32,
    pub max_bubble_bp: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlOlcResult {
    pub n_unitigs: usize,
    pub seqs: PlBuf,
    pub offsets: PlBuf,
    pub lengths: PlBuf,
    pub depths: PlBuf,
    pub is_circular: PlBuf,
    pub n_edges: usize,
    pub sources: PlBuf,
    pub targets: PlBuf,
    pub src_revs: PlBuf,
    pub tgt_revs: PlBuf,
    pub overlaps: PlBuf,
}

impl PlOlcResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_unitigs: 0,
            seqs: PlBuf::empty::<u8>(),
            offsets: PlBuf::empty::<i32>(),
            lengths: PlBuf::empty::<i32>(),
            depths: PlBuf::empty::<f32>(),
            is_circular: PlBuf::empty::<u8>(),
            n_edges: 0,
            sources: PlBuf::empty::<i32>(),
            targets: PlBuf::empty::<i32>(),
            src_revs: PlBuf::empty::<u8>(),
            tgt_revs: PlBuf::empty::<u8>(),
            overlaps: PlBuf::empty::<i32>(),
        }
    }
}

type AdjList = Vec<Vec<(usize, i32, i32)>>;

fn trim_reads(
    r_lens: &[i32],
    events: &[Vec<(i32, i32)>],
    min_trimmed_bp: i32,
    min_depth: usize,
) -> (Vec<i32>, Vec<i32>, Vec<bool>) {
    let n_r = r_lens.len();
    let mut trim_s = vec![0i32; n_r];
    let mut trim_e = r_lens.to_vec();
    let mut alive = vec![false; n_r];
    let mut cov: Vec<i32> = Vec::new();
    let min_cov_i = min_depth as i32;

    for r in 0..n_r {
        let rl = r_lens[r];
        let ivs = &events[r];
        if rl < min_trimmed_bp || ivs.len() < min_depth {
            continue;
        }
        let nb = ((rl + 127) >> 7) as usize;
        if nb == 0 {
            continue;
        }
        cov.clear();
        cov.resize(nb + 1, 0);
        for &(a, b) in ivs {
            let (b0, b1) = if min_depth >= 2 {
                (
                    ((a + 128).max(0) >> 7).min(nb as i32) as usize,
                    ((b - 128).max(0) >> 7).min(nb as i32) as usize,
                )
            } else {
                (
                    (a.max(0) >> 7).min(nb as i32) as usize,
                    ((b.min(rl) + 127) >> 7).min(nb as i32) as usize,
                )
            };
            if b1 > b0 {
                cov[b0] += 1;
                cov[b1] -= 1;
            }
        }
        let mut acc = 0i32;
        let mut cur_s: Option<usize> = None;
        let mut best_s = 0usize;
        let mut best_e = 0usize;
        for (bi, &delta) in cov[..nb].iter().enumerate() {
            acc += delta;
            if acc >= min_cov_i {
                if cur_s.is_none() {
                    cur_s = Some(bi);
                }
            } else if let Some(s_i) = cur_s.take()
                && bi - s_i > best_e - best_s
            {
                best_s = s_i;
                best_e = bi;
            }
        }
        if let Some(s_i) = cur_s
            && nb - s_i > best_e - best_s
        {
            best_s = s_i;
            best_e = nb;
        }
        if best_e <= best_s {
            continue;
        }
        let s_bp = ((best_s as i32) * 128 - 128).max(0);
        let e_bp = ((best_e as i32) * 128 + 128).min(rl);
        if e_bp - s_bp >= min_trimmed_bp {
            trim_s[r] = s_bp;
            trim_e[r] = e_bp;
            alive[r] = true;
        }
    }
    (trim_s, trim_e, alive)
}

fn rebuild_sym(
    adj_map: &[HashMap<usize, (i32, i32)>],
    dr: &[bool],
    fuzz: i32,
) -> (AdjList, AdjList) {
    let n_v = adj_map.len();
    let mut adj_l: Vec<Vec<(i32, i32, usize)>> = vec![Vec::new(); n_v];
    for v in 0..n_v {
        if dr[v >> 1] {
            continue;
        }
        let row = &mut adj_l[v];
        for (&w, &(ext, ov)) in &adj_map[v] {
            if !dr[w >> 1] {
                row.push((ext, ov, w));
            }
        }
        row.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
    }

    let mut mark = vec![0u8; n_v];
    let mut red: Vec<HashSet<usize>> = vec![HashSet::new(); n_v];
    for v in 0..n_v {
        let eb = &adj_l[v];
        if eb.len() < 2 {
            continue;
        }
        let longest = eb[eb.len() - 1].0.saturating_add(fuzz);
        for &(_, _, w) in eb {
            mark[w] = 1;
        }
        for &(ext_vw, _, w) in eb {
            if mark[w] == 1 {
                for &(ext_wx, _, x) in &adj_l[w] {
                    if ext_vw.saturating_add(ext_wx) <= longest {
                        if mark[x] == 1 {
                            mark[x] = 2;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        for &(_, _, w) in eb {
            if mark[w] == 2 {
                red[v].insert(w);
            }
            mark[w] = 0;
        }
    }

    let mut ca: Vec<Vec<(i32, i32, usize)>> = vec![Vec::new(); n_v];
    for v in 0..n_v {
        for &(ext, ov, w) in &adj_l[v] {
            if !red[v].contains(&w) && !red[w ^ 1].contains(&(v ^ 1)) {
                ca[v].push((ext, ov, w));
            }
        }
        if ca[v].len() > 1 {
            let best_ov = ca[v].iter().map(|e| e.1).max().unwrap_or(0);
            let min_keep = ((best_ov as f64) * 0.70) as i32;
            ca[v].retain(|e| e.1 >= min_keep);
        }
    }

    let mut so: AdjList = vec![Vec::new(); n_v];
    let mut si: AdjList = vec![Vec::new(); n_v];
    for v in 0..n_v {
        let v_rc = v ^ 1;
        for &(ext, ov, w) in &ca[v] {
            if ca[w ^ 1].iter().any(|&(_, _, u2)| u2 == v_rc) {
                so[v].push((w, ov, ext));
                si[w].push((v, ov, ext));
            }
        }
    }
    for v in 0..n_v {
        so[v].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        si[v].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    }
    (so, si)
}

fn simplify_graph(
    adj_map: &[HashMap<usize, (i32, i32)>],
    eff_len: &[i32],
    read_cov_sum: &[f64],
    contained: &[bool],
    fuzz: i32,
    max_tip_bp: i32,
    max_bubble_bp: i32,
) -> (Vec<bool>, AdjList, AdjList) {
    let n_r = eff_len.len();
    let n_v = 2 * n_r;
    let mut dr = contained.to_vec();

    for _ in 0..6 {
        let (so, si) = rebuild_sym(adj_map, &dr, fuzz);
        let mut changed = false;

        for r0 in 0..n_r {
            if !dr[r0]
                && so[2 * r0].is_empty()
                && si[2 * r0].is_empty()
                && (1.0 + read_cov_sum[r0] / (eff_len[r0].max(1) as f64)) < 2.5
            {
                dr[r0] = true;
                changed = true;
            }
        }

        for v in 0..n_v {
            let r0 = v >> 1;
            if dr[r0] || !si[v].is_empty() || so[v].len() != 1 {
                continue;
            }
            let mut chain_r = vec![r0];
            let mut cur = v;
            let mut tip_bp = eff_len[r0];
            while so[cur].len() == 1 {
                let (nxt, _ov, ext) = so[cur][0];
                if si[nxt].len() != 1 || so[nxt].len() != 1 || chain_r.len() >= 4 {
                    if si[nxt].len() >= 2 && tip_bp <= max_tip_bp {
                        for &rr in &chain_r {
                            dr[rr] = true;
                        }
                        changed = true;
                    }
                    break;
                }
                let rn = nxt >> 1;
                if chain_r.contains(&rn) {
                    break;
                }
                chain_r.push(rn);
                tip_bp = tip_bp.saturating_add(ext);
                cur = nxt;
            }
        }

        let (so2, si2) = rebuild_sym(adj_map, &dr, fuzz);
        for s_v in 0..n_v {
            if dr[s_v >> 1] || so2[s_v].len() < 2 {
                continue;
            }
            let mut dist: HashMap<usize, i32> = HashMap::new();
            let mut best_pred: HashMap<usize, (usize, i32)> = HashMap::new();
            let mut in_sub: HashMap<usize, usize> = HashMap::new();
            let mut heap: BinaryHeap<Reverse<(i32, usize)>> = BinaryHeap::new();
            dist.insert(s_v, 0);
            for &(w, ov, ext) in &so2[s_v] {
                let cnt = in_sub.entry(w).or_insert(0);
                *cnt += 1;
                dist.insert(w, ext);
                best_pred.insert(w, (s_v, ov));
                if *cnt == si2[w].len() {
                    heap.push(Reverse((ext, w)));
                }
            }
            let mut visited: HashSet<usize> = HashSet::new();
            visited.insert(s_v);
            let mut sink: Option<usize> = None;
            let mut aborted = false;

            while let Some(Reverse((d_u, u))) = heap.pop() {
                if d_u > max_bubble_bp {
                    aborted = true;
                    break;
                }
                visited.insert(u);
                if heap.is_empty()
                    && visited.len() > 1
                    && !in_sub.iter().any(|(&x, &c)| c < si2[x].len())
                {
                    sink = Some(u);
                    break;
                }
                if so2[u].is_empty() {
                    aborted = true;
                    break;
                }
                for &(w, ov, ext) in &so2[u] {
                    if w == s_v || visited.contains(&w) || visited.contains(&(w ^ 1)) {
                        aborted = true;
                        break;
                    }
                    let nd = d_u.saturating_add(ext);
                    let replace = match best_pred.get(&w) {
                        None => true,
                        Some(&(_, prev_ov)) => ov > prev_ov,
                    };
                    if replace {
                        dist.insert(w, nd);
                        best_pred.insert(w, (u, ov));
                    }
                    let cnt = in_sub.entry(w).or_insert(0);
                    *cnt += 1;
                    if *cnt == si2[w].len() {
                        let dw = *dist.get(&w).unwrap_or(&nd);
                        heap.push(Reverse((dw, w)));
                    }
                }
                if aborted {
                    break;
                }
            }

            if let Some(sink_v) = sink
                && !aborted
                && visited.len() >= 3
            {
                let mut keep_v: HashSet<usize> = HashSet::new();
                keep_v.insert(s_v);
                let mut cur = sink_v;
                while cur != s_v && keep_v.insert(cur) {
                    if let Some(&(pred, _)) = best_pred.get(&cur) {
                        cur = pred;
                    } else {
                        break;
                    }
                }
                let keep_r: HashSet<usize> = keep_v.iter().map(|&x| x >> 1).collect();
                for &u in &visited {
                    if !keep_v.contains(&u) && !keep_r.contains(&(u >> 1)) {
                        dr[u >> 1] = true;
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }

    let (so, si) = rebuild_sym(adj_map, &dr, fuzz);
    (dr, so, si)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pl_assemble_olc_layout(
    view_ptr: *const PlOlcInputView,
    out: *mut PlOlcResult,
) {
    if out.is_null() {
        return;
    }
    if view_ptr.is_null() {
        unsafe {
            *out = PlOlcResult::empty();
        }
        return;
    }
    let inp = unsafe { *view_ptr };
    let n_r = inp.n_reads;
    if n_r == 0 || inp.n_chains == 0 || inp.comp_lut.is_null() {
        unsafe {
            *out = PlOlcResult::empty();
        }
        return;
    }

    let comp_lut = unsafe { &*(inp.comp_lut as *const [u8; 256]) };
    let qi = unsafe { slice_or_empty(inp.query_indices, inp.n_chains) };
    let ti = unsafe { slice_or_empty(inp.target_indices, inp.n_chains) };
    let qs_arr = unsafe { slice_or_empty(inp.query_starts, inp.n_chains) };
    let qe_arr = unsafe { slice_or_empty(inp.query_ends, inp.n_chains) };
    let ts_arr = unsafe { slice_or_empty(inp.target_starts, inp.n_chains) };
    let te_arr = unsafe { slice_or_empty(inp.target_ends, inp.n_chains) };
    let st_arr = unsafe { slice_or_empty(inp.strands, inp.n_chains) };

    let mut r_lens = vec![0i32; n_r];
    for (r, slot) in r_lens.iter_mut().enumerate() {
        *slot = unsafe { inp.reads.seq_len(r) } as i32;
    }

    let min_cov_span = inp.min_cov_span_bp.max(1);
    let min_trimmed = inp.min_trimmed_bp.max(1);
    let min_ov = inp.min_ov_bp.max(1);
    let max_hang = inp.max_hang_bp.max(0);
    let max_tip = inp.max_tip_bp.max(0);
    let max_bubble = inp.max_bubble_bp.max(0);

    let mut events: Vec<Vec<(i32, i32)>> = vec![Vec::new(); n_r];
    for idx_c in 0..inp.n_chains {
        let q = qi[idx_c] as usize;
        let t = ti[idx_c] as usize;
        if q >= n_r || t >= n_r || q == t {
            continue;
        }
        let qs = qs_arr[idx_c];
        let qe = qe_arr[idx_c];
        let ts = ts_arr[idx_c];
        let te = te_arr[idx_c];
        if qe - qs >= min_cov_span && te - ts >= min_cov_span {
            events[q].push((qs, qe));
            events[t].push((ts, te));
        }
    }

    let (mut trim_s, mut trim_e, mut alive) = trim_reads(&r_lens, &events, min_trimmed, 2);
    if n_r <= 8 && !alive.iter().any(|&a| a) {
        let res1 = trim_reads(&r_lens, &events, min_trimmed, 1);
        trim_s = res1.0;
        trim_e = res1.1;
        alive = res1.2;
    }

    let eff_len: Vec<i32> = (0..n_r).map(|r| (trim_e[r] - trim_s[r]).max(0)).collect();
    let mut contained: Vec<bool> = alive.iter().map(|&a| !a).collect();
    let mut raw_arcs: Vec<(usize, usize, i32)> = Vec::new();
    let mut read_cov_sum = vec![0.0f64; n_r];

    for idx_c in 0..inp.n_chains {
        let q = qi[idx_c] as usize;
        let t = ti[idx_c] as usize;
        if q >= n_r || t >= n_r || q == t || !alive[q] || !alive[t] {
            continue;
        }
        let lq = eff_len[q];
        let lt = eff_len[t];
        let r = usize::from(st_arr[idx_c] < 0);
        let mut qs_r = qs_arr[idx_c];
        let mut qe_r = qe_arr[idx_c];
        let mut ts_r = ts_arr[idx_c];
        let mut te_r = te_arr[idx_c];
        // Symmetrically project trim clips onto both query and target alignment endpoints.
        if qs_r < trim_s[q] {
            let d = trim_s[q] - qs_r;
            qs_r += d;
            if r == 0 {
                ts_r += d;
            } else {
                te_r -= d;
            }
        }
        if qe_r > trim_e[q] {
            let d = qe_r - trim_e[q];
            qe_r -= d;
            if r == 0 {
                te_r -= d;
            } else {
                ts_r += d;
            }
        }
        if ts_r < trim_s[t] {
            let d = trim_s[t] - ts_r;
            ts_r += d;
            if r == 0 {
                qs_r += d;
            } else {
                qe_r -= d;
            }
        }
        if te_r > trim_e[t] {
            let d = te_r - trim_e[t];
            te_r -= d;
            if r == 0 {
                qe_r -= d;
            } else {
                qs_r += d;
            }
        }
        let qs = (qs_r - trim_s[q]).clamp(0, lq);
        let qe = (qe_r - trim_s[q]).clamp(0, lq);
        let ts = (ts_r - trim_s[t]).clamp(0, lt);
        let te = (te_r - trim_s[t]).clamp(0, lt);
        if qe - qs < min_ov || te - ts < min_ov {
            continue;
        }
        let (bq, eq) = (qs, qe);
        let (bt, et) = if r == 1 { (lt - te, lt - ts) } else { (ts, te) };
        let ov_span = (eq - bq).min(et - bt);
        let hang_lim = max_hang.min(ov_span / 4);
        if bq.min(bt) > hang_lim || (lq - eq).min(lt - et) > hang_lim {
            continue;
        }
        read_cov_sum[q] += ov_span as f64;
        read_cov_sum[t] += ov_span as f64;
        let t_in_q = bt <= hang_lim && (lt - et) <= hang_lim;
        let q_in_t = bq <= hang_lim && (lq - eq) <= hang_lim;
        if t_in_q && (!q_in_t || (lq, -(q as i64)) > (lt, -(t as i64))) {
            contained[t] = true;
        } else if q_in_t && (!t_in_q || (lt, -(t as i64)) > (lq, -(q as i64))) {
            contained[q] = true;
        } else if bt <= hang_lim && (lq - eq) <= hang_lim {
            let max_ov = (lq - 1).min(lt - 1).max(1);
            let ov = (((lq - bq + bt) + (lq - eq + et)) / 2).clamp(1, max_ov);
            raw_arcs.push((2 * q, 2 * t + r, ov));
        } else if bq <= hang_lim && (lt - et) <= hang_lim {
            let max_ov = (lq - 1).min(lt - 1).max(1);
            let ov = (((lt - bt + bq) + (lt - et + eq)) / 2).clamp(1, max_ov);
            raw_arcs.push((2 * t + r, 2 * q, ov));
        }
    }

    let n_v = 2 * n_r;
    let mut adj_map: Vec<HashMap<usize, (i32, i32)>> = vec![HashMap::new(); n_v];
    for &(v, w, ov) in &raw_arcs {
        let q = v >> 1;
        let t = w >> 1;
        if contained[q] || contained[t] || q == t {
            continue;
        }
        for (a, b) in [(v, w), (w ^ 1, v ^ 1)] {
            let ext = eff_len[b >> 1] - ov;
            adj_map[a]
                .entry(b)
                .and_modify(|e| {
                    if ext < e.0 || (ext == e.0 && ov > e.1) {
                        *e = (ext, ov);
                    }
                })
                .or_insert((ext, ov));
        }
    }

    let fuzz = ((min_ov * 4) / 5).max(400);
    let (dr, so, si) = simplify_graph(
        &adj_map,
        &eff_len,
        &read_cov_sum,
        &contained,
        fuzz,
        max_tip,
        max_bubble,
    );

    let mut vis_r = dr;
    let mut seqs_out: Vec<u8> = Vec::new();
    let mut offsets_out: Vec<i32> = Vec::new();
    let mut lengths_out: Vec<i32> = Vec::new();
    let mut depths_out: Vec<f32> = Vec::new();
    let mut circ_out: Vec<u8> = Vec::new();
    let mut state_enter: HashMap<usize, (usize, u8)> = HashMap::new();
    let mut state_exit: HashMap<usize, (usize, u8)> = HashMap::new();
    let mut rc_scratch: Vec<u8> = Vec::new();
    let min_cyc_rem = ((min_ov as usize) / 2).min(500);

    for pass_kind in 0..2 {
        for v0 in 0..n_v {
            let r0 = v0 >> 1;
            if vis_r[r0] {
                continue;
            }
            if pass_kind == 0 && si[v0].len() == 1 {
                let p = si[v0][0].0;
                if so[p].len() == 1 && (p >> 1) != r0 {
                    continue;
                }
            }
            let mut chain: Vec<(usize, i32)> = vec![(v0, 0)];
            vis_r[r0] = true;
            let mut cur = v0;
            let mut is_cyc = false;
            let mut cyc_ov = 0i32;
            while so[cur].len() == 1 {
                let (nxt, ov, _) = so[cur][0];
                if nxt == v0 {
                    is_cyc = true;
                    cyc_ov = ov;
                    break;
                }
                let rn = nxt >> 1;
                if vis_r[rn] || (pass_kind == 0 && si[nxt].len() != 1) {
                    break;
                }
                vis_r[rn] = true;
                chain.push((nxt, ov));
                cur = nxt;
            }

            let uid = lengths_out.len();
            let seq_start = seqs_out.len();
            let mut cov_acc = 0.0f64;
            let mut bp_acc = 0usize;

            for (step_i, &(st, ov)) in chain.iter().enumerate() {
                let ri = st >> 1;
                let rev = (st & 1) != 0;
                let raw_full = unsafe { inp.reads.seq_slice(ri) };
                let s0 = (trim_s[ri].max(0) as usize).min(raw_full.len());
                let e0 = (trim_e[ri].max(0) as usize).min(raw_full.len()).max(s0);
                let trimmed = &raw_full[s0..e0];
                let rb_len = trimmed.len();
                let skip = if step_i == 0 {
                    0
                } else {
                    (ov.max(0) as usize).min(rb_len)
                };
                if rev {
                    rc_scratch.resize(rb_len, 0);
                    reverse_complement_slice(trimmed, &mut rc_scratch[..rb_len], comp_lut);
                    seqs_out.extend_from_slice(&rc_scratch[skip..rb_len]);
                } else {
                    seqs_out.extend_from_slice(&trimmed[skip..rb_len]);
                }
                cov_acc += (1.0 + read_cov_sum[ri] / (rb_len.max(1) as f64)) * (rb_len as f64);
                bp_acc += rb_len;
            }

            let cyc_ov_u = cyc_ov.max(0) as usize;
            let u_len_raw = seqs_out.len() - seq_start;
            if is_cyc && cyc_ov_u > 0 && u_len_raw > cyc_ov_u + min_cyc_rem {
                seqs_out.truncate(seqs_out.len() - cyc_ov_u);
            }
            let u_len = seqs_out.len() - seq_start;
            offsets_out.push(seq_start as i32);
            lengths_out.push(u_len as i32);
            depths_out.push((cov_acc / (bp_acc.max(1) as f64)) as f32);
            circ_out.push(u8::from(is_cyc));

            state_enter.insert(v0, (uid, 0));
            state_exit.insert(cur, (uid, 0));
            state_enter.insert(cur ^ 1, (uid, 1));
            state_exit.insert(v0 ^ 1, (uid, 1));
        }
    }

    let n_u = lengths_out.len();
    let mut e_map: BTreeMap<(usize, u8, usize, u8), i32> = BTreeMap::new();
    for (uid, &is_c) in circ_out.iter().enumerate() {
        if is_c != 0 {
            e_map.insert((uid, 0, uid, 0), 0);
        }
    }
    for (&v, &(u_src, sr)) in &state_exit {
        if circ_out[u_src] != 0 {
            continue;
        }
        for &(w, ov, _) in &so[v] {
            if let Some(&(u_tgt, tr)) = state_enter.get(&w)
                && circ_out[u_tgt] == 0
            {
                let cap = (lengths_out[u_src] - 1).min(lengths_out[u_tgt] - 1).max(0);
                let cl_ov = ov.clamp(0, cap);
                e_map
                    .entry((u_src, sr, u_tgt, tr))
                    .and_modify(|prev| {
                        if cl_ov > *prev {
                            *prev = cl_ov;
                        }
                    })
                    .or_insert(cl_ov);
            }
        }
    }

    let n_e = e_map.len();
    let mut sources = Vec::with_capacity(n_e);
    let mut targets = Vec::with_capacity(n_e);
    let mut src_revs = Vec::with_capacity(n_e);
    let mut tgt_revs = Vec::with_capacity(n_e);
    let mut overlaps = Vec::with_capacity(n_e);
    for ((us, sr, ut, tr), ov) in e_map {
        sources.push(us as i32);
        targets.push(ut as i32);
        src_revs.push(sr);
        tgt_revs.push(tr);
        overlaps.push(ov);
    }

    unsafe {
        *out = PlOlcResult {
            n_unitigs: n_u,
            seqs: PlBuf::from_vec(seqs_out),
            offsets: PlBuf::from_vec(offsets_out),
            lengths: PlBuf::from_vec(lengths_out),
            depths: PlBuf::from_vec(depths_out),
            is_circular: PlBuf::from_vec(circ_out),
            n_edges: n_e,
            sources: PlBuf::from_vec(sources),
            targets: PlBuf::from_vec(targets),
            src_revs: PlBuf::from_vec(src_revs),
            tgt_revs: PlBuf::from_vec(tgt_revs),
            overlaps: PlBuf::from_vec(overlaps),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soa::buf::pl_free_buf;

    fn dna_comp_lut() -> [u8; 256] {
        let mut lut = [b'N'; 256];
        lut[b'A' as usize] = b'T';
        lut[b'T' as usize] = b'A';
        lut[b'C' as usize] = b'G';
        lut[b'G' as usize] = b'C';
        lut
    }

    #[test]
    fn closes_circular_dovetail_ring_and_drops_contained_read() {
        // Synthetic 4,000 bp circular genome at 4x depth: 8 staggered 2,000 bp reads (step 500 bp)
        // plus 1 contained 1,200 bp read. Exercises coverage trimming, containment filtering,
        // Myers transitive reduction (r_i -> r_{i+2} reduced by r_i -> r_{i+1} -> r_{i+2}),
        // and circular unitig spelling.
        let bases = *b"ACGT";
        let ring: Vec<u8> = (0..4000)
            .map(|i| bases[(i * 7 + (i / 13) * 3) & 3])
            .collect();
        let double: Vec<u8> = ring.iter().chain(ring.iter()).copied().collect();
        let mut slices: Vec<&[u8]> = (0..8).map(|i| &double[i * 500..i * 500 + 2000]).collect();
        slices.push(&double[300..1500]); // read 8: contained inside read 0

        let mut seqs = Vec::new();
        let mut offs = Vec::new();
        let mut lens = Vec::new();
        for s in &slices {
            offs.push(seqs.len() as i32);
            lens.push(s.len() as i32);
            seqs.extend_from_slice(s);
        }

        let mut qi = Vec::new();
        let mut ti = Vec::new();
        let mut qs = Vec::new();
        let mut qe = Vec::new();
        let mut ts = Vec::new();
        let mut te = Vec::new();
        // Add 1-step (1,500 bp overlap) and 2-step (1,000 bp overlap) dovetails around the ring
        for i in 0..8u32 {
            let j1 = (i + 1) % 8;
            qi.push(i);
            ti.push(j1);
            qs.push(500);
            qe.push(2000);
            ts.push(0);
            te.push(1500);

            let j2 = (i + 2) % 8;
            qi.push(i);
            ti.push(j2);
            qs.push(1000);
            qe.push(2000);
            ts.push(0);
            te.push(1000);
        }
        // Contained read 8 overlaps read 0 ([300, 1500]) and read 1 ([0, 1000] vs [200, 1200])
        qi.push(0);
        ti.push(8);
        qs.push(300);
        qe.push(1500);
        ts.push(0);
        te.push(1200);
        qi.push(1);
        ti.push(8);
        qs.push(0);
        qe.push(1000);
        ts.push(200);
        te.push(1200);

        let st = vec![1i8; qi.len()];
        let lut = dna_comp_lut();

        let view = PlOlcInputView {
            reads: PlSeqsView {
                seqs: seqs.as_ptr(),
                seqs_len: seqs.len(),
                offsets: offs.as_ptr(),
                lengths: lens.as_ptr(),
                n_seqs: slices.len(),
            },
            n_reads: slices.len(),
            query_indices: qi.as_ptr(),
            target_indices: ti.as_ptr(),
            query_starts: qs.as_ptr(),
            query_ends: qe.as_ptr(),
            target_starts: ts.as_ptr(),
            target_ends: te.as_ptr(),
            strands: st.as_ptr(),
            n_chains: qi.len(),
            comp_lut: lut.as_ptr(),
            min_cov_span_bp: 400,
            min_trimmed_bp: 500,
            min_ov_bp: 400,
            max_hang_bp: 250,
            max_tip_bp: 10_000,
            max_bubble_bp: 12_000,
        };
        let mut res = PlOlcResult::empty();
        unsafe {
            pl_assemble_olc_layout(&view, &mut res);
        }
        assert_eq!(res.n_unitigs, 1);
        let len_slice = unsafe { slice_or_empty(res.lengths.ptr as *const i32, res.lengths.len) };
        let circ_slice = unsafe { slice_or_empty(res.is_circular.ptr, res.is_circular.len) };
        assert_eq!(len_slice[0], 4000);
        assert_eq!(circ_slice[0], 1);
        assert_eq!(res.n_edges, 1);
        unsafe {
            pl_free_buf(&mut res.seqs);
            pl_free_buf(&mut res.offsets);
            pl_free_buf(&mut res.lengths);
            pl_free_buf(&mut res.depths);
            pl_free_buf(&mut res.is_circular);
            pl_free_buf(&mut res.sources);
            pl_free_buf(&mut res.targets);
            pl_free_buf(&mut res.src_revs);
            pl_free_buf(&mut res.tgt_revs);
            pl_free_buf(&mut res.overlaps);
        }
    }
}
