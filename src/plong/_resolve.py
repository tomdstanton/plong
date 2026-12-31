r"""Internal graph-resolution, read-linking, micro-assembly, and Rust contraction helpers for `plong.assemble`."""

import heapq
from collections import defaultdict
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.interval import Strand
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, ContigEdge, ContigNode
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry, ReadInfo, Reads
from baclib.types import Types

from plong._native.assemble import NativeAssemble
from plong.compact import Compactor
from plong.prior import PanPriors


@final
class _GraphResolver:
    r"""Static namespace for unitig annotation, read-link extraction, micro-assembly, contraction, and partitioning."""

    MAX_REPEAT_BRIDGE_BP: ClassVar[int] = 15_000
    MIN_DB_SIZE_CORROBORATE: ClassVar[int] = 20
    TIP_WINDOW_K: ClassVar[int] = 4
    MICRO_K: ClassVar[int] = 19
    MIN_DOVETAIL_OV: ClassVar[int] = 15

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Prevent instantiation of static resolver namespace."""
        raise TypeError("_GraphResolver is a static namespace and cannot be instantiated.")

    @staticmethod
    def revcomp_bytes(seq: bytes) -> bytes:
        r"""Return the reverse-complement DNA byte string of `seq`."""
        return Seqs.from_parts([b"s"], [seq]).reverse_complement()[0].seq.tobytes() if seq else b""

    @staticmethod
    def unitig_gc(contigs: Seqs[Any]) -> Types.Float32Array:
        r"""Compute per-unitig GC fraction in float32."""
        n = len(contigs)
        if n == 0:
            return Types.EMPTY_F32
        s, e = contigs.active_bounds
        if e <= s:
            return np.full(n, 0.5, dtype=np.float32)
        raw = contigs.seqs[s:e]
        is_gc = (raw == ord("G")) | (raw == ord("C")) | (raw == ord("g")) | (raw == ord("c"))
        cs = np.empty(len(raw) + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(is_gc, out=cs[1:])
        offs = contigs.offsets - s
        lens = contigs.lengths
        return ((cs[offs + lens] - cs[offs]) / np.maximum(lens.astype(np.float64), 1.0)).astype(np.float32)

    @staticmethod
    def extract_graph_csr(
        graph: Assemblies,
    ) -> tuple[
        int,
        Types.Int32Array,
        Types.Float32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
    ]:
        r"""Extract active unitig metadata and 0-based CSR adjacency arrays from `graph`."""
        s0, s1 = int(graph.node_offsets[0]), int(graph.node_offsets[-1])
        n_v = s1 - s0
        u_lens = graph.contig_lengths[s0:s1].astype(np.int32, copy=False)
        u_depths = graph.depths[s0:s1].astype(np.float32, copy=False)
        u_kcs = (
            graph.kmer_counts[s0:s1].astype(np.uint32, copy=False)
            if len(graph.kmer_counts) >= s1
            else np.zeros(n_v, dtype=np.uint32)
        )
        e0, e1 = int(graph.edge_indptr[s0]), int(graph.edge_indptr[s1])
        if e1 > e0:
            ip = (graph.edge_indptr[s0 : s1 + 1] - np.uint32(e0)).astype(np.uint32, copy=False)
            tg = (graph.edge_targets[e0:e1] - np.uint32(s0)).astype(np.uint32, copy=False)
            et = graph.edge_types[e0:e1].astype(np.uint32, copy=False)
            ovs = np.maximum(graph.edge_cigars[e0:e1].target_lengths.astype(np.int32, copy=False), 0)
        else:
            ip = np.zeros(n_v + 1, dtype=np.uint32)
            tg, et, ovs = Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_I32
        return n_v, u_lens, u_depths, u_kcs, ip, tg, et, ovs

    @staticmethod
    def connected_components(adj_sets: list[set[int]], skip: Types.BoolArray | None = None) -> list[Types.Int32Array]:
        r"""Return sorted vertex index arrays for connected components excluding `skip` nodes."""
        n = len(adj_sets)
        vis = np.zeros(n, dtype=np.bool_)
        comps: list[Types.Int32Array] = []
        for start in range(n):
            if vis[start] or (skip is not None and bool(skip[start])):
                continue
            comp: list[int] = []
            stack = [start]
            vis[start] = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj_sets[cur]:
                    if not vis[nb] and (skip is None or not bool(skip[nb])):
                        vis[nb] = True
                        stack.append(nb)
            comp.sort()
            comps.append(np.array(comp, dtype=np.int32))
        return comps

    @staticmethod
    def estimate_chr_stats(
        u_lens: Types.Int32Array,
        u_depths: Types.Float32Array,
        u_gc: Types.Float32Array,
        bb_dens: Types.Float64Array,
        max_plasmid_bp: int,
    ) -> tuple[float, float]:
        r"""Estimate chromosomal median depth and length-weighted GC from oversized low-backbone unitigs."""
        large_chr = (u_lens > max_plasmid_bp) & (bb_dens < 0.15) & (u_depths > 0.0)
        if bool(np.any(large_chr)):
            sel = large_chr
        else:
            low_bb = (bb_dens < 0.12) & (u_depths > 0.0)
            if not bool(np.any(low_bb)) or int(np.sum(u_lens[low_bb], dtype=np.int64)) < int(max_plasmid_bp):
                return 0.0, 0.0
            long_low = low_bb & (u_lens >= 10_000)
            sel = long_low if int(np.sum(u_lens[long_low], dtype=np.int64)) >= int(max_plasmid_bp) else low_bb
        sel_l = u_lens[sel].astype(np.float64)
        sel_d = u_depths[sel].astype(np.float64)
        sel_g = u_gc[sel].astype(np.float64)
        ord_d = np.argsort(sel_d)
        cs = np.cumsum(sel_l[ord_d])
        d_chr = float(sel_d[ord_d[int(np.searchsorted(cs, 0.5 * cs[-1]))]])
        gc_chr = float(np.sum(sel_g * sel_l) / max(float(np.sum(sel_l)), 1.0))
        return d_chr, gc_chr

    @classmethod
    def annotate_unitigs(
        cls,
        graph: Assemblies,
        priors: PanPriors,
        *,
        gene_finder: GeneFinder,
        min_aa_identity: float,
        min_aa_coverage: float,
        min_backbone_conservation: float,
        min_db_plasmids: int,
    ) -> tuple[
        Types.Float64Array,
        Types.Float64Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array[int, int],
        Types.Float32Array[int, int],
        Types.Int32Array[int, int],
        Types.UInt8Array[int, int],
        Types.Int32Array[int, int],
        Types.Float32Array[int, int],
    ]:
        r"""Predict unitig ORFs, map against `priors.proteins`, and build community and terminal ORF features."""
        n_v = graph.total_nodes
        cw, wk = PanPriors.COMM_WIDTH, cls.TIP_WINDOW_K
        bb_bp = np.zeros(n_v, dtype=np.float64)
        hom_bp = np.zeros(n_v, dtype=np.float64)
        bb_genes = np.zeros(n_v, dtype=np.int32)
        matched_genes = np.zeros(n_v, dtype=np.int32)
        total_genes = np.zeros(n_v, dtype=np.int32)
        comm_ids = np.full((n_v, cw), -1, dtype=np.int32)
        comm_wts = np.zeros((n_v, cw), dtype=np.float32)
        tip_fams = np.full((2 * n_v, wk), -1, dtype=np.int32)
        tip_poles = np.zeros((2 * n_v, wk), dtype=np.uint8)
        tip_margins = np.zeros((2 * n_v, wk), dtype=np.int32)
        tip_sims = np.zeros((2 * n_v, wk), dtype=np.float32)
        empty_res = (
            bb_bp,
            hom_bp,
            bb_genes,
            matched_genes,
            total_genes,
            comm_ids,
            comm_wts,
            tip_fams,
            tip_poles,
            tip_margins,
            tip_sims,
        )
        if n_v == 0 or len(priors) == 0:
            return empty_res

        act_contigs = graph.active_contigs
        genes = gene_finder(act_contigs, circular=graph.is_circular_nodes)
        if len(genes) == 0:
            return empty_res

        prots = genes.translate()
        n_fam = len(priors)
        ok_fam = (
            priors.plasmid_counts >= np.uint32(min_db_plasmids)
            if (min_db_plasmids > 1 and priors.num_source_plasmids >= cls.MIN_DB_SIZE_CORROBORATE)
            else np.ones(n_fam, dtype=np.bool_)
        )
        raw_cons = np.where(ok_fam, priors.conservation.astype(np.float64), 0.0)
        if priors.num_source_plasmids >= cls.MIN_DB_SIZE_CORROBORATE:
            p_cnt = priors.plasmid_counts.astype(np.float64)
            tau_prev = max(float(min_db_plasmids), 0.005 * float(priors.num_source_plasmids))
            prev_w = p_cnt / (p_cnt + tau_prev)
        else:
            prev_w = np.ones(n_fam, dtype=np.float64)
        fam_cons = raw_cons * prev_w
        merged_prots, ap_ids, _ = prots.deduplicate(base=priors.proteins)
        u_total = len(merged_prots)
        u_novel = u_total - n_fam

        best_sim = np.zeros(u_total, dtype=np.float64)
        best_bb = np.zeros(u_total, dtype=np.float64)
        best_fam = np.full(u_total, -1, dtype=np.int32)
        best_sim[:n_fam] = np.where(ok_fam, 1.0, 0.0)
        best_bb[:n_fam] = fam_cons
        best_fam[:n_fam] = np.where(ok_fam, np.arange(n_fam, dtype=np.int32), -1)

        if u_novel > 0:
            h_nov, _, _, _ = Compactor.build_homology_matrix(
                merged_prots[n_fam:],
                priors.proteins,
                min_aa_identity=min_aa_identity,
                min_aa_coverage=min_aa_coverage,
                max_homologs=32,
                include_diagonal=False,
            )
            if h_nov.nnz > 0:
                ip, idx, vals = h_nov.indptr, h_nov.indices, h_nov.values
                for r in range(u_novel):
                    rs, re = int(ip[r]), int(ip[r + 1])
                    if re <= rs:
                        continue
                    row_idx = idx[rs:re]
                    valid_m = ok_fam[row_idx]
                    if not bool(np.any(valid_m)):
                        continue
                    row_idx, row_v = row_idx[valid_m], vals[rs:re][valid_m]
                    k_best = int(np.argmax(row_v * np.maximum(raw_cons[row_idx], 0.10)))
                    best_sim[n_fam + r] = float(row_v[k_best])
                    best_bb[n_fam + r] = float(row_v[k_best] * fam_cons[row_idx[k_best]])
                    best_fam[n_fam + r] = int(row_idx[k_best])

        c_idx = genes.contig_indices.astype(np.int32, copy=False)
        starts = genes.intervals.starts.astype(np.int32, copy=False)
        ends = genes.intervals.ends.astype(np.int32, copy=False)
        strands = genes.intervals.strands.astype(np.int8, copy=False)
        g_bp = genes.intervals.lengths.astype(np.float64, copy=False)
        g_sim, g_bb, g_fid = best_sim[ap_ids], best_bb[ap_ids], best_fam[ap_ids]
        u_lens = act_contigs.lengths.astype(np.int32, copy=False)

        np.add.at(total_genes, c_idx, 1)
        np.add.at(hom_bp, c_idx, g_bp * g_sim)
        np.add.at(bb_bp, c_idx, g_bp * g_bb)
        is_hit = (g_fid >= 0) & (g_sim >= 0.50)
        if bool(np.any(is_hit)):
            np.add.at(matched_genes, c_idx[is_hit], 1)
        is_bb_gene = is_hit & (g_bb >= float(min_backbone_conservation))
        if bool(np.any(is_bb_gene)):
            np.add.at(bb_genes, c_idx[is_bb_gene], 1)

        unitig_orfs: list[list[tuple[int, int, int, int, float]]] = [[] for _ in range(n_v)]
        u_comm_acc: list[dict[int, float]] = [defaultdict(float) for _ in range(n_v)]
        p_cids, p_cwts = priors.comm_top_ids, priors.comm_top_weights

        for gi in np.flatnonzero(is_hit).tolist():
            u, fid, sim_v = int(c_idx[gi]), int(g_fid[gi]), float(g_sim[gi])
            unitig_orfs[u].append((int(starts[gi]), int(ends[gi]), int(strands[gi]), fid, sim_v))
            w_g = float(g_bp[gi]) * sim_v * max(float(raw_cons[fid]), 0.15)
            for slot in range(cw):
                cid = int(p_cids[fid, slot])
                if cid >= 0:
                    u_comm_acc[u][cid] += w_g * float(p_cwts[fid, slot])

        for u in range(n_v):
            if u_comm_acc[u]:
                items = sorted(u_comm_acc[u].items(), key=lambda kv: -kv[1])[:cw]
                norm = float(np.sqrt(sum(v * v for _, v in items)))
                if norm > 0.0:
                    for slot, (cid, wv) in enumerate(items):
                        comm_ids[u, slot], comm_wts[u, slot] = cid, np.float32(wv / norm)
            orfs = unitig_orfs[u]
            if not orfs:
                continue
            ul = int(u_lens[u])
            orfs.sort(key=lambda o: o[0])
            for slot, (st, _, strand, fid, sim_v) in enumerate(orfs[:wk]):
                tip_fams[2 * u, slot] = fid
                tip_poles[2 * u, slot] = np.uint8(1 if strand < 0 else 0)
                tip_margins[2 * u, slot] = max(st, 0)
                tip_sims[2 * u, slot] = np.float32(sim_v)
            orfs.sort(key=lambda o: ul - o[1])
            for slot, (_, en, strand, fid, sim_v) in enumerate(orfs[:wk]):
                tip_fams[2 * u + 1, slot] = fid
                tip_poles[2 * u + 1, slot] = np.uint8(1 if strand >= 0 else 0)
                tip_margins[2 * u + 1, slot] = max(ul - en, 0)
                tip_sims[2 * u + 1, slot] = np.float32(sim_v)
        return empty_res

    @classmethod
    def classify_chr_and_bridges(
        cls,
        graph: Assemblies,
        u_lens: Types.Int32Array,
        u_depths: Types.Float32Array,
        u_gc: Types.Float32Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        bb_bp: Types.Float64Array,
        hom_bp: Types.Float64Array,
        bb_genes: Types.Int32Array,
        *,
        max_plasmid_bp: int,
    ) -> tuple[Types.BoolArray, Types.BoolArray, Types.BoolArray, Types.Int32Array, float, float]:
        r"""Flag chromosomal arms, mobile repeat bridges, branching nodes, and max-pole degree on `graph`."""
        n_v = len(u_lens)
        bb_dens = bb_bp / np.maximum(u_lens.astype(np.float64), 1.0)
        d_chr, gc_chr = cls.estimate_chr_stats(u_lens, u_depths, u_gc, bb_dens, max_plasmid_bp)

        undir: list[set[int]] = [set() for _ in range(n_v)]
        deg_5, deg_3 = np.zeros(n_v, dtype=np.int32), np.zeros(n_v, dtype=np.int32)
        if len(tg) > 0:
            sr = ContigEdge.SRC_REV.extract_array(et).astype(np.int32, copy=False)
            for u in range(n_v):
                for ei in range(int(ip[u]), int(ip[u + 1])):
                    v = int(tg[ei])
                    if 0 <= v < n_v:
                        undir[u].add(v)
                        undir[v].add(u)
                        if int(sr[ei]) == 0:
                            deg_3[u] += 1
                        else:
                            deg_5[u] += 1

        is_chr_anchor = (u_lens > max_plasmid_bp) & (bb_dens < 0.15)
        is_branch = (ContigNode.IS_BRANCH.extract_array(graph.node_types) != np.uint32(0)) | (deg_5 > 1) | (deg_3 > 1)
        pos_d = u_depths > 0.0
        d_ref = d_chr if d_chr > 0.0 else (float(np.median(u_depths[pos_d])) if bool(np.any(pos_d)) else 0.0)
        has_cov = d_ref > 0.0 and bool(np.any(u_depths >= np.float32(1.30 * d_ref)))
        if has_cov:
            is_mobile_bridge = (
                (u_lens <= cls.MAX_REPEAT_BRIDGE_BP)
                & is_branch
                & (u_depths >= np.float32(1.30 * d_ref))
                & (
                    (bb_dens < 0.25)
                    | ((hom_bp > 0.0) & (bb_bp < 0.55 * hom_bp))
                    | (u_depths >= np.float32(1.50 * d_ref))
                )
            )
        else:
            is_mobile_bridge = (
                (u_lens <= cls.MAX_REPEAT_BRIDGE_BP)
                & is_branch
                & ((bb_dens < 0.15) | ((hom_bp > 0.0) & (bb_bp < 0.45 * hom_bp)))
            )

        raw_comp_bp = np.zeros(n_v, dtype=np.int64)
        raw_comp_bb = np.zeros(n_v, dtype=np.int32)
        for rc_arr in cls.connected_components(undir):
            raw_comp_bp[rc_arr] = int(np.sum(u_lens[rc_arr], dtype=np.int64))
            raw_comp_bb[rc_arr] = int(np.sum(bb_genes[rc_arr], dtype=np.int32))

        is_chr_seed = is_chr_anchor.copy()
        plasmid_like = (u_lens >= 500) & (bb_dens >= 0.22)
        cut_br = is_mobile_bridge | plasmid_like | ((u_lens < 2_000) & is_branch)
        for comp_arr in cls.connected_components(undir, skip=cut_br):
            c_bp = int(np.sum(u_lens[comp_arr], dtype=np.int64))
            c_bb = float(np.sum(bb_bp[comp_arr])) / max(float(c_bp), 1.0)
            oversized_mixed = int(raw_comp_bp[comp_arr[0]]) > max_plasmid_bp and int(raw_comp_bb[comp_arr[0]]) > 0
            c_d = float(np.sum(u_depths[comp_arr].astype(np.float64) * u_lens[comp_arr])) / max(float(c_bp), 1.0)
            c_g = float(np.sum(u_gc[comp_arr].astype(np.float64) * u_lens[comp_arr])) / max(float(c_bp), 1.0)
            chr_flank = (
                d_chr > 0.0
                and gc_chr > 0.0
                and oversized_mixed
                and c_bp >= 15_000
                and c_bb < 0.18
                and (0.60 * d_chr <= c_d <= 1.45 * d_chr)
                and abs(c_g - gc_chr) <= 0.04
            )
            if c_bb < 0.18 and (
                bool(np.any(is_chr_anchor[comp_arr]))
                or (c_bp > max_plasmid_bp and c_bb < 0.15)
                or (oversized_mixed and c_bp >= 3_500 and c_bb < 0.10)
                or chr_flank
            ):
                is_chr_seed[comp_arr] = True

        is_chr_arm = is_chr_seed.copy()
        for comp_arr in cls.connected_components(undir, skip=is_mobile_bridge | plasmid_like):
            if bool(np.all(is_chr_seed[comp_arr])):
                continue
            c_bp = int(np.sum(u_lens[comp_arr], dtype=np.int64))
            c_bb = float(np.sum(bb_bp[comp_arr])) / max(float(c_bp), 1.0)
            c_set = set(comp_arr.tolist())
            nbrs = {nb for u in c_set for nb in undir[u]} - c_set
            oversized_mixed = int(raw_comp_bp[comp_arr[0]]) > max_plasmid_bp and int(raw_comp_bb[comp_arr[0]]) > 0
            if c_bb < 0.18 and (
                (bool(nbrs) and all(bool(is_chr_seed[nb]) for nb in nbrs))
                or (
                    oversized_mixed and c_bb < 0.10 and c_bp >= 3_500 and not any(bool(plasmid_like[nb]) for nb in nbrs)
                )
            ):
                is_chr_arm[comp_arr] = True
        return is_chr_arm, is_mobile_bridge, is_branch, np.maximum(deg_5, deg_3), d_chr, gc_chr

    @classmethod
    def extract_short_pole_links(
        cls,
        act_ctgs: Seqs[Any],
        u_lens: Types.Int32Array,
        is_anchor: Types.BoolArray,
        short_reads: Reads,
        *,
        ip: Types.UInt32Array | None = None,
        tg: Types.UInt32Array | None = None,
        et: Types.UInt32Array | None = None,
        max_bp: int = 25_000_000,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.Float32Array, dict[int, list[int]]]:
        r"""Competitively map capped short reads onto `act_ctgs`, extract PE physical-end links, and index tip reads."""
        e_u32, e_f32 = Types.EMPTY_U32, Types.EMPTY_F32
        tip_reads: dict[int, list[int]] = defaultdict(list)
        if len(short_reads) < 2 or len(act_ctgs) < 1 or not bool(np.any(is_anchor)):
            return e_u32, e_u32, e_u32, e_f32, tip_reads

        if max_bp > 0 and int(np.sum(short_reads.lengths, dtype=np.int64)) > max_bp:
            cut = min(
                len(short_reads),
                int(np.searchsorted(np.cumsum(short_reads.lengths, dtype=np.int64), max_bp, side="left")) + 1,
            )
            if short_reads.n_pairs > 0:
                cut = max(2, cut & ~1)
            sr = short_reads[:cut]
        else:
            sr = short_reads

        k_map, w_map = (19, 9) if len(sr) > 200_000 else (17, 7)
        idx = MapIndexer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k_map, w=w_map, canonical=True)
        )(act_ctgs)
        mappings = ReadMapper(aligner=None, split_reads=False, max_secondary=0)(sr, idx)
        if len(mappings) == 0:
            return e_u32, e_u32, e_u32, e_f32, tip_reads

        pair_id_by_read = np.zeros(len(sr), dtype=np.uint32)
        if sr.n_pairs > 0:
            ps = np.flatnonzero(ReadInfo.intact_pair_starts(sr.infos))
            if len(ps) > 0:
                pids = np.arange(1, len(ps) + 1, dtype=np.uint32)
                pair_id_by_read[ps], pair_id_by_read[ps + 1] = pids, pids

        q_idx = mappings.query_indices.astype(np.uint32, copy=False)
        t_idx = mappings.target_indices.astype(np.uint32, copy=False)
        t_s = mappings.target_intervals.starts.astype(np.int32, copy=False)
        t_e = mappings.target_intervals.ends.astype(np.int32, copy=False)
        st = mappings.query_intervals.strands.astype(np.int8, copy=False)
        prim = mappings.is_primary
        anc_prim = prim & is_anchor[t_idx]

        for end_bit, mask in ((0, anc_prim & (t_s <= 800)), (1, anc_prim & ((u_lens[t_idx] - t_e) <= 800))):
            for qi, ti in zip(q_idx[mask].tolist(), t_idx[mask].tolist(), strict=True):
                end_id = 2 * ti + end_bit
                if len(tip_reads[end_id]) < 600:
                    tip_reads[end_id].append(qi)

        if ip is not None and tg is not None and et is not None and len(tg) > 0:
            n_v = len(u_lens)
            sr_arr = ContigEdge.SRC_REV.extract_array(et).astype(np.int32, copy=False)
            tr_arr = ContigEdge.TGT_REV.extract_array(et).astype(np.int32, copy=False)
            nbr_ends: dict[int, set[int]] = defaultdict(set)
            tip_parent: dict[int, set[tuple[int, int]]] = defaultdict(set)
            all_nbrs: dict[int, set[int]] = defaultdict(set)
            for u in range(n_v):
                for ei in range(int(ip[u]), int(ip[u + 1])):
                    v = int(tg[ei])
                    if 0 <= v < n_v and u != v:
                        all_nbrs[u].add(v)
                        all_nbrs[v].add(u)
                        if bool(is_anchor[u]) and not bool(is_anchor[v]) and int(u_lens[v]) < 500:
                            end_u = 2 * u + (1 - int(sr_arr[ei]))
                            nbr_ends[v].add(end_u)
                            if int(u_lens[v]) < 250:
                                tip_parent[v].add((end_u, int(tr_arr[ei])))

            if nbr_ends:
                nbr_mask = np.zeros(n_v, dtype=np.bool_)
                for v in nbr_ends:
                    nbr_mask[v] = True
                nb_prim = prim & nbr_mask[t_idx]
                for qi, ti in zip(q_idx[nb_prim].tolist(), t_idx[nb_prim].tolist(), strict=True):
                    for end_id in nbr_ends[ti]:
                        if len(tip_reads[end_id]) < 600:
                            tip_reads[end_id].append(qi)

                unique_tips = {
                    v: next(iter(ps_v)) for v, ps_v in tip_parent.items() if len(ps_v) == 1 and len(all_nbrs[v]) == 1
                }
                if unique_tips:
                    t_idx, t_s, t_e, st = t_idx.copy(), t_s.copy(), t_e.copy(), st.copy()
                    for v, (end_u, tr_v) in unique_tips.items():
                        hit_v = prim & (t_idx == np.uint32(v))
                        if not bool(np.any(hit_v)):
                            continue
                        pu, end_bit = end_u // 2, end_u & 1
                        plen, aln_l = int(u_lens[pu]), np.maximum(t_e[hit_v] - t_s[hit_v], 1)
                        t_idx[hit_v] = np.uint32(pu)
                        t_s[hit_v] = 0 if end_bit == 0 else np.maximum(0, plen - aln_l)
                        t_e[hit_v] = np.minimum(plen, aln_l) if end_bit == 0 else plen
                        if end_bit == tr_v:
                            st[hit_v] = -st[hit_v]

        if sr.n_pairs == 0:
            return e_u32, e_u32, e_u32, e_f32, tip_reads

        ex, ey, sup, mg, _ = NativeAssemble.read_pole_links(
            q_idx,
            t_idx,
            pair_id_by_read[q_idx],
            mappings.query_intervals.starts.astype(np.int32, copy=False),
            mappings.query_intervals.ends.astype(np.int32, copy=False),
            t_s,
            t_e,
            st,
            prim,
            u_lens,
            max_tip_bp=1_200,
            max_gap_bp=15_000,
            min_align_bp=35,
            is_long_mode=False,
        )
        return ex, ey, sup, mg, tip_reads

    @classmethod
    def extract_long_pole_links(
        cls,
        act_ctgs: Seqs[Any],
        u_lens: Types.Int32Array,
        is_anchor: Types.BoolArray,
        long_reads: Reads,
        *,
        max_bp: int = 80_000_000,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Float32Array,
        dict[tuple[int, int], list[tuple[int, int, int, bool]]],
    ]:
        r"""Competitively map capped longest reads onto `act_ctgs`, extract split pole links, and collect spanning slices."""
        e_u32, e_f32 = Types.EMPTY_U32, Types.EMPTY_F32
        spans: dict[tuple[int, int], list[tuple[int, int, int, bool]]] = defaultdict(list)
        if len(long_reads) == 0 or len(act_ctgs) < 1 or not bool(np.any(is_anchor)):
            return e_u32, e_u32, e_u32, e_f32, spans

        keep_order: Types.Int32Array | None = None
        lr = long_reads
        if max_bp > 0 and int(np.sum(long_reads.lengths, dtype=np.int64)) > max_bp:
            ord_l = np.argsort(long_reads.lengths)[::-1]
            n_keep = min(
                len(long_reads),
                int(np.searchsorted(np.cumsum(long_reads.lengths[ord_l], dtype=np.int64), max_bp, side="left")) + 1,
            )
            keep_order = np.sort(ord_l[:n_keep]).astype(np.int32)
            lr = long_reads[keep_order]

        sub_lr = lr[: min(len(lr), 512)]
        phred_eps = (
            float(np.median(sub_lr.expected_errors() / np.maximum(sub_lr.lengths.astype(np.float32), 1.0)))
            if len(sub_lr.quals) > 0
            else 0.02
        )
        chem0 = int(sub_lr.chemistries[0]) if len(sub_lr) > 0 else int(ReadChemistry.UNKNOWN)
        chem_eps = (
            ErrorModel.for_chemistry(chem0).total_error_rate if chem0 != int(ReadChemistry.UNKNOWN) else phred_eps
        )
        eff_em = ErrorModel.from_rates(sub_rate=min(max(phred_eps, chem_eps), 0.5), ins_rate=0.0, del_rate=0.0)
        k_lr = 15 if eff_em.kmer_survival(15) >= 0.85 else 12

        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k_lr, w=7, canonical=True)
        idx = MapIndexer(seeder=seeder, max_occurrences=64)(act_ctgs)
        mappings = ReadMapper(aligner=None, split_reads=True, max_secondary=0)(lr, idx)
        if len(mappings) == 0:
            return e_u32, e_u32, e_u32, e_f32, spans

        t_all = mappings.target_indices.astype(np.uint32, copy=False)
        q_s_all = mappings.query_intervals.starts.astype(np.int32, copy=False)
        q_e_all = mappings.query_intervals.ends.astype(np.int32, copy=False)
        keep = is_anchor[t_all] & ((q_e_all - q_s_all) >= 350)
        if not bool(np.any(keep)):
            return e_u32, e_u32, e_u32, e_f32, spans

        raw_q = mappings.query_indices[keep].astype(np.uint32, copy=False)
        q_idx = keep_order[raw_q].astype(np.uint32, copy=False) if keep_order is not None else raw_q
        t_idx = t_all[keep]
        q_s, q_e = q_s_all[keep], q_e_all[keep]
        t_s = mappings.target_intervals.starts[keep].astype(np.int32, copy=False)
        t_e = mappings.target_intervals.ends[keep].astype(np.int32, copy=False)
        st = mappings.query_intervals.strands[keep].astype(np.int8, copy=False)

        ex, ey, sup, mg, _ = NativeAssemble.read_pole_links(
            q_idx,
            t_idx,
            np.zeros(len(q_idx), dtype=np.uint32),
            q_s,
            q_e,
            t_s,
            t_e,
            st,
            np.ones(len(q_idx), dtype=np.bool_),
            u_lens,
            max_tip_bp=3_500,
            max_gap_bp=25_000,
            min_align_bp=350,
            is_long_mode=True,
        )
        if len(ex) == 0:
            return ex, ey, sup, mg, spans

        order = np.lexsort((q_s, q_idx))
        m_len, pos = len(order), 0
        while pos < m_len:
            cur_q = int(q_idx[order[pos]])
            end_p = pos + 1
            while end_p < m_len and int(q_idx[order[end_p]]) == cur_q:
                end_p += 1
            for a_i in range(pos, end_p - 1):
                ia, ib = int(order[a_i]), int(order[a_i + 1])
                u, v = int(t_idx[ia]), int(t_idx[ib])
                ur, vr = int(st[ia] < 0), int(st[ib] < 0)
                if u == v and ur == vr and int(t_s[ib]) > int(t_s[ia]):
                    continue
                u_tail = int(t_s[ia]) if ur else (int(u_lens[u]) - int(t_e[ia]))
                v_head = (int(u_lens[v]) - int(t_e[ib])) if vr else int(t_s[ib])
                est_gap = (int(q_s[ib]) - int(q_e[ia])) - u_tail - v_head
                if u_tail < 0 or v_head < 0 or u_tail > 3_500 or v_head > 3_500 or not (0 < est_gap <= 25_000):
                    continue
                end_a, end_b = 2 * u + (1 - ur), 2 * v + vr
                f_s, f_e = int(q_e[ia]) + u_tail, int(q_s[ib]) - v_head
                if end_a != end_b and f_e > f_s:
                    if end_a < end_b:
                        spans[(end_a, end_b)].append((cur_q, f_s, f_e, False))
                    else:
                        spans[(end_b, end_a)].append((cur_q, f_s, f_e, True))
            pos = end_p
        return ex, ey, sup, mg, spans

    @classmethod
    def dovetail_overlap(cls, tail_a: bytes, head_b: bytes) -> int:
        r"""Return the longest exact suffix-prefix overlap ($\ge 15$ bp) between `tail_a` and `head_b`."""
        for ov in range(min(len(tail_a), len(head_b), 250), cls.MIN_DOVETAIL_OV - 1, -1):
            if tail_a.endswith(head_b[:ov]):
                return ov
        return 0

    @classmethod
    def micro_assemble_gap(
        cls,
        lo: int,
        hi: int,
        ctg_bytes: list[bytes],
        short_reads: Reads,
        tip_reads: dict[int, list[int]],
    ) -> tuple[bytes, int] | None:
        r"""Attempt terminal dovetail closure or local $k=19$ tip micro-assembly across `{lo, hi}`."""
        ua, rev_a = lo // 2, 1 - (lo & 1)
        ub, rev_b = hi // 2, hi & 1
        seq_a = cls.revcomp_bytes(ctg_bytes[ua]) if rev_a else ctg_bytes[ua]
        seq_b = cls.revcomp_bytes(ctg_bytes[ub]) if rev_b else ctg_bytes[ub]
        tail_a, head_b = seq_a[-600:], seq_b[:600]

        ov = cls.dovetail_overlap(tail_a, head_b)
        if ov >= cls.MIN_DOVETAIL_OV:
            return b"", ov

        if len(short_reads) < 4:
            return None
        rec_set: set[int] = set(tip_reads.get(lo, ())) | set(tip_reads.get(hi, ()))
        if not rec_set:
            return None
        local_reads = short_reads.select_templates(np.array(sorted(rec_set)[:800], dtype=np.int32))
        if len(local_reads) < 4:
            return None
        loc_asm = Assembler(
            k=cls.MICRO_K, min_count=2, min_base_qual=5, max_tip_len=38, max_bubble_len=60, min_depth=2.0
        )(local_reads)
        k_anc = cls.MICRO_K
        if len(loc_asm) == 0 or loc_asm.total_nodes == 0 or len(tail_a) < k_anc or len(head_b) < k_anc:
            return None

        a_tag, b_tag = tail_a[-k_anc:], head_b[:k_anc]
        loc_ctgs = loc_asm.active_contigs
        n_loc = len(loc_ctgs)
        ori_seqs: list[tuple[bytes, bytes]] = []
        starts: list[tuple[int, int, int]] = []
        targets: dict[tuple[int, int], int] = {}
        for i in range(n_loc):
            fwd = loc_ctgs[i].seq.tobytes()
            rev = cls.revcomp_bytes(fwd)
            ori_seqs.append((fwd, rev))
            for r_i, orient_seq in ((0, fwd), (1, rev)):
                pa = orient_seq.find(a_tag)
                if pa >= 0:
                    pb = orient_seq.find(b_tag, pa)
                    if pb >= 0 and pb - pa <= 3_500:
                        if pb >= pa + k_anc:
                            return orient_seq[pa + k_anc : pb], 0
                        return b"", (pa + k_anc) - pb
                    starts.append((i, r_i, orient_seq.rfind(a_tag)))
                pb0 = orient_seq.find(b_tag)
                if pb0 >= 0:
                    targets[(i, r_i)] = pb0

        if not starts or not targets:
            return None

        _, _, _, _, l_ip, l_tg, l_et, l_ovs = cls.extract_graph_csr(loc_asm)
        if len(l_tg) == 0:
            return None
        l_sr = ContigEdge.SRC_REV.extract_array(l_et).astype(np.int32, copy=False)
        l_tr = ContigEdge.TGT_REV.extract_array(l_et).astype(np.int32, copy=False)
        l_adj: list[list[tuple[int, int, int]]] = [[] for _ in range(2 * n_loc)]
        for u in range(n_loc):
            for ei in range(int(l_ip[u]), int(l_ip[u + 1])):
                v = int(l_tg[ei])
                if 0 <= v < n_loc:
                    l_adj[2 * u + int(l_sr[ei])].append((v, int(l_tr[ei]), int(l_ovs[ei])))

        heap: list[tuple[int, int, int, int, int, tuple[tuple[int, int, int], ...]]] = []
        best_seen: dict[tuple[int, int], int] = {}
        for u0, r0, pa in starts:
            rem0 = len(ori_seqs[u0][r0]) - (pa + k_anc)
            if 0 <= rem0 <= 3_500:
                heapq.heappush(heap, (rem0, 0, u0, r0, pa, ()))

        while heap:
            cur_len, hops, u, r, pa0, steps = heapq.heappop(heap)
            if hops >= 24:
                continue
            st_key = 2 * u + r
            vis_c = sum(1 for su, sr_s, _ in steps if su == u and sr_s == r)
            seen_k = (st_key, vis_c)
            if best_seen.get(seen_k, 10**9) <= cur_len:
                continue
            best_seen[seen_k] = cur_len
            for v, tr, ov in l_adj[st_key]:
                if (v, tr) in targets:
                    pb = targets[(v, tr)]
                    tot = cur_len + pb - ov
                    if -k_anc <= tot <= 3_500:
                        u0, r0 = (u, r) if not steps else (steps[0][0], steps[0][1])
                        # Reconstruct start state from initial push.
                        buf = bytearray(ori_seqs[u0][r0][pa0 + k_anc :])
                        for su, sr_s, sov in steps[1:]:
                            buf.extend(ori_seqs[su][sr_s][sov:])
                        if pb >= ov:
                            buf.extend(ori_seqs[v][tr][ov:pb])
                            return bytes(buf), 0
                        trim = ov - pb
                        if len(buf) >= trim:
                            return bytes(buf[: len(buf) - trim]), 0
                        return b"", trim - len(buf)
                v_visits = sum(1 for su, sr_s, _ in steps if su == v and sr_s == tr) + int(
                    not steps and u == v and r == tr
                )
                if v_visits >= 2:
                    continue
                nxt_len = cur_len + max(len(ori_seqs[v][tr]) - ov, 0)
                if nxt_len <= 3_500:
                    init_steps = steps if steps else ((u, r, 0),)
                    heapq.heappush(heap, (nxt_len, hops + 1, v, tr, pa0, (*init_steps, (v, tr, ov))))
        return None

    @staticmethod
    def select_best_long_fill(long_reads: Reads, cand_spans: list[tuple[int, int, int, bool]]) -> bytes:
        r"""Pick the lowest expected-error oriented slice among near-median-length spanning long reads."""
        valid: list[tuple[int, int, int, bool]] = []
        r_lens = long_reads.lengths
        for q_i, fs, fe, need_rc in cand_spans:
            rl = int(r_lens[q_i])
            s, e = max(0, min(fs, rl)), max(0, min(fe, rl))
            if e > s:
                valid.append((q_i, s, e, need_rc))
        if not valid:
            return b""
        valid.sort(key=lambda sp: sp[2] - sp[1])
        med_i = len(valid) // 2
        med_len = valid[med_i][2] - valid[med_i][1]
        tol = max(150, int(0.12 * med_len))
        near = [sp for sp in valid if abs((sp[2] - sp[1]) - med_len) <= tol]
        if len(near) > 32:
            mid = len(near) // 2
            near = near[max(0, mid - 16) : mid + 16]
        slices = long_reads.extract(
            np.array([sp[0] for sp in near], dtype=np.int32),
            np.array([sp[1] for sp in near], dtype=np.int32),
            np.array([sp[2] for sp in near], dtype=np.int32),
            np.array([Strand.REVERSE if sp[3] else Strand.FORWARD for sp in near], dtype=np.int8),
        )
        best_k = int(np.argmin(slices.expected_errors() / np.maximum(slices.lengths.astype(np.float32), 1.0)))
        return slices[best_k].seq.tobytes()

    @staticmethod
    def corridor_steps_directed(
        ci: int,
        from_end: int,
        cor_ex: Types.UInt32Array,
        cor_su: Types.Int32Array,
        cor_sr: Types.UInt8Array,
        cor_so: Types.Int32Array,
        cor_co: Types.Int32Array,
        cor_off: Types.Int32Array,
        cor_len: Types.Int32Array,
    ) -> tuple[list[tuple[int, int, int]], int]:
        r"""Orient stored corridor `ci` steps from `from_end` (`lo -> hi` or reversed `hi -> lo`)."""
        off, ln, close_ov = int(cor_off[ci]), int(cor_len[ci]), int(cor_co[ci])
        if from_end == int(cor_ex[ci]):
            return [(int(cor_su[k]), int(cor_sr[k]), int(cor_so[k])) for k in range(off, off + ln)], close_ov
        if ln == 0:
            return [], close_ov
        rev_steps = [
            (int(cor_su[off + j]), 1 - int(cor_sr[off + j]), close_ov if j == ln - 1 else int(cor_so[off + j + 1]))
            for j in range(ln - 1, -1, -1)
        ]
        return rev_steps, int(cor_so[off])

    @classmethod
    def contract_matched_graph(
        cls,
        raw_graph: Assemblies,
        u_lens: Types.Int32Array,
        u_depths: Types.Float32Array,
        u_kcs: Types.UInt32Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        ovs: Types.Int32Array,
        corridors: tuple[
            Types.UInt32Array,
            Types.UInt32Array,
            Types.Int32Array,
            Types.Int32Array,
            Types.UInt8Array,
            Types.Int32Array,
            Types.Int32Array,
            Types.Int32Array,
            Types.Int32Array,
        ],
        matches: tuple[
            Types.UInt32Array,
            Types.UInt32Array,
            Types.Float32Array,
            Types.Float32Array,
            Types.Int32Array,
            Types.Int32Array,
            Types.UInt32Array,
            Types.BoolArray,
        ],
        u_gc: Types.Float32Array,
        long_reads: Reads,
        lr_spans: dict[tuple[int, int], list[tuple[int, int, int, bool]]],
        short_reads: Reads,
        tip_reads: dict[int, list[int]],
        *,
        min_stitch_score: float,
        min_stitch_margin: float,
    ) -> tuple[Assemblies, int, bool, int, Types.Int32Array]:
        r"""Contract sequence-backed matches via `NativeAssemble.contract_walks` and emit `0M` dropout scaffolds."""
        cor_ex, _, cor_gap, cor_su, cor_sr, cor_so, cor_co, cor_off, cor_len = corridors
        m_ex, m_ey, m_sc, m_mar, m_cor, m_gap, m_lr, m_can = matches
        n_v = len(u_lens)
        act_ctgs = raw_graph.active_contigs
        ctg_bytes = [act_ctgs[i].seq.tobytes() for i in range(n_v)]

        stitch_adj: dict[int, tuple[int, str, Any]] = {}
        scaffold_edges: list[tuple[int, int]] = []
        fill_seqs: list[bytes] = []
        used_raw_lr_fill = False

        for mi in range(len(m_ex)):
            lo, hi, ci = int(m_ex[mi]), int(m_ey[mi]), int(m_cor[mi])
            sc, mar = float(m_sc[mi]), float(m_mar[mi])
            gap, lr_sup = int(m_gap[mi]), int(m_lr[mi])
            ok_scaf = (
                sc >= min_stitch_score
                and mar >= min_stitch_margin
                and -1_000 <= gap <= 25_000
                and abs(float(u_gc[lo // 2]) - float(u_gc[hi // 2])) <= 0.06
            )
            if not bool(m_can[mi]):
                if ok_scaf:
                    scaffold_edges.append((lo, hi))
                continue

            lr_conflict = ci >= 0 and lr_sup >= 3 and abs(int(cor_gap[ci]) - gap) > 4_000
            if ci >= 0 and not lr_conflict:
                stitch_adj[lo], stitch_adj[hi] = (hi, "cor", ci), (lo, "cor", ci)
                continue

            if lr_sup >= 2:
                cand_spans = lr_spans.get((lo, hi), [])
                if gap > 0 and cand_spans:
                    raw_fill = cls.select_best_long_fill(long_reads, cand_spans)
                    if raw_fill:
                        f_idx = len(fill_seqs)
                        fill_seqs.append(raw_fill)
                        used_raw_lr_fill = True
                        stitch_adj[lo] = (hi, "fill", (lo, f_idx, 0))
                        stitch_adj[hi] = (lo, "fill", (lo, f_idx, 0))
                        continue
                elif gap <= 0:
                    ov = max(0, -gap)
                    stitch_adj[lo], stitch_adj[hi] = (hi, "ov", ov), (lo, "ov", ov)
                    continue

            if -1_000 <= gap <= 3_500:
                micro = cls.micro_assemble_gap(lo, hi, ctg_bytes, short_reads, tip_reads)
                if micro is not None:
                    f_bytes, ov = micro
                    if f_bytes:
                        f_idx = len(fill_seqs)
                        fill_seqs.append(f_bytes)
                        stitch_adj[lo] = (hi, "fill", (lo, f_idx, 0))
                        stitch_adj[hi] = (lo, "fill", (lo, f_idx, 0))
                    else:
                        stitch_adj[lo], stitch_adj[hi] = (hi, "ov", ov), (lo, "ov", ov)
                    continue

            if ok_scaf:
                scaffold_edges.append((lo, hi))

        if not stitch_adj and not scaffold_edges:
            return raw_graph, 0, False, 0, np.arange(n_v, dtype=np.int32)

        def _edge_steps(from_end: int, kind: str, payload: Any) -> tuple[list[tuple[int, int, int]], int]:
            if kind == "cor":
                return cls.corridor_steps_directed(
                    int(payload), from_end, cor_ex, cor_su, cor_sr, cor_so, cor_co, cor_off, cor_len
                )
            if kind == "fill":
                f_lo, f_idx, ov = payload
                return [(-1 - int(f_idx), 0 if from_end == int(f_lo) else 1, 0)], int(ov)
            return [], int(payload)

        used_anchor = np.zeros(n_v, dtype=np.bool_)
        used_repeat = np.zeros(n_v, dtype=np.bool_)
        c_u: list[int] = []
        c_r: list[int] = []
        c_o: list[int] = []
        c_off: list[int] = []
        c_len: list[int] = []
        c_circ: list[bool] = []
        c_cov: list[int] = []
        chain_open: list[tuple[int, int] | None] = []
        n_stitches = 0

        linear_starts = [e ^ 1 for e in sorted(stitch_adj) if (e ^ 1) not in stitch_adj]
        for start_in in [*linear_starts, *sorted(stitch_adj)]:
            u0 = start_in // 2
            if bool(used_anchor[u0]):
                continue
            cur_in = start_in
            used_anchor[u0] = True
            su_l, sr_l, so_l = [u0], [cur_in & 1], [0]
            is_cyc, close_ov = False, 0
            while (cur_out := cur_in ^ 1) in stitch_adj:
                nxt_in, kind, payload = stitch_adj[cur_out]
                mid, entry_ov = _edge_steps(cur_out, kind, payload)
                for su, sr_i, so_i in mid:
                    if su >= 0:
                        used_repeat[su] = True
                    su_l.append(su)
                    sr_l.append(sr_i)
                    so_l.append(so_i)
                n_stitches += 1
                if nxt_in == start_in:
                    is_cyc, close_ov = True, entry_ov
                    break
                v = nxt_in // 2
                if bool(used_anchor[v]):
                    break
                used_anchor[v] = True
                su_l.append(v)
                sr_l.append(nxt_in & 1)
                so_l.append(entry_ov)
                cur_in = nxt_in

            c_off.append(len(c_u))
            c_len.append(len(su_l))
            c_u.extend(su_l)
            c_r.extend(sr_l)
            c_o.extend(so_l)
            c_circ.append(is_cyc)
            c_cov.append(close_ov)
            chain_open.append(None if is_cyc else (start_in, cur_in ^ 1))

        n_chains = len(c_off)
        fills_batch = (
            Seqs.from_parts([f"f{i}".encode("ascii") for i in range(len(fill_seqs))], fill_seqs)
            if fill_seqs
            else Seqs.empty()
        )
        out_seqs_u8, out_offs, out_lens, out_depths, out_kcs, out_circ, rem_old = NativeAssemble.contract_walks(
            act_ctgs,
            u_depths,
            u_kcs,
            fills_batch,
            np.array(c_u, dtype=np.int32),
            np.array(c_r, dtype=np.uint8),
            np.array(c_o, dtype=np.int32),
            np.array(c_off, dtype=np.int32),
            np.array(c_len, dtype=np.int32),
            np.array(c_circ, dtype=np.bool_),
            np.array(c_cov, dtype=np.int32),
            used_anchor | used_repeat,
        )

        end_remap: dict[int, int] = {}
        for ci, open_pair in enumerate(chain_open):
            if open_pair is not None:
                end_remap[open_pair[0]], end_remap[open_pair[1]] = 2 * ci, 2 * ci + 1
        for ri, old_u in enumerate(rem_old.tolist()):
            new_u = n_chains + ri
            end_remap[2 * old_u], end_remap[2 * old_u + 1] = 2 * new_u, 2 * new_u + 1

        edge_set: dict[tuple[int, int, int, int], int] = {}
        for ci in range(n_chains):
            if bool(out_circ[ci]):
                edge_set[(ci, 0, ci, 0)] = 0

        scaf_pairs: set[tuple[int, int]] = set()
        scaf_ends: set[int] = set()
        for lo, hi in scaffold_edges:
            if lo in end_remap and hi in end_remap:
                nx, ny = end_remap[lo], end_remap[hi]
                if nx // 2 != ny // 2 or (nx ^ ny) == 1:
                    scaf_pairs.add((min(nx, ny), max(nx, ny)))
                    scaf_ends.add(nx)
                    scaf_ends.add(ny)

        if len(tg) > 0:
            sr_arr = ContigEdge.SRC_REV.extract_array(et).astype(np.int32, copy=False)
            tr_arr = ContigEdge.TGT_REV.extract_array(et).astype(np.int32, copy=False)
            for u in range(n_v):
                for ei in range(int(ip[u]), int(ip[u + 1])):
                    old_x = 2 * u + (1 - int(sr_arr[ei]))
                    old_y = 2 * int(tg[ei]) + int(tr_arr[ei])
                    if old_x in end_remap and old_y in end_remap:
                        nx, ny, ov_v = end_remap[old_x], end_remap[old_y], int(ovs[ei])
                        if (nx in scaf_ends or ny in scaf_ends) and (min(nx, ny), max(nx, ny)) not in scaf_pairs:
                            continue
                        k = (nx // 2, 1 - (nx & 1), ny // 2, ny & 1)
                        if k not in edge_set or ov_v > edge_set[k]:
                            edge_set[k] = ov_v

        for lo, hi in scaffold_edges:
            if lo in end_remap and hi in end_remap:
                nx, ny = end_remap[lo], end_remap[hi]
                if nx // 2 != ny // 2 or (nx ^ ny) == 1:
                    edge_set.setdefault((nx // 2, 1 - (nx & 1), ny // 2, ny & 1), 0)

        out_ids = np.array(
            [f"s{i}".encode("ascii") for i in range(n_chains)] + [act_ctgs.ids[int(u)] for u in rem_old.tolist()],
            dtype="S",
        )
        new_seqs = Seqs(ids=out_ids, seqs=out_seqs_u8, offsets=out_offs, lengths=out_lens)
        if edge_set:
            e_items = list(edge_set.items())
            out_graph = Assemblies.from_parts(
                new_seqs,
                depths=out_depths,
                kmer_counts=out_kcs,
                sources=np.array([k[0] for k, _ in e_items], dtype=np.int32),
                targets=np.array([k[2] for k, _ in e_items], dtype=np.int32),
                src_revs=np.array([k[1] for k, _ in e_items], dtype=np.uint8),
                tgt_revs=np.array([k[3] for k, _ in e_items], dtype=np.uint8),
                cigars=Cigars.from_exact_matches(np.array([v for _, v in e_items], dtype=np.int32)),
                expand_twins=True,
            )
        else:
            out_graph = Assemblies.from_parts(new_seqs, depths=out_depths, kmer_counts=out_kcs)
        return out_graph, n_stitches, used_raw_lr_fill, n_chains, rem_old
