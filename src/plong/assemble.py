r"""Stage-0 plasmid assembly engine ([`PlasmidAssembler`][plong.assemble.PlasmidAssembler]).

Assembles plasmids from single-sample short reads, long reads, hybrid reads, or pre-built
[GFA](https://gfa-spec.github.io/GFA-spec/) / [`Assemblies`][baclib.seq.assembly.Assemblies] graphs
into an [`Assemblies`][baclib.seq.assembly.Assemblies] batch keyed as `{sample}_p1`, `{sample}_p2`,
and so on. With a Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database, each unitig $v$ of
length $L_v$ is scored by weighting gene hits by Stage-2 neighbor conservation $c_p \in [0, 1]$:

$$B_v = \sum_{g \in \text{genes}(v)} \ell_g \cdot \max_{p \in \text{hits}(g)} \bigl(s(g, p)\,c_p\bigr), \qquad b_v = \frac{B_v}{L_v}$$

Mobile elements (IS26, Tn3) have $c_p \approx 0$ whereas plasmid backbones (rep, par, tra, mob) have
high $c_p$, so backbone density $b_v$ and chromosomal depth $d_{\text{chr}}$ detach chromosomal
branches across repeat bridges without excising repeats from plasmid replicons.

Examples:
    ```python
    from baclib.seq.assembly import Assemblies
    from baclib.seq.models import Seqs
    from plong.assemble import PlasmidAssembler

    dna = b"ATGCGCTAGCTAGCTAGCATCGATCGATGCTAGCTAGCAT" * 40
    raw = Assemblies.from_seqs(Seqs.from_parts([b"u0"], [dna]), circular=[True])
    out = PlasmidAssembler(min_plasmid_bp=1_000).extract_plasmids(raw, sample=b"iso1")
    assert out.names.tolist() == [b"iso1_p1"]
    ```
"""

import heapq
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import field
from typing import Any, ClassVar, Literal

import numpy as np
from baclib.coloring import ColorSets
from baclib.graph.walks import PostmanWalker, SafeWalker
from baclib.hashing import BloomFilter
from baclib.pipeline import Pipeline
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, ContigEdge, ContigNode, SeederAssembler
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads import ReadInfo, Reads
from baclib.seq.variants import Polisher
from baclib.types import Types

from plong.compact import Compactor, PanPlasmids
from plong.io import StageEvent


class PlasmidAssembler(Pipeline[Reads, Assemblies]):
    r"""Stage-0 plasmid assembler turning sequencing [`Reads`][baclib.seq.reads.Reads] or draft graphs into [`Assemblies`][baclib.seq.assembly.Assemblies].

    Supports compacted [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) short-read
    assembly ([`Assembler`][baclib.seq.assembly.Assembler]), minimizer-space long-read assembly
    ([`SeederAssembler`][baclib.seq.assembly.SeederAssembler]), adaptive hybrid assembly (bridging
    for R9.4 reads or long-first + [`Polisher`][baclib.seq.variants.Polisher] + unmapped short-read
    rescue for Q20+ reads), optional [`BloomFilter`][baclib.hashing.BloomFilter] baiting, and
    pre-built [GFA](https://gfa-spec.github.io/GFA-spec/) inputs.

    References:
        - Chikhi, R., & Rizk, G. (2013). Space-efficient and exact de Bruijn graph representation
          based on a Bloom filter. *Algorithms for Molecular Biology*, 8, 22.
        - Ekim, B., Berger, B., & Chikhi, R. (2021). Minimizer-space de Bruijn graphs: whole-genome
          assembly of long reads in minutes on a personal computer. *Cell Systems*, 12(10), 958-968.
    """

    type Mode = Literal["auto", "short", "long"]
    type HybridMode = Literal["auto", "bridge", "long_first"]

    streamable: ClassVar[bool] = False
    _MAX_REPEAT_BRIDGE_BP: ClassVar[int] = 15_000
    _RESCUE_DUP_CONTAINMENT: ClassVar[float] = 0.95
    _LONG_Q_THRESHOLD: ClassVar[float] = 15.0
    _MIN_DB_SIZE_CORROBORATE: ClassVar[int] = 20
    _BRIDGE_MIN_ANCHOR_BP: ClassVar[int] = 2_000
    _BRIDGE_MIN_ALIGN_BP: ClassVar[int] = 350
    _BRIDGE_MAX_TIP_BP: ClassVar[int] = 3_500
    _BRIDGE_MAX_GAP_BP: ClassVar[int] = 25_000

    assembler: Assembler = field(
        default_factory=lambda: Assembler(
            k=55, min_count=4, min_base_qual=15, max_tip_len=150, max_bubble_len=250, min_depth=4.0
        )
    )
    mdbg: SeederAssembler = field(
        default_factory=lambda: SeederAssembler(
            k=5,
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=15, canonical=True),
            min_count=2,
            min_depth=2.0,
            max_tip_len=5000,
            max_bubble_len=5000,
        )
    )
    mode: PlasmidAssembler.Mode = "auto"
    hybrid_mode: PlasmidAssembler.HybridMode = "auto"
    bait: bool = False
    bait_k: int = 21
    bloom_fpr: float = 0.0001
    min_bloom_hits: int = 3
    max_short_bp: int = 300_000_000
    max_long_bp: int = 300_000_000
    polisher_rounds: int = 2
    rescue_unmapped_short: bool = True
    min_plasmid_bp: int = 1_000
    max_plasmid_bp: int = 350_000
    db_only: bool = False
    reference_guided: bool = False
    gene_finder: GeneFinder = field(default_factory=lambda: GeneFinder(meta=True))
    min_aa_identity: float = 0.50
    min_aa_coverage: float = 0.70
    min_backbone_conservation: float = 0.30
    min_plasmid_genes: int = 1
    min_plasmid_coverage: float = 0.25
    min_db_plasmids: int = 2

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "short", "long"):
            raise ValueError(f"Unsupported assembly mode {self.mode!r}; expected 'auto', 'short', or 'long'.")
        if self.hybrid_mode not in ("auto", "bridge", "long_first"):
            raise ValueError(
                f"Unsupported hybrid_mode {self.hybrid_mode!r}; expected 'auto', 'bridge', or 'long_first'."
            )
        if not (11 <= int(self.bait_k) <= 31) or int(self.bait_k) % 2 == 0:
            raise ValueError(f"bait_k must be an odd integer in [11, 31], got {self.bait_k}.")
        if not (0.0 < float(self.bloom_fpr) < 1.0):
            raise ValueError(f"bloom_fpr must be in (0, 1), got {self.bloom_fpr}.")
        if int(self.min_plasmid_bp) < 1 or int(self.max_plasmid_bp) < int(self.min_plasmid_bp):
            raise ValueError(f"Invalid plasmid length bounds [{self.min_plasmid_bp}, {self.max_plasmid_bp}].")
        if int(self.polisher_rounds) < 0:
            raise ValueError(f"polisher_rounds must be >= 0, got {self.polisher_rounds}.")
        if int(self.min_db_plasmids) < 1:
            raise ValueError(f"min_db_plasmids must be >= 1, got {self.min_db_plasmids}.")
        super().__post_init__()

    @classmethod
    def corroborated_db_proteins(cls, db: PanPlasmids, *, min_db_plasmids: int = 2) -> Types.BoolArray:
        r"""Flag Stage-2 proteins supported across at least `min_db_plasmids` distinct database plasmids."""
        u_db = db.num_proteins
        if u_db == 0:
            return Types.EMPTY_BOOL
        req = int(min_db_plasmids)
        if req <= 1 or len(db) < cls._MIN_DB_SIZE_CORROBORATE or len(db.protein_plasmid_counts) != u_db:
            return np.ones(u_db, dtype=np.bool_)
        counts = db.protein_plasmid_counts
        ok = counts >= np.uint32(req)
        if db.homology.nnz > 0:
            owner = np.full(u_db, -1, dtype=np.int32)
            if db.total_nodes > 0:
                owner[db.active_protein_ids] = np.repeat(
                    np.arange(len(db), dtype=np.int32), db.node_lengths.astype(np.intp)
                )
            ip, idx, vals = db.homology.indptr, db.homology.indices, db.homology.values
            for p in np.flatnonzero(~ok & (counts == np.uint32(1))).tolist():
                rs, re = int(ip[p]), int(ip[p + 1])
                if re <= rs:
                    continue
                nbrs = idx[rs:re][vals[rs:re] >= 0.50]
                if any(int(q) != p and int(counts[q]) >= req for q in nbrs):
                    ok[p] = True
                elif (
                    len({int(owner[p])} | {int(owner[int(q)]) for q in nbrs if int(q) != p and int(owner[int(q)]) >= 0})
                    >= req
                ):
                    ok[p] = True
        return ok

    @classmethod
    def build_bait_bloom(
        cls,
        db: PanPlasmids,
        *,
        k: int = 21,
        fpr: float = 0.0001,
        min_db_plasmids: int = 2,
    ) -> BloomFilter:
        r"""Build a canonical $k$-mer [`BloomFilter`][baclib.hashing.BloomFilter] over corroborated Stage-2 alleles."""
        if db.num_alleles == 0:
            return BloomFilter.from_hashes(Types.EMPTY_U64, fpr=fpr)
        dna = db.alleles.to_seqs()
        if len(db.allele_protein_ids) == db.num_alleles:
            ok = cls.corroborated_db_proteins(db, min_db_plasmids=min_db_plasmids)
            keep_a = ok[db.allele_protein_ids]
            if not bool(np.any(keep_a)):
                return BloomFilter.from_hashes(Types.EMPTY_U64, fpr=fpr)
            if not bool(np.all(keep_a)):
                dna = dna[keep_a]
        seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=int(k), w=1, canonical=True)(dna)
        s, e = seeds.active_bounds
        return BloomFilter.from_hashes(seeds.hashes[s:e] if e > s else Types.EMPTY_U64, fpr=fpr)

    @staticmethod
    def _encode_sample(sample: bytes | str) -> bytes:
        raw = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        return raw.strip() or b"sample"

    @staticmethod
    def _cap_short_reads(reads: Reads, max_bp: int) -> Reads:
        if max_bp <= 0 or len(reads) == 0:
            return reads
        total_bp = int(np.sum(reads.lengths, dtype=np.int64))
        if total_bp <= max_bp:
            return reads
        csum = np.cumsum(reads.lengths, dtype=np.int64)
        cut = min(len(reads), int(np.searchsorted(csum, max_bp, side="left")) + 1)
        if reads.n_pairs > 0 and cut % 2 == 1 and cut < len(reads):
            cut += 1
        return reads[:cut]

    @staticmethod
    def _cap_long_reads(reads: Reads, max_bp: int) -> Reads:
        if max_bp <= 0 or len(reads) == 0:
            return reads
        total_bp = int(np.sum(reads.lengths, dtype=np.int64))
        if total_bp <= max_bp:
            return reads
        order = np.argsort(reads.lengths)[::-1]
        csum = np.cumsum(reads.lengths[order], dtype=np.int64)
        n_keep = min(len(reads), int(np.searchsorted(csum, max_bp, side="left")) + 1)
        return reads[np.sort(order[:n_keep]).astype(np.int32)]

    @staticmethod
    def _median_read_qual(reads: Reads, max_sample: int = 2_000) -> float:
        if len(reads) == 0 or len(reads.quals) == 0:
            return 0.0
        sub = reads[: min(len(reads), max_sample)]
        if len(sub.quals) == 0:
            return 0.0
        return float(np.median(sub.quals))

    @staticmethod
    def _graph_n50(graph: Assemblies) -> int:
        if len(graph) == 0 or graph.total_nodes == 0:
            return 0
        s, e = int(graph.node_offsets[0]), int(graph.node_offsets[-1])
        lens = np.sort(graph.contig_lengths[s:e])[::-1]
        tot = int(np.sum(lens, dtype=np.int64))
        return int(lens[np.searchsorted(np.cumsum(lens, dtype=np.int64), tot // 2)]) if tot > 0 else 0

    def _run_short_cdbg(self, short_reads: Reads) -> Assemblies:
        if len(short_reads) < 2:
            return Assemblies.empty()
        med_len = int(np.median(short_reads.lengths))
        if med_len <= 11:
            return Assemblies.empty()
        eff_asm = self.assembler
        if med_len - 1 < eff_asm.k:
            eff_k = med_len - 1
            if eff_asm.canonical and eff_k % 2 == 0:
                eff_k -= 1
            if eff_k < 11:
                return Assemblies.empty()
            eff_asm = eff_asm.replace(k=eff_k, max_tip_len=2 * eff_k if eff_asm.max_tip_len > 0 else 0)
        return eff_asm(short_reads)

    @staticmethod
    def _revcomp_bytes(seq: bytes) -> bytes:
        return Seqs.from_parts([b"s"], [seq]).reverse_complement()[0].seq.tobytes()

    @staticmethod
    def _extract_bidir_adj(
        graph: Assemblies,
    ) -> tuple[
        int,
        Types.Int32Array,
        Types.Float32Array,
        list[list[tuple[int, int, int]]],
        dict[tuple[int, int, int, int], int],
    ]:
        s0, s1 = int(graph.node_offsets[0]), int(graph.node_offsets[-1])
        n_v = s1 - s0
        u_lens = graph.contig_lengths[s0:s1].astype(np.int32, copy=False)
        u_depths = graph.depths[s0:s1].astype(np.float32, copy=False)
        adj: list[list[tuple[int, int, int]]] = [[] for _ in range(2 * n_v)]
        ov_map: dict[tuple[int, int, int, int], int] = {}
        e0, e1 = int(graph.edge_indptr[s0]), int(graph.edge_indptr[s1])
        if e1 > e0:
            ip = graph.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
            tg = (graph.edge_targets[e0:e1] - np.uint32(s0)).astype(np.int32, copy=False)
            et = graph.edge_types[e0:e1]
            sr = ContigEdge.SRC_REV.extract_array(et).astype(np.int32, copy=False)
            tr = ContigEdge.TGT_REV.extract_array(et).astype(np.int32, copy=False)
            ovs = graph.edge_cigars[e0:e1].target_lengths.astype(np.int32, copy=False)
            for u in range(n_v):
                for ei in range(int(ip[u]), int(ip[u + 1])):
                    v = int(tg[ei])
                    if not (0 <= v < n_v):
                        continue
                    s_rev, t_rev, ov = int(sr[ei]), int(tr[ei]), max(0, int(ovs[ei]))
                    adj[2 * u + s_rev].append((v, t_rev, ov))
                    key = (u, s_rev, v, t_rev)
                    if key not in ov_map or ov > ov_map[key]:
                        ov_map[key] = ov
        return n_v, u_lens, u_depths, adj, ov_map

    @classmethod
    def _shortest_bidir_path(
        cls,
        adj: list[list[tuple[int, int, int]]],
        u_lens: Types.Int32Array,
        start: tuple[int, int],
        goal: tuple[int, int],
        target_gap: int,
        *,
        max_hops: int = 12,
        max_bp: int = 25_000,
    ) -> list[tuple[int, int, int]] | None:
        tol = max(1_500, int(0.35 * max(abs(target_gap), 1)))
        hi_bp = min(max_bp, max(0, target_gap) + tol)
        pq: list[tuple[int, int, int, int, list[tuple[int, int, int]]]] = []
        for nxt, nxt_rev, ov in adj[2 * start[0] + start[1]]:
            if (nxt, nxt_rev) == goal:
                if abs(-ov - target_gap) <= tol:
                    return [(nxt, nxt_rev, ov)]
                continue
            step_len = int(u_lens[nxt]) - ov
            if step_len <= hi_bp:
                heapq.heappush(pq, (abs(step_len - target_gap), 1, step_len, 2 * nxt + nxt_rev, [(nxt, nxt_rev, ov)]))
        best_seen: dict[int, int] = {}
        while pq:
            _, hops, cur_len, state, path = heapq.heappop(pq)
            if hops >= max_hops:
                continue
            prev_best = best_seen.get(state)
            if prev_best is not None and prev_best <= cur_len:
                continue
            best_seen[state] = cur_len
            for nxt, nxt_rev, ov in adj[state]:
                if (nxt, nxt_rev) == goal:
                    inter_bp = cur_len - ov
                    if abs(inter_bp - target_gap) <= tol:
                        return [*path, (nxt, nxt_rev, ov)]
                    continue
                new_len = cur_len + int(u_lens[nxt]) - ov
                if new_len <= hi_bp:
                    heapq.heappush(
                        pq,
                        (abs(new_len - target_gap), hops + 1, new_len, 2 * nxt + nxt_rev, [*path, (nxt, nxt_rev, ov)]),
                    )
        return None

    def _score_unitigs(
        self,
        graph: Assemblies,
        db: PanPlasmids | None,
    ) -> tuple[Types.Float64Array, Types.Float64Array, Types.Int32Array, list[set[int]]]:
        n_v = graph.total_nodes
        bb_bp = np.zeros(n_v, dtype=np.float64)
        hom_bp = np.zeros(n_v, dtype=np.float64)
        bb_genes = np.zeros(n_v, dtype=np.int32)
        unitig_db_prots: list[set[int]] = [set() for _ in range(n_v)]
        if n_v == 0 or db is None or db.num_proteins == 0:
            return bb_bp, hom_bp, bb_genes, unitig_db_prots

        act_contigs = graph.active_contigs
        genes = self.gene_finder(act_contigs, circular=graph.is_circular_nodes)
        if len(genes) == 0:
            return bb_bp, hom_bp, bb_genes, unitig_db_prots

        prots = genes.translate()
        u_db = db.num_proteins
        ok_db = self.corroborated_db_proteins(db, min_db_plasmids=int(self.min_db_plasmids))
        raw_cons = (
            db.protein_conservation.astype(np.float64)
            if len(db.protein_conservation) == u_db
            else np.ones(u_db, dtype=np.float64)
        )
        db_cons = np.where(ok_db, raw_cons, 0.0)
        merged_prots, ap_ids, _ = prots.deduplicate(base=db.proteins)
        u_total = len(merged_prots)
        u_novel = u_total - u_db

        best_sim = np.zeros(u_total, dtype=np.float64)
        best_bb = np.zeros(u_total, dtype=np.float64)
        best_db_p = np.full(u_total, -1, dtype=np.int32)
        best_sim[:u_db] = np.where(ok_db, 1.0, 0.0)
        best_bb[:u_db] = db_cons
        best_db_p[:u_db] = np.where(ok_db, np.arange(u_db, dtype=np.int32), -1)

        if u_novel > 0:
            h_nov, _, _, _ = Compactor.build_homology_matrix(
                merged_prots[u_db:],
                db.proteins,
                min_aa_identity=self.min_aa_identity,
                min_aa_coverage=self.min_aa_coverage,
                max_homologs=32,
                include_diagonal=False,
            )
            if h_nov.nnz > 0:
                indptr, indices, vals = h_nov.indptr, h_nov.indices, h_nov.values
                for r in range(u_novel):
                    rs, re = int(indptr[r]), int(indptr[r + 1])
                    if re <= rs:
                        continue
                    row_idx = indices[rs:re]
                    valid_m = ok_db[row_idx]
                    if not bool(np.any(valid_m)):
                        continue
                    row_idx = row_idx[valid_m]
                    row_v = vals[rs:re][valid_m]
                    row_bb = row_v * db_cons[row_idx]
                    k_sim = int(np.argmax(row_v))
                    k_bb = int(np.argmax(row_bb))
                    best_sim[u_db + r] = float(row_v[k_sim])
                    best_bb[u_db + r] = float(row_bb[k_bb])
                    best_db_p[u_db + r] = int(row_idx[k_bb])

        c_idx = genes.contig_indices.astype(np.int32, copy=False)
        g_bp = genes.intervals.lengths.astype(np.float64, copy=False)
        g_sim = best_sim[ap_ids]
        g_bb = best_bb[ap_ids]
        g_pid = best_db_p[ap_ids]

        np.add.at(hom_bp, c_idx, g_bp * g_sim)
        np.add.at(bb_bp, c_idx, g_bp * g_bb)
        is_bb_gene = (g_sim >= 0.50) & (g_bb >= float(self.min_backbone_conservation))
        if bool(np.any(is_bb_gene)):
            np.add.at(bb_genes, c_idx[is_bb_gene], 1)
        for u_i, pid_i, sim_i in zip(c_idx.tolist(), g_pid.tolist(), g_sim.tolist(), strict=True):
            if pid_i >= 0 and sim_i >= 0.50:
                unitig_db_prots[u_i].add(pid_i)
        return bb_bp, hom_bp, bb_genes, unitig_db_prots

    @staticmethod
    def _estimate_chr_depth(
        u_lens: Types.Int32Array,
        u_depths: Types.Float32Array,
        bb_dens: Types.Float64Array,
        max_plasmid_bp: int,
    ) -> float:
        large_chr = (u_lens > max_plasmid_bp) & (bb_dens < 0.15) & (u_depths > 0.0)
        if bool(np.any(large_chr)):
            sel_l = u_lens[large_chr].astype(np.float64)
            sel_d = u_depths[large_chr].astype(np.float64)
        else:
            low_bb = (bb_dens < 0.10) & (u_depths > 0.0)
            if not bool(np.any(low_bb)) or int(np.sum(u_lens[low_bb], dtype=np.int64)) < int(max_plasmid_bp):
                return 0.0
            sel_l = u_lens[low_bb].astype(np.float64)
            sel_d = u_depths[low_bb].astype(np.float64)
        ord_d = np.argsort(sel_d)
        cs = np.cumsum(sel_l[ord_d])
        return float(sel_d[ord_d[int(np.searchsorted(cs, 0.5 * cs[-1]))]])

    def _bridge_with_long_reads(
        self,
        c_graph: Assemblies,
        long_reads: Reads,
        short_reads: Reads,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Assemblies:
        t0 = time.perf_counter()
        if len(c_graph) == 0 or c_graph.total_nodes == 0 or len(long_reads) == 0:
            return c_graph

        n_v, u_lens, u_depths, adj, ov_map = self._extract_bidir_adj(c_graph)
        act_ctgs = c_graph.active_contigs
        d_med = (
            float(np.median(u_depths[u_lens >= 5_000]))
            if bool(np.any(u_lens >= 5_000))
            else (float(np.median(u_depths[u_depths > 0])) if bool(np.any(u_depths > 0)) else 1.0)
        )
        is_br = np.array([len(adj[2 * u]) > 1 or len(adj[2 * u + 1]) > 1 for u in range(n_v)], dtype=np.bool_)
        is_anchor = (u_lens >= self._BRIDGE_MIN_ANCHOR_BP) & ~(
            (u_lens <= self._MAX_REPEAT_BRIDGE_BP) & (is_br | (u_depths >= 1.6 * max(d_med, 1.0)))
        )
        if not bool(np.any(is_anchor)):
            is_anchor = u_lens >= 500
        if not bool(np.any(is_anchor)):
            return c_graph

        idx = MapIndexer(seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=11, w=5, canonical=True))(
            act_ctgs
        )
        mappings = ReadMapper(aligner=None, split_reads=True, max_secondary=0)(long_reads, idx)
        if len(mappings) == 0:
            return c_graph

        q_idx = mappings.query_indices.astype(np.int32, copy=False)
        t_idx = mappings.target_indices.astype(np.int32, copy=False)
        q_s = mappings.query_intervals.starts.astype(np.int32, copy=False)
        q_e = mappings.query_intervals.ends.astype(np.int32, copy=False)
        t_s = mappings.target_intervals.starts.astype(np.int32, copy=False)
        t_e = mappings.target_intervals.ends.astype(np.int32, copy=False)
        q_st = mappings.query_intervals.strands.astype(np.int8, copy=False)

        keep_m = is_anchor[t_idx] & ((q_e - q_s) >= self._BRIDGE_MIN_ALIGN_BP)
        if not bool(np.any(keep_m)):
            return c_graph
        sel = np.flatnonzero(keep_m)
        order = sel[np.lexsort((q_s[sel], q_idx[sel]))]

        trans_gaps: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
        trans_spans: dict[tuple[int, int, int, int], list[tuple[int, int, int]]] = defaultdict(list)
        m_len = len(order)
        pos = 0
        while pos < m_len:
            cur_q = int(q_idx[order[pos]])
            end_p = pos + 1
            while end_p < m_len and int(q_idx[order[end_p]]) == cur_q:
                end_p += 1
            if end_p - pos >= 2:
                for a_i in range(pos, end_p - 1):
                    ia, ib = int(order[a_i]), int(order[a_i + 1])
                    u, v = int(t_idx[ia]), int(t_idx[ib])
                    ur = 1 if int(q_st[ia]) < 0 else 0
                    vr = 1 if int(q_st[ib]) < 0 else 0
                    if u == v and ur == vr and int(t_s[ib]) > int(t_s[ia]):
                        continue
                    q_gap = int(q_s[ib]) - int(q_e[ia])
                    if q_gap < -1_000 or q_gap > self._BRIDGE_MAX_GAP_BP:
                        continue
                    u_tail = int(t_s[ia]) if ur else (int(u_lens[u]) - int(t_e[ia]))
                    v_head = (int(u_lens[v]) - int(t_e[ib])) if vr else int(t_s[ib])
                    if u_tail > self._BRIDGE_MAX_TIP_BP or v_head > self._BRIDGE_MAX_TIP_BP:
                        continue
                    est_gap = q_gap - u_tail - v_head
                    if est_gap < -1_500 or est_gap > self._BRIDGE_MAX_GAP_BP:
                        continue
                    trans_gaps[(u, ur, v, vr)].append(est_gap)
                    trans_gaps[(v, 1 - vr, u, 1 - ur)].append(est_gap)
                    if q_gap > 0:
                        trans_spans[(u, ur, v, vr)].append((cur_q, int(q_e[ia]) + u_tail, int(q_s[ib]) - v_head))
            pos = end_p

        out_votes: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        in_votes: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for (u, ur, v, vr), gaps in trans_gaps.items():
            cnt = len(gaps)
            if cnt >= 2:
                out_votes[(u, ur)].append((cnt, v, vr))
                in_votes[(v, vr)].append((cnt, u, ur))

        chosen_next: dict[tuple[int, int], tuple[int, int, list[tuple[int, int, int]] | None, int]] = {}
        for src, cands in out_votes.items():
            cands.sort(reverse=True)
            best_cnt, v, vr = cands[0]
            tot_out = sum(c for c, _, _ in cands)
            in_cands = sorted(in_votes[(v, vr)], reverse=True)
            tot_in = sum(c for c, _, _ in in_cands)
            if in_cands[0][1:] != src:
                continue
            if best_cnt / max(tot_out, 1) < 0.60 or best_cnt / max(tot_in, 1) < 0.60:
                continue
            med_gap = int(np.median(trans_gaps[(src[0], src[1], v, vr)]))
            path = self._shortest_bidir_path(adj, u_lens, src, (v, vr), med_gap)
            if path is not None or best_cnt >= 3:
                chosen_next[src] = (v, vr, path, med_gap)

        if not chosen_next:
            StageEvent.emit(on_stage, "bridge", t0, {"n_bridges": 0, "n_unitigs": n_v})
            return c_graph

        # Stitch maximal bridged paths and circular rings; preserve untouched unitigs as-is.
        in_chosen = {(v, vr): src for src, (v, vr, _, _) in chosen_next.items()}
        used_anchors: set[int] = set()
        used_interior: set[int] = set()
        ctg_bytes = [act_ctgs[i].seq.tobytes() for i in range(n_v)]

        def _oriented_seq(uid: int, rev: int) -> bytes:
            return self._revcomp_bytes(ctg_bytes[uid]) if rev else ctg_bytes[uid]

        def _append_step(
            buf: bytearray,
            src: tuple[int, int],
            nxt: tuple[int, int],
            path: list[tuple[int, int, int]] | None,
            gap: int,
        ) -> None:
            if path is not None:
                for step_u, step_r, ov in path[:-1]:
                    used_interior.add(step_u)
                    s_b = _oriented_seq(step_u, step_r)
                    buf.extend(s_b[ov:] if ov < len(s_b) else b"")
                last_u, last_r, last_ov = path[-1]
                if (last_u, last_r) != src:
                    s_b = _oriented_seq(last_u, last_r)
                    buf.extend(s_b[last_ov:] if last_ov < len(s_b) else b"")
                elif last_ov > 0 and len(buf) > last_ov:
                    del buf[-last_ov:]
                return
            spans = trans_spans.get((src[0], src[1], nxt[0], nxt[1]), [])
            if gap > 0 and spans:
                q_i, s_pos, e_pos = spans[len(spans) // 2]
                r_seq = long_reads[q_i].seq.tobytes()
                s_cl = max(0, min(s_pos, len(r_seq)))
                e_cl = max(s_cl, min(e_pos, len(r_seq)))
                fill = r_seq[s_cl:e_cl]
                if fill:
                    buf.extend(fill)
            if nxt != src:
                s_b = _oriented_seq(nxt[0], nxt[1])
                trim_ov = max(0, -gap) if gap < 0 else 0
                buf.extend(s_b[trim_ov:] if trim_ov < len(s_b) else b"")
            elif gap < 0 and len(buf) > -gap:
                del buf[gap:]

        stitched_seqs: list[bytes] = []
        stitched_depths: list[float] = []
        stitched_circ: list[bool] = []
        stitched_ids: list[bytes] = []
        n_bridges = 0

        # Stitch linear chains first (no incoming chosen bridge), then remaining pure cycles.
        starts = [s for s in chosen_next if s not in in_chosen]
        for start in [*starts, *list(chosen_next.keys())]:
            if start[0] in used_anchors:
                continue
            buf = bytearray(_oriented_seq(start[0], start[1]))
            chain_nodes = [start[0]]
            used_anchors.add(start[0])
            cur = start
            is_cyc = False
            while cur in chosen_next:
                v, vr, path, gap = chosen_next[cur]
                if (v, vr) == start:
                    _append_step(buf, cur, (v, vr), path, gap)
                    is_cyc = True
                    n_bridges += 1
                    break
                if v in used_anchors:
                    break
                _append_step(buf, cur, (v, vr), path, gap)
                used_anchors.add(v)
                chain_nodes.append(v)
                n_bridges += 1
                cur = (v, vr)
            seq_b = bytes(buf)
            if seq_b:
                stitched_ids.append(f"b{len(stitched_seqs)}".encode("ascii"))
                stitched_seqs.append(seq_b)
                w_l = u_lens[chain_nodes].astype(np.float64)
                stitched_depths.append(float(np.sum(u_depths[chain_nodes] * w_l) / max(np.sum(w_l), 1.0)))
                stitched_circ.append(is_cyc)

        if not stitched_seqs:
            StageEvent.emit(on_stage, "bridge", t0, {"n_bridges": 0, "n_unitigs": n_v})
            return c_graph

        # Polish any gap-filled stitched contigs if short reads are present and unbridged fill occurred
        s_batch = Seqs.from_parts(stitched_ids, stitched_seqs)
        if self.polisher_rounds > 0 and len(short_reads) > 0:
            if any(path is None for _, _, path, _ in chosen_next.values()):
                s_batch = Polisher(rounds=1)(short_reads, s_batch)

        consumed = used_anchors | used_interior
        rem_nodes = [i for i in range(n_v) if i not in consumed]
        n_st = len(s_batch)
        rem_map = {old: n_st + idx_r for idx_r, old in enumerate(rem_nodes)}
        all_ids = list(s_batch.ids.tolist()) + [act_ctgs.ids[i] for i in rem_nodes]
        all_seqs = [s_batch[i].seq.tobytes() for i in range(n_st)] + [ctg_bytes[i] for i in rem_nodes]
        all_depths = np.array(stitched_depths + [float(u_depths[i]) for i in rem_nodes], dtype=np.float32)

        srcs: list[int] = []
        tgts: list[int] = []
        srs: list[int] = []
        trs: list[int] = []
        ovs_out: list[int] = []
        for idx_s, is_c in enumerate(stitched_circ):
            if is_c:
                srcs.append(idx_s)
                tgts.append(idx_s)
                srs.append(0)
                trs.append(0)
                ovs_out.append(0)
        for (u, sr_i, v, tr_i), ov in ov_map.items():
            if u in rem_map and v in rem_map:
                srcs.append(rem_map[u])
                tgts.append(rem_map[v])
                srs.append(sr_i)
                trs.append(tr_i)
                ovs_out.append(ov)

        out = Assemblies.from_parts(
            Seqs.from_parts(all_ids, all_seqs),
            depths=all_depths,
            sources=np.array(srcs, dtype=np.int32) if srcs else None,
            targets=np.array(tgts, dtype=np.int32) if tgts else None,
            src_revs=np.array(srs, dtype=np.uint8) if srcs else None,
            tgt_revs=np.array(trs, dtype=np.uint8) if srcs else None,
            cigars=Cigars.from_exact_matches(np.array(ovs_out, dtype=np.int32)) if srcs else None,
            expand_twins=True,
        )
        StageEvent.emit(
            on_stage,
            "bridge",
            t0,
            {
                "n_bridges": n_bridges,
                "n_stitched": n_st,
                "n_circular": sum(stitched_circ),
                "n_unitigs": out.total_nodes,
            },
        )
        return out

    @staticmethod
    def _connected_components(adj_sets: list[set[int]], skip: Types.BoolArray | None = None) -> list[Types.Int32Array]:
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

    def extract_plasmids(
        self,
        raw_graph: Assemblies,
        *,
        db: PanPlasmids | None = None,
        sample: bytes | str = b"sample",
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Assemblies:
        r"""Detach chromosomal branches and extract named plasmid subgraphs with resolved walk `paths`."""
        t0 = time.perf_counter()
        if self.db_only and db is None:
            raise ValueError("`db_only=True` requires a Stage-2 PanPlasmids database (`-d / --db`).")
        if self.reference_guided and db is None:
            raise ValueError("`reference_guided=True` requires a Stage-2 PanPlasmids database (`-d / --db`).")
        if len(raw_graph) == 0 or raw_graph.total_nodes == 0:
            return Assemblies.empty()

        sample_b = self._encode_sample(sample)
        n_v, u_lens, u_depths, adj, _ = self._extract_bidir_adj(raw_graph)
        bb_bp, hom_bp, bb_genes, unitig_db_prots = self._score_unitigs(raw_graph, db)
        bb_dens = bb_bp / np.maximum(u_lens.astype(np.float64), 1.0)
        d_chr = self._estimate_chr_depth(u_lens, u_depths, bb_dens, int(self.max_plasmid_bp))

        # Build undirected adjacency & detect mobile/repeat bridges and chromosomal arms.
        undir: list[set[int]] = [set() for _ in range(n_v)]
        for u in range(n_v):
            for v, _, _ in adj[2 * u]:
                undir[u].add(v)
                undir[v].add(u)
            for v, _, _ in adj[2 * u + 1]:
                undir[u].add(v)
                undir[v].add(u)

        is_chr_anchor = (u_lens > int(self.max_plasmid_bp)) & (bb_dens < 0.15)
        is_branch = (ContigNode.IS_BRANCH.extract_array(raw_graph.node_types) != np.uint32(0)) | np.array(
            [len(adj[2 * u]) > 1 or len(adj[2 * u + 1]) > 1 for u in range(n_v)], dtype=np.bool_
        )
        is_mobile_bridge = (
            (u_lens <= self._MAX_REPEAT_BRIDGE_BP)
            & is_branch
            & (
                (bb_dens < 0.15)
                | ((hom_bp > 0.0) & (bb_bp < 0.45 * hom_bp))
                | ((d_chr > 0.0) & (u_depths >= np.float32(1.5 * d_chr)))
            )
        )

        raw_comp_bp = np.zeros(n_v, dtype=np.int64)
        raw_comp_bb = np.zeros(n_v, dtype=np.int32)
        for rc_arr in self._connected_components(undir):
            raw_comp_bp[rc_arr] = int(np.sum(u_lens[rc_arr], dtype=np.int64))
            raw_comp_bb[rc_arr] = int(np.sum(bb_genes[rc_arr], dtype=np.int32))

        is_chr_arm = is_chr_anchor.copy()
        for comp_arr in self._connected_components(undir, skip=is_mobile_bridge):
            c_bp = int(np.sum(u_lens[comp_arr], dtype=np.int64))
            c_bb = float(np.sum(bb_bp[comp_arr])) / max(float(c_bp), 1.0)
            c_bb_g = int(np.sum(bb_genes[comp_arr]))
            oversized_mixed = (
                int(raw_comp_bp[comp_arr[0]]) > int(self.max_plasmid_bp) and int(raw_comp_bb[comp_arr[0]]) > 0
            )
            if (
                bool(np.any(is_chr_anchor[comp_arr]))
                or (c_bp > int(self.max_plasmid_bp) and c_bb < 0.10)
                or (oversized_mixed and c_bb_g == 0 and c_bb < 0.05)
            ):
                is_chr_arm[comp_arr] = True

        # Prune edges touching chromosomal arms so shared IS26/Tn3 bridges detach cleanly from chromosomes.
        s0, s1 = int(raw_graph.node_offsets[0]), int(raw_graph.node_offsets[-1])
        e0, e1 = int(raw_graph.edge_indptr[s0]), int(raw_graph.edge_indptr[s1])
        if e1 > e0:
            ip = raw_graph.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
            e_src = np.repeat(np.arange(n_v, dtype=np.int32), np.diff(ip).astype(np.intp))
            e_tgt = (raw_graph.edge_targets[e0:e1] - np.uint32(s0)).astype(np.int32, copy=False)
            keep_e = (~is_chr_arm[e_src]) & (~is_chr_arm[e_tgt])
            pruned = raw_graph.filter_edges(keep_e) if not bool(np.all(keep_e)) else raw_graph
        else:
            pruned = raw_graph

        # Build connected components over non-chromosomal vertices.
        p_undir: list[set[int]] = [set() for _ in range(n_v)]
        p_in = np.zeros(n_v, dtype=np.int32)
        p_out = np.zeros(n_v, dtype=np.int32)
        pe0, pe1 = int(pruned.edge_indptr[s0]), int(pruned.edge_indptr[s1])
        if pe1 > pe0:
            pip = pruned.edge_indptr[s0 : s1 + 1] - np.uint32(pe0)
            ptg = (pruned.edge_targets[pe0:pe1] - np.uint32(s0)).astype(np.int32, copy=False)
            pet = pruned.edge_types[pe0:pe1]
            psr = ContigEdge.SRC_REV.extract_array(pet).astype(np.int32, copy=False)
            for u in range(n_v):
                for ei in range(int(pip[u]), int(pip[u + 1])):
                    v = int(ptg[ei])
                    p_undir[u].add(v)
                    p_undir[v].add(u)
                    if int(psr[ei]) == 0:
                        p_out[u] += 1
                    else:
                        p_in[u] += 1

        # Precompute Stage-2 plasmid protein-count denominators when db is available.
        db_prot_to_pls: dict[int, list[int]] = defaultdict(list)
        db_pl_n_prots = np.zeros(0, dtype=np.int32)
        if db is not None and len(db) > 0 and db.total_nodes > 0:
            m_db = len(db)
            db_pl_n_prots = np.zeros(m_db, dtype=np.int32)
            base_d = int(db.node_offsets[0])
            for pi in range(m_db):
                ds, de = int(db.node_offsets[pi]) - base_d, int(db.node_offsets[pi + 1]) - base_d
                uniq_p = np.unique(db.active_protein_ids[ds:de]).tolist()
                db_pl_n_prots[pi] = len(uniq_p)
                for pid in uniq_p:
                    db_prot_to_pls[int(pid)].append(pi)

        circ_nodes = pruned.is_circular_nodes
        tip_nodes = ContigNode.IS_TIP.extract_array(pruned.node_types) != np.uint32(0)
        candidates: list[tuple[int, Types.Int32Array]] = []

        for c_arr in self._connected_components(p_undir, skip=is_chr_arm):
            comp = c_arr.tolist()
            # Drop isolated mobile bridges detached from chromosomal arms with no plasmid anchor
            if len(c_arr) == 1 and bool(is_mobile_bridge[c_arr[0]]) and int(bb_genes[c_arr[0]]) == 0:
                continue
            c_len = int(np.sum(u_lens[c_arr], dtype=np.int64))
            if c_len < int(self.min_plasmid_bp) or c_len > int(self.max_plasmid_bp):
                continue

            is_closed_circ = (len(c_arr) == 1 and bool(circ_nodes[c_arr[0]])) or (
                len(c_arr) > 1
                and not bool(np.any(tip_nodes[c_arr]))
                and bool(np.all((p_in[c_arr] > 0) & (p_out[c_arr] > 0)))
            )

            if not is_closed_circ and c_len <= 3_000 and d_chr > 0.0 and float(np.mean(u_depths[c_arr])) >= 2.0 * d_chr:
                continue

            is_db_pl = False
            if db is not None:
                c_bb_genes = int(np.sum(bb_genes[c_arr]))
                c_bb_dens = float(np.sum(bb_bp[c_arr])) / max(float(c_len), 1.0)
                best_cov = 0.0
                if db_prot_to_pls:
                    matched_prots: set[int] = set()
                    for u_i in comp:
                        matched_prots.update(unitig_db_prots[u_i])
                    if matched_prots:
                        pl_hits: dict[int, int] = defaultdict(int)
                        for pid in matched_prots:
                            for pi in db_prot_to_pls.get(pid, ()):
                                pl_hits[pi] += 1
                        best_cov = max(
                            (cnt / max(int(db_pl_n_prots[pi]), 1) for pi, cnt in pl_hits.items()),
                            default=0.0,
                        )
                is_db_pl = (c_bb_genes >= int(self.min_plasmid_genes)) and (
                    c_bb_dens >= 0.12 or (best_cov >= float(self.min_plasmid_coverage) and c_bb_dens >= 0.05)
                )

            if is_db_pl or (not self.db_only and is_closed_circ):
                candidates.append((c_len, c_arr))

        if not candidates:
            StageEvent.emit(on_stage, "extract", t0, {"n_plasmids": 0, "n_unitigs": 0})
            return Assemblies.empty()

        candidates.sort(key=lambda item: item[0], reverse=True)
        subsets = [c_arr for _, c_arr in candidates]
        names = [b"%b_p%d" % (sample_b, i + 1) for i in range(len(subsets))]
        out = pruned.subgraphs(subsets, names=names)

        # Rename unitigs deterministically per plasmid and attach sample ColorSets + walks.
        u_ids: list[bytes] = []
        base_o = int(out.node_offsets[0])
        for i in range(len(out)):
            cnt_i = int(out.node_offsets[i + 1]) - int(out.node_offsets[i])
            p_nm = names[i]
            u_ids.extend(b"%b_u%d" % (p_nm, j) for j in range(cnt_i))
        renamed = Seqs(
            ids=np.array(u_ids, dtype="S"),
            seqs=out.contigs.seqs,
            offsets=out.contigs.offsets,
            lengths=out.contigs.lengths,
        )
        n_tot_u = int(out.node_offsets[-1]) - base_o
        csets = ColorSets(
            colors=np.array([0], dtype=np.int32),
            offsets=np.array([0], dtype=np.int32),
            lengths=np.array([1], dtype=np.int32),
            meta=np.array([1], dtype=np.int32),
            names=np.array([sample_b], dtype=f"|S{max(len(sample_b), 1)}"),
        )
        walker = PostmanWalker() if self.reference_guided else SafeWalker()
        out = out.replace(
            contigs=renamed,
            color_ids=np.zeros(n_tot_u, dtype=np.uint32),
            color_sets=csets,
        ).with_walks(walker, node_cover=True)
        StageEvent.emit(
            on_stage,
            "extract",
            t0,
            {"n_plasmids": len(out), "n_unitigs": out.total_nodes, "n_walks": len(out.paths)},
        )
        return out

    def _polish_plasmids(
        self,
        plasmids: Assemblies,
        short_reads: Reads,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Assemblies:
        if self.polisher_rounds <= 0 or len(short_reads) == 0 or len(plasmids) == 0 or plasmids.total_nodes == 0:
            return plasmids
        t0 = time.perf_counter()
        polished_ctgs = Polisher(rounds=int(self.polisher_rounds))(short_reads, plasmids.active_contigs)
        walker = PostmanWalker() if self.reference_guided else SafeWalker()
        out = plasmids.replace(
            contigs=polished_ctgs,
            contig_lengths=polished_ctgs.lengths.astype(np.int32, copy=False),
        ).with_walks(walker, node_cover=True)
        StageEvent.emit(on_stage, "polish", t0, {"n_unitigs": out.total_nodes, "rounds": int(self.polisher_rounds)})
        return out

    @staticmethod
    def _kmer_containment(query: Seqs[Any], ref_hashes: set[int], k: int = 21) -> float:
        if len(query) == 0 or not ref_hashes:
            return 0.0
        q_seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k, w=1, canonical=True)(query)
        s, e = q_seeds.active_bounds
        if e <= s:
            return 0.0
        qh = np.unique(q_seeds.hashes[s:e])
        if len(qh) == 0:
            return 0.0
        hits = sum(1 for h in qh.tolist() if int(h) in ref_hashes)
        return hits / len(qh)

    def _rescue_unmapped_short(
        self,
        full_long_graph: Assemblies,
        existing_plasmids: Assemblies,
        short_reads: Reads,
        *,
        db: PanPlasmids | None,
        sample_b: bytes,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Assemblies:
        if not self.rescue_unmapped_short or len(short_reads) < 2 or full_long_graph.total_nodes == 0:
            return existing_plasmids
        t0 = time.perf_counter()
        idx = MapIndexer(seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=17, w=5, canonical=True))(
            full_long_graph.active_contigs
        )
        mappings = ReadMapper(aligner=None, max_secondary=0, split_reads=False)(short_reads, idx)
        mapped = np.zeros(len(short_reads), dtype=np.bool_)
        if len(mappings) > 0:
            prim = mappings.is_primary
            if bool(np.any(prim)):
                mapped[mappings.query_indices[prim].astype(np.int32, copy=False)] = True
        if short_reads.n_pairs > 0:
            pair_starts = np.flatnonzero(ReadInfo.intact_pair_starts(short_reads.infos))
            if len(pair_starts) > 0:
                either = mapped[pair_starts] | mapped[pair_starts + 1]
                mapped[pair_starts] = either
                mapped[pair_starts + 1] = either
        unmapped = short_reads[~mapped]
        if len(unmapped) < 2:
            StageEvent.emit(on_stage, "rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": 0})
            return existing_plasmids

        short_raw = self._run_short_cdbg(self._cap_short_reads(unmapped, int(self.max_short_bp)))
        rescued = self.extract_plasmids(short_raw, db=db, sample=sample_b)
        if len(rescued) == 0:
            StageEvent.emit(on_stage, "rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": 0})
            return existing_plasmids

        ref_hashes: set[int] = set()
        if len(existing_plasmids) > 0 and existing_plasmids.total_nodes > 0:
            r_seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=21, w=1, canonical=True)(
                existing_plasmids.active_contigs
            )
            rs, re = r_seeds.active_bounds
            if re > rs:
                ref_hashes = {int(h) for h in r_seeds.hashes[rs:re].tolist()}

        keep_r = [
            i
            for i in range(len(rescued))
            if self._kmer_containment(rescued[i].contigs, ref_hashes) < self._RESCUE_DUP_CONTAINMENT
        ]
        if not keep_r:
            StageEvent.emit(on_stage, "rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": 0})
            return existing_plasmids

        rescued_kept = rescued[np.array(keep_r, dtype=np.int32)]
        start_num = len(existing_plasmids) + 1
        new_names = [b"%b_p%d" % (sample_b, start_num + j) for j in range(len(rescued_kept))]
        rescued_kept = rescued_kept.replace(names=np.array(new_names, dtype="S"))
        StageEvent.emit(
            on_stage,
            "rescue",
            t0,
            {"unmapped_reads": len(unmapped), "n_rescued": len(rescued_kept)},
        )
        return rescued_kept if len(existing_plasmids) == 0 else Assemblies.concat([existing_plasmids, rescued_kept])

    def __call__(
        self,
        reads: Reads,
        /,
        *,
        db: PanPlasmids | None = None,
        base_graph: Assemblies | None = None,
        sample: bytes | str = b"sample",
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Assemblies:
        r"""Assemble plasmids from `reads` and/or a pre-built `base_graph` into [`Assemblies`][baclib.seq.assembly.Assemblies]."""
        sample_b = self._encode_sample(sample)
        long_mask = reads.is_long_mask if len(reads) > 0 else Types.EMPTY_BOOL
        has_long = bool(long_mask.any()) if len(reads) > 0 else False
        has_short = bool((~long_mask).any()) if len(reads) > 0 else False
        short_reads = reads[~long_mask] if (has_short and has_long) else (reads if has_short else Reads.empty())
        long_reads = reads[long_mask] if (has_short and has_long) else (reads if has_long else Reads.empty())

        # 1) Pre-built .gfa / Assemblies input (standalone or hybrid with short reads)
        if base_graph is not None:
            plasmids = self.extract_plasmids(base_graph, db=db, sample=sample_b, on_stage=on_stage)
            if len(short_reads) > 0:
                plasmids = self._polish_plasmids(plasmids, short_reads, on_stage=on_stage)
                plasmids = self._rescue_unmapped_short(
                    base_graph, plasmids, short_reads, db=db, sample_b=sample_b, on_stage=on_stage
                )
            return plasmids

        if len(reads) == 0:
            return Assemblies.empty()

        # 2) Explicit or pure single-technology dispatch
        if self.mode == "short" or (self.mode == "auto" and has_short and not has_long):
            t0 = time.perf_counter()
            capped_s = short_reads if self.bait else self._cap_short_reads(short_reads, int(self.max_short_bp))
            raw = self._run_short_cdbg(capped_s)
            StageEvent.emit(on_stage, "cdbg", t0, {"reads": len(capped_s), "unitigs": raw.total_nodes})
            return self.extract_plasmids(raw, db=db, sample=sample_b, on_stage=on_stage)

        if self.mode == "long" or (self.mode == "auto" and has_long and not has_short):
            t0 = time.perf_counter()
            src_l = long_reads if len(long_reads) > 0 else reads
            capped_l = src_l if self.bait else self._cap_long_reads(src_l, int(self.max_long_bp))
            raw = self.mdbg(capped_l)
            StageEvent.emit(on_stage, "mdbg", t0, {"reads": len(capped_l), "unitigs": raw.total_nodes})
            return self.extract_plasmids(raw, db=db, sample=sample_b, on_stage=on_stage)

        # 3) Hybrid dispatch (both short_reads and long_reads present)
        capped_s = short_reads if self.bait else self._cap_short_reads(short_reads, int(self.max_short_bp))
        capped_l = long_reads if self.bait else self._cap_long_reads(long_reads, int(self.max_long_bp))
        use_long_first = self.hybrid_mode == "long_first"
        if self.hybrid_mode == "auto":
            use_long_first = self._median_read_qual(capped_l) >= self._LONG_Q_THRESHOLD

        if use_long_first:
            t0 = time.perf_counter()
            long_raw = self.mdbg(capped_l)
            StageEvent.emit(on_stage, "mdbg", t0, {"reads": len(capped_l), "unitigs": long_raw.total_nodes})
            if self.hybrid_mode == "long_first" or self._graph_n50(long_raw) >= 10_000:
                plasmids = self.extract_plasmids(long_raw, db=db, sample=sample_b, on_stage=on_stage)
                plasmids = self._polish_plasmids(plasmids, capped_s, on_stage=on_stage)
                return self._rescue_unmapped_short(
                    long_raw, plasmids, capped_s, db=db, sample_b=sample_b, on_stage=on_stage
                )

        t0 = time.perf_counter()
        short_raw = self._run_short_cdbg(capped_s)
        StageEvent.emit(on_stage, "cdbg", t0, {"reads": len(capped_s), "unitigs": short_raw.total_nodes})
        bridged = self._bridge_with_long_reads(short_raw, capped_l, capped_s, on_stage=on_stage)
        return self.extract_plasmids(bridged, db=db, sample=sample_b, on_stage=on_stage)
