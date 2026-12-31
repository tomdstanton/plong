r"""Pan-gene-graph-guided plasmid assembly ([`PlasmidAssembler`][plong.assemble.PlasmidAssembler]).

Assembles plasmids from single-sample short reads, long reads, hybrid reads, or pre-built
[GFA](https://gfa-spec.github.io/GFA-spec/) / [`Assemblies`][baclib.seq.assembly.Assemblies] graphs
using a precomputed [`PanPriors`][plong.prior.PanPriors] orthologous-family neighborhood prior (or
a [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database compiled on demand via
[`PriorBuilder`][plong.prior.PriorBuilder]).

Inspired by biosyntheticSPAdes and generalized to the full plasmid pangenome graph, every oriented
transition $(u, s_u) \to (v, s_v)$ maps onto an undirected edge between physical contig ends
$x = 2u + (1 - s_u)$ and $y = 2v + s_v$ ($0 = 5'$ head, $1 = 3'$ tail), scored in parallel Rust by
fusing multi-hop pan-synteny log-odds, pan-community co-membership, cDBG repeat corridors, paired-end
and split long-read pole links, and depth/GC continuity:

$$\mathcal{L}(x \leftrightarrow y) = \mathcal{L}_{\text{syn}}(x, y, \hat{g}) + \mathcal{L}_{\text{comm}}(u, v) + \mathcal{L}_{\text{path}}(\pi_{x,y}) + \mathcal{L}_{\text{reads}}(x, y) + \mathcal{L}_{\text{cov,gc}}(u, v)$$

Confident sequence-backed matches passing a chimera-safe tie-margin gate $\Delta\mathcal{L}$ (via
exact cDBG repeat corridors, long-read gap spans, or local dovetail / $k=19$ tip micro-assembly) are
contracted in parallel Rust (`pl_assemble_contract_walks`); unclosed syntenic coverage dropouts stay
grouped and oriented inside the same plasmid `Assembly` via `0M` scaffold `ContigEdge` links and
[`SafeWalker`][baclib.graph.walks.SafeWalker] walks without fabricating `N` bases.

Examples:
    ```python
    from baclib.seq.assembly import Assemblies
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.assemble import PlasmidAssembler
    from plong.compact import Compactor
    from plong.extract import Extractor

    sd, sp = b"AAGGAGGTGATAA", b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    pan = (Extractor(gene_finder=GeneFinder(meta=True)) | Compactor())(
        Seqs.from_parts([b"ref_01 [topology=circular]"], [dna])
    )
    raw = Assemblies.from_seqs(Seqs.from_parts([b"u0"], [dna]), circular=[True])
    out = PlasmidAssembler(min_plasmid_bp=1_000, sample=b"iso1")(raw, pan)
    assert out.names.tolist() == [b"iso1_p1"]
    ```
"""

import time
from collections import deque
from collections.abc import Iterable
from dataclasses import field
from typing import Any, ClassVar, Literal, Self, cast

import numpy as np
from baclib.client.seqhub import ProteinAnnotations
from baclib.coloring import ColorSets
from baclib.graph.walks import SafeWalker
from baclib.pipeline import BoundTool, Pipeline
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, ContigNode, SeederAssembler
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.models import ReadInfo, Reads
from baclib.seq.variants import Polisher
from baclib.struct import Batch
from baclib.types import Types

from plong._ann import _Annotations
from plong._long import _LongReadAssembler
from plong._native.assemble import NativeAssemble
from plong._resolve import _GraphResolver
from plong.compact import Compactor, PanPlasmids
from plong.io import StepEvent
from plong.prior import PanPriors, PriorBuilder


class PlasmidAssemblies(Assemblies):
    r"""Assembled plasmid graphs extending [`Assemblies`][baclib.seq.assembly.Assemblies] with optional lifted protein annotations.

    Stores optional deduplicated protein sequences (`proteins`) and 1-to-1 aligned
    `ProteinAnnotations` (`annotations`) in `_shared_fields`, adding zero Row-Group streams when
    unannotated while preserving 100% compatibility with `Assemblies`, GFA export, `WalkSpeller`,
    and `Extractor`.
    """

    _shared_fields: ClassVar[tuple[str, ...]] = ("color_sets", "proteins", "annotations")

    proteins: Seqs[Any] = field(default_factory=Seqs.empty)
    annotations: ProteinAnnotations = field(default_factory=ProteinAnnotations.empty)

    def __post_init__(self) -> None:
        if len(self.annotations) not in (0, len(self.proteins)):
            raise ValueError(
                f"PlasmidAssemblies.annotations length ({len(self.annotations)}) must match proteins ({len(self.proteins)})."
            )
        super().__post_init__()

    @classmethod
    def from_assemblies(
        cls,
        asm: Assemblies,
        *,
        proteins: Seqs[Any] | None = None,
        annotations: ProteinAnnotations | None = None,
    ) -> PlasmidAssemblies:
        r"""Zero-copy wrap any [`Assemblies`][baclib.seq.assembly.Assemblies] batch with optional lifted protein annotations."""
        eff_p = (asm.proteins if isinstance(asm, PlasmidAssemblies) else Seqs.empty()) if proteins is None else proteins
        eff_a = (
            (asm.annotations if isinstance(asm, PlasmidAssemblies) else ProteinAnnotations.empty())
            if annotations is None
            else annotations
        )
        return cls(
            node_types=asm.node_types,
            node_offsets=asm.node_offsets,
            edge_indptr=asm.edge_indptr,
            edge_targets=asm.edge_targets,
            edge_types=asm.edge_types,
            contigs=asm.contigs,
            contig_lengths=asm.contig_lengths,
            kmer_counts=asm.kmer_counts,
            depths=asm.depths,
            color_ids=asm.color_ids,
            edge_cigars=asm.edge_cigars,
            paths=asm.paths,
            path_offsets=asm.path_offsets,
            names=asm.names,
            color_sets=asm.color_sets,
            proteins=eff_p,
            annotations=eff_a,
        )

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        r"""Concatenate `PlasmidAssemblies` batches while merging shared deduplicated protein annotations."""
        all_b = list(batches)
        merged = super().concat(all_b, _copy_single=_copy_single)
        if len(all_b) <= 1:
            return merged
        m_prots, m_anns = _Annotations.merge_protein_catalogs([(b.proteins, b.annotations) for b in all_b])
        return merged.replace(proteins=m_prots, annotations=m_anns)


class PlasmidAssembler(Pipeline[tuple[Reads | Assemblies, PanPriors | PanPlasmids], Assemblies]):
    r"""Pan-gene-graph-guided plasmid assembler producing [`Assemblies`][baclib.seq.assembly.Assemblies].

    Always requires a pan-gene synteny prior ([`PanPriors`][plong.prior.PanPriors] or pan-plasmid
    database [`PanPlasmids`][plong.compact.PanPlasmids]). Call
    [`bind_targets`][plong.assemble.PlasmidAssembler.bind_targets] to compile a prior once into a
    unary [`BoundTool`][baclib.pipeline.BoundTool] that composes with `|` (`bound_asm | Extractor()`).

    References:
        - Meleshko, D., Mohimani, H., Tracanna, V., Hajirasouliha, I., Medema, M. H., Korobeynikov, A.,
          & Pevzner, P. A. (2019). BiosyntheticSPAdes: reconstructing biosynthetic gene clusters from
          assembly graphs. *Genome Research*, 29(8), 1352-1362.
        - Ekim, B., Berger, B., & Chikhi, R. (2021). Minimizer-space de Bruijn graphs: whole-genome
          assembly of long reads in minutes on a personal computer. *Cell Systems*, 12(10), 958-968.
    """

    type Mode = Literal["auto", "short", "long"]
    type LongMode = Literal["auto", "mdbg", "olc"]
    type HybridMode = Literal["auto", "bridge", "long_first"]

    streamable: ClassVar[bool] = False
    _RESCUE_DUP_CONTAINMENT: ClassVar[float] = 0.95
    _MAX_MDBG_ERR: ClassVar[float] = 0.035
    _DEFAULT_MAX_PLASMID_BP: ClassVar[int] = 350_000
    _DB_MAX_PLASMID_SCALE: ClassVar[float] = 1.25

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
    prior_builder: PriorBuilder = field(default_factory=PriorBuilder)
    mode: PlasmidAssembler.Mode = "auto"
    long_mode: PlasmidAssembler.LongMode = "auto"
    hybrid_mode: PlasmidAssembler.HybridMode = "auto"
    max_short_bp: int = 300_000_000
    max_long_bp: int = 300_000_000
    polisher_rounds: int = 2
    rescue_unmapped_short: bool = True
    min_plasmid_bp: int = 1_000
    max_plasmid_bp: int | None = None
    gene_finder: GeneFinder = field(default_factory=lambda: GeneFinder(meta=True))
    min_aa_identity: float = 0.50
    min_aa_coverage: float = 0.70
    min_backbone_conservation: float = 0.30
    min_plasmid_genes: int = 1
    min_plasmid_coverage: float = 0.25
    min_db_plasmids: int = 2
    min_stitch_score: float = 1.6
    min_stitch_margin: float = 0.35
    min_link_score: float = 0.6
    sample: bytes | str = b"sample"

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "short", "long"):
            raise ValueError(f"Unsupported assembly mode {self.mode!r}; expected 'auto', 'short', or 'long'.")
        if self.long_mode not in ("auto", "mdbg", "olc"):
            raise ValueError(f"Unsupported long_mode {self.long_mode!r}; expected 'auto', 'mdbg', or 'olc'.")
        if self.hybrid_mode not in ("auto", "bridge", "long_first"):
            raise ValueError(
                f"Unsupported hybrid_mode {self.hybrid_mode!r}; expected 'auto', 'bridge', or 'long_first'."
            )
        if int(self.min_plasmid_bp) < 1 or (
            self.max_plasmid_bp is not None and int(self.max_plasmid_bp) < int(self.min_plasmid_bp)
        ):
            raise ValueError(f"Invalid plasmid length bounds [{self.min_plasmid_bp}, {self.max_plasmid_bp}].")
        if int(self.polisher_rounds) < 0:
            raise ValueError(f"polisher_rounds must be >= 0, got {self.polisher_rounds}.")
        if int(self.min_db_plasmids) < 1:
            raise ValueError(f"min_db_plasmids must be >= 1, got {self.min_db_plasmids}.")
        object.__setattr__(self, "sample", self._encode_sample(self.sample))
        super().__post_init__()

    def bind_targets(
        self,
        targets: Batch[Any],
        /,
    ) -> BoundTool[Reads | Assemblies, Assemblies]:
        r"""Bind a [`PanPriors`][plong.prior.PanPriors] (or compile [`PanPlasmids`][plong.compact.PanPlasmids] once) into a unary [`BoundTool`][baclib.pipeline.BoundTool]."""
        if isinstance(targets, PanPlasmids):
            targets = self.prior_builder(targets)
        return cast(BoundTool[Reads | Assemblies, Assemblies], super().bind_targets(targets))

    @staticmethod
    def _encode_sample(sample: bytes | str) -> bytes:
        raw = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        return raw.strip() or b"sample"

    def _effective_max_plasmid_bp(self, priors: PanPriors) -> int:
        if self.max_plasmid_bp is not None:
            return int(self.max_plasmid_bp)
        return max(self._DEFAULT_MAX_PLASMID_BP, int(self._DB_MAX_PLASMID_SCALE * priors.max_source_plasmid_bp))

    @staticmethod
    def _cap_short_reads(reads: Reads, max_bp: int) -> Reads:
        if max_bp <= 0 or len(reads) == 0 or int(np.sum(reads.lengths, dtype=np.int64)) <= max_bp:
            return reads
        cut = min(len(reads), int(np.searchsorted(np.cumsum(reads.lengths, dtype=np.int64), max_bp, side="left")) + 1)
        if reads.n_pairs > 0 and cut % 2 == 1 and cut < len(reads):
            cut += 1
        return reads[:cut]

    @staticmethod
    def _cap_long_reads(reads: Reads, max_bp: int) -> Reads:
        if len(reads) == 0:
            return reads
        lens = reads.lengths.astype(np.int32, copy=False)
        max_rlen = max(150_000, 12 * _LongReadAssembler.read_n50(lens))
        if bool(np.any(lens > max_rlen)) and bool(np.any(lens <= max_rlen)):
            reads = reads[lens <= max_rlen]
        if max_bp <= 0 or len(reads) == 0 or int(np.sum(reads.lengths, dtype=np.int64)) <= max_bp:
            return reads
        order = np.argsort(reads.lengths)[::-1]
        n_keep = min(
            len(reads), int(np.searchsorted(np.cumsum(reads.lengths[order], dtype=np.int64), max_bp, side="left")) + 1
        )
        return reads[np.sort(order[:n_keep]).astype(np.int32)]

    @staticmethod
    def _chr_tethered_mask(
        n_v: int,
        u_lens: Types.Int32Array,
        bb_bp: Types.Float64Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        is_chr_arm: Types.BoolArray,
        is_mobile: Types.BoolArray,
    ) -> Types.BoolArray:
        r"""Flag nodes connected to `is_chr_arm` directly or across mobile/short non-backbone transit chains."""
        touches = np.zeros(n_v, dtype=np.bool_)
        if not bool(np.any(is_chr_arm)) or len(tg) == 0:
            return touches
        adj: list[set[int]] = [set() for _ in range(n_v)]
        for u in range(n_v):
            for ei in range(int(ip[u]), int(ip[u + 1])):
                v = int(tg[ei])
                if 0 <= v < n_v:
                    adj[u].add(v)
                    adj[v].add(u)
        bb_dens = bb_bp / np.maximum(u_lens.astype(np.float64), 1.0)
        is_transit = (~is_chr_arm) & (
            is_mobile | (u_lens < 3_000) | ((u_lens <= _GraphResolver.MAX_REPEAT_BRIDGE_BP) & (bb_dens < 0.25))
        )
        vis = is_chr_arm.copy()
        q: deque[int] = deque(np.flatnonzero(is_chr_arm).tolist())
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                touches[nb] = True
                if not bool(vis[nb]) and bool(is_transit[nb]):
                    vis[nb] = True
                    q.append(nb)
        return touches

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

    def _resolve_with_priors(
        self,
        raw_graph: Assemblies,
        priors: PanPriors,
        *,
        short_reads: Reads,
        long_reads: Reads,
        sample_b: bytes,
    ) -> Assemblies:
        if len(raw_graph) == 0 or raw_graph.total_nodes == 0:
            return Assemblies.empty()
        if len(long_reads) > 0:
            long_reads = self._cap_long_reads(long_reads, 0)

        # Phase 1: Joint Rust corridor + read-link + pan-synteny physical-end solver & contraction.
        t_solve = time.perf_counter()
        eff_max_bp = self._effective_max_plasmid_bp(priors)
        _, u_lens, u_depths, u_kcs, ip, tg, et, ovs = _GraphResolver.extract_graph_csr(raw_graph)
        u_gc = _GraphResolver.unitig_gc(raw_graph.active_contigs)
        (
            bb_bp,
            hom_bp,
            bb_genes,
            matched_g,
            total_g,
            comm_ids,
            comm_wts,
            tip_fams,
            tip_poles,
            tip_margins,
            tip_sims,
        ) = _GraphResolver.annotate_unitigs(
            raw_graph,
            priors,
            gene_finder=self.gene_finder,
            min_aa_identity=self.min_aa_identity,
            min_aa_coverage=self.min_aa_coverage,
            min_backbone_conservation=self.min_backbone_conservation,
            min_db_plasmids=int(self.min_db_plasmids),
        )
        is_chr_arm, is_mobile_bridge, is_branch, max_deg, _, _ = _GraphResolver.classify_chr_and_bridges(
            raw_graph,
            u_lens,
            u_depths,
            u_gc,
            ip,
            tg,
            et,
            bb_bp,
            hom_bp,
            bb_genes,
            max_plasmid_bp=eff_max_bp,
        )

        non_chr = ~is_chr_arm
        long_non_chr = non_chr & (u_lens >= 5_000) & (u_depths > 0)
        d_med = (
            float(np.median(u_depths[long_non_chr]))
            if bool(np.any(long_non_chr))
            else (
                float(np.median(u_depths[non_chr & (u_depths > 0)])) if bool(np.any(non_chr & (u_depths > 0))) else 1.0
            )
        )
        is_repeat = (u_lens <= _GraphResolver.MAX_REPEAT_BRIDGE_BP) & (
            is_mobile_bridge | (u_depths >= np.float32(1.55 * max(d_med, 1.0))) | ((u_lens < 300) & is_branch)
        )
        is_anchor = non_chr & (~is_repeat) & (((u_lens >= 1_000) & (matched_g >= 1)) | (u_lens >= 5_000))
        if not bool(np.any(is_anchor)):
            is_anchor = non_chr & (u_lens >= 500) & (~is_repeat)
        if not bool(np.any(is_anchor)):
            is_anchor = non_chr & (u_lens >= 500)
        repeat_caps = np.maximum(1, np.rint(u_depths / max(d_med, 1.0))).astype(np.int32)
        short_junc = (~is_anchor) & (~is_chr_arm) & (u_lens < 1_000)
        if bool(np.any(short_junc)):
            repeat_caps[short_junc] = np.maximum(repeat_caps[short_junc], np.maximum(max_deg[short_junc], 2))

        graph = raw_graph
        n_stitches = 0
        used_raw_lr_fill = False
        n_chains = 0
        rem_old = np.arange(len(u_lens), dtype=np.int32)
        if bool(np.any(is_anchor)) and len(priors) > 0:
            corridors = NativeAssemble.corridor_paths(
                u_lens, ip, tg, et, ovs, is_anchor, is_chr_arm, max_corridor_bp=25_000, max_hops=64
            )
            cor_ex, cor_ey, cor_gap, cor_su, cor_sr, cor_so, cor_co, cor_off, cor_len = corridors
            pe_ex, pe_ey, pe_sup, pe_gap, tip_reads = _GraphResolver.extract_short_pole_links(
                raw_graph.active_contigs,
                u_lens,
                is_anchor,
                short_reads,
                ip=ip,
                tg=tg,
                et=et,
                max_bp=25_000_000 if len(long_reads) > 0 else 300_000_000,
            )
            lr_ex, lr_ey, lr_sup, lr_gap, lr_spans = _GraphResolver.extract_long_pole_links(
                raw_graph.active_contigs, u_lens, is_anchor, long_reads
            )
            ps, pe = priors.active_bounds
            m_ex, m_ey, m_sc, m_mar, m_cor, m_gap, _, m_lr, m_can, _, _, _, _ = NativeAssemble.solve_stitching(
                u_lens,
                u_depths,
                u_gc,
                is_anchor,
                is_chr_arm,
                repeat_caps,
                comm_ids,
                comm_wts,
                tip_fams,
                tip_poles,
                tip_margins,
                tip_sims,
                (priors.offsets - ps).astype(np.int32, copy=False),
                priors.lengths,
                priors.edges[ps:pe],
                priors.collinear_scores[ps:pe],
                priors.inverted_scores[ps:pe],
                priors.mean_gaps_bp[ps:pe],
                priors.std_gaps_bp[ps:pe],
                cor_ex,
                cor_ey,
                cor_gap,
                cor_su,
                cor_sr,
                cor_so,
                cor_co,
                cor_off,
                cor_len,
                pe_ex,
                pe_ey,
                pe_sup,
                pe_gap,
                lr_ex,
                lr_ey,
                lr_sup,
                lr_gap,
                max_gap_bp=25_000,
                min_stitch_score=float(self.min_stitch_score),
                min_stitch_margin=float(self.min_stitch_margin),
                min_link_score=float(self.min_link_score),
            )
            if len(m_ex) > 0:
                graph, n_stitches, used_raw_lr_fill, n_chains, rem_old = _GraphResolver.contract_matched_graph(
                    raw_graph,
                    u_lens,
                    u_depths,
                    u_kcs,
                    ip,
                    tg,
                    et,
                    ovs,
                    corridors,
                    (m_ex, m_ey, m_sc, m_mar, m_cor, m_gap, m_lr, m_can),
                    u_gc,
                    long_reads,
                    lr_spans,
                    short_reads,
                    tip_reads,
                    min_stitch_score=float(self.min_stitch_score),
                    min_stitch_margin=float(self.min_stitch_margin),
                )
        StepEvent.emit(
            "bridge" if len(long_reads) > 0 else "solve",
            t_solve,
            {"n_stitches": n_stitches, "n_unitigs": graph.total_nodes},
        )

        # Phase 2: Incrementally annotate stitched contigs, detach chromosomes, partition plasmids, drop 0-hit contigs.
        t_ext = time.perf_counter()
        n_v2, u_lens2, u_depths2, _, ip2, tg2, et2, _ = _GraphResolver.extract_graph_csr(graph)
        u_gc2 = _GraphResolver.unitig_gc(graph.active_contigs)
        if n_chains == 0:
            bb_bp2, hom_bp2, bb_genes2 = bb_bp[rem_old], hom_bp[rem_old], bb_genes[rem_old]
            matched_g2, total_g2 = matched_g[rem_old], total_g[rem_old]
        else:
            stitched_sub = graph.subgraphs([np.arange(n_chains, dtype=np.int32)])
            c_bb, c_hom, c_bbg, c_mg, c_tg, _, _, _, _, _, _ = _GraphResolver.annotate_unitigs(
                stitched_sub,
                priors,
                gene_finder=self.gene_finder,
                min_aa_identity=self.min_aa_identity,
                min_aa_coverage=self.min_aa_coverage,
                min_backbone_conservation=self.min_backbone_conservation,
                min_db_plasmids=int(self.min_db_plasmids),
            )
            bb_bp2 = np.concatenate([c_bb, bb_bp[rem_old]])
            hom_bp2 = np.concatenate([c_hom, hom_bp[rem_old]])
            bb_genes2 = np.concatenate([c_bbg, bb_genes[rem_old]])
            matched_g2 = np.concatenate([c_mg, matched_g[rem_old]])
            total_g2 = np.concatenate([c_tg, total_g[rem_old]])
        is_chr_arm2, is_mobile2, _, _, d_chr2, _ = _GraphResolver.classify_chr_and_bridges(
            graph,
            u_lens2,
            u_depths2,
            u_gc2,
            ip2,
            tg2,
            et2,
            bb_bp2,
            hom_bp2,
            bb_genes2,
            max_plasmid_bp=eff_max_bp,
        )

        # Track raw adjacency to chromosome arms (both before and after contraction removes shared repeats).
        raw_touches_chr = self._chr_tethered_mask(len(u_lens), u_lens, bb_bp, ip, tg, is_chr_arm, is_mobile_bridge)
        node_touches_chr = self._chr_tethered_mask(n_v2, u_lens2, bb_bp2, ip2, tg2, is_chr_arm2, is_mobile2)
        if len(rem_old) > 0:
            node_touches_chr[n_chains:] |= raw_touches_chr[rem_old]

        is_tip2 = ContigNode.IS_TIP.extract_array(graph.active_node_types) != np.uint32(0)
        is_noise_tip2 = (u_lens2 < 500) & (matched_g2 == 0) & is_tip2 & (~graph.is_circular_nodes)
        skip_node2 = is_chr_arm2 | is_mobile2 | is_noise_tip2

        s0, s1 = int(graph.node_offsets[0]), int(graph.node_offsets[-1])
        e0, e1 = int(graph.edge_indptr[s0]), int(graph.edge_indptr[s1])
        if e1 > e0:
            e_src = np.repeat(np.arange(n_v2, dtype=np.int32), np.diff(ip2).astype(np.intp))
            keep_e = (~skip_node2[e_src]) & (~skip_node2[tg2.astype(np.int32, copy=False)])
            pruned = graph.filter_edges(keep_e) if not bool(np.all(keep_e)) else graph
        else:
            pruned = graph

        p_undir: list[set[int]] = [set() for _ in range(n_v2)]
        pe0, pe1 = int(pruned.edge_indptr[s0]), int(pruned.edge_indptr[s1])
        if pe1 > pe0:
            pip = pruned.edge_indptr[s0 : s1 + 1] - np.uint32(pe0)
            ptg = (pruned.edge_targets[pe0:pe1] - np.uint32(s0)).astype(np.int32, copy=False)
            for u in range(n_v2):
                for ei in range(int(pip[u]), int(pip[u + 1])):
                    v = int(ptg[ei])
                    p_undir[u].add(v)
                    p_undir[v].add(u)

        p_circ = pruned.is_circular_nodes
        p_tip = ContigNode.IS_TIP.extract_array(pruned.active_node_types) != np.uint32(0)
        has_chr2 = d_chr2 > 0.0 and bool(np.any(is_chr_arm2))
        candidates: list[tuple[int, Types.Int32Array]] = []
        for c_arr in _GraphResolver.connected_components(p_undir, skip=skip_node2):
            c_len = int(np.sum(u_lens2[c_arr], dtype=np.int64))
            if c_len < int(self.min_plasmid_bp):
                continue
            if (
                c_len <= 3_000
                and d_chr2 > 0.0
                and float(np.mean(u_depths2[c_arr])) >= 2.0 * d_chr2
                and int(np.sum(bb_genes2[c_arr])) == 0
            ):
                continue
            c_bb_g = int(np.sum(bb_genes2[c_arr]))
            c_bb_dens = float(np.sum(bb_bp2[c_arr])) / max(float(c_len), 1.0)
            c_hom_dens = float(np.sum(hom_bp2[c_arr])) / max(float(c_len), 1.0)
            c_g_cov = float(np.sum(matched_g2[c_arr])) / max(float(np.sum(total_g2[c_arr])), 1.0)
            is_closed_cycle = (len(c_arr) == 1 and bool(p_circ[c_arr[0]])) or (
                len(c_arr) > 1 and not bool(np.any(p_tip[c_arr])) and all(len(p_undir[int(u)]) >= 1 for u in c_arr)
            )
            if c_len > eff_max_bp:
                is_novel_mega = (
                    self.max_plasmid_bp is None
                    and is_closed_cycle
                    and c_len <= max(1_000_000, 2 * eff_max_bp)
                    and c_bb_g >= max(int(self.min_plasmid_genes), 10)
                    and c_bb_dens >= 0.30
                    and c_g_cov >= 0.40
                )
                if not is_novel_mega:
                    continue
            c_depth = float(np.sum(u_depths2[c_arr].astype(np.float64) * u_lens2[c_arr])) / max(float(c_len), 1.0)
            if (
                not is_closed_cycle
                and has_chr2
                and bool(np.any(node_touches_chr[c_arr]))
                and (0.65 * d_chr2 <= c_depth <= 1.40 * d_chr2)
                and c_bb_dens < 0.45
            ):
                continue
            if c_bb_g >= int(self.min_plasmid_genes) and (
                c_bb_dens >= 0.10
                or (c_g_cov >= float(self.min_plasmid_coverage) and c_bb_dens >= 0.04)
                or (c_hom_dens >= 0.25 and c_bb_g >= 2)
            ):
                candidates.append((c_len, c_arr))

        if not candidates:
            StepEvent.emit("extract", t_ext, {"n_plasmids": 0, "n_unitigs": 0})
            return Assemblies.empty()

        candidates.sort(key=lambda item: item[0], reverse=True)
        if len(candidates) > 1:
            kept: list[tuple[int, Types.Int32Array]] = []
            kept_nodes: list[int] = []
            act_p = pruned.active_contigs
            is_circ_n = pruned.is_circular_nodes
            for c_len, c_arr in candidates:
                is_circ_c = len(c_arr) == 1 and bool(is_circ_n[c_arr[0]])
                if not is_circ_c and kept_nodes:
                    ref_s = act_p[np.array(kept_nodes, dtype=np.int32)]
                    if self._mapped_containment(act_p[c_arr], ref_s) >= 0.85:
                        continue
                kept.append((c_len, c_arr))
                kept_nodes.extend(c_arr.tolist())
            candidates = kept
        subsets = [c_arr for _, c_arr in candidates]
        names = [b"%b_p%d" % (sample_b, i + 1) for i in range(len(subsets))]
        out = pruned.subgraphs(subsets, names=names)

        u_ids: list[bytes] = []
        base_o = int(out.node_offsets[0])
        for i in range(len(out)):
            cnt_i = int(out.node_offsets[i + 1]) - int(out.node_offsets[i])
            u_ids.extend(b"%b_u%d" % (names[i], j) for j in range(cnt_i))
        renamed = Seqs(
            ids=np.array(u_ids, dtype="S"),
            seqs=out.contigs.seqs,
            offsets=out.contigs.offsets,
            lengths=out.contigs.lengths,
        )
        csets = ColorSets(
            colors=np.array([0], dtype=np.int32),
            offsets=np.array([0], dtype=np.int32),
            lengths=np.array([1], dtype=np.int32),
            meta=np.array([1], dtype=np.int32),
            names=np.array([sample_b], dtype=f"|S{max(len(sample_b), 1)}"),
        )
        out = out.replace(
            contigs=renamed,
            color_ids=np.zeros(int(out.node_offsets[-1]) - base_o, dtype=np.uint32),
            color_sets=csets,
        ).with_walks(SafeWalker(), node_cover=True)
        if used_raw_lr_fill and self.polisher_rounds > 0 and len(short_reads) > 0:
            out = self._polish_plasmids(out, short_reads, rounds=int(self.polisher_rounds))
        StepEvent.emit(
            "extract",
            t_ext,
            {"n_plasmids": len(out), "n_unitigs": out.total_nodes, "n_walks": len(out.paths)},
        )
        return out

    def _polish_plasmids(
        self,
        plasmids: Assemblies,
        reads: Reads,
        *,
        rounds: int | None = None,
        is_long: bool = False,
    ) -> Assemblies:
        n_rounds = (1 if is_long else int(self.polisher_rounds)) if rounds is None else int(rounds)
        if n_rounds <= 0 or len(reads) == 0 or len(plasmids) == 0 or plasmids.total_nodes == 0:
            return plasmids
        t0 = time.perf_counter()
        if is_long:
            q_reads = self._cap_long_reads(reads, 25_000_000)
            polisher = Polisher(
                indexer=MapIndexer(
                    seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=7, canonical=True)
                ),
                rounds=n_rounds,
                error_model="auto",
            )
        else:
            q_reads = reads
            polisher = Polisher(rounds=n_rounds, error_model="auto")
        polished_ctgs = polisher(q_reads, plasmids.active_contigs)
        out = plasmids.replace(
            contigs=polished_ctgs,
            contig_lengths=polished_ctgs.lengths.astype(np.int32, copy=False),
        ).with_walks(SafeWalker(), node_cover=True)
        StepEvent.emit("polish", t0, {"n_unitigs": out.total_nodes, "rounds": n_rounds})
        return out

    @staticmethod
    def _mapped_containment(query: Seqs[Any], ref_seqs: Seqs[Any]) -> float:
        total_bp = int(np.sum(query.lengths, dtype=np.int64))
        if len(query) == 0 or len(ref_seqs) == 0 or total_bp <= 0:
            return 0.0
        idx = MapIndexer(seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=11, w=5, canonical=True))(
            ref_seqs
        )
        maps = ReadMapper(aligner=None, split_reads=True, max_secondary=0)(query, idx)
        if len(maps) == 0:
            return 0.0
        q_idx = maps.query_indices.astype(np.int32, copy=False)
        q_s = maps.query_intervals.starts.astype(np.int32, copy=False)
        q_e = maps.query_intervals.ends.astype(np.int32, copy=False)
        covered = 0
        for qi in range(len(query)):
            m = q_idx == qi
            if not bool(np.any(m)):
                continue
            iv = sorted(zip(q_s[m].tolist(), q_e[m].tolist(), strict=True))
            cur_s, cur_e = iv[0]
            for s_i, e_i in iv[1:]:
                if s_i <= cur_e:
                    cur_e = max(cur_e, e_i)
                else:
                    covered += max(0, cur_e - cur_s)
                    cur_s, cur_e = s_i, e_i
            covered += max(0, cur_e - cur_s)
        return covered / float(total_bp)

    @staticmethod
    def _kmer_containment(query: Seqs[Any], ref_hashes: set[int], k: int = 21) -> float:
        if len(query) == 0 or not ref_hashes:
            return 0.0
        q_seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k, w=1, canonical=True)(query)
        s, e = q_seeds.active_bounds
        if e <= s:
            return 0.0
        qh = np.unique(q_seeds.hashes[s:e])
        return sum(1 for h in qh.tolist() if int(h) in ref_hashes) / len(qh) if len(qh) > 0 else 0.0

    def _rescue_unmapped_short(
        self,
        full_long_graph: Assemblies,
        existing_plasmids: Assemblies,
        short_reads: Reads,
        *,
        priors: PanPriors,
        sample_b: bytes,
    ) -> Assemblies:
        if not self.rescue_unmapped_short or len(short_reads) < 2 or full_long_graph.total_nodes == 0:
            return existing_plasmids
        t0 = time.perf_counter()
        idx = MapIndexer(seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=17, w=5, canonical=True))(
            full_long_graph.active_contigs
        )
        mappings = ReadMapper(aligner=None, max_secondary=0, split_reads=False)(short_reads, idx)
        mapped = np.zeros(len(short_reads), dtype=np.bool_)
        if len(mappings) > 0 and bool(np.any(mappings.is_primary)):
            mapped[mappings.query_indices[mappings.is_primary].astype(np.int32, copy=False)] = True
        if short_reads.n_pairs > 0:
            ps = ReadInfo.intact_pair_starts(short_reads.infos)
            both = ps & (mapped[:-1] | mapped[1:])
            mapped[:-1] |= both
            mapped[1:] |= both
        unmapped = short_reads[~mapped]
        if len(unmapped) < 2:
            StepEvent.emit("rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": 0})
            return existing_plasmids

        capped_u = self._cap_short_reads(unmapped, int(self.max_short_bp))
        short_raw = self._run_short_cdbg(capped_u)
        rescued = self._resolve_with_priors(
            short_raw, priors, short_reads=capped_u, long_reads=Reads.empty(), sample_b=sample_b
        )
        if len(rescued) == 0:
            StepEvent.emit("rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": 0})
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
            StepEvent.emit("rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": 0})
            return existing_plasmids

        rescued_kept = rescued[np.array(keep_r, dtype=np.int32)]
        start_num = len(existing_plasmids) + 1
        new_names = [b"%b_p%d" % (sample_b, start_num + j) for j in range(len(rescued_kept))]
        rescued_kept = rescued_kept.replace(names=np.array(new_names, dtype="S"))
        StepEvent.emit("rescue", t0, {"unmapped_reads": len(unmapped), "n_rescued": len(rescued_kept)})
        return rescued_kept if len(existing_plasmids) == 0 else Assemblies.concat([existing_plasmids, rescued_kept])

    def _build_long_graph(
        self,
        capped_l: Reads,
        priors: PanPriors,
        *,
        allele_seqs: Seqs[Any],
        est_err: float,
        polish_candidates: bool,
    ) -> tuple[Assemblies, str]:
        engine = ("mdbg" if est_err <= self._MAX_MDBG_ERR else "olc") if self.long_mode == "auto" else self.long_mode
        t0 = time.perf_counter()
        if engine == "mdbg":
            raw = self.mdbg(capped_l)
            StepEvent.emit(
                "mdbg", t0, {"reads": len(capped_l), "unitigs": raw.total_nodes, "est_error": round(est_err, 4)}
            )
            return raw, engine

        raw = _LongReadAssembler.purge_contained_unitigs(_LongReadAssembler.build_olc_graph(capped_l))
        StepEvent.emit("olc", t0, {"reads": len(capped_l), "unitigs": raw.total_nodes, "est_error": round(est_err, 4)})
        if polish_candidates and int(self.polisher_rounds) > 0 and raw.total_nodes > 0:
            t_pol = time.perf_counter()
            raw, n_cand, n_rec = _LongReadAssembler.polish_olc_candidates(
                raw,
                capped_l,
                priors,
                max_plasmid_bp=self._effective_max_plasmid_bp(priors),
                allele_seqs=allele_seqs,
            )
            StepEvent.emit("polish", t_pol, {"n_candidates": n_cand, "n_reads": n_rec})
        return raw, engine

    def _attach_lifted_annotations(self, out: Assemblies, priors: PanPriors) -> PlasmidAssemblies:
        if len(out) == 0 or out.total_nodes == 0 or _Annotations.num_annotated(priors.annotations) == 0:
            return PlasmidAssemblies.from_assemblies(out)
        genes = self.gene_finder(out.active_contigs, circular=out.is_circular_nodes)
        if len(genes) == 0:
            return PlasmidAssemblies.from_assemblies(out)
        u_prots, _, _ = genes.translate().deduplicate()
        lifted = _Annotations.lift_from_catalog(
            u_prots,
            priors.proteins,
            priors.annotations,
            build_homology=Compactor.build_homology_matrix,
            min_aa_identity=float(self.min_aa_identity),
            min_aa_coverage=float(self.min_aa_coverage),
        )
        keep = _Annotations.is_annotated(lifted)
        if not bool(np.any(keep)):
            return PlasmidAssemblies.from_assemblies(out)
        k_prots = u_prots[keep]
        return PlasmidAssemblies.from_assemblies(
            out, proteins=k_prots, annotations=lifted[keep].replace(query_ids=k_prots.ids)
        )

    def _run_bound(
        self,
        reads: Reads,
        priors: PanPriors,
        *,
        allele_seqs: Seqs[Any] | None = None,
        base_graph: Assemblies | None = None,
        sample_b: bytes = b"sample",
    ) -> PlasmidAssemblies:
        raw_out = self._assemble_bound(reads, priors, allele_seqs=allele_seqs, base_graph=base_graph, sample_b=sample_b)
        return self._attach_lifted_annotations(raw_out, priors)

    def _assemble_bound(
        self,
        reads: Reads,
        priors: PanPriors,
        *,
        allele_seqs: Seqs[Any] | None = None,
        base_graph: Assemblies | None = None,
        sample_b: bytes = b"sample",
    ) -> Assemblies:
        eff_alleles = (
            allele_seqs
            if allele_seqs is not None
            else (priors.alleles.to_seqs() if len(priors.alleles) > 0 else Seqs.empty())
        )
        long_mask = reads.is_long_mask if len(reads) > 0 else Types.EMPTY_BOOL
        has_long = bool(long_mask.any()) if len(reads) > 0 else False
        has_short = bool((~long_mask).any()) if len(reads) > 0 else False
        short_reads = reads[~long_mask] if (has_short and has_long) else (reads if has_short else Reads.empty())
        long_reads = reads[long_mask] if (has_short and has_long) else (reads if has_long else Reads.empty())

        if base_graph is not None:
            plasmids = self._resolve_with_priors(
                base_graph,
                priors,
                short_reads=short_reads,
                long_reads=long_reads,
                sample_b=sample_b,
            )
            if len(short_reads) > 0:
                plasmids = self._polish_plasmids(plasmids, short_reads)
                plasmids = self._rescue_unmapped_short(
                    base_graph, plasmids, short_reads, priors=priors, sample_b=sample_b
                )
            return plasmids

        if len(reads) == 0:
            return Assemblies.empty()

        if self.mode == "short" or (self.mode == "auto" and has_short and not has_long):
            t0 = time.perf_counter()
            capped_s = self._cap_short_reads(short_reads, int(self.max_short_bp))
            raw = self._run_short_cdbg(capped_s)
            StepEvent.emit("cdbg", t0, {"reads": len(capped_s), "unitigs": raw.total_nodes})
            return self._resolve_with_priors(
                raw, priors, short_reads=capped_s, long_reads=Reads.empty(), sample_b=sample_b
            )

        if self.mode == "long" or (self.mode == "auto" and has_long and not has_short):
            capped_l = self._cap_long_reads(long_reads if len(long_reads) > 0 else reads, int(self.max_long_bp))
            est_err = _LongReadAssembler.estimate_empirical_error(capped_l)
            raw, engine = self._build_long_graph(
                capped_l,
                priors,
                allele_seqs=eff_alleles,
                est_err=est_err,
                polish_candidates=True,
            )
            n_stitches_seen = 0

            def _track_stitches(ev: StepEvent) -> None:
                nonlocal n_stitches_seen
                if ev.step == "bridge":
                    n_stitches_seen = int(ev.metrics.get("n_stitches", 0))

            with StepEvent.listen(_track_stitches):
                plasmids = self._resolve_with_priors(
                    raw, priors, short_reads=Reads.empty(), long_reads=capped_l, sample_b=sample_b
                )
            if int(self.polisher_rounds) > 0 and len(plasmids) > 0:
                if engine == "olc":
                    if n_stitches_seen > 0:
                        t_p2 = time.perf_counter()
                        plasmids = _LongReadAssembler.polish_extracted_long(
                            plasmids, capped_l, priors, allele_seqs=eff_alleles, rounds=1
                        )
                        StepEvent.emit("polish", t_p2, {"n_unitigs": plasmids.total_nodes, "rounds": 1})
                elif est_err > 0.015:
                    t_p2 = time.perf_counter()
                    plasmids = _LongReadAssembler.polish_extracted_long(
                        plasmids, capped_l, priors, allele_seqs=eff_alleles, rounds=1
                    )
                    StepEvent.emit("polish", t_p2, {"n_unitigs": plasmids.total_nodes, "rounds": 1})
                else:
                    plasmids = self._polish_plasmids(plasmids, capped_l, rounds=1, is_long=True)
            return plasmids

        capped_s = self._cap_short_reads(short_reads, int(self.max_short_bp))
        capped_l = self._cap_long_reads(long_reads, int(self.max_long_bp))
        est_err = (
            _LongReadAssembler.estimate_empirical_error(capped_l)
            if (self.hybrid_mode == "auto" or self.long_mode == "auto")
            else 0.0
        )
        use_long_first = (
            (est_err <= self._MAX_MDBG_ERR) if self.hybrid_mode == "auto" else (self.hybrid_mode == "long_first")
        )

        if use_long_first:
            long_raw, _ = self._build_long_graph(
                capped_l,
                priors,
                allele_seqs=eff_alleles,
                est_err=est_err,
                polish_candidates=True,
            )
            plasmids = self._resolve_with_priors(
                long_raw, priors, short_reads=capped_s, long_reads=capped_l, sample_b=sample_b
            )
            plasmids = self._polish_plasmids(plasmids, capped_s)
            return self._rescue_unmapped_short(long_raw, plasmids, capped_s, priors=priors, sample_b=sample_b)

        t0 = time.perf_counter()
        short_raw = self._run_short_cdbg(capped_s)
        StepEvent.emit("cdbg", t0, {"reads": len(capped_s), "unitigs": short_raw.total_nodes})
        return self._resolve_with_priors(
            short_raw, priors, short_reads=capped_s, long_reads=capped_l, sample_b=sample_b
        )

    def __call__(
        self,
        inputs: Reads | Assemblies,
        db: PanPriors | PanPlasmids,
        /,
        *,
        reads: Reads | None = None,
    ) -> Assemblies:
        r"""Assemble plasmids from `Reads` or resolve a draft `Assemblies` graph guided by `db` (`PanPriors` or `PanPlasmids`)."""
        if isinstance(db, PanPriors):
            priors = db
        elif isinstance(db, PanPlasmids):
            priors = self.prior_builder(db)
        else:
            raise TypeError(f"Expected PanPriors or PanPlasmids database, got {type(db).__name__}.")
        eff_alleles = priors.alleles.to_seqs() if len(priors.alleles) > 0 else Seqs.empty()
        sample_b = self._encode_sample(self.sample)
        if isinstance(inputs, Assemblies):
            eff_reads = Reads.empty() if reads is None else reads
            return self._run_bound(eff_reads, priors, allele_seqs=eff_alleles, base_graph=inputs, sample_b=sample_b)
        if isinstance(inputs, Reads):
            if reads is not None:
                raise ValueError("Cannot pass extra `reads=` when primary input is already a Reads batch.")
            return self._run_bound(inputs, priors, allele_seqs=eff_alleles, base_graph=None, sample_b=sample_b)
        raise TypeError(f"PlasmidAssembler expects Reads or Assemblies, got {type(inputs).__name__}.")
