r"""Query-vs-database plasmid search ([`Searcher`][plong.search.Searcher] and [`SearchHits`][plong.search.SearchHits]).

[`Searcher`][plong.search.Searcher] compares incoming Stage-1 [`Genomes`][baclib.seq.genome.Genomes]
(for example draft assembly contigs or newly sequenced plasmids) against an existing Stage-2
[`PanPlasmids`][plong.compact.PanPlasmids] reference database without rebuilding or modifying the
database. Only query proteins absent from the database catalog are aligned against database
proteins; exact matches reuse the database protein ID directly.

Unmatched novel query proteins are given neutral conservation weight $p_0$ (`prior_purity`) rather
than zero, so large chromosomal contigs carrying a single transposon keep their full backbone-mass
denominator $M^{\text{bb}}_q$ instead of looking artificially covered. After bipartite screening and
[`SparseFAQ`][baclib.graph.matching.SparseFAQ] gene-order alignment, each retained hit with $k$
aligned homologous genes receives directional gene coverages:

$$C_q = \frac{k}{\max(|V_q|, 1)}, \qquad C_t = \frac{k}{\max(|V_t|, 1)}$$

and is marked [`SearchHitFlags.PLASMID_HIT`][plong.search.SearchHitFlags] when:

$$|V_q| > 0 \quad \land \quad C_q \ge \text{min\_plasmid\_coverage} \quad \land \quad \max\!\bigl(S_{\text{bb}},\; C_{\max},\; C_q\bigr) \ge \text{min\_plasmid\_sim}$$

Queries that match at least one database plasmid yet fail this rule (such as chromosomes sharing
only a mobile cassette) are separated into
[`SearchHits.mobile_only_query_indices`][plong.search.SearchHits.mobile_only_query_indices].

Examples:
    Search query contigs against a Stage-2 `PanPlasmids` reference database:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.compact import Compactor
    from plong.extract import Extractor
    from plong.search import Searcher

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    ext = Extractor(gene_finder=GeneFinder(meta=True))
    db_pan = Compactor()(ext(Seqs.from_parts([b"ref_01 [topology=circular]"], [dna])))
    q_genomes = ext(Seqs.from_parts([b"query_01 [topology=linear]"], [dna]))

    hits = Searcher(min_prefilter_sim=0.0, min_gain=0.0)(q_genomes, db_pan)
    assert hits.plasmid_query_mask(1).tolist() == [True]
    assert len(hits.for_query("query_01")) == 1
    ```
"""

import time
from collections.abc import Callable
from dataclasses import field
from enum import IntFlag
from typing import Any, ClassVar, Self

import numpy as np
from baclib.graph.matching import SparseFAQ
from baclib.math.sparse import CSRMatrix, PlusTimes
from baclib.pipeline import Tool
from baclib.seq.genome import GeneEdge, Genomes
from baclib.seq.models import Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types

from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, Decomp, Decomps, Divergence, Divergences, PlasmidSummaries
from plong.extract import Plasmids
from plong.io import StageEvent


class SearchHitFlags(IntFlag):
    r"""Bit flags describing each query-vs-database hit in [`SearchHits`][plong.search.SearchHits].

    Attributes:
        NONE: No flags set.
        PLASMID_HIT: Hit satisfies both `min_plasmid_coverage` and `min_plasmid_sim`, classifying
            the query contig as a plasmid match.
        ASYMMETRIC_CONTAINMENT: One sequence is strongly contained inside the other
            ($C_{\max} \ge 0.80$ and $C_{\min} \le 0.60\,C_{\max}$).
        HAS_INVERSION: At least one strand inversion separates query and target gene order.
        IDENTICAL_ALLELES: All aligned coding alleles have zero nucleotide and indel differences.
        SHARED_CARGO: Collinear mobile-cargo similarity $S_{\text{cg}} \ge 0.25$.
        QUERY_IN_DB: Query sequence name already exists in the searched reference database.
    """

    NONE = 0
    PLASMID_HIT = 1 << 0
    ASYMMETRIC_CONTAINMENT = 1 << 1
    HAS_INVERSION = 1 << 2
    IDENTICAL_ALLELES = 1 << 3
    SHARED_CARGO = 1 << 4
    QUERY_IN_DB = 1 << 5


class SearchHit(View["SearchHits"]):
    r"""Read-only cursor for one query-vs-database hit in [`SearchHits`][plong.search.SearchHits].

    Attributes:
        query_index: 0-based index of the query contig in the searched input stream.
        target_index: 0-based index of the matched database plasmid in `targets`.
        query_name: Query contig name bytes.
        query_length_bp: Query contig length in base pairs.
        query_gene_count: Number of predicted genes on the query contig.
        query_is_circular: Whether the query contig is marked circular.
        matched_genes: Number of 1-to-1 aligned homologous genes.
        query_coverage: Fraction of query genes aligned ($C_q \in [0, 1]$).
        target_coverage: Fraction of target database plasmid genes aligned ($C_t \in [0, 1]$).
        flags: Active [`SearchHitFlags`][plong.search.SearchHitFlags] bitmask.
        decomp: Nested [`Decomp`][plong.compare.Decomp] structural similarity cursor.
        divergence: Nested [`Divergence`][plong.compare.Divergence] coding divergence cursor.
    """

    __slots__ = ()
    _batch: SearchHits
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    query_name: Column[bytes] = Column("query_names", bytes)
    query_length_bp: Column[int] = Column("query_lengths_bp", int)
    query_gene_count: Column[int] = Column("query_gene_counts", int)
    query_is_circular: Column[bool] = Column("query_circular", bool)
    matched_genes: Column[int] = Column("matched_genes", int)
    query_coverage: Column[float] = Column("query_coverages", float)
    target_coverage: Column[float] = Column("target_coverages", float)
    flags: Column[SearchHitFlags] = Column("flags", lambda v: SearchHitFlags(int(v)))
    decomp: Column[Decomp] = Column("decomps")
    divergence: Column[Divergence] = Column("divergences")

    @property
    def query_nodes(self) -> Types.Int32Array:
        r"""Zero-copy local query ORF indices aligned 1-to-1 with `target_nodes`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.query_nodes[off : off + int(self._batch.lengths[self._index])]

    @property
    def target_nodes(self) -> Types.Int32Array:
        r"""Zero-copy local database target ORF indices aligned 1-to-1 with `query_nodes`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.target_nodes[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of stored 1-to-1 aligned gene pairs (0 if alignments were omitted)."""
        return int(self._batch.lengths[self._index])


class SearchHits(RaggedBatch[SearchHit]):
    r"""Streamable query-vs-database hit table composing [`Decomps`][plong.compare.Decomps] and [`Divergences`][plong.compare.Divergences].

    Stores per-hit query metadata alongside shared database target summaries (`targets`) so hits can
    be streamed chunk-by-chunk into a `.bacz` file with `.to_store(...)` in constant memory.

    Attributes:
        query_indices: 0-based query contig indices.
        target_indices: 0-based database plasmid indices into `targets`.
        query_names: Per-hit query contig name bytes.
        query_lengths_bp: Per-hit query contig lengths in base pairs.
        query_gene_counts: Per-hit query gene counts.
        query_circular: Per-hit query circularity flags.
        matched_genes: Number of aligned homologous genes per hit.
        query_coverages: Aligned fraction of query genes $C_q$.
        target_coverages: Aligned fraction of target database plasmid genes $C_t$.
        flags: Packed [`SearchHitFlags`][plong.search.SearchHitFlags] bitmasks.
        decomps: Nested [`Decomps`][plong.compare.Decomps] batch aligned with rows.
        divergences: Nested [`Divergences`][plong.compare.Divergences] batch aligned with rows.
        query_nodes: Flat ragged array of local query gene indices.
        target_nodes: Flat ragged array of local target database gene indices.
        offsets: Row start offsets into `query_nodes` and `target_nodes`.
        lengths: Number of stored aligned gene pairs per row.
        targets: Shared [`PlasmidSummaries`][plong.compare.PlasmidSummaries] of the searched database.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("query_nodes", "target_nodes")
    _shared_fields: ClassVar[tuple[str, ...]] = ("targets",)
    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")

    query_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    target_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    query_names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    query_lengths_bp: Types.Int64Array = field(default_factory=lambda: Types.EMPTY_I64)
    query_gene_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    query_circular: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    matched_genes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    query_coverages: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    target_coverages: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    flags: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    decomps: Decomps = field(default_factory=Decomps.empty)
    divergences: Divergences = field(default_factory=Divergences.empty)
    query_nodes: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    target_nodes: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    targets: PlasmidSummaries = field(default_factory=PlasmidSummaries.empty)

    @property
    def num_targets(self) -> int:
        r"""Total number of plasmids in the searched Stage-2 database."""
        return len(self.targets)

    @property
    def target_names(self) -> Types.BytesArray:
        r"""Database plasmid names aligned to `target_indices`."""
        return (
            self.targets.names[self.target_indices] if (len(self) > 0 and len(self.targets) > 0) else Types.EMPTY_BYTES
        )

    @property
    def hit_query_indices(self) -> Types.UInt32Array:
        r"""Sorted unique query indices having at least one retained database hit."""
        return np.unique(self.query_indices).astype(np.uint32, copy=False) if len(self) > 0 else Types.EMPTY_U32

    @property
    def plasmid_query_indices(self) -> Types.UInt32Array:
        r"""Sorted unique query indices with at least one `SearchHitFlags.PLASMID_HIT` match."""
        if len(self) == 0:
            return Types.EMPTY_U32
        mask = (self.flags & np.uint8(SearchHitFlags.PLASMID_HIT)) != np.uint8(0)
        return (
            np.unique(self.query_indices[mask]).astype(np.uint32, copy=False) if bool(np.any(mask)) else Types.EMPTY_U32
        )

    @property
    def mobile_only_query_indices(self) -> Types.UInt32Array:
        r"""Sorted unique query indices that matched database hits only below the plasmid threshold."""
        hit_q = self.hit_query_indices
        if len(hit_q) == 0:
            return Types.EMPTY_U32
        pl_q = self.plasmid_query_indices
        if len(pl_q) == 0:
            return hit_q
        return np.setdiff1d(hit_q, pl_q, assume_unique=True).astype(np.uint32, copy=False)

    @property
    def in_db_query_indices(self) -> Types.UInt32Array:
        r"""Sorted unique query indices whose sequence name already appeared in the searched database."""
        if len(self) == 0:
            return Types.EMPTY_U32
        mask = (self.flags & np.uint8(SearchHitFlags.QUERY_IN_DB)) != np.uint8(0)
        return (
            np.unique(self.query_indices[mask]).astype(np.uint32, copy=False) if bool(np.any(mask)) else Types.EMPTY_U32
        )

    def plasmid_query_mask(self, n_queries: int) -> Types.BoolArray:
        r"""Build a length-`n_queries` boolean mask marking queries with at least one `PLASMID_HIT`.

        Args:
            n_queries: Total number of query contigs in the searched input batch.

        Returns:
            Boolean mask of length `n_queries`.

        Raises:
            ValueError: If `n_queries` is negative.
            IndexError: If any hit's `query_index` is outside `range(n_queries)`.
        """
        if n_queries < 0:
            raise ValueError(f"n_queries must be >= 0, got {n_queries}.")
        mask = np.zeros(n_queries, dtype=np.bool_)
        pl_q = self.plasmid_query_indices
        if len(pl_q) > 0:
            if int(pl_q[-1]) >= n_queries:
                raise IndexError(f"Query index {int(pl_q[-1])} out of bounds for n_queries={n_queries}.")
            mask[pl_q] = True
        return mask

    def for_query(self, query: int | str | bytes) -> Self:
        r"""Return all retained hits belonging to one query index or contig name.

        Args:
            query: 0-based query integer index, UTF-8 string name, or raw name bytes.

        Returns:
            Sliced [`SearchHits`][plong.search.SearchHits] batch (empty if `query` has no hits).

        Raises:
            ValueError: If an integer `query` index is negative.
        """
        if isinstance(query, (int, np.integer)):
            idx = int(query)
            if idx < 0:
                raise ValueError(f"Query index must be >= 0, got {idx}.")
            if len(self) == 0:
                return self[np.zeros(0, dtype=np.bool_)]
            return self[self.query_indices == np.uint32(idx)]
        raw = query.encode("utf-8") if isinstance(query, str) else bytes(query)
        if len(self) == 0 or len(raw) > self.query_names.dtype.itemsize or b"\x00" in raw:
            return self[np.zeros(0, dtype=np.bool_)]
        return self[self.query_names == np.bytes_(raw)]


class Searcher(Tool[tuple[Genomes, PanPlasmids], SearchHits]):
    r"""Bipartite query search tool matching Stage-1 [`Genomes`][baclib.seq.genome.Genomes] against [`PanPlasmids`][plong.compact.PanPlasmids].

    Bind a fixed database with `.bind_targets(db_pan)` to chain after [`Extractor`][plong.extract.Extractor]
    or stream large FASTA files directly to disk with `.to_store(...)`.

    Attributes:
        min_aa_identity: Minimum amino-acid identity in [0, 1] when aligning novel query proteins
            against the database protein catalog.
        min_aa_coverage: Minimum bidirectional alignment span coverage in [0, 1].
        max_homologs: Maximum homologous database proteins kept per novel query protein (0 disables cap).
        keyframe_similarity: Minimum protein similarity in [0, 1] when encoding matched query DNA
            alleles for codon divergence.
        prior_purity: Neutral conservation weight $p_0 \in [0, 1]$ assigned to unmatched novel query
            proteins so non-plasmid contigs keep real denominator mass.
        min_plasmid_coverage: Minimum aligned query-gene fraction $C_q \in [0, 1]$ required to set
            [`SearchHitFlags.PLASMID_HIT`][plong.search.SearchHitFlags].
        min_plasmid_sim: Minimum $\max(S_{\text{bb}}, C_{\max}, C_q) \in [0, 1]$ required alongside
            `min_plasmid_coverage` to set `PLASMID_HIT`.
        min_prefilter_sim: Minimum bipartite max-containment overlap in [0, 1] for candidate screening.
        max_candidates: Maximum candidate database plasmids aligned per query (0 disables cap).
        conservation_floor: Minimum effective conservation floor $c_{\text{floor}} \in [0, 1]$ during screening.
        node_weight: Weight $\lambda_n \ge 0$ on gene similarity in [`SparseFAQ`][baclib.graph.matching.SparseFAQ].
        edge_weight: Weight $\lambda_e \ge 0$ on synteny preservation in [`SparseFAQ`][baclib.graph.matching.SparseFAQ].
        min_gain: Minimum marginal `SparseFAQ` gain required to match an isolated gene pair.
        max_iter: Maximum [Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm) iterations per pair.
        tol: Convergence tolerance on relative objective change in `SparseFAQ`.
        min_similarity: Minimum post-alignment $\max(S_{\text{bb}}, C_{\max}, S_{\text{cg}}, C_q, C_t)$
            required to retain a hit.
        min_matched_genes: Minimum aligned homologous gene pairs required to retain a hit.
        kappa: [Kimura two-parameter](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#K80_model_(Kimura_1980))
            transition/transversion ratio for Modified Nei-Gojobori (`None` estimates empirically).
        jukes_cantor: Whether to apply [Jukes-Cantor](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969))
            multiple-hit correction to $d_N$ and $d_S$.
        store_alignments: Whether to persist ragged 1-to-1 `(query_nodes, target_nodes)` index arrays.
    """

    _ASYM_MIN_CONTAINMENT: ClassVar[float] = 0.80
    _ASYM_MAX_RATIO: ClassVar[float] = 0.60
    _SHARED_CARGO_MIN: ClassVar[float] = 0.25

    min_aa_identity: float = 0.35
    min_aa_coverage: float = 0.70
    max_homologs: int = 64
    keyframe_similarity: float = 0.80
    prior_purity: float = 0.50
    min_plasmid_coverage: float = 0.50
    min_plasmid_sim: float = 0.30
    min_prefilter_sim: float = 0.05
    max_candidates: int = 128
    conservation_floor: float = 0.15
    node_weight: float = 1.0
    edge_weight: float = 1.0
    min_gain: float = 0.25
    max_iter: int = 30
    tol: float = 1e-6
    min_similarity: float = 0.0
    min_matched_genes: int = 1
    kappa: float | None = 2.0
    jukes_cantor: bool = True
    store_alignments: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_aa_identity <= 1.0):
            raise ValueError(f"min_aa_identity must be in [0.0, 1.0], got {self.min_aa_identity}.")
        if not (0.0 <= self.min_aa_coverage <= 1.0):
            raise ValueError(f"min_aa_coverage must be in [0.0, 1.0], got {self.min_aa_coverage}.")
        if self.max_homologs < 0:
            raise ValueError(f"max_homologs must be >= 0, got {self.max_homologs}.")
        if not (0.0 <= self.keyframe_similarity <= 1.0):
            raise ValueError(f"keyframe_similarity must be in [0.0, 1.0], got {self.keyframe_similarity}.")
        if not (0.0 <= self.prior_purity <= 1.0):
            raise ValueError(f"prior_purity must be in [0.0, 1.0], got {self.prior_purity}.")
        if not (0.0 <= self.min_plasmid_coverage <= 1.0):
            raise ValueError(f"min_plasmid_coverage must be in [0.0, 1.0], got {self.min_plasmid_coverage}.")
        if not (0.0 <= self.min_plasmid_sim <= 1.0):
            raise ValueError(f"min_plasmid_sim must be in [0.0, 1.0], got {self.min_plasmid_sim}.")
        if not (0.0 <= self.min_prefilter_sim <= 1.0):
            raise ValueError(f"min_prefilter_sim must be in [0.0, 1.0], got {self.min_prefilter_sim}.")
        if self.max_candidates < 0:
            raise ValueError(f"max_candidates must be >= 0, got {self.max_candidates}.")
        if not (0.0 <= self.conservation_floor <= 1.0):
            raise ValueError(f"conservation_floor must be in [0.0, 1.0], got {self.conservation_floor}.")
        if self.node_weight < 0.0 or self.edge_weight < 0.0 or self.min_gain < 0.0:
            raise ValueError("node_weight, edge_weight, and min_gain must be >= 0.0.")
        if self.max_iter < 1 or self.tol < 0.0:
            raise ValueError(f"max_iter must be >= 1 and tol >= 0.0, got ({self.max_iter}, {self.tol}).")
        if not (0.0 <= self.min_similarity <= 1.0) or self.min_matched_genes < 0:
            raise ValueError("min_similarity must be in [0.0, 1.0] and min_matched_genes >= 0.")
        if self.kappa is not None and not (np.isfinite(self.kappa) and self.kappa > 0.0):
            raise ValueError(f"kappa must be a finite positive float or None, got {self.kappa}.")
        super().__post_init__()

    @staticmethod
    def _contig_topology(
        graphs: Genomes[Any] | PanPlasmids,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.BoolArray, Types.Int32Array]:
        m, total_v = len(graphs), graphs.total_nodes
        if total_v == 0:
            return (
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_BOOL,
                np.zeros(m, dtype=np.int32),
            )
        n_s, n_e = int(graphs.node_offsets[0]), int(graphs.node_offsets[-1])
        act_contig = graphs.contig_indices[n_s:n_e]
        pl_id_of_orf = np.repeat(np.arange(m, dtype=np.int32), graphs.node_lengths)
        c_starts = np.r_[
            0, np.flatnonzero((pl_id_of_orf[1:] != pl_id_of_orf[:-1]) | (act_contig[1:] != act_contig[:-1])) + 1
        ]
        c_lens = np.diff(np.r_[c_starts, total_v]).astype(np.int32)
        orf_contig_id = np.repeat(np.arange(len(c_lens), dtype=np.int32), c_lens)
        orf_contig_rank = (np.arange(total_v, dtype=np.int32) - np.repeat(c_starts, c_lens)).astype(np.int32)
        orf_contig_len = np.repeat(c_lens, c_lens)
        plasmid_n_contigs = np.bincount(pl_id_of_orf[c_starts], minlength=m).astype(np.int32)
        contig_is_circular = graphs.circular[pl_id_of_orf] & (plasmid_n_contigs[pl_id_of_orf] == 1)
        return orf_contig_id, orf_contig_rank, orf_contig_len, contig_is_circular, plasmid_n_contigs

    def _prefilter_bipartite(
        self,
        query_genomes: Plasmids,
        q_prot_ids: Types.UInt32Array,
        q_prot_cons: Types.Float64Array,
        db_pan: PanPlasmids,
        db_prot_cons: Types.Float64Array,
        h_db_eff: CSRMatrix,
        h_q_to_db: CSRMatrix,
        u_novel: int,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        m_q, m_db = len(query_genomes), len(db_pan)
        u_db = db_pan.num_proteins
        u_total = u_db + u_novel
        if (
            m_q == 0
            or m_db == 0
            or query_genomes.total_nodes == 0
            or db_pan.total_nodes == 0
            or u_db == 0
            or h_q_to_db.nnz == 0
        ):
            return Types.EMPTY_U32, Types.EMPTY_U32

        q_pl = np.repeat(np.arange(m_q, dtype=np.uint64), query_genomes.node_lengths)
        uniq_q = np.unique((q_pl << np.uint64(32)) | q_prot_ids.astype(np.uint64))
        q_rows = (uniq_q >> np.uint64(32)).astype(np.int32)
        q_cols = (uniq_q & np.uint64(0xFFFFFFFF)).astype(np.int32)
        w_q = np.maximum(q_prot_cons, float(self.conservation_floor))
        b_q = CSRMatrix.from_coo(m_q, u_total, q_rows, q_cols, w_q[q_cols], dup_op="max")

        db_p = db_pan.active_protein_ids
        db_pl = np.repeat(np.arange(m_db, dtype=np.uint64), db_pan.node_lengths)
        uniq_db = np.unique((db_pl << np.uint64(32)) | db_p.astype(np.uint64))
        db_rows = (uniq_db >> np.uint64(32)).astype(np.int32)
        db_cols = (uniq_db & np.uint64(0xFFFFFFFF)).astype(np.int32)
        w_db = np.maximum(db_prot_cons, float(self.conservation_floor))
        b_db = CSRMatrix.from_coo(m_db, u_db, db_rows, db_cols, w_db[db_cols], dup_op="max")

        bh_db = PlusTimes.spgemm(b_db, h_db_eff)
        db_norms = (b_db * bh_db).row_sums()
        h_q_diag = h_db_eff if u_novel == 0 else CSRMatrix.bmat([[h_db_eff, None], [None, CSRMatrix.eye(u_novel)]])
        q_norms = (b_q * PlusTimes.spgemm(b_q, h_q_diag)).row_sums()

        qh = PlusTimes.spgemm(b_q, h_q_to_db)
        sim_ov = PlusTimes.spgemm(qh, b_db.T, drop_diagonal=False).normalize_similarity(
            q_norms,
            db_norms,
            metric="max_containment",
            threshold=self.min_prefilter_sim,
            max_keep=self.max_candidates,
            drop_diagonal=False,
        )
        if sim_ov.nnz == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32
        cand_q = np.repeat(np.arange(m_q, dtype=np.uint32), np.diff(sim_ov.indptr))
        cand_t = sim_ov.indices.astype(np.uint32, copy=False)
        return cand_q, cand_t

    @staticmethod
    def _mass_vectors(
        graphs: Genomes[Any] | PanPlasmids, act_cons: Types.Float64Array
    ) -> tuple[Types.Float64Array, Types.Float64Array]:
        m = len(graphs)
        if graphs.total_nodes == 0:
            return np.zeros(m, dtype=np.float64), np.zeros(m, dtype=np.float64)
        pl_id = np.repeat(np.arange(m, dtype=np.int32), graphs.node_lengths)
        return (
            np.bincount(pl_id, weights=act_cons, minlength=m),
            np.bincount(pl_id, weights=np.clip(1.0 - act_cons, 0.0, 1.0), minlength=m),
        )

    def _decompose_bipartite(
        self,
        query_genomes: Plasmids,
        q_prot_ids: Types.UInt32Array,
        q_act_cons: Types.Float64Array,
        q_masses: tuple[Types.Float64Array, Types.Float64Array],
        db_pan: PanPlasmids,
        db_act_cons: Types.Float64Array,
        db_masses: tuple[Types.Float64Array, Types.Float64Array],
        h_q_to_db: CSRMatrix,
        cand_q: Types.UInt32Array,
        cand_t: Types.UInt32Array,
        q_nodes: Types.Int32Array,
        t_nodes: Types.Int32Array,
        lengths: Types.Int32Array,
    ) -> tuple[Decomps, Types.UInt32Array, Types.UInt32Array]:
        q_bb_masses, q_cg_masses = q_masses
        db_bb_masses, db_cg_masses = db_masses
        k = len(lengths)
        q_cid, q_crank, q_clen, q_ccirc, q_n_contigs = self._contig_topology(query_genomes)
        t_cid, t_crank, t_clen, t_ccirc, t_n_contigs = self._contig_topology(db_pan)

        q_strands = np.where(query_genomes.active_intervals.strands < 0, np.int8(-1), np.int8(1)).astype(np.int8)
        t_strands = np.where(db_pan.active_intervals.strands < 0, np.int8(-1), np.int8(1)).astype(np.int8)
        q_rel_offs = (query_genomes.node_offsets - query_genomes.node_offsets[0]).astype(np.uint32)
        t_rel_offs = (db_pan.node_offsets - db_pan.node_offsets[0]).astype(np.uint32)

        pair_ids = np.repeat(np.arange(k, dtype=np.int32), lengths)
        gq = (q_rel_offs[cand_q[pair_ids]] + q_nodes.astype(np.uint32)).astype(np.uint32)
        gt = (t_rel_offs[cand_t[pair_ids]] + t_nodes.astype(np.uint32)).astype(np.uint32)
        n_orth = len(gq)
        if n_orth == 0:
            zf, zu = np.zeros(k, dtype=np.float32), np.zeros(k, dtype=np.uint32)
            ind0 = (q_n_contigs[cand_q] + t_n_contigs[cand_t]).astype(np.uint32)
            return Decomps(zf, zf, zf, zf, zf, zu, ind0), Types.EMPTY_U32, Types.EMPTY_U32

        cq_glob, ct_glob = q_cid[gq], t_cid[gt]
        sigma = (q_strands[gq] * t_strands[gt]).astype(np.int8)

        t_order = np.lexsort((t_nodes, ct_glob, pair_ids))
        tp_s, tc_s = pair_ids[t_order], ct_glob[t_order]
        t_starts = np.r_[0, np.flatnonzero(~((tp_s[1:] == tp_s[:-1]) & (tc_s[1:] == tc_s[:-1]))) + 1]
        t_sizes = np.diff(np.r_[t_starts, n_orth]).astype(np.int32)
        rank_t = np.empty(n_orth, dtype=np.int32)
        t_contig_matched = np.empty(n_orth, dtype=np.int32)
        rank_t[t_order] = (np.arange(n_orth, dtype=np.int32) - np.repeat(t_starts, t_sizes)).astype(np.int32)
        t_contig_matched[t_order] = np.repeat(t_sizes, t_sizes)

        indels_q = Comparator._count_side_indel_blocks(
            pair_ids, cq_glob, q_crank[gq], q_clen[gq], q_ccirc[gq], q_n_contigs, cand_q, k
        )
        indels_t = Comparator._count_side_indel_blocks(
            tp_s, tc_s, t_crank[gt[t_order]], t_clen[gt[t_order]], t_ccirc[gt[t_order]], t_n_contigs, cand_t, k
        )
        indel_blocks = (indels_q + indels_t).astype(np.uint32)

        q_same = (pair_ids[1:] == pair_ids[:-1]) & (cq_glob[1:] == cq_glob[:-1])
        q_starts = np.r_[0, np.flatnonzero(~q_same) + 1]
        q_ends = np.r_[q_starts[1:], n_orth]
        q_sizes = (q_ends - q_starts).astype(np.int32)
        q_grp_of = np.repeat(np.arange(len(q_starts), dtype=np.int32), q_sizes)

        lin_a = np.flatnonzero(q_same).astype(np.int32)
        lin_b = lin_a + np.int32(1)
        wrap_mask = q_ccirc[gq[q_starts]] & (q_sizes >= 2)
        wrap_a, wrap_b = (q_ends[wrap_mask] - 1).astype(np.int32), q_starts[wrap_mask].astype(np.int32)
        step_a = np.concatenate([lin_a, wrap_a]) if len(wrap_a) > 0 else lin_a
        step_b = np.concatenate([lin_b, wrap_b]) if len(wrap_a) > 0 else lin_b
        step_grp = (
            np.concatenate([q_grp_of[lin_a], np.flatnonzero(wrap_mask).astype(np.int32)])
            if len(wrap_a) > 0
            else q_grp_of[lin_a]
        )

        deg_ind, col_ind = np.zeros(n_orth, dtype=np.float64), np.zeros(n_orth, dtype=np.float64)
        pair_steps, pair_col = np.zeros(k, dtype=np.float64), np.zeros(k, dtype=np.float64)
        inversions = np.zeros(k, dtype=np.uint32)
        if len(step_a) > 0:
            exp_lin = rank_t[step_a] + sigma[step_a].astype(np.int32)
            exp_cyc = np.mod(exp_lin, np.maximum(t_contig_matched[step_a], 1))
            xi_f = (
                (ct_glob[step_a] == ct_glob[step_b])
                & (sigma[step_a] == sigma[step_b])
                & (rank_t[step_b] == np.where(t_ccirc[gt[step_a]], exp_cyc, exp_lin))
            ).astype(np.float64)
            np.add.at(deg_ind, step_a, 1.0)
            np.add.at(deg_ind, step_b, 1.0)
            np.add.at(col_ind, step_a, xi_f)
            np.add.at(col_ind, step_b, xi_f)
            step_pairs = pair_ids[step_a]
            pair_steps = np.bincount(step_pairs, minlength=k).astype(np.float64)
            pair_col = np.bincount(step_pairs, weights=xi_f, minlength=k).astype(np.float64)
            sign_chg = sigma[step_a] != sigma[step_b]
            if bool(np.any(sign_chg)):
                grp_inv = (np.bincount(step_grp[sign_chg], minlength=len(q_starts)) + 1) // 2
                inversions = np.bincount(pair_ids[q_starts], weights=grp_inv, minlength=k).astype(np.uint32)

        has_deg = deg_ind > 0.0
        xi_ratio = np.where(has_deg, col_ind / np.where(has_deg, deg_ind, 1.0), 0.0)
        single_orf_pair = (query_genomes.node_lengths[cand_q[pair_ids]] == 1) & (
            db_pan.node_lengths[cand_t[pair_ids]] == 1
        )
        xi_bar_bb = np.where(has_deg, xi_ratio, np.where(single_orf_pair, 1.0, 0.0))
        xi_bar_cargo = np.where(has_deg, xi_ratio, 0.0)

        h_vals = Comparator._lookup_homology(h_q_to_db, q_prot_ids[gq], db_pan.active_protein_ids[gt])
        cq_w, ct_w = q_act_cons[gq], db_act_cons[gt]
        bb_factor = h_vals * (0.5 + 0.5 * xi_bar_bb)
        ov_bb = np.bincount(pair_ids, weights=np.sqrt(cq_w * ct_w) * bb_factor, minlength=k)
        ov_q = np.bincount(pair_ids, weights=cq_w * bb_factor, minlength=k)
        ov_t = np.bincount(pair_ids, weights=ct_w * bb_factor, minlength=k)

        wb_q, wb_t = q_bb_masses[cand_q], db_bb_masses[cand_t]
        wb_sum = wb_q + wb_t
        backbone_sims = np.clip(
            np.where(wb_sum > 0.0, (2.0 * ov_bb) / np.where(wb_sum > 0.0, wb_sum, 1.0), 0.0), 0.0, 1.0
        ).astype(np.float32)
        cont_q = np.clip(np.where(wb_q > 0.0, ov_q / np.where(wb_q > 0.0, wb_q, 1.0), 0.0), 0.0, 1.0)
        cont_t = np.clip(np.where(wb_t > 0.0, ov_t / np.where(wb_t > 0.0, wb_t, 1.0), 0.0), 0.0, 1.0)

        ov_cargo = np.bincount(
            pair_ids,
            weights=np.sqrt(np.clip(1.0 - cq_w, 0.0, 1.0) * np.clip(1.0 - ct_w, 0.0, 1.0)) * h_vals * xi_bar_cargo,
            minlength=k,
        )
        wc_sum = q_cg_masses[cand_q] + db_cg_masses[cand_t]
        cargo_sims = np.clip(
            np.where(wc_sum > 0.0, (2.0 * ov_cargo) / np.where(wc_sum > 0.0, wc_sum, 1.0), 0.0), 0.0, 1.0
        ).astype(np.float32)

        single_gene = (lengths == 1) & ((query_genomes.node_lengths[cand_q] == 1) | (db_pan.node_lengths[cand_t] == 1))
        synteny_sims = np.clip(
            np.where(
                pair_steps > 0.0,
                pair_col / np.where(pair_steps > 0.0, pair_steps, 1.0),
                np.where(single_gene, 1.0, 0.0),
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        decomps = Decomps(
            backbone_sims=backbone_sims,
            containments=np.maximum(cont_q, cont_t).astype(np.float32),
            min_containments=np.minimum(cont_q, cont_t).astype(np.float32),
            cargo_sims=cargo_sims,
            synteny_sims=synteny_sims,
            inversions=inversions,
            indel_blocks=indel_blocks,
        )
        return decomps, gq, gt

    def _compute_bipartite_divergence(
        self,
        q_unique_dna: Seqs[Any],
        q_local_allele_ids: Types.UInt32Array,
        db_pan: PanPlasmids,
        gq: Types.UInt32Array,
        gt: Types.UInt32Array,
        lengths: Types.Int32Array,
    ) -> tuple[Divergences, int]:
        k = len(lengths)
        if k == 0:
            return Divergences.empty(), 0
        if len(gq) == 0 or len(db_pan.alleles) == 0:
            zu, zf, nf = (
                np.zeros(k, dtype=np.uint32),
                np.zeros(k, dtype=np.float32),
                np.full(k, np.nan, dtype=np.float32),
            )
            return Divergences(zu, zu, zu, zf, zf, nf, nf, nf), 0

        qloc = q_local_allele_ids[gq]
        at = db_pan.active_allele_ids[gt]
        used_qloc, inv_used = np.unique(qloc, return_inverse=True)
        _, first_occ = np.unique(inv_used, return_index=True)
        hints = at[first_occ].astype(np.int32)
        temp_alleles = db_pan.alleles.append(
            q_unique_dna[used_qloc.astype(np.int32)],
            keyframe_hints=hints,
            min_aa_identity=self.keyframe_similarity,
        )
        aq = (np.uint32(len(db_pan.alleles)) + inv_used.astype(np.uint32)).astype(np.uint32)
        uniq_keys, inv = np.unique(
            (aq.astype(np.uint64) << np.uint64(32)) | at.astype(np.uint64),
            return_inverse=True,
        )
        div = temp_alleles.pairwise_divergence(
            (uniq_keys >> np.uint64(32)).astype(np.uint32),
            (uniq_keys & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            kappa=self.kappa,
            jukes_cantor=False,
        )
        pids = np.repeat(np.arange(k, dtype=np.int32), lengths)
        aligned_codons = np.rint(Comparator._bin_sum(pids, div.aligned_codons, inv, k)).astype(np.uint32)
        nt_diffs = np.rint(Comparator._bin_sum(pids, div.nt_diffs, inv, k)).astype(np.uint32)
        indel_bp = np.rint(Comparator._bin_sum(pids, div.indel_bp, inv, k)).astype(np.uint32)
        syn_d = Comparator._bin_sum(pids, div.syn_diffs, inv, k)
        nonsyn_d = Comparator._bin_sum(pids, div.nonsyn_diffs, inv, k)
        syn_s = Comparator._bin_sum(pids, div.syn_sites, inv, k)
        nonsyn_s = Comparator._bin_sum(pids, div.nonsyn_sites, inv, k)

        dn = Comparator._finalize_rate(nonsyn_d, nonsyn_s, aligned_codons, jukes_cantor=self.jukes_cantor)
        ds = Comparator._finalize_rate(syn_d, syn_s, aligned_codons, jukes_cantor=self.jukes_cantor)
        aligned_bp = 3.0 * aligned_codons.astype(np.float64)
        denom = aligned_bp + indel_bp.astype(np.float64)
        num = np.maximum(0.0, aligned_bp - nt_diffs.astype(np.float64))
        anis = np.where(denom > 0.0, np.clip(num / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0), np.nan).astype(
            np.float32
        )
        return (
            Divergences(
                aligned_codons=aligned_codons,
                nt_diffs=nt_diffs,
                indel_bp=indel_bp,
                syn_diffs=syn_d.astype(np.float32),
                nonsyn_diffs=nonsyn_d.astype(np.float32),
                dn=dn,
                ds=ds,
                anis=anis,
            ),
            len(uniq_keys),
        )

    def __call__(
        self,
        queries: Plasmids,
        targets: PanPlasmids,
        /,
        *,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> SearchHits:
        r"""Search Stage-1 [`Genomes`][baclib.seq.genome.Genomes] (`queries`) against a Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database.

        Args:
            queries: Query [`Genomes`][baclib.seq.genome.Genomes] batch.
            targets: Reference Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database.
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records after
                each internal step.
            on_progress: Optional callback receiving progress strings across stages and homology tiles.

        Returns:
            Streamable [`SearchHits`][plong.search.SearchHits] table sorted by query index,
            `PLASMID_HIT` status, query coverage, and backbone similarity.

        Raises:
            TypeError: If `queries` is not `Genomes` or `targets` is not `PanPlasmids`.
        """
        if not isinstance(queries, Genomes):
            raise TypeError(f"Searcher queries must be a Genomes batch, got {type(queries).__name__}.")
        if not isinstance(targets, PanPlasmids):
            raise TypeError(f"Searcher targets must be a Stage-2 PanPlasmids batch, got {type(targets).__name__}.")

        t0 = time.perf_counter()
        if on_progress is not None:
            on_progress("ingest · checking query plasmids against Stage-2 database...")
        query_genomes, db_pan = queries, targets
        m_q, m_db = len(query_genomes), len(db_pan)

        already_in_db = (
            db_pan.key_index().lookup_batch(query_genomes.names) >= 0
            if (m_q > 0 and m_db > 0)
            else np.zeros(m_q, dtype=np.bool_)
        )

        StageEvent.emit(
            on_stage,
            "ingest",
            t0,
            {
                "n_queries": m_q,
                "n_query_orfs": query_genomes.total_nodes,
                "n_db_plasmids": m_db,
                "n_db_proteins": db_pan.num_proteins,
            },
        )

        u_db = db_pan.num_proteins
        h_db_eff = Comparator._effective_homology(db_pan)
        db_prot_cons = (
            db_pan.protein_conservation.astype(np.float64)
            if len(db_pan.protein_conservation) == u_db
            else np.ones(u_db, dtype=np.float64)
        )
        db_act_cons = db_prot_cons[db_pan.active_protein_ids] if db_pan.total_nodes > 0 else Types.EMPTY_F64
        db_bb_f64, db_cg_f64 = self._mass_vectors(db_pan, db_act_cons)
        target_summaries = PlasmidSummaries.from_pan(db_pan, db_bb_f64.astype(np.float32))

        t0 = time.perf_counter()
        n_cand, n_fast, n_dp = 0, 0, 0
        if query_genomes.total_nodes > 0:
            q_unique_dna, q_local_allele_ids, _ = query_genomes.active_seqs.deduplicate()
            _, first_pos = np.unique(q_local_allele_ids, return_index=True)
            q_allele_prots = query_genomes.translate()[first_pos.astype(np.int32)]
            base_prots = db_pan.proteins if u_db > 0 else None
            merged_prots, q_ap_ids, _ = q_allele_prots.deduplicate(base=base_prots)
            q_prot_ids = q_ap_ids[q_local_allele_ids]
            u_total = len(merged_prots)
            u_novel = u_total - u_db
            if u_novel == 0:
                h_novel_to_db = CSRMatrix.empty(0, u_db)
                h_q_to_db = h_db_eff
            elif u_db == 0:
                h_novel_to_db = CSRMatrix.empty(u_novel, 0)
                h_q_to_db = CSRMatrix.empty(u_total, 0)
            else:
                h_novel_to_db, n_cand, n_fast, n_dp = Compactor.build_homology_matrix(
                    merged_prots[u_db:],
                    db_pan.proteins,
                    min_aa_identity=self.min_aa_identity,
                    min_aa_coverage=self.min_aa_coverage,
                    max_homologs=self.max_homologs,
                    include_diagonal=False,
                    on_progress=on_progress,
                )
                h_q_to_db = CSRMatrix.bmat([[h_db_eff], [h_novel_to_db]])

            novel_cons = np.full(u_novel, float(self.prior_purity), dtype=np.float64)
            if h_novel_to_db.nnz > 0:
                nr = np.repeat(np.arange(u_novel, dtype=np.int32), np.diff(h_novel_to_db.indptr))
                nv = h_novel_to_db.values * db_prot_cons[h_novel_to_db.indices]
                novel_cons[np.diff(h_novel_to_db.indptr) > 0] = 0.0
                np.maximum.at(novel_cons, nr, nv)
            q_prot_cons = np.concatenate([db_prot_cons, novel_cons]) if u_db > 0 else novel_cons
            q_act_cons = q_prot_cons[q_prot_ids]
        else:
            q_unique_dna, q_local_allele_ids, q_prot_ids = Seqs.empty(), Types.EMPTY_U32, Types.EMPTY_U32
            u_novel, h_q_to_db = 0, CSRMatrix.empty(u_db, u_db)
            q_prot_cons, q_act_cons = db_prot_cons, Types.EMPTY_F64

        q_bb_f64, q_cg_f64 = self._mass_vectors(query_genomes, q_act_cons)

        StageEvent.emit(
            on_stage,
            "homology",
            t0,
            {
                "n_novel_proteins": u_novel,
                "n_candidates": n_cand,
                "n_fastpath": n_fast,
                "n_aligned": n_dp,
                "cross_nnz": h_q_to_db.nnz,
            },
        )

        t0 = time.perf_counter()
        cand_q, cand_t = self._prefilter_bipartite(
            query_genomes, q_prot_ids, q_prot_cons, db_pan, db_prot_cons, h_db_eff, h_q_to_db, u_novel
        )
        StageEvent.emit(on_stage, "prefilter", t0, {"n_queries": m_q, "n_candidates": len(cand_q)})
        if len(cand_q) == 0:
            return SearchHits(targets=target_summaries)

        t0 = time.perf_counter()
        faq = SparseFAQ(
            max_iter=self.max_iter,
            tol=self.tol,
            min_gain=self.min_gain,
            node_weight=self.node_weight,
            edge_weight=self.edge_weight,
            use_edge_weights=False,
            ignore_zero_labels=False,
        )
        matchings = faq(
            query_genomes,
            targets=db_pan,
            candidates=(cand_q, cand_t),
            query_labels=q_prot_ids,
            target_labels=db_pan.active_protein_ids,
            label_similarity=h_q_to_db,
            query_node_weights=np.sqrt(np.clip(q_act_cons, 0.0, 1.0)),
            target_node_weights=np.sqrt(np.clip(db_act_cons, 0.0, 1.0)),
            edge_mask=int(GeneEdge._match_mask),
        )
        cand_q, cand_t, q_nodes, t_nodes, offsets, lengths = Comparator._compact_matchings(
            matchings, matchings.lengths >= np.int32(self.min_matched_genes)
        )
        StageEvent.emit(on_stage, "align", t0, {"n_aligned_pairs": len(cand_q), "n_matched_orthologs": len(q_nodes)})
        if len(cand_q) == 0:
            return SearchHits(targets=target_summaries)

        t0 = time.perf_counter()
        decomps, gq, gt = self._decompose_bipartite(
            query_genomes,
            q_prot_ids,
            q_act_cons,
            (q_bb_f64, q_cg_f64),
            db_pan,
            db_act_cons,
            (db_bb_f64, db_cg_f64),
            h_q_to_db,
            cand_q,
            cand_t,
            q_nodes,
            t_nodes,
            lengths,
        )
        q_gene_counts = query_genomes.node_lengths.astype(np.uint32)
        db_gene_counts = db_pan.node_lengths.astype(np.uint32)
        query_coverages = np.clip(
            lengths.astype(np.float64) / np.maximum(q_gene_counts[cand_q], np.uint32(1)).astype(np.float64), 0.0, 1.0
        ).astype(np.float32)
        target_coverages = np.clip(
            lengths.astype(np.float64) / np.maximum(db_gene_counts[cand_t], np.uint32(1)).astype(np.float64), 0.0, 1.0
        ).astype(np.float32)

        if self.min_similarity > 0.0:
            best_score = np.maximum(
                np.maximum(decomps.backbone_sims, decomps.containments),
                np.maximum(decomps.cargo_sims, np.maximum(query_coverages, target_coverages)),
            )
            keep_s = best_score >= np.float32(self.min_similarity)
            if not bool(np.all(keep_s)):
                if not bool(np.any(keep_s)):
                    StageEvent.emit(on_stage, "decompose", t0, {"n_retained_hits": 0})
                    return SearchHits(targets=target_summaries)
                n_keep = keep_s[np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)]
                cand_q, cand_t, lengths = cand_q[keep_s], cand_t[keep_s], lengths[keep_s]
                q_nodes, t_nodes, gq, gt = q_nodes[n_keep], t_nodes[n_keep], gq[n_keep], gt[n_keep]
                offsets = SearchHits.lengths_to_offsets(lengths)
                decomps = decomps[keep_s]
                query_coverages = query_coverages[keep_s]
                target_coverages = target_coverages[keep_s]

        is_plasmid_hit = (
            (q_gene_counts[cand_q] > np.uint32(0))
            & (query_coverages >= np.float32(self.min_plasmid_coverage))
            & (
                np.maximum(np.maximum(decomps.backbone_sims, decomps.containments), query_coverages)
                >= np.float32(self.min_plasmid_sim)
            )
        )
        order = np.lexsort((cand_t, -decomps.backbone_sims, -query_coverages, -is_plasmid_hit.astype(np.int8), cand_q))
        if not bool(np.array_equal(order, np.arange(len(order)))):
            new_lengths = lengths[order]
            new_offs = SearchHits.lengths_to_offsets(new_lengths)
            total_orth = int(new_lengths.sum())
            if total_orth > 0:
                dst_pair = np.repeat(np.arange(len(order), dtype=np.int32), new_lengths)
                local_pos = np.arange(total_orth, dtype=np.int32) - new_offs[dst_pair]
                src_idx = offsets[order[dst_pair]] + local_pos
                q_nodes, t_nodes, gq, gt = q_nodes[src_idx], t_nodes[src_idx], gq[src_idx], gt[src_idx]
            cand_q, cand_t = cand_q[order], cand_t[order]
            lengths, offsets = new_lengths, new_offs
            decomps = decomps[order]
            query_coverages, target_coverages = query_coverages[order], target_coverages[order]
            is_plasmid_hit = is_plasmid_hit[order]

        StageEvent.emit(
            on_stage,
            "decompose",
            t0,
            {
                "n_retained_hits": len(cand_q),
                "n_plasmid_hits": int(np.count_nonzero(is_plasmid_hit)),
            },
        )

        t0 = time.perf_counter()
        divergences, n_unique_alleles = self._compute_bipartite_divergence(
            q_unique_dna, q_local_allele_ids, db_pan, gq, gt, lengths
        )
        is_ident = (lengths > 0) & (divergences.nt_diffs == 0) & (divergences.indel_bp == 0)
        StageEvent.emit(
            on_stage,
            "divergence",
            t0,
            {"n_unique_allele_pairs": n_unique_alleles, "n_identical_hits": int(np.count_nonzero(is_ident))},
        )

        is_asym = (decomps.containments >= np.float32(self._ASYM_MIN_CONTAINMENT)) & (
            decomps.min_containments <= np.float32(self._ASYM_MAX_RATIO) * decomps.containments
        )
        hit_flags = (
            (is_plasmid_hit.astype(np.uint8) * np.uint8(SearchHitFlags.PLASMID_HIT))
            | (is_asym.astype(np.uint8) * np.uint8(SearchHitFlags.ASYMMETRIC_CONTAINMENT))
            | ((decomps.inversions > 0).astype(np.uint8) * np.uint8(SearchHitFlags.HAS_INVERSION))
            | (is_ident.astype(np.uint8) * np.uint8(SearchHitFlags.IDENTICAL_ALLELES))
            | (
                (decomps.cargo_sims >= np.float32(self._SHARED_CARGO_MIN)).astype(np.uint8)
                * np.uint8(SearchHitFlags.SHARED_CARGO)
            )
            | (already_in_db[cand_q].astype(np.uint8) * np.uint8(SearchHitFlags.QUERY_IN_DB))
        )

        out_qn, out_tn = (q_nodes, t_nodes) if self.store_alignments else (Types.EMPTY_I32, Types.EMPTY_I32)
        z_i32 = np.zeros(len(cand_q), dtype=np.int32)
        out_off, out_len = (offsets, lengths) if self.store_alignments else (z_i32, z_i32.copy())
        return SearchHits(
            query_indices=cand_q,
            target_indices=cand_t,
            query_names=query_genomes.names[cand_q],
            query_lengths_bp=query_genomes.lengths_bp[cand_q],
            query_gene_counts=q_gene_counts[cand_q],
            query_circular=query_genomes.circular[cand_q],
            matched_genes=lengths.astype(np.uint32),
            query_coverages=query_coverages,
            target_coverages=target_coverages,
            flags=hit_flags,
            decomps=decomps,
            divergences=divergences,
            query_nodes=out_qn,
            target_nodes=out_tn,
            offsets=out_off,
            lengths=out_len,
            targets=target_summaries,
        )
