r"""Stage-3 pairwise plasmid comparison: gene-order alignment, backbone/cargo decomposition, and codon divergence.

[`Comparator`][plong.compare.Comparator] compares plasmids inside a Stage-2
[`PanPlasmids`][plong.compact.PanPlasmids] database in four sequential steps and returns a sparse
[`PlasmidComparisons`][plong.compare.PlasmidComparisons] table:

1. **Candidate screening**: builds a conservation-floored similarity kernel
   $H_{\text{eff}} = D_{\tilde{c}}^{1/2} H D_{\tilde{c}}^{1/2}$ with
   $\tilde{c}_u = \max(c_u, c_{\text{floor}})$ and keeps pairs whose max-containment overlap meets
   `min_prefilter_sim` (up to `max_candidates` neighbors per plasmid).
2. **Gene-order graph alignment**: matches homologous genes 1-to-1 by solving a sparse
   [quadratic assignment problem](https://en.wikipedia.org/wiki/Quadratic_assignment_problem) with
   [`SparseFAQ`][baclib.graph.matching.SparseFAQ] ([Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm)
   optimization), maximizing
   $\lambda_e \sum_{c=0}^{2} \operatorname{tr}(A^{(c)} P (B^{(c)})^\top P^\top) + \lambda_n \operatorname{tr}(C^\top P)$
   across all three bidirected gene-edge orientations using node weights $\sqrt{c_u}$. Because the
   three orientation channels are unchanged by circular rotation or whole-plasmid reverse
   complementation, circular plasmids align without needing a fixed start coordinate.
3. **Backbone, containment, cargo, and rearrangement scoring**: for each matched gene pair
   $k = 1 \dots K$ with local neighbor collinearity fraction $\bar{\xi}_k \in [0, 1]$ and
   half-synteny-weighted factor $b_k = H_{u_k v_k}(0.5 + 0.5\,\bar{\xi}_k)$:

   $$S_{\text{bb}}(q, t) = \frac{2 \sum_k \sqrt{c_{u_k} c_{v_k}}\, b_k}{M^{\text{bb}}_q + M^{\text{bb}}_t}, \qquad C_{q \to t} = \frac{\sum_k c_{u_k} b_k}{M^{\text{bb}}_q}, \qquad C_{\max} = \max(C_{q \to t}, C_{t \to q}), \qquad C_{\min} = \min(C_{q \to t}, C_{t \to q})$$

   $$S_{\text{cg}}(q, t) = \frac{2 \sum_k \sqrt{(1 - c_{u_k})(1 - c_{v_k})}\, H_{u_k v_k}\, \bar{\xi}_k}{M^{\text{cg}}_q + M^{\text{cg}}_t}, \qquad S_{\text{syn}}(q, t) = \frac{1}{N_{\text{steps}}} \sum_{e} \xi_e$$

   where $M^{\text{bb}}$ and $M^{\text{cg}}$ are the per-plasmid backbone and cargo masses, and
   inversions count relative strand-sign flips along matched runs.
4. **Whole-plasmid coding divergence**: aggregates Modified Nei-Gojobori
   [synonymous and non-synonymous](https://en.wikipedia.org/wiki/Ka/Ks_ratio) counts across unique
   matched allele pairs ($p_N = \Delta_{\text{nonsyn}} / S_{\text{nonsyn}}$,
   $p_S = \Delta_{\text{syn}} / S_{\text{syn}}$), optionally applies the
   [Jukes-Cantor](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969))
   correction $d = -\frac{3}{4}\ln(1 - \frac{4}{3}p)$ (NaN if $S \le 0$ or $p \ge 0.75$), and
   computes coding [Average Nucleotide Identity](https://en.wikipedia.org/wiki/Average_nucleotide_identity) (ANI):

   $$\mathrm{ANI} = \frac{\max(0,\; 3 N_{\text{codons}} - N_{\text{diff}})}{3 N_{\text{codons}} + B_{\text{indel}}}$$

Examples:
    Compare two synthetic plasmids and project their backbone similarity into a sparse matrix:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.compact import Compactor
    from plong.compare import Comparator
    from plong.extract import Extractor

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    seqs = Seqs.from_parts([b"p_01 [topology=circular]", b"p_02 [topology=circular]"], [dna, dna])

    pan = (Extractor(gene_finder=GeneFinder(meta=True)) | Compactor())(seqs)
    comps = Comparator(min_prefilter_sim=0.0, min_gain=0.0)(pan)
    assert len(comps) == 1
    assert float(comps[0].decomp.backbone_sim) > 0.99
    assert int(comps[0].divergence.nt_diffs) == 0
    assert comps.to_csr(metric="backbone").nnz == 2
    ```
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import field
from enum import IntFlag
from typing import Any, ClassVar, Literal, Self

import numpy as np
from baclib.graph.matching import GraphMatchings, SparseFAQ
from baclib.hashing import KeyedBase
from baclib.math.sparse import CSRMatrix, PlusTimes
from baclib.pipeline import Tool
from baclib.seq.genome import GeneEdge
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from plong.compact import PanPlasmids
from plong.io import StageEvent


class PlasmidComparisonFlags(IntFlag):
    r"""Bit flags describing notable structural or sequence properties of a compared plasmid pair.

    Attributes:
        NONE: No flags set.
        ASYMMETRIC_CONTAINMENT: One plasmid is strongly contained inside a much larger one
            ($C_{\max} \ge 0.80$ and $C_{\min} \le 0.60\,C_{\max}$), typical of a fragment or
            cointegrate fusion.
        HAS_INVERSION: At least one strand inversion separates the aligned gene orders.
        IDENTICAL_ALLELES: All aligned coding alleles have zero nucleotide differences and zero
            indel bases.
        SHARED_CARGO: Collinear mobile-cargo similarity $S_{\text{cg}} \ge 0.25$.
    """

    NONE = 0
    ASYMMETRIC_CONTAINMENT = 1 << 0
    HAS_INVERSION = 1 << 1
    IDENTICAL_ALLELES = 1 << 2
    SHARED_CARGO = 1 << 3


class PlasmidSummary(View["PlasmidSummaries"]):
    r"""Read-only cursor for one plasmid's summary metadata in [`PlasmidSummaries`][plong.compare.PlasmidSummaries].

    Attributes:
        name: Plasmid accession or identifier bytes.
        length_bp: Total plasmid DNA length in base pairs.
        gene_count: Number of predicted ORFs in this plasmid.
        is_circular: Whether the plasmid is marked circular.
        backbone_mass: Total backbone conservation mass $M^{\text{bb}}_p = \sum_i c_{u(i)}$.
    """

    __slots__ = ()
    _batch: PlasmidSummaries
    name: Column[bytes] = Column("names", bytes)
    length_bp: Column[int] = Column("lengths_bp", int)
    gene_count: Column[int] = Column("gene_counts", int)
    is_circular: Column[bool] = Column("circular", bool)
    backbone_mass: Column[float] = Column("backbone_masses", float)


class PlasmidSummaries(Batch[PlasmidSummary], KeyedBase):
    r"""Shared per-plasmid metadata table attached to Stage-3 comparisons, Stage-4 clusters, and search hits.

    Attributes:
        names: Fixed-width byte strings naming each plasmid.
        lengths_bp: Total length in base pairs for each plasmid.
        gene_counts: Number of genes per plasmid.
        circular: Circularity flags per plasmid.
        backbone_masses: Total backbone conservation mass $M^{\text{bb}}_p$ per plasmid.
    """

    _key_field: ClassVar[str] = "names"
    _key_skip_empty: ClassVar[bool] = True

    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    lengths_bp: Types.Int64Array = field(default_factory=lambda: Types.EMPTY_I64)
    gene_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    circular: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    backbone_masses: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)

    @classmethod
    def from_pan(cls, pan: PanPlasmids, backbone_masses: Types.Float32Array) -> Self:
        r"""Build plasmid metadata summaries from a Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] batch.

        Args:
            pan: Source Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database.
            backbone_masses: Precomputed per-plasmid backbone mass array.

        Returns:
            Populated [`PlasmidSummaries`][plong.compare.PlasmidSummaries] batch.
        """
        return cls(
            names=pan.names,
            lengths_bp=pan.lengths_bp,
            gene_counts=pan.node_lengths.astype(np.uint32),
            circular=pan.circular,
            backbone_masses=backbone_masses,
        )


class Decomp(View["Decomps"]):
    r"""Read-only cursor for one pair's structural metrics in [`Decomps`][plong.compare.Decomps].

    Attributes:
        backbone_sim: Symmetric conservation-weighted backbone Dice similarity $S_{\text{bb}} \in [0, 1]$.
        containment: Maximum directional backbone containment $C_{\max} \in [0, 1]$.
        min_containment: Minimum directional backbone containment $C_{\min} \in [0, 1]$.
        cargo_sim: Collinear mobile-cargo Dice similarity $S_{\text{cg}} \in [0, 1]$.
        synteny_sim: Fraction of consecutive matched gene steps preserving order and strand $S_{\text{syn}} \in [0, 1]$.
        inversions: Number of relative strand-orientation inversions across matched runs.
        indel_blocks: Number of contiguous unmatched gene-block gaps on both plasmids combined.
    """

    __slots__ = ()
    _batch: Decomps
    backbone_sim: Column[float] = Column("backbone_sims", float)
    containment: Column[float] = Column("containments", float)
    min_containment: Column[float] = Column("min_containments", float)
    cargo_sim: Column[float] = Column("cargo_sims", float)
    synteny_sim: Column[float] = Column("synteny_sims", float)
    inversions: Column[int] = Column("inversions", int)
    indel_blocks: Column[int] = Column("indel_blocks", int)


class Decomps(Batch[Decomp]):
    r"""Columnar batch of pairwise backbone, containment, cargo, synteny, and rearrangement metrics.

    Attributes:
        backbone_sims: Symmetric backbone similarities $S_{\text{bb}}$.
        containments: Maximum directional containments $C_{\max}$.
        min_containments: Minimum directional containments $C_{\min}$.
        cargo_sims: Collinear cargo similarities $S_{\text{cg}}$.
        synteny_sims: Collinear neighbor-step fractions $S_{\text{syn}}$.
        inversions: Inversion counts.
        indel_blocks: Contiguous unmatched gene-block counts.
    """

    backbone_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    containments: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    min_containments: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    cargo_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    synteny_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    inversions: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    indel_blocks: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)


class Divergence(View["Divergences"]):
    r"""Read-only cursor for one pair's coding divergence metrics in [`Divergences`][plong.compare.Divergences].

    Attributes:
        aligned_codons: Total aligned ungapped sense codons across matched genes.
        nt_diffs: Total nucleotide substitutions across aligned codons.
        indel_bp: Total inserted or deleted coding base pairs across matched genes.
        syn_diffs: Estimated synonymous substitutions (Modified Nei-Gojobori).
        nonsyn_diffs: Estimated non-synonymous substitutions (Modified Nei-Gojobori).
        dn: Non-synonymous substitution rate $d_N$ (NaN if undefined or saturated).
        ds: Synonymous substitution rate $d_S$ (NaN if undefined or saturated).
        ani: Coding nucleotide identity $\mathrm{ANI} \in [0, 1]$ (NaN when no aligned bases exist).
    """

    __slots__ = ()
    _batch: Divergences
    aligned_codons: Column[int] = Column("aligned_codons", int)
    nt_diffs: Column[int] = Column("nt_diffs", int)
    indel_bp: Column[int] = Column("indel_bp", int)
    syn_diffs: Column[float] = Column("syn_diffs", float)
    nonsyn_diffs: Column[float] = Column("nonsyn_diffs", float)
    dn: Column[float] = Column("dn", float)
    ds: Column[float] = Column("ds", float)
    ani: Column[float] = Column("anis", float)


class Divergences(Batch[Divergence]):
    r"""Columnar batch of whole-plasmid coding SNP, indel, $d_N$/$d_S$, and ANI metrics.

    Attributes:
        aligned_codons: Total aligned sense codons per pair.
        nt_diffs: Total nucleotide substitutions across aligned codons.
        indel_bp: Total coding indel base pairs.
        syn_diffs: Synonymous substitution counts.
        nonsyn_diffs: Non-synonymous substitution counts.
        dn: Non-synonymous substitution rates $d_N$.
        ds: Synonymous substitution rates $d_S$.
        anis: Coding nucleotide identities.
    """

    aligned_codons: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    nt_diffs: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    indel_bp: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    syn_diffs: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    nonsyn_diffs: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    dn: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    ds: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    anis: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)

    @property
    def omega(self) -> Types.Float32Array:
        r"""Whole-plasmid selective pressure ratio $d_N / d_S$ (NaN where $d_S \le 0$ or non-finite)."""
        if len(self) == 0:
            return Types.EMPTY_F32
        valid = np.isfinite(self.dn) & np.isfinite(self.ds) & (self.ds > np.float32(0.0))
        safe_ds = np.where(valid, self.ds, np.float32(1.0))
        return np.where(valid, self.dn / safe_ds, np.float32(np.nan)).astype(np.float32)


class PlasmidComparison(View["PlasmidComparisons"]):
    r"""Read-only cursor for one compared plasmid pair in [`PlasmidComparisons`][plong.compare.PlasmidComparisons].

    Attributes:
        query_index: 0-based index of the query plasmid in `plasmids`.
        target_index: 0-based index of the target plasmid in `plasmids`.
        matched_genes: Number of 1-to-1 aligned homologous gene pairs.
        flags: Active [`PlasmidComparisonFlags`][plong.compare.PlasmidComparisonFlags] bitmask.
        decomp: Nested [`Decomp`][plong.compare.Decomp] structural similarity cursor.
        divergence: Nested [`Divergence`][plong.compare.Divergence] coding divergence cursor.
    """

    __slots__ = ()
    _batch: PlasmidComparisons
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    matched_genes: Column[int] = Column("matched_genes", int)
    flags: Column[PlasmidComparisonFlags] = Column("flags", lambda v: PlasmidComparisonFlags(int(v)))
    decomp: Column[Decomp] = Column("decomps")
    divergence: Column[Divergence] = Column("divergences")

    @property
    def query_nodes(self) -> Types.Int32Array:
        r"""Zero-copy local query ORF indices aligned 1-to-1 with `target_nodes`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.query_nodes[off : off + int(self._batch.lengths[self._index])]

    @property
    def target_nodes(self) -> Types.Int32Array:
        r"""Zero-copy local target ORF indices aligned 1-to-1 with `query_nodes`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.target_nodes[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of stored 1-to-1 aligned gene pairs (0 if alignments were omitted)."""
        return int(self._batch.lengths[self._index])


class PlasmidComparisons(RaggedBatch[PlasmidComparison]):
    r"""Stage-3 sparse pairwise plasmid comparison table composing [`Decomps`][plong.compare.Decomps] and [`Divergences`][plong.compare.Divergences].

    Each row stores one retained plasmid pair `(query_index, target_index)` together with nested
    structural scores (`decomps`), coding nucleotide divergence (`divergences`), and optional ragged
    1-to-1 aligned gene index pairs (`query_nodes`, `target_nodes`).

    Attributes:
        query_indices: 0-based query plasmid indices into `plasmids`.
        target_indices: 0-based target plasmid indices into `plasmids`.
        matched_genes: Number of aligned homologous gene pairs per comparison.
        flags: Packed [`PlasmidComparisonFlags`][plong.compare.PlasmidComparisonFlags] masks.
        decomps: Nested [`Decomps`][plong.compare.Decomps] batch aligned 1-to-1 with rows.
        divergences: Nested [`Divergences`][plong.compare.Divergences] batch aligned 1-to-1 with rows.
        query_nodes: Flat ragged array of local query gene indices.
        target_nodes: Flat ragged array of local target gene indices.
        offsets: Row start offsets into `query_nodes` and `target_nodes`.
        lengths: Number of stored aligned gene pairs per row.
        plasmids: Shared [`PlasmidSummaries`][plong.compare.PlasmidSummaries] cohort metadata.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("query_nodes", "target_nodes")
    _shared_fields: ClassVar[tuple[str, ...]] = ("plasmids",)
    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")
    _METRIC_COLUMNS: ClassVar[dict[str, tuple[str, str]]] = {
        "backbone": ("decomps", "backbone_sims"),
        "containment": ("decomps", "containments"),
        "cargo": ("decomps", "cargo_sims"),
        "synteny": ("decomps", "synteny_sims"),
        "ani": ("divergences", "anis"),
    }

    query_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    target_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    matched_genes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    flags: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    decomps: Decomps = field(default_factory=Decomps.empty)
    divergences: Divergences = field(default_factory=Divergences.empty)
    query_nodes: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    target_nodes: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    plasmids: PlasmidSummaries = field(default_factory=PlasmidSummaries.empty)

    @property
    def num_plasmids(self) -> int:
        r"""Total number of plasmids in the shared cohort metadata (or inferred from pair indices)."""
        if len(self.plasmids) > 0:
            return len(self.plasmids)
        if len(self) == 0:
            return 0
        return int(max(int(self.query_indices.max()), int(self.target_indices.max())) + 1)

    @property
    def query_names(self) -> Types.BytesArray:
        r"""Query plasmid accession names aligned to `query_indices`."""
        return (
            Types.EMPTY_BYTES
            if (len(self) == 0 or len(self.plasmids) == 0)
            else self.plasmids.names[self.query_indices]
        )

    @property
    def target_names(self) -> Types.BytesArray:
        r"""Target plasmid accession names aligned to `target_indices`."""
        return (
            Types.EMPTY_BYTES
            if (len(self) == 0 or len(self.plasmids) == 0)
            else self.plasmids.names[self.target_indices]
        )

    def to_csr(
        self,
        *,
        metric: Literal["backbone", "containment", "cargo", "synteny", "ani"] = "backbone",
        min_similarity: float = 0.0,
        symmetric: bool = True,
        exclude_asymmetric_containment: bool = False,
    ) -> CSRMatrix:
        r"""Convert one comparison metric column into a square sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Args:
            metric: Similarity channel to extract.
            min_similarity: Minimum metric value required to keep an edge.
            symmetric: When `True`, mirror `(q, t)` onto `(t, q)` for undirected clustering.
            exclude_asymmetric_containment: When `True`, drop pairs flagged with
                `ASYMMETRIC_CONTAINMENT` so fragments and cointegrates do not bridge unrelated clusters.

        Returns:
            Square [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of shape `(num_plasmids, num_plasmids)`.

        Raises:
            ValueError: If `metric` is not one of the supported metric names.
        """
        spec = self._METRIC_COLUMNS.get(metric)
        if spec is None:
            raise ValueError(f"Unsupported metric {metric!r}; expected one of {tuple(self._METRIC_COLUMNS)}.")
        m = self.num_plasmids
        if m == 0 or len(self) == 0:
            return CSRMatrix.empty(m, m)
        grp, col_name = spec
        vals: Types.Float32Array = getattr(getattr(self, grp), col_name)
        keep = np.isfinite(vals) & (vals >= np.float32(min_similarity))
        if exclude_asymmetric_containment:
            keep &= (self.flags & np.uint8(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT)) == np.uint8(0)
        if not bool(np.any(keep)):
            return CSRMatrix.empty(m, m)
        rows = self.query_indices[keep].astype(np.int32)
        cols = self.target_indices[keep].astype(np.int32)
        v = vals[keep].astype(np.float64)
        if symmetric:
            return CSRMatrix.from_coo(
                m, m, np.concatenate([rows, cols]), np.concatenate([cols, rows]), np.concatenate([v, v]), dup_op="max"
            )
        return CSRMatrix.from_coo(m, m, rows, cols, v, dup_op="max")

    def filter_outbreak(
        self,
        *,
        max_nt_diffs: int | None = 15,
        max_syn_diffs: float | None = None,
        max_ds: float | None = None,
        min_backbone_sim: float = 0.0,
        min_matched_genes: int = 1,
    ) -> Self:
        r"""Return a sliced `PlasmidComparisons` batch retaining low-divergence candidate transmission pairs.

        Args:
            max_nt_diffs: Optional maximum total nucleotide differences across matched coding alleles.
            max_syn_diffs: Optional maximum synonymous nucleotide differences (`divergences.syn_diffs`).
            max_ds: Optional maximum whole-plasmid synonymous divergence (`divergences.ds`).
            min_backbone_sim: Minimum conservation-weighted backbone similarity.
            min_matched_genes: Minimum matched ortholog count.

        Returns:
            Filtered `PlasmidComparisons` batch preserving shared plasmid metadata and ragged alignments.
        """
        if len(self) == 0:
            return self
        div = self.divergences
        keep = (self.matched_genes >= np.uint32(max(0, int(min_matched_genes)))) & (
            self.decomps.backbone_sims >= np.float32(min_backbone_sim)
        )
        if max_nt_diffs is not None:
            keep &= div.nt_diffs <= np.uint32(max(0, int(max_nt_diffs)))
        if max_syn_diffs is not None:
            keep &= np.isfinite(div.syn_diffs) & (div.syn_diffs <= np.float32(max_syn_diffs))
        if max_ds is not None:
            keep &= np.isfinite(div.ds) & (div.ds <= np.float32(max_ds))
        return self[keep]


class Comparator(Tool[PanPlasmids, PlasmidComparisons]):
    r"""Stage-3 tool aligning plasmid gene-order graphs and computing backbone, cargo, and SNP divergence.

    Attributes:
        min_prefilter_sim: Minimum max-containment overlap in [0, 1] to pass candidate screening.
        max_candidates: Maximum candidate neighbors screened per plasmid (0 disables the cap).
        conservation_floor: Minimum effective conservation weight $c_{\text{floor}} \in [0, 1]$ used
            during candidate screening so mobile-only plasmids can still be screened.
        node_weight: Weight $\lambda_n \ge 0$ on gene similarity in [`SparseFAQ`][baclib.graph.matching.SparseFAQ].
        edge_weight: Weight $\lambda_e \ge 0$ on synteny preservation in [`SparseFAQ`][baclib.graph.matching.SparseFAQ].
        min_gain: Minimum marginal `SparseFAQ` gain required to match an isolated gene pair.
        max_iter: Maximum [Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm) iterations per pair.
        tol: Convergence tolerance on relative objective change in `SparseFAQ`.
        min_similarity: Minimum $\max(S_{\text{bb}}, C_{\max}, S_{\text{cg}})$ required to retain a pair.
        min_matched_genes: Minimum aligned homologous gene pairs required to retain a comparison.
        kappa: [Kimura two-parameter](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#K80_model_(Kimura_1980))
            transition/transversion ratio for Modified Nei-Gojobori (`None` estimates empirically).
        jukes_cantor: Whether to apply the [Jukes-Cantor](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969))
            multiple-hit correction to $d_N$ and $d_S$.
        store_alignments: Whether to persist ragged 1-to-1 `(query_nodes, target_nodes)` index arrays.

    References:
        - Vogelstein, J. T., Conroy, J. M., Lyzinski, V., Podrazik, L. J., Kratzer, S. G.,
          Harley, E. T., Fishkind, D. E., Vogelstein, R. J., & Priebe, C. E. (2015). Fast
          approximate quadratic programming for graph matching. *PLOS ONE*, 10(4), e0121002.
        - Nei, M., & Gojobori, T. (1986). Simple methods for estimating the numbers of synonymous
          and nonsynonymous nucleotide substitutions. *Molecular Biology and Evolution*, 3(5), 418-426.
        - Kimura, M. (1980). A simple method for estimating evolutionary rates of base
          substitutions through comparative studies of nucleotide sequences. *Journal of Molecular
          Evolution*, 16(2), 111-120.
    """

    streamable: ClassVar[bool] = False
    _ASYM_MIN_CONTAINMENT: ClassVar[float] = 0.80
    _ASYM_MAX_RATIO: ClassVar[float] = 0.60
    _SHARED_CARGO_MIN: ClassVar[float] = 0.25

    min_prefilter_sim: float = 0.10
    max_candidates: int = 256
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

    @staticmethod
    def _resolve_queries(
        pan: PanPlasmids,
        queries: Sequence[int | str | bytes] | Types.Int32Array | Types.UInt32Array | Types.BytesArray | None,
    ) -> Types.UInt32Array | None:
        if queries is None:
            return None
        m = len(pan)
        if len(queries) == 0:
            return Types.EMPTY_U32
        if isinstance(queries, np.ndarray) and np.issubdtype(queries.dtype, np.integer):
            raw_i = np.ascontiguousarray(queries, dtype=np.int64).ravel()
            if int(raw_i.min()) < 0 or int(raw_i.max()) >= m:
                raise IndexError(f"Query index out of bounds for PanPlasmids of length {m}.")
            return np.unique(raw_i).astype(np.uint32)

        resolved: list[int] = []
        for item in queries:
            if isinstance(item, (int, np.integer)):
                idx = int(item) + (m if int(item) < 0 else 0)
                if idx < 0 or idx >= m:
                    raise IndexError(f"Query index {int(item)} out of bounds for PanPlasmids of length {m}.")
                resolved.append(idx)
            else:
                raw_b = item.encode("utf-8") if isinstance(item, str) else bytes(item)
                pos = pan.key_index().get(raw_b, -1)
                if pos < 0:
                    raise KeyError(f"Query plasmid accession not found: {raw_b.decode('utf-8', 'replace')!r}.")
                resolved.append(pos)
        return np.unique(np.array(resolved, dtype=np.uint32))

    @staticmethod
    def _effective_homology(pan: PanPlasmids) -> CSRMatrix:
        u_cnt = pan.num_proteins
        if u_cnt == 0:
            return CSRMatrix.empty(0, 0)
        return pan.homology if (pan.homology.shape == (u_cnt, u_cnt) and pan.homology.nnz > 0) else CSRMatrix.eye(u_cnt)

    def _prefilter(
        self,
        pan: PanPlasmids,
        h_eff: CSRMatrix,
        q_idx: Types.UInt32Array | None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        m, u_cnt = len(pan), pan.num_proteins
        if m < 2 or pan.total_nodes == 0 or u_cnt == 0 or (q_idx is not None and len(q_idx) == 0):
            return Types.EMPTY_U32, Types.EMPTY_U32

        act_p = pan.active_protein_ids
        pl_ids = np.repeat(np.arange(m, dtype=np.uint64), pan.node_lengths)
        uniq_pp = np.unique((pl_ids << np.uint64(32)) | act_p.astype(np.uint64))
        rows = (uniq_pp >> np.uint64(32)).astype(np.int32)
        cols = (uniq_pp & np.uint64(0xFFFFFFFF)).astype(np.int32)

        prot_cons = (
            pan.protein_conservation.astype(np.float64)
            if len(pan.protein_conservation) == u_cnt
            else np.ones(u_cnt, dtype=np.float64)
        )
        w_prot = np.maximum(prot_cons, float(self.conservation_floor))
        b_mat = CSRMatrix.from_coo(m, u_cnt, rows, cols, w_prot[cols], dup_op="max")
        bh = PlusTimes.spgemm(b_mat, h_eff)
        self_norms = (b_mat * bh).row_sums()

        if q_idx is None:
            b_left, left_norms, left_map, drop_diag = b_mat, self_norms, np.arange(m, dtype=np.uint32), True
        else:
            q_remap = np.full(m, -1, dtype=np.int32)
            q_remap[q_idx] = np.arange(len(q_idx), dtype=np.int32)
            in_q = q_remap[rows] >= 0
            if not bool(np.any(in_q)):
                return Types.EMPTY_U32, Types.EMPTY_U32
            b_left = CSRMatrix.from_coo(
                len(q_idx), u_cnt, q_remap[rows[in_q]], cols[in_q], w_prot[cols[in_q]], dup_op="max"
            )
            left_norms, left_map, drop_diag = self_norms[q_idx], q_idx, False

        sim_ov = PlusTimes.spgemm(b_left, bh.T, drop_diagonal=drop_diag).normalize_similarity(
            left_norms,
            self_norms,
            metric="max_containment",
            threshold=self.min_prefilter_sim,
            max_keep=self.max_candidates,
            drop_diagonal=drop_diag,
        )
        if sim_ov.nnz == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32
        r_glob = left_map[np.repeat(np.arange(len(left_map), dtype=np.int32), np.diff(sim_ov.indptr))]
        c_glob = sim_ov.indices.astype(np.uint32)
        keep_ns = r_glob != c_glob
        r_glob, c_glob = r_glob[keep_ns], c_glob[keep_ns]
        if len(r_glob) == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32
        lo, hi = np.minimum(r_glob, c_glob).astype(np.uint64), np.maximum(r_glob, c_glob).astype(np.uint64)
        uniq_pairs = np.unique((lo << np.uint64(32)) | hi)
        return (uniq_pairs >> np.uint64(32)).astype(np.uint32), (uniq_pairs & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    @staticmethod
    def _lookup_homology(h_eff: CSRMatrix, prot_q: Types.UInt32Array, prot_t: Types.UInt32Array) -> Types.Float64Array:
        if len(prot_q) == 0:
            return Types.EMPTY_F64
        out = np.where(prot_q == prot_t, 1.0, 0.0).astype(np.float64)
        if h_eff.nnz == 0:
            return out
        h_rows = np.repeat(np.arange(h_eff.n_rows, dtype=np.uint64), np.diff(h_eff.indptr))
        h_keys = (h_rows << np.uint64(32)) | h_eff.indices.astype(np.uint64)
        q_keys = (prot_q.astype(np.uint64) << np.uint64(32)) | prot_t.astype(np.uint64)
        pos = np.searchsorted(h_keys, q_keys)
        in_rng = pos < len(h_keys)
        safe_pos = np.where(in_rng, pos, 0)
        hit = in_rng & (h_keys[safe_pos] == q_keys)
        return np.clip(np.where(hit, h_eff.values[safe_pos], out), 0.0, 1.0)

    @staticmethod
    def _count_side_indel_blocks(
        p_sorted: Types.Int32Array,
        c_sorted: Types.Int32Array,
        rk_sorted: Types.Int32Array,
        len_sorted: Types.Int32Array,
        circ_sorted: Types.BoolArray,
        plasmid_n_contigs: Types.Int32Array,
        side_plasmids: Types.UInt32Array,
        n_pairs: int,
    ) -> Types.UInt32Array:
        if len(p_sorted) == 0:
            return plasmid_n_contigs[side_plasmids].astype(np.uint32)
        same_grp = (p_sorted[1:] == p_sorted[:-1]) & (c_sorted[1:] == c_sorted[:-1])
        grp_starts = np.r_[0, np.flatnonzero(~same_grp) + 1]
        grp_ends = np.r_[grp_starts[1:], len(p_sorted)]
        int_gaps = np.bincount(p_sorted[:-1][same_grp & ((rk_sorted[1:] - rk_sorted[:-1]) > 1)], minlength=n_pairs)
        has_lead = rk_sorted[grp_starts] > 0
        has_trail = rk_sorted[grp_ends - 1] < (len_sorted[grp_starts] - 1)
        bnd_cnt = np.where(
            circ_sorted[grp_starts],
            (has_lead | has_trail).astype(np.int64),
            has_lead.astype(np.int64) + has_trail.astype(np.int64),
        )
        grp_pairs = p_sorted[grp_starts]
        bnd_gaps = np.bincount(grp_pairs, weights=bnd_cnt, minlength=n_pairs).astype(np.int64)
        unmatched = np.maximum(
            plasmid_n_contigs[side_plasmids].astype(np.int64) - np.bincount(grp_pairs, minlength=n_pairs), 0
        )
        return (int_gaps + bnd_gaps + unmatched).astype(np.uint32)

    @staticmethod
    def _compact_matchings(
        matchings: GraphMatchings,
        keep: Types.BoolArray,
    ) -> tuple[
        Types.UInt32Array, Types.UInt32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array
    ]:
        cand_q = matchings.query_indices[keep].astype(np.uint32, copy=False)
        cand_t = matchings.target_indices[keep].astype(np.uint32, copy=False)
        lengths = matchings.lengths[keep].astype(np.int32, copy=False)
        if len(lengths) == 0:
            return cand_q, cand_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        offsets = PlasmidComparisons.lengths_to_offsets(lengths)
        node_keep = keep[np.repeat(np.arange(len(matchings), dtype=np.int32), matchings.lengths)]
        return (
            cand_q,
            cand_t,
            matchings.query_nodes[node_keep].astype(np.int32, copy=False),
            matchings.target_nodes[node_keep].astype(np.int32, copy=False),
            offsets,
            lengths,
        )

    @staticmethod
    def _finalize_rate(
        diffs: Types.Float64Array, sites: Types.Float64Array, aligned_codons: Types.UInt32Array, *, jukes_cantor: bool
    ) -> Types.Float32Array:
        if len(aligned_codons) == 0:
            return Types.EMPTY_F32
        has_c = aligned_codons > np.uint32(0)
        zero_d = has_c & (diffs == 0.0)
        valid_p = has_c & (diffs > 0.0) & (sites > 0.0)
        p = np.where(valid_p, diffs / np.where(valid_p, sites, 1.0), 0.0)
        if not jukes_cantor:
            return np.where(zero_d, 0.0, np.where(valid_p, p, np.nan)).astype(np.float32)
        arg = 1.0 - (4.0 / 3.0) * p
        valid_jc = valid_p & (arg > 0.0)
        d_jc = np.maximum(0.0, -0.75 * np.log(np.where(valid_jc, arg, 1.0)))
        return np.where(zero_d, 0.0, np.where(valid_jc, d_jc, np.nan)).astype(np.float32)

    @staticmethod
    def _empty_result(pan: PanPlasmids, bb_masses: Types.Float32Array) -> PlasmidComparisons:
        return PlasmidComparisons(plasmids=PlasmidSummaries.from_pan(pan, bb_masses))

    @staticmethod
    def _bin_sum(
        pids: Types.Int32Array, arr: np.ndarray[Any, Any], inv: np.ndarray[Any, Any], k: int
    ) -> Types.Float64Array:
        return np.bincount(pids, weights=arr[inv].astype(np.float64), minlength=k)

    def _decompose(
        self,
        pan: PanPlasmids,
        h_eff: CSRMatrix,
        act_cons: Types.Float64Array,
        cand_q: Types.UInt32Array,
        cand_t: Types.UInt32Array,
        q_nodes: Types.Int32Array,
        t_nodes: Types.Int32Array,
        lengths: Types.Int32Array,
        bb_masses: Types.Float64Array,
        cargo_masses: Types.Float64Array,
    ) -> tuple[Decomps, Types.UInt32Array, Types.UInt32Array]:
        k, m, total_v = len(lengths), len(pan), pan.total_nodes
        act_prots, act_contig = pan.active_protein_ids, pan.active_contig_indices
        act_strands = np.where(pan.active_intervals.strands < 0, np.int8(-1), np.int8(1)).astype(np.int8)
        rel_offs = (pan.node_offsets - pan.node_offsets[0]).astype(np.uint32)

        pl_id_of_orf = np.repeat(np.arange(m, dtype=np.int32), pan.node_lengths)
        c_starts = np.r_[
            0, np.flatnonzero((pl_id_of_orf[1:] != pl_id_of_orf[:-1]) | (act_contig[1:] != act_contig[:-1])) + 1
        ]
        c_lens = np.diff(np.r_[c_starts, total_v]).astype(np.int32)
        orf_contig_id = np.repeat(np.arange(len(c_lens), dtype=np.int32), c_lens)
        orf_contig_rank = (np.arange(total_v, dtype=np.int32) - np.repeat(c_starts, c_lens)).astype(np.int32)
        orf_contig_len = np.repeat(c_lens, c_lens)
        plasmid_n_contigs = np.bincount(pl_id_of_orf[c_starts], minlength=m).astype(np.int32)
        contig_is_circular = pan.circular[pl_id_of_orf] & (plasmid_n_contigs[pl_id_of_orf] == 1)

        pair_ids = np.repeat(np.arange(k, dtype=np.int32), lengths)
        gq = (rel_offs[cand_q[pair_ids]] + q_nodes.astype(np.uint32)).astype(np.uint32)
        gt = (rel_offs[cand_t[pair_ids]] + t_nodes.astype(np.uint32)).astype(np.uint32)
        n_orth = len(gq)
        if n_orth == 0:
            zf, zu = np.zeros(k, dtype=np.float32), np.zeros(k, dtype=np.uint32)
            ind0 = (plasmid_n_contigs[cand_q] + plasmid_n_contigs[cand_t]).astype(np.uint32)
            return Decomps(zf, zf, zf, zf, zf, zu, ind0), Types.EMPTY_U32, Types.EMPTY_U32

        cq_glob, ct_glob = orf_contig_id[gq], orf_contig_id[gt]
        sigma = (act_strands[gq] * act_strands[gt]).astype(np.int8)

        t_order = np.lexsort((t_nodes, ct_glob, pair_ids))
        tp_s, tc_s = pair_ids[t_order], ct_glob[t_order]
        t_starts = np.r_[0, np.flatnonzero(~((tp_s[1:] == tp_s[:-1]) & (tc_s[1:] == tc_s[:-1]))) + 1]
        t_sizes = np.diff(np.r_[t_starts, n_orth]).astype(np.int32)
        rank_t = np.empty(n_orth, dtype=np.int32)
        t_contig_matched = np.empty(n_orth, dtype=np.int32)
        rank_t[t_order] = (np.arange(n_orth, dtype=np.int32) - np.repeat(t_starts, t_sizes)).astype(np.int32)
        t_contig_matched[t_order] = np.repeat(t_sizes, t_sizes)

        indels_q = self._count_side_indel_blocks(
            pair_ids,
            cq_glob,
            orf_contig_rank[gq],
            orf_contig_len[gq],
            contig_is_circular[gq],
            plasmid_n_contigs,
            cand_q,
            k,
        )
        indels_t = self._count_side_indel_blocks(
            tp_s,
            tc_s,
            orf_contig_rank[gt[t_order]],
            orf_contig_len[gt[t_order]],
            contig_is_circular[gt[t_order]],
            plasmid_n_contigs,
            cand_t,
            k,
        )
        indel_blocks = (indels_q + indels_t).astype(np.uint32)

        q_same = (pair_ids[1:] == pair_ids[:-1]) & (cq_glob[1:] == cq_glob[:-1])
        q_starts = np.r_[0, np.flatnonzero(~q_same) + 1]
        q_ends = np.r_[q_starts[1:], n_orth]
        q_sizes = (q_ends - q_starts).astype(np.int32)
        q_grp_of = np.repeat(np.arange(len(q_starts), dtype=np.int32), q_sizes)

        lin_a = np.flatnonzero(q_same).astype(np.int32)
        lin_b = lin_a + np.int32(1)
        wrap_mask = contig_is_circular[gq[q_starts]] & (q_sizes >= 2)
        wrap_a, wrap_b = (q_ends[wrap_mask] - 1).astype(np.int32), q_starts[wrap_mask].astype(np.int32)
        step_a = np.concatenate([lin_a, wrap_a]) if len(wrap_a) > 0 else lin_a
        step_b = np.concatenate([lin_b, wrap_b]) if len(wrap_b) > 0 else lin_b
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
                & (rank_t[step_b] == np.where(contig_is_circular[gt[step_a]], exp_cyc, exp_lin))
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
        single_orf_pair = (pan.node_lengths[cand_q[pair_ids]] == 1) & (pan.node_lengths[cand_t[pair_ids]] == 1)
        xi_bar_bb = np.where(has_deg, xi_ratio, np.where(single_orf_pair, 1.0, 0.0))
        xi_bar_cargo = np.where(has_deg, xi_ratio, 0.0)

        h_vals = self._lookup_homology(h_eff, act_prots[gq], act_prots[gt])
        cq_w, ct_w = act_cons[gq], act_cons[gt]
        bb_factor = h_vals * (0.5 + 0.5 * xi_bar_bb)
        ov_bb = np.bincount(pair_ids, weights=np.sqrt(cq_w * ct_w) * bb_factor, minlength=k)
        ov_q = np.bincount(pair_ids, weights=cq_w * bb_factor, minlength=k)
        ov_t = np.bincount(pair_ids, weights=ct_w * bb_factor, minlength=k)

        wb_q, wb_t = bb_masses[cand_q], bb_masses[cand_t]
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
        wc_sum = cargo_masses[cand_q] + cargo_masses[cand_t]
        cargo_sims = np.clip(
            np.where(wc_sum > 0.0, (2.0 * ov_cargo) / np.where(wc_sum > 0.0, wc_sum, 1.0), 0.0), 0.0, 1.0
        ).astype(np.float32)

        single_gene = (lengths == 1) & ((pan.node_lengths[cand_q] == 1) | (pan.node_lengths[cand_t] == 1))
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

    def _compute_divergence(
        self, pan: PanPlasmids, gq: Types.UInt32Array, gt: Types.UInt32Array, lengths: Types.Int32Array
    ) -> tuple[Divergences, int]:
        k = len(lengths)
        if k == 0:
            return Divergences.empty(), 0
        if len(gq) == 0 or len(pan.alleles) == 0:
            zu, zf, nf = (
                np.zeros(k, dtype=np.uint32),
                np.zeros(k, dtype=np.float32),
                np.full(k, np.nan, dtype=np.float32),
            )
            return Divergences(zu, zu, zu, zf, zf, nf, nf, nf), 0

        act_alleles = pan.active_allele_ids
        aq, at = act_alleles[gq], act_alleles[gt]
        uniq_keys, inv = np.unique(
            (np.minimum(aq, at).astype(np.uint64) << np.uint64(32)) | np.maximum(aq, at).astype(np.uint64),
            return_inverse=True,
        )
        div = pan.alleles.pairwise_divergence(
            (uniq_keys >> np.uint64(32)).astype(np.uint32),
            (uniq_keys & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            kappa=self.kappa,
            jukes_cantor=False,
        )
        pids = np.repeat(np.arange(k, dtype=np.int32), lengths)
        aligned_codons = np.rint(self._bin_sum(pids, div.aligned_codons, inv, k)).astype(np.uint32)
        nt_diffs = np.rint(self._bin_sum(pids, div.nt_diffs, inv, k)).astype(np.uint32)
        indel_bp = np.rint(self._bin_sum(pids, div.indel_bp, inv, k)).astype(np.uint32)
        syn_d, nonsyn_d = self._bin_sum(pids, div.syn_diffs, inv, k), self._bin_sum(pids, div.nonsyn_diffs, inv, k)
        syn_s, nonsyn_s = self._bin_sum(pids, div.syn_sites, inv, k), self._bin_sum(pids, div.nonsyn_sites, inv, k)

        dn = self._finalize_rate(nonsyn_d, nonsyn_s, aligned_codons, jukes_cantor=self.jukes_cantor)
        ds = self._finalize_rate(syn_d, syn_s, aligned_codons, jukes_cantor=self.jukes_cantor)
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
        pan: PanPlasmids,
        /,
        *,
        queries: Sequence[int | str | bytes] | Types.Int32Array | Types.UInt32Array | Types.BytesArray | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> PlasmidComparisons:
        r"""Compare plasmids inside a Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database.

        Args:
            pan: Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database.
            queries: Optional plasmid indices or accession names restricting query rows (`None`
                compares all upper-triangle pairs $0 \le q < t < M$).
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records after
                each internal step.

        Returns:
            Sparse [`PlasmidComparisons`][plong.compare.PlasmidComparisons] table of retained pairs.

        Raises:
            TypeError: If `pan` is not a `PanPlasmids` instance.
            KeyError: If a named plasmid in `queries` is not found in `pan`.
            IndexError: If an integer index in `queries` is out of bounds.
        """
        if not isinstance(pan, PanPlasmids):
            raise TypeError(f"Comparator expects a Stage-2 PanPlasmids batch, got {type(pan).__name__}.")
        m, total_v = len(pan), pan.total_nodes
        has_cons = total_v > 0 and len(pan.protein_conservation) > 0
        act_cons = pan.node_conservation.astype(np.float64) if has_cons else np.ones(total_v, dtype=np.float64)
        bb_f64, cg_f64 = pan._plasmid_masses_f64()
        bb_f32 = bb_f64.astype(np.float32)

        q_idx = self._resolve_queries(pan, queries)
        h_eff = self._effective_homology(pan)

        t0 = time.perf_counter()
        cand_q, cand_t = self._prefilter(pan, h_eff, q_idx)
        StageEvent.emit(on_stage, "prefilter", t0, {"n_plasmids": m, "n_candidates": len(cand_q)})
        if len(cand_q) == 0:
            return self._empty_result(pan, bb_f32)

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
            pan,
            candidates=(cand_q, cand_t),
            query_labels=pan.active_protein_ids,
            label_similarity=h_eff,
            query_node_weights=np.sqrt(np.clip(act_cons, 0.0, 1.0)),
            edge_mask=int(GeneEdge._match_mask),
        )
        cand_q, cand_t, q_nodes, t_nodes, offsets, lengths = self._compact_matchings(
            matchings, matchings.lengths >= np.int32(self.min_matched_genes)
        )
        StageEvent.emit(on_stage, "align", t0, {"n_aligned_pairs": len(cand_q), "n_matched_orthologs": len(q_nodes)})
        if len(cand_q) == 0:
            return self._empty_result(pan, bb_f32)

        t0 = time.perf_counter()
        decomps, gq, gt = self._decompose(
            pan, h_eff, act_cons, cand_q, cand_t, q_nodes, t_nodes, lengths, bb_f64, cg_f64
        )
        if self.min_similarity > 0.0:
            keep_s = np.maximum(
                np.maximum(decomps.backbone_sims, decomps.containments), decomps.cargo_sims
            ) >= np.float32(self.min_similarity)
            if not bool(np.all(keep_s)):
                if not bool(np.any(keep_s)):
                    StageEvent.emit(on_stage, "decompose", t0, {"n_retained_pairs": 0})
                    return self._empty_result(pan, bb_f32)
                n_keep = keep_s[np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)]
                cand_q, cand_t, lengths = cand_q[keep_s], cand_t[keep_s], lengths[keep_s]
                q_nodes, t_nodes, gq, gt = q_nodes[n_keep], t_nodes[n_keep], gq[n_keep], gt[n_keep]
                offsets = PlasmidComparisons.lengths_to_offsets(lengths)
                decomps = decomps[keep_s]
        StageEvent.emit(
            on_stage,
            "decompose",
            t0,
            {"n_retained_pairs": len(cand_q), "n_inversion_pairs": int(np.count_nonzero(decomps.inversions > 0))},
        )

        t0 = time.perf_counter()
        divergences, n_unique_alleles = self._compute_divergence(pan, gq, gt, lengths)
        is_ident = (lengths > 0) & (divergences.nt_diffs == 0) & (divergences.indel_bp == 0)
        StageEvent.emit(
            on_stage,
            "divergence",
            t0,
            {"n_unique_allele_pairs": n_unique_alleles, "n_identical_pairs": int(np.count_nonzero(is_ident))},
        )

        is_asym = (decomps.containments >= np.float32(self._ASYM_MIN_CONTAINMENT)) & (
            decomps.min_containments <= np.float32(self._ASYM_MAX_RATIO) * decomps.containments
        )
        flags = (
            (is_asym.astype(np.uint8) * np.uint8(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT))
            | ((decomps.inversions > 0).astype(np.uint8) * np.uint8(PlasmidComparisonFlags.HAS_INVERSION))
            | (is_ident.astype(np.uint8) * np.uint8(PlasmidComparisonFlags.IDENTICAL_ALLELES))
            | (
                (decomps.cargo_sims >= np.float32(self._SHARED_CARGO_MIN)).astype(np.uint8)
                * np.uint8(PlasmidComparisonFlags.SHARED_CARGO)
            )
        )
        out_qn, out_tn = (q_nodes, t_nodes) if self.store_alignments else (Types.EMPTY_I32, Types.EMPTY_I32)
        z_i32 = np.zeros(len(cand_q), dtype=np.int32)
        out_off, out_len = (offsets, lengths) if self.store_alignments else (z_i32, z_i32.copy())
        return PlasmidComparisons(
            query_indices=cand_q,
            target_indices=cand_t,
            matched_genes=lengths.astype(np.uint32),
            flags=flags,
            decomps=decomps,
            divergences=divergences,
            query_nodes=out_qn,
            target_nodes=out_tn,
            offsets=out_off,
            lengths=out_len,
            plasmids=PlasmidSummaries.from_pan(pan, bb_f32),
        )
