r"""Stage-4 3-tier plasmid clustering: backbone communities, structural subtypes, and outbreak clones.

[`Clusterer`][plong.cluster.Clusterer] partitions a Stage-3
[`PlasmidComparisons`][plong.compare.PlasmidComparisons] similarity graph into three strictly
nested levels stored in [`PlasmidClusters`][plong.cluster.PlasmidClusters]:

1. **Backbone communities (Tier 1)**: clusters plasmids sharing similar backbones
   ($S_{\text{bb}} \ge \text{min\_backbone\_sim}$, excluding asymmetric containment pairs) by
   maximizing the Constant [Potts model](https://en.wikipedia.org/wiki/Potts_model) (CPM)
   [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) objective at resolution $\gamma$:

   $$\mathcal{H}_{\text{CPM}} = \sum_{c} \left[\sum_{i < j \in c} w_{ij} - \gamma \binom{|c|}{2}\right]$$

   Unlike modularity, CPM has no cohort-size resolution limit: every community keeps average
   internal similarity at least $\gamma$. Next, asymmetric containment pairs ($C_{\max} \ge 0.80$,
   $C_{\min} \le 0.60\,C_{\max}$) are oriented from smaller to larger plasmid (by `backbone_mass`,
   tie-breaking on `length_bp`): small elements contained ($\ge 0.55$) inside $\ge 2$ mutually
   uncontained communities are marked `HUB`, single-parent partial contigs
   ($C_{\max} \ge \text{fragment\_containment}$) join their parent community as `FRAGMENT`, and
   multi-backbone fusions ($\ge 2$ non-hub parent communities each contributing at least 20% share)
   form isolated `COINTEGRATE` communities unless anchored to non-cointegrate peers with
   $S_{\text{bb}} \ge \text{min\_subtype\_sim}$.
2. **Structural subtypes (Tier 2)**: subdivides each community using synteny-weighted similarity:

   $$s_{\text{struct}}(q, t) = S_{\text{bb}}(q, t)\,\bigl(0.5 + 0.5\,S_{\text{syn}}(q, t)\bigr) \ge \text{min\_subtype\_sim}$$

   keeping only pairs with at most `max_subtype_inversions` inversions (and optional
   `max_subtype_indels` gene-block indels).
3. **Outbreak clones (Tier 3)**: subdivides each subtype using SNP-decay edge weights:

   $$w_{\text{out}}(q, t) = 1 - \frac{N_{\text{diff}}(q, t)}{N_{\max} + 1}, \qquad N_{\text{diff}}(q, t) \le N_{\max}$$

   where $N_{\max} = \text{max\_outbreak\_snps}$ (with an optional synonymous-rate cap
   $d_S \le \text{max\_outbreak\_ds}$).

Examples:
    Cluster two identical synthetic plasmids and inspect their 3-tier assignments:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.cluster import Clusterer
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
    clusters = Clusterer()(comps)
    assert len(clusters) == 1 and clusters.num_subtypes == 1 and clusters.num_outbreaks == 1
    assert clusters.assignments.community_ids.tolist() == [0, 0]
    ```
"""

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import field
from enum import IntFlag
from typing import Any, ClassVar, Self, cast, overload

import numpy as np
from baclib.graph.clustering import LeidenClusterer
from baclib.graph.models import Graphs
from baclib.math.clustering import Cluster, Clusters
from baclib.math.sparse import CSRMatrix
from baclib.pipeline import Tool
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from plong.compare import (
    Decomps,
    PlasmidComparisonFlags,
    PlasmidComparisons,
    PlasmidSummaries,
    PlasmidSummary,
)
from plong.io import StageEvent


class PlasmidClusterFlags(IntFlag):
    r"""Per-plasmid bit flags recording representative status and special structural roles.

    Attributes:
        NONE: No flags set.
        COMMUNITY_REP: Medoid representative of its Tier-1 backbone community.
        SUBTYPE_REP: Medoid representative of its Tier-2 structural subtype.
        OUTBREAK_REP: Medoid representative of its Tier-3 outbreak clone.
        SINGLETON: Sole member of a size-1 community.
        FRAGMENT: Incomplete plasmid or contig attached to a larger parent plasmid's community.
        COINTEGRATE: Multi-backbone fusion plasmid combining two or more unrelated parent communities.
        HUB: Small mobile plasmid or cassette contained across two or more unrelated communities.
    """

    NONE = 0
    COMMUNITY_REP = 1 << 0
    SUBTYPE_REP = 1 << 1
    OUTBREAK_REP = 1 << 2
    SINGLETON = 1 << 3
    FRAGMENT = 1 << 4
    COINTEGRATE = 1 << 5
    HUB = 1 << 6


class CommunityFlags(IntFlag):
    r"""Per-community bit flags summarizing community composition.

    Attributes:
        NONE: Standard multi-member community without special role flags.
        SINGLETON: Community containing a single plasmid.
        HAS_FRAGMENTS: Community containing at least one attached `FRAGMENT` plasmid.
        COINTEGRATE: Isolated community representing a multi-backbone cointegrate fusion.
        HUB: Community whose member(s) are flagged as mobile `HUB` elements.
    """

    NONE = 0
    SINGLETON = 1 << 0
    HAS_FRAGMENTS = 1 << 1
    COINTEGRATE = 1 << 2
    HUB = 1 << 3


class PlasmidAssignment(View["PlasmidAssignments"]):
    r"""Read-only cursor for one plasmid's 3-tier cluster membership in [`PlasmidAssignments`][plong.cluster.PlasmidAssignments].

    Attributes:
        plasmid: Nested [`PlasmidSummary`][plong.compare.PlasmidSummary] metadata cursor.
        community_id: 0-based Tier-1 backbone community ID.
        subtype_id: 0-based Tier-2 structural subtype ID (nested inside `community_id`).
        outbreak_id: 0-based Tier-3 outbreak clone ID (nested inside `subtype_id`).
        parent_index: 0-based index of the parent plasmid for attached fragments, or -1 if none.
        flags: Active [`PlasmidClusterFlags`][plong.cluster.PlasmidClusterFlags] bitmask.
    """

    __slots__ = ()
    _batch: PlasmidAssignments
    plasmid: Column[PlasmidSummary] = Column("plasmids")
    community_id: Column[int] = Column("community_ids", int)
    subtype_id: Column[int] = Column("subtype_ids", int)
    outbreak_id: Column[int] = Column("outbreak_ids", int)
    parent_index: Column[int] = Column("parent_indices", int)
    flags: Column[PlasmidClusterFlags] = Column("flags", lambda v: PlasmidClusterFlags(int(v)))


class PlasmidAssignments(Batch[PlasmidAssignment]):
    r"""Flat per-plasmid table holding 3-tier cluster IDs, fragment parents, role flags, and metadata.

    Attributes:
        plasmids: Nested [`PlasmidSummaries`][plong.compare.PlasmidSummaries] cohort metadata.
        community_ids: 0-based Tier-1 community ID per plasmid.
        subtype_ids: 0-based Tier-2 subtype ID per plasmid.
        outbreak_ids: 0-based Tier-3 outbreak clone ID per plasmid.
        parent_indices: 0-based parent plasmid index per plasmid, or -1 when not a fragment.
        flags: Packed [`PlasmidClusterFlags`][plong.cluster.PlasmidClusterFlags] bitmasks.
    """

    plasmids: PlasmidSummaries = field(default_factory=PlasmidSummaries.empty)
    community_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    subtype_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    outbreak_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    parent_indices: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    flags: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)


class ClusterEdge(View["ClusterEdges"]):
    r"""Read-only cursor for one plasmid similarity edge in [`ClusterEdges`][plong.cluster.ClusterEdges].

    Attributes:
        source: 0-based source plasmid index.
        target: 0-based target plasmid index.
        matched_genes: Number of 1-to-1 aligned homologous genes.
        backbone_sim: Symmetric backbone similarity $S_{\text{bb}}$.
        containment: Maximum directional backbone containment $C_{\max}$.
        cargo_sim: Collinear mobile-cargo similarity $S_{\text{cg}}$.
        synteny_sim: Collinear neighbor-step fraction $S_{\text{syn}}$.
        inversions: Number of strand inversions.
        nt_diffs: Total coding nucleotide substitutions across aligned codons.
        ds: Whole-plasmid synonymous substitution rate $d_S$.
        ani: Coding nucleotide identity.
        edge_flags: Active [`PlasmidComparisonFlags`][plong.compare.PlasmidComparisonFlags] bitmask.
    """

    __slots__ = ()
    _batch: ClusterEdges
    source: Column[int] = Column("sources", int)
    target: Column[int] = Column("targets", int)
    matched_genes: Column[int] = Column("matched_genes", int)
    backbone_sim: Column[float] = Column("backbone_sims", float)
    containment: Column[float] = Column("containments", float)
    cargo_sim: Column[float] = Column("cargo_sims", float)
    synteny_sim: Column[float] = Column("synteny_sims", float)
    inversions: Column[int] = Column("inversions", int)
    nt_diffs: Column[int] = Column("nt_diffs", int)
    ds: Column[float] = Column("ds", float)
    ani: Column[float] = Column("anis", float)
    edge_flags: Column[PlasmidComparisonFlags] = Column("edge_flags", lambda v: PlasmidComparisonFlags(int(v)))


class ClusterEdges(Batch[ClusterEdge]):
    r"""Compact plasmid similarity edge table stored inside Stage-4 archives for standalone export and visualization.

    Attributes:
        sources: 0-based source plasmid indices.
        targets: 0-based target plasmid indices.
        matched_genes: Aligned homologous gene counts.
        backbone_sims: Symmetric backbone similarities.
        containments: Maximum directional containments.
        cargo_sims: Collinear cargo similarities.
        synteny_sims: Collinear synteny fractions.
        inversions: Strand inversion counts.
        nt_diffs: Coding nucleotide difference counts.
        ds: Whole-plasmid synonymous substitution rates.
        anis: Coding nucleotide identities.
        edge_flags: Packed [`PlasmidComparisonFlags`][plong.compare.PlasmidComparisonFlags] masks.
    """

    sources: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    targets: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    matched_genes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    backbone_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    containments: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    cargo_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    synteny_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    inversions: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    nt_diffs: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    ds: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    anis: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    edge_flags: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)

    @classmethod
    def from_comparisons(cls, comparisons: PlasmidComparisons) -> Self:
        r"""Copy summary edge metrics from Stage-3 [`PlasmidComparisons`][plong.compare.PlasmidComparisons].

        Args:
            comparisons: Source Stage-3 comparison table.

        Returns:
            Populated [`ClusterEdges`][plong.cluster.ClusterEdges] batch.
        """
        if len(comparisons) == 0:
            return cls.empty()
        dec = comparisons.decomps
        div = comparisons.divergences
        return cls(
            sources=comparisons.query_indices,
            targets=comparisons.target_indices,
            matched_genes=comparisons.matched_genes,
            backbone_sims=dec.backbone_sims,
            containments=dec.containments,
            cargo_sims=dec.cargo_sims,
            synteny_sims=dec.synteny_sims,
            inversions=dec.inversions,
            nt_diffs=div.nt_diffs,
            ds=div.ds,
            anis=div.anis,
            edge_flags=comparisons.flags,
        )


class PlasmidCluster(Cluster):
    r"""Read-only cursor for one Tier-1 backbone community in [`PlasmidClusters`][plong.cluster.PlasmidClusters].

    Attributes:
        n_subtypes: Number of Tier-2 structural subtypes nested inside this community.
        n_outbreaks: Number of Tier-3 outbreak clones nested inside this community.
        mean_sim: Mean symmetric backbone similarity among non-asymmetric pairs inside the community
            (1.0 for singleton communities).
        flags: Active [`CommunityFlags`][plong.cluster.CommunityFlags] bitmask.
    """

    __slots__ = ()
    n_subtypes: Column[int] = Column("n_subtypes", int)
    n_outbreaks: Column[int] = Column("n_outbreaks", int)
    mean_sim: Column[float] = Column("mean_sims", float)
    flags: Column[CommunityFlags] = Column("flags", lambda v: CommunityFlags(int(v)))


class PlasmidClusters(Clusters):
    r"""Stage-4 3-tier plasmid clustering database subclassing [`Clusters`][baclib.math.clustering.Clusters].

    Each row is one Tier-1 backbone community ordered by descending member count, while shared
    `assignments` ([`PlasmidAssignments`][plong.cluster.PlasmidAssignments]) and `edges`
    ([`ClusterEdges`][plong.cluster.ClusterEdges]) provide per-plasmid 3-tier labels, on-demand
    `subtypes` and `outbreaks` views, and standalone visualization and TSV export.

    Attributes:
        representatives: 0-based medoid plasmid index for each community.
        members: Flat ragged array of 0-based member plasmid indices.
        offsets: Start offset of each community in `members`.
        lengths: Number of plasmids in each community.
        n_subtypes: Count of Tier-2 subtypes inside each community.
        n_outbreaks: Count of Tier-3 outbreak clones inside each community.
        mean_sims: Mean internal backbone similarity per community.
        flags: Packed [`CommunityFlags`][plong.cluster.CommunityFlags] per community.
        assignments: Shared per-plasmid [`PlasmidAssignments`][plong.cluster.PlasmidAssignments] table.
        edges: Shared [`ClusterEdges`][plong.cluster.ClusterEdges] similarity graph.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("members",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("assignments", "edges")
    _view_type: ClassVar[type[Any] | None] = PlasmidCluster

    representatives: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    members: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    n_subtypes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    n_outbreaks: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    mean_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    flags: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    assignments: PlasmidAssignments = field(default_factory=PlasmidAssignments.empty)
    edges: ClusterEdges = field(default_factory=ClusterEdges.empty)

    @overload
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> PlasmidCluster: ...

    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | Sequence[Any]) -> Self: ...

    @overload
    def __getitem__(
        self, item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any]
    ) -> PlasmidCluster | Self: ...

    def __getitem__(
        self, item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any]
    ) -> PlasmidCluster | Self:
        r"""Select one [`PlasmidCluster`][plong.cluster.PlasmidCluster] community or a sliced batch.

        Args:
            item: Integer community index, slice, boolean mask, or index sequence/array.

        Returns:
            A [`PlasmidCluster`][plong.cluster.PlasmidCluster] cursor for integer indices, or a
            sliced [`PlasmidClusters`][plong.cluster.PlasmidClusters] batch otherwise.
        """
        return cast(PlasmidCluster | Self, super().__getitem__(item))

    def __iter__(self) -> Iterator[PlasmidCluster]:
        r"""Yield each Tier-1 backbone community in descending-size order."""
        for i in range(len(self)):
            yield cast(PlasmidCluster, self._get_view(i))

    @property
    def num_plasmids(self) -> int:
        r"""Total number of plasmids in the clustered cohort."""
        return len(self.assignments) if len(self.assignments) > 0 else self.n_nodes

    @property
    def plasmids(self) -> PlasmidSummaries:
        r"""Shared `PlasmidSummaries` cohort metadata batch."""
        return self.assignments.plasmids

    @property
    def num_subtypes(self) -> int:
        r"""Total number of Tier-2 Structural Subtypes across all communities."""
        return 0 if len(self.assignments) == 0 else int(self.assignments.subtype_ids.max()) + 1

    @property
    def num_outbreaks(self) -> int:
        r"""Total number of Tier-3 Outbreak Clones across all subtypes."""
        return 0 if len(self.assignments) == 0 else int(self.assignments.outbreak_ids.max()) + 1

    @staticmethod
    def _bucket_clusters(
        labels: Types.Int32Array,
        flags: Types.UInt8Array,
        rep_bit: PlasmidClusterFlags,
    ) -> Clusters:
        if len(labels) == 0:
            return Clusters.empty()
        k = int(labels.max()) + 1
        if k <= 0:
            return Clusters.empty()
        indptr, order = RaggedBatch.bucket_by_u32(labels.astype(np.uint32), k)
        members = order.astype(np.int32)
        offsets = indptr[:-1]
        lengths = np.diff(indptr).astype(np.int32)
        reps = members[offsets].copy()
        is_rep = (flags & np.uint8(rep_bit)) != np.uint8(0)
        if bool(np.any(is_rep)):
            rep_idx = np.flatnonzero(is_rep).astype(np.int32)
            reps[labels[rep_idx]] = rep_idx
        return Clusters(representatives=reps, members=members, offsets=offsets, lengths=lengths)

    @property
    def subtypes(self) -> Clusters:
        r"""Materialize Tier-2 structural subtypes as a [`Clusters`][baclib.math.clustering.Clusters] batch in $O(M)$."""
        return self._bucket_clusters(
            self.assignments.subtype_ids, self.assignments.flags, PlasmidClusterFlags.SUBTYPE_REP
        )

    @property
    def outbreaks(self) -> Clusters:
        r"""Materialize Tier-3 outbreak clones as a [`Clusters`][baclib.math.clustering.Clusters] batch in $O(M)$."""
        return self._bucket_clusters(
            self.assignments.outbreak_ids, self.assignments.flags, PlasmidClusterFlags.OUTBREAK_REP
        )


class Clusterer(Tool[PlasmidComparisons, PlasmidClusters]):
    r"""Stage-4 tool partitioning [`PlasmidComparisons`][plong.compare.PlasmidComparisons] into 3 nested tiers.

    Runs weighted Constant [Potts model](https://en.wikipedia.org/wiki/Potts_model) (CPM)
    [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) clustering across backbone communities,
    structural subtypes, and SNP-bounded outbreak clones, with asymmetric post-resolution for
    partial fragments, multi-backbone cointegrates, and mobile hubs.

    Attributes:
        min_backbone_sim: Minimum symmetric backbone similarity $S_{\text{bb}} \in [0, 1]$ kept in
            the Tier-1 community graph.
        community_resolution: CPM density resolution $\gamma \in (0, 1]$ for Tier-1 communities.
        fragment_containment: Minimum asymmetric containment $C_{\max} \in [0, 1]$ for attaching
            partial fragments and identifying cointegrate parent communities.
        min_subtype_sim: Minimum synteny-weighted similarity $s_{\text{struct}} \in [0, 1]$ kept in
            the Tier-2 subtype graph.
        subtype_resolution: CPM density resolution $\gamma \in (0, 1]$ for Tier-2 subtypes.
        max_subtype_inversions: Maximum strand inversions permitted between two plasmids in the same
            structural subtype.
        max_subtype_indels: Optional maximum unmatched gene-block count allowed within one subtype
            (`None` disables indel gating).
        max_outbreak_snps: Maximum coding nucleotide differences (`nt_diffs`) allowed between two
            plasmids in the same Tier-3 outbreak clone.
        max_outbreak_ds: Optional maximum synonymous substitution rate $d_S$ allowed within one
            outbreak clone (`None` disables $d_S$ gating).
        outbreak_resolution: CPM density resolution $\gamma \in (0, 1]$ on SNP-decay weights for
            Tier-3 outbreak clones.
        seed: Random seed passed to [`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer] for
            reproducible runs.

    References:
        - Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: guaranteeing
          well-connected communities. *Scientific Reports*, 9, 5233.
        - Frolova, D., Lima, L., Roberts, L. W., Bohnenkämper, L., Rachtman, E., Mirarab, S., &
          Iqbal, Z. (2024). Applying rearrangement distances to enable plasmid epidemiology with
          pling. *Genome Biology*, 25, 255.
    """

    streamable: ClassVar[bool] = False
    _LEIDEN_WEIGHT_SCALE: ClassVar[float] = 1000.0
    _ASYM_MAX_RATIO: ClassVar[float] = 0.60
    _HUB_MIN_CONTAINMENT: ClassVar[float] = 0.55
    _COINT_MIN_SHARE: ClassVar[float] = 0.20

    min_backbone_sim: float = 0.30
    community_resolution: float = 0.30
    fragment_containment: float = 0.70
    min_subtype_sim: float = 0.80
    subtype_resolution: float = 0.55
    max_subtype_inversions: int = 1
    max_subtype_indels: int | None = None
    max_outbreak_snps: int = 15
    max_outbreak_ds: float | None = None
    outbreak_resolution: float = 0.50
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_backbone_sim <= 1.0):
            raise ValueError(f"min_backbone_sim must be in [0.0, 1.0], got {self.min_backbone_sim}.")
        if not (0.0 < self.community_resolution <= 1.0):
            raise ValueError(f"community_resolution must be in (0.0, 1.0], got {self.community_resolution}.")
        if not (0.0 <= self.fragment_containment <= 1.0):
            raise ValueError(f"fragment_containment must be in [0.0, 1.0], got {self.fragment_containment}.")
        if not (0.0 <= self.min_subtype_sim <= 1.0):
            raise ValueError(f"min_subtype_sim must be in [0.0, 1.0], got {self.min_subtype_sim}.")
        if not (0.0 < self.subtype_resolution <= 1.0):
            raise ValueError(f"subtype_resolution must be in (0.0, 1.0], got {self.subtype_resolution}.")
        if self.max_subtype_inversions < 0:
            raise ValueError(f"max_subtype_inversions must be >= 0, got {self.max_subtype_inversions}.")
        if self.max_subtype_indels is not None and self.max_subtype_indels < 0:
            raise ValueError(f"max_subtype_indels must be >= 0 or None, got {self.max_subtype_indels}.")
        if self.max_outbreak_snps < 0:
            raise ValueError(f"max_outbreak_snps must be >= 0, got {self.max_outbreak_snps}.")
        if self.max_outbreak_ds is not None and not (np.isfinite(self.max_outbreak_ds) and self.max_outbreak_ds >= 0.0):
            raise ValueError(f"max_outbreak_ds must be a finite float >= 0.0 or None, got {self.max_outbreak_ds}.")
        if not (0.0 < self.outbreak_resolution <= 1.0):
            raise ValueError(f"outbreak_resolution must be in (0.0, 1.0], got {self.outbreak_resolution}.")

    def _run_cpm_leiden(
        self,
        n_nodes: int,
        rows: Types.Int32Array,
        cols: Types.Int32Array,
        weights: Types.Float64Array,
        resolution: float,
    ) -> Types.Int32Array:
        if n_nodes == 0:
            return Types.EMPTY_I32
        if len(rows) == 0:
            return np.arange(n_nodes, dtype=np.int32)
        csr = CSRMatrix.from_coo(n_nodes, n_nodes, rows, cols, weights, dup_op="max")
        graph = Graphs.from_csr(csr, directed=False, weight_scale=self._LEIDEN_WEIGHT_SCALE)
        clusters = LeidenClusterer(
            resolution=max(float(resolution), 1e-6) * self._LEIDEN_WEIGHT_SCALE,
            objective="cpm",
            weighted=True,
            seed=self.seed,
        )(graph)
        return clusters.cluster_ids

    def _resolve_asymmetric(
        self,
        m: int,
        raw_comm: Types.Int32Array,
        q: Types.Int32Array,
        t: Types.Int32Array,
        dec: Decomps,
        is_asym: Types.BoolArray,
        pl: PlasmidSummaries,
    ) -> tuple[Types.Int32Array, Types.BoolArray, Types.BoolArray, Types.BoolArray, Types.Int32Array]:
        comm = raw_comm.copy()
        is_frag = np.zeros(m, dtype=np.bool_)
        is_coint = np.zeros(m, dtype=np.bool_)
        is_hub = np.zeros(m, dtype=np.bool_)
        parent_idx = np.full(m, -1, dtype=np.int32)
        if len(q) == 0 or m < 2:
            return comm, is_frag, is_coint, is_hub, parent_idx

        frag_thr = float(self.fragment_containment)
        hub_thr = min(frag_thr, self._HUB_MIN_CONTAINMENT)
        containments = dec.containments
        min_containments = dec.min_containments
        keep_dir = (
            np.isfinite(containments)
            & (containments >= np.float32(hub_thr))
            & (is_asym | (min_containments <= np.float32(self._ASYM_MAX_RATIO) * containments))
        )
        if not bool(np.any(keep_dir)):
            return comm, is_frag, is_coint, is_hub, parent_idx

        bb_masses = pl.backbone_masses
        lengths_bp = pl.lengths_bp
        qd, td = q[keep_dir], t[keep_dir]
        cd, mcd = containments[keep_dir], min_containments[keep_dir]
        q_small = (bb_masses[qd] < bb_masses[td]) | (
            (bb_masses[qd] == bb_masses[td]) & (lengths_bp[qd] < lengths_bp[td])
        )
        t_small = (bb_masses[td] < bb_masses[qd]) | (
            (bb_masses[td] == bb_masses[qd]) & (lengths_bp[td] < lengths_bp[qd])
        )
        strict_dir = q_small | t_small
        if not bool(np.any(strict_dir)):
            return comm, is_frag, is_coint, is_hub, parent_idx

        small_u = np.where(q_small[strict_dir], qd[strict_dir], td[strict_dir])
        large_v = np.where(q_small[strict_dir], td[strict_dir], qd[strict_dir])
        c_val = cd[strict_dir]
        mc_val = mcd[strict_dir]

        plasmid_supers: dict[int, set[int]] = {}
        containers_hub: dict[int, list[int]] = {}
        containers_frag: dict[int, list[tuple[int, float]]] = {}
        for u_i, v_i, cv in zip(small_u.tolist(), large_v.tolist(), c_val.tolist(), strict=True):
            if cv >= hub_thr:
                plasmid_supers.setdefault(u_i, set()).add(v_i)
                containers_hub.setdefault(u_i, []).append(v_i)
            if cv >= frag_thr:
                containers_frag.setdefault(u_i, []).append((v_i, float(cv)))

        for u_i, vs in containers_hub.items():
            cu = int(comm[u_i])
            ext_vs = [v_i for v_i in vs if int(comm[v_i]) != cu]
            min_vs = [
                v_i for v_i in ext_vs if not any(v_i in plasmid_supers.get(v_j, ()) for v_j in ext_vs if v_j != v_i)
            ]
            if len({int(comm[v_i]) for v_i in min_vs}) >= 2:
                is_hub[u_i] = True

        eff_comm = comm.copy()
        comm_counts = np.bincount(comm.astype(np.int64), minlength=int(comm.max()) + 1)
        for u_i, pairs in containers_frag.items():
            if is_hub[u_i]:
                continue
            cu = int(comm[u_i])
            if int(comm_counts[cu]) != 1 or bool(pl.circular[u_i]):
                continue
            ext_vs = [v_i for v_i, _ in pairs if int(comm[v_i]) != cu]
            min_vs = [
                v_i for v_i in ext_vs if not any(v_i in plasmid_supers.get(v_j, ()) for v_j in ext_vs if v_j != v_i)
            ]
            min_cids = {int(comm[v_i]) for v_i in min_vs}
            if len(min_cids) == 1:
                eff_comm[u_i] = next(iter(min_cids))

        contained_by_v: dict[int, set[int]] = {}
        for u_i, v_i, cv, mcv in zip(small_u.tolist(), large_v.tolist(), c_val.tolist(), mc_val.tolist(), strict=True):
            if cv >= frag_thr and float(mcv) >= self._COINT_MIN_SHARE and not is_hub[u_i]:
                contained_by_v.setdefault(v_i, set()).add(int(eff_comm[u_i]))

        cand_coint = np.zeros(m, dtype=np.bool_)
        for v_i, sub_comms in contained_by_v.items():
            if len(sub_comms) >= 2 and not is_hub[v_i]:
                cand_coint[v_i] = True

        if bool(np.any(cand_coint)):
            strong_sym = (
                (~is_asym)
                & np.isfinite(dec.backbone_sims)
                & (dec.backbone_sims >= np.float32(self.min_subtype_sim))
                & (comm[q] == comm[t])
            )
            qs, ts = q[strong_sym], t[strong_sym]
            anchored_normal = ~cand_coint
            for _ in range(4):
                newly_anchored = np.zeros(m, dtype=np.bool_)
                if len(qs) > 0:
                    newly_anchored[qs[cand_coint[qs] & anchored_normal[ts]]] = True
                    newly_anchored[ts[cand_coint[ts] & anchored_normal[qs]]] = True
                newly_anchored &= ~anchored_normal
                if not bool(np.any(newly_anchored)):
                    break
                anchored_normal |= newly_anchored
            is_coint = cand_coint & (~anchored_normal)

        if bool(np.any(is_coint)):
            next_cid = int(comm.max()) + 1
            for cid in np.unique(comm[is_coint]).tolist():
                in_c = comm == cid
                c_coint = in_c & is_coint
                if bool(np.any(in_c & ~is_coint)):
                    comm[c_coint] = next_cid
                    next_cid += 1

        for _ in range(3):
            changed = False
            comm_groups: dict[int, list[int]] = {}
            for idx_i in range(m):
                if not is_coint[idx_i] and not is_hub[idx_i]:
                    comm_groups.setdefault(int(comm[idx_i]), []).append(idx_i)
            ordered_cids = sorted(comm_groups, key=lambda c: float(np.max(bb_masses[comm_groups[c]])))
            for cid in ordered_cids:
                members = comm_groups[cid]
                if all(bool(is_frag[u_i]) for u_i in members):
                    continue
                target_comms: set[int] = set()
                best_parent: dict[int, int] = {}
                valid_all = True
                for u_i in members:
                    ext = [
                        (v_i, cv)
                        for v_i, cv in containers_frag.get(u_i, ())
                        if not is_coint[v_i] and int(comm[v_i]) != cid
                    ]
                    if not ext:
                        valid_all = False
                        break
                    for v_i, _ in ext:
                        target_comms.add(int(comm[v_i]))
                    best_parent[u_i] = max(ext, key=lambda pair: (pair[1], int(lengths_bp[pair[0]]), -pair[0]))[0]
                if valid_all and len(target_comms) == 1:
                    c_parent = next(iter(target_comms))
                    for u_i in members:
                        comm[u_i] = c_parent
                        is_frag[u_i] = True
                        parent_idx[u_i] = best_parent[u_i]
                    changed = True
            if not changed:
                break
        return comm, is_frag, is_coint, is_hub, parent_idx

    @staticmethod
    def _canonicalize_partition(
        m: int,
        raw_labels: Types.Int32Array,
        parent_ids: Types.Int32Array | None,
        u_e: Types.Int32Array,
        v_e: Types.Int32Array,
        w_e: Types.Float64Array,
        circular: Types.BoolArray,
        lengths_bp: Types.Int64Array,
        is_frag: Types.BoolArray,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        if m == 0:
            e = Types.EMPTY_I32
            return e, e, e, e, e
        if parent_ids is not None:
            keys = (parent_ids.astype(np.int64) << np.int64(32)) | (raw_labels.astype(np.int64) & np.int64(0xFFFFFFFF))
            _, comp = np.unique(keys, return_inverse=True)
        else:
            _, comp = np.unique(raw_labels, return_inverse=True)
        comp_i32 = comp.astype(np.int32)
        k = int(comp_i32.max()) + 1
        indptr, order = RaggedBatch.bucket_by_u32(comp_i32.astype(np.uint32), k)

        intra_w = np.zeros(m, dtype=np.float64)
        if len(u_e) > 0:
            same = comp_i32[u_e] == comp_i32[v_e]
            if bool(np.any(same)):
                intra_w = np.bincount(u_e[same], weights=w_e[same], minlength=m) + np.bincount(
                    v_e[same], weights=w_e[same], minlength=m
                )

        raw_reps = np.empty(k, dtype=np.int32)
        sort_keys: list[tuple[int, int, int, int]] = []
        for c in range(k):
            s_i, e_i = int(indptr[c]), int(indptr[c + 1])
            mem = order[s_i:e_i].tolist()
            best_u = max(
                mem,
                key=lambda u: (
                    2 if (bool(circular[u]) and not bool(is_frag[u])) else (1 if not bool(is_frag[u]) else 0),
                    float(intra_w[u]),
                    int(lengths_bp[u]),
                    -int(u),
                ),
            )
            raw_reps[c] = int(best_u)
            p_key = int(parent_ids[mem[0]]) if parent_ids is not None else 0
            sort_keys.append((p_key, -(e_i - s_i), min(mem), c))

        sort_keys.sort()
        old_order = np.array([sk[3] for sk in sort_keys], dtype=np.int32)
        remap = np.empty(k, dtype=np.int32)
        remap[old_order] = np.arange(k, dtype=np.int32)
        new_labels = remap[comp_i32]
        new_reps = raw_reps[old_order]
        new_ip, new_ord = RaggedBatch.bucket_by_u32(new_labels.astype(np.uint32), k)
        return new_labels, new_reps, new_ord.astype(np.int32), new_ip[:-1], np.diff(new_ip).astype(np.int32)

    def __call__(
        self,
        comparisons: PlasmidComparisons,
        /,
        *,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> PlasmidClusters:
        r"""Partition `comparisons` into nested communities, structural subtypes, and outbreak clones.

        Args:
            comparisons: Stage-3 [`PlasmidComparisons`][plong.compare.PlasmidComparisons] table.
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records after
                each internal step.

        Returns:
            Stage-4 [`PlasmidClusters`][plong.cluster.PlasmidClusters] archive containing community
            records, per-plasmid assignments, and summary similarity edges.

        Raises:
            TypeError: If `comparisons` is not a `PlasmidComparisons` instance.
        """
        if not isinstance(comparisons, PlasmidComparisons):
            raise TypeError(f"Clusterer expects a Stage-3 PlasmidComparisons batch, got {type(comparisons).__name__}.")
        cmp = comparisons
        m = cmp.num_plasmids
        if m == 0:
            return PlasmidClusters.empty()

        pl = cmp.plasmids
        if len(pl) != m:
            pl = PlasmidSummaries(
                names=np.array([f"plasmid_{i}".encode("ascii") for i in range(m)], dtype="S"),
                lengths_bp=np.zeros(m, dtype=np.int64),
                gene_counts=np.zeros(m, dtype=np.uint32),
                circular=np.zeros(m, dtype=np.bool_),
                backbone_masses=np.ones(m, dtype=np.float32),
            )
        q = cmp.query_indices.astype(np.int32, copy=False)
        t = cmp.target_indices.astype(np.int32, copy=False)
        dec = cmp.decomps
        div = cmp.divergences
        is_asym = (cmp.flags & np.uint8(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT)) != np.uint8(0)

        t0 = time.perf_counter()
        keep_bb = (~is_asym) & np.isfinite(dec.backbone_sims) & (dec.backbone_sims >= np.float32(self.min_backbone_sim))
        q_bb, t_bb, w_bb = q[keep_bb], t[keep_bb], dec.backbone_sims[keep_bb].astype(np.float64)
        raw_comm = self._run_cpm_leiden(m, q_bb, t_bb, w_bb, self.community_resolution)
        raw_comm, is_frag, is_coint, is_hub, parent_idx = self._resolve_asymmetric(m, raw_comm, q, t, dec, is_asym, pl)
        comm_ids, comm_reps, comm_members, comm_offs, comm_lens = self._canonicalize_partition(
            m, raw_comm, None, q_bb, t_bb, w_bb, pl.circular, pl.lengths_bp, is_frag
        )
        n_comm = len(comm_reps)
        StageEvent.emit(
            on_stage,
            "communities",
            t0,
            {
                "n_plasmids": m,
                "n_communities": n_comm,
                "n_fragments": int(np.count_nonzero(is_frag)),
                "n_cointegrates": int(np.count_nonzero(is_coint)),
                "n_hubs": int(np.count_nonzero(is_hub)),
            },
        )

        t0 = time.perf_counter()
        s_struct = (
            (dec.backbone_sims * (np.float32(0.5) + np.float32(0.5) * dec.synteny_sims)).astype(np.float32)
            if len(q) > 0
            else Types.EMPTY_F32
        )
        keep_sub = (
            (comm_ids[q] == comm_ids[t])
            & (~is_asym)
            & (dec.inversions <= np.uint32(self.max_subtype_inversions))
            & np.isfinite(s_struct)
            & (s_struct >= np.float32(self.min_subtype_sim))
        )
        if self.max_subtype_indels is not None:
            keep_sub &= dec.indel_blocks <= np.uint32(self.max_subtype_indels)
        q_sub, t_sub, w_sub = q[keep_sub], t[keep_sub], s_struct[keep_sub].astype(np.float64)
        raw_sub = self._run_cpm_leiden(m, q_sub, t_sub, w_sub, self.subtype_resolution)
        sub_ids, sub_reps, _, _, _ = self._canonicalize_partition(
            m, raw_sub, comm_ids, q_sub, t_sub, w_sub, pl.circular, pl.lengths_bp, is_frag
        )
        n_sub = len(sub_reps)
        StageEvent.emit(on_stage, "subtypes", t0, {"n_subtypes": n_sub})

        t0 = time.perf_counter()
        keep_out = (
            (sub_ids[q] == sub_ids[t])
            & (cmp.matched_genes >= np.uint32(1))
            & (div.nt_diffs <= np.uint32(self.max_outbreak_snps))
        )
        if self.max_outbreak_ds is not None:
            keep_out &= np.isfinite(div.ds) & (div.ds <= np.float32(self.max_outbreak_ds))
        q_out, t_out = q[keep_out], t[keep_out]
        w_out = (
            1.0 - (div.nt_diffs[keep_out].astype(np.float64) / float(self.max_outbreak_snps + 1))
            if len(q_out) > 0
            else Types.EMPTY_F64
        )
        raw_out = self._run_cpm_leiden(m, q_out, t_out, w_out, self.outbreak_resolution)
        out_ids, out_reps, _, _, _ = self._canonicalize_partition(
            m, raw_out, sub_ids, q_out, t_out, w_out, pl.circular, pl.lengths_bp, is_frag
        )
        n_out = len(out_reps)
        StageEvent.emit(on_stage, "outbreaks", t0, {"n_outbreaks": n_out})

        pl_flags = np.zeros(m, dtype=np.uint8)
        pl_flags[comm_reps] |= np.uint8(PlasmidClusterFlags.COMMUNITY_REP)
        pl_flags[sub_reps] |= np.uint8(PlasmidClusterFlags.SUBTYPE_REP)
        pl_flags[out_reps] |= np.uint8(PlasmidClusterFlags.OUTBREAK_REP)
        pl_flags[comm_lens[comm_ids] == 1] |= np.uint8(PlasmidClusterFlags.SINGLETON)
        pl_flags[is_frag] |= np.uint8(PlasmidClusterFlags.FRAGMENT)
        pl_flags[is_coint] |= np.uint8(PlasmidClusterFlags.COINTEGRATE)
        pl_flags[is_hub] |= np.uint8(PlasmidClusterFlags.HUB)

        comm_of_sub = comm_ids[sub_reps]
        comm_of_out = comm_ids[out_reps]
        n_sub_per_c = np.bincount(comm_of_sub, minlength=n_comm).astype(np.uint32)
        n_out_per_c = np.bincount(comm_of_out, minlength=n_comm).astype(np.uint32)

        mean_sims = np.where(comm_lens == 1, np.float32(1.0), np.float32(0.0)).astype(np.float32)
        if len(q) > 0:
            intra_c = (comm_ids[q] == comm_ids[t]) & (~is_asym) & np.isfinite(dec.backbone_sims)
            if bool(np.any(intra_c)):
                ic_cid = comm_ids[q[intra_c]]
                c_sum = np.bincount(ic_cid, weights=dec.backbone_sims[intra_c].astype(np.float64), minlength=n_comm)
                c_cnt = np.bincount(ic_cid, minlength=n_comm)
                has_e = c_cnt > 0
                mean_sims = np.where(
                    has_e,
                    (c_sum / np.where(has_e, c_cnt, 1)).astype(np.float32),
                    mean_sims,
                ).astype(np.float32)

        c_flags = np.zeros(n_comm, dtype=np.uint8)
        c_flags[comm_lens == 1] |= np.uint8(CommunityFlags.SINGLETON)
        if bool(np.any(is_frag)):
            c_flags[np.unique(comm_ids[is_frag])] |= np.uint8(CommunityFlags.HAS_FRAGMENTS)
        if bool(np.any(is_coint)):
            c_flags[np.unique(comm_ids[is_coint])] |= np.uint8(CommunityFlags.COINTEGRATE)
        if bool(np.any(is_hub)):
            c_flags[np.unique(comm_ids[is_hub])] |= np.uint8(CommunityFlags.HUB)

        assignments = PlasmidAssignments(
            plasmids=pl,
            community_ids=comm_ids,
            subtype_ids=sub_ids,
            outbreak_ids=out_ids,
            parent_indices=parent_idx,
            flags=pl_flags,
        )
        return PlasmidClusters(
            representatives=comm_reps,
            members=comm_members,
            offsets=comm_offs,
            lengths=comm_lens,
            n_subtypes=n_sub_per_c,
            n_outbreaks=n_out_per_c,
            mean_sims=mean_sims,
            flags=c_flags,
            assignments=assignments,
            edges=ClusterEdges.from_comparisons(cmp),
        )
