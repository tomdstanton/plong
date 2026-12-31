r"""Pan-plasmid database compaction, protein homology, codon delta compression, and neighbor conservation.

Compiles gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes]) into a pan-plasmid database
([`PanPlasmids`][plong.compact.PanPlasmids]) using [`Compactor`][plong.compact.Compactor].
Rather than collapsing genes into hard orthogroup clusters up front, `PanPlasmids` keeps every plasmid's
exact circular or linear gene order while storing deduplicated coding DNA alleles
([`CodonDeltas`][baclib.seq.codons.CodonDeltas]), deduplicated proteins, a sparse
[BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) similarity matrix $H$, and per-protein
neighbor-consistency scores $c_u$.

Pairwise protein similarity $H_{uv} \in [0, 1]$ normalizes the banded BLOSUM62 alignment score
$S(u, v)$ against both self-alignment scores:

$$H_{uv} = \operatorname{clip}\!\left(\frac{2\,S(u, v)}{S(u, u) + S(v, v)},\; 0,\; 1\right)$$

retaining pairs whose aligned span covers at least `min_aa_coverage` of both proteins and whose
identity is at least `min_aa_identity` (capped to `max_homologs` neighbors per protein, with
$H_{uu} = 1$). To separate conserved backbones from mobile cargo, [`Compactor`][plong.compact.Compactor]
scores how consistently each protein $u$ borders similar neighbors on its $5'$ and $3'$ ends:

$$p_{u,e} = \frac{f_{u,e}^\top H f_{u,e} + w_0 p_0}{d_{u,e}^2 + w_0}, \qquad c_u = \operatorname{clip}\!\left(\frac{\sqrt{p_{u,5'}\, p_{u,3'}}}{\mu_u},\; 0,\; 1\right), \qquad \mu_u = \frac{\text{copy\_count}(u)}{\max(\text{plasmid\_count}(u), 1)}$$

where $f_{u,e}(v)$ counts occurrences of protein $v$ next to end $e \in \{5', 3'\}$ of protein $u$,
$d_{u,e} = \sum_v f_{u,e}(v)$, and $(w_0, p_0)$ are `prior_weight` and `prior_purity`. Summing $c_u$
and $1 - c_u$ over a plasmid's genes yields its backbone and cargo masses:

$$M^{\text{bb}}_p = \sum_{i \in V_p} c_{u(i)}, \qquad M^{\text{cg}}_p = \sum_{i \in V_p} \operatorname{clip}(1 - c_{u(i)},\; 0,\; 1)$$

Examples:
    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.compact import Compactor
    from plong.extract import Extractor

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    seqs = Seqs.from_parts([b"p_01 [topology=circular]", b"p_02 [topology=circular]"], [dna, dna])
    pan = Compactor()(Extractor(gene_finder=GeneFinder(meta=True))(seqs))
    assert len(pan) == 2 and pan.num_alleles == 2 and pan.num_proteins == 2
    ```
"""

import time
from collections.abc import Callable, Iterable
from dataclasses import field
from typing import Any, ClassVar, Literal, Self

import numpy as np
from baclib.client.seqhub import ProteinAnnotations
from baclib.graph.clustering import LeidenClusterer
from baclib.graph.models import Edge, Graph, Graphs, QuotientGraphs
from baclib.hashing import KeyedBase
from baclib.interval import Intervals
from baclib.math.sparse import CSRMatrix, PlusTimes
from baclib.pipeline import Tool
from baclib.seq.align.anchors import AnchorFinder, Anchors
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.codons import CodonDeltas
from baclib.seq.genome import GeneEdge, GeneNode, Genomes
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.struct import Column
from baclib.types import Types

from plong._ann import _Annotations
from plong.extract import Plasmids
from plong.io import Archive, StepEvent


class PanPlasmid[B: PanPlasmids = Any](Graph[B]):
    r"""Read-only cursor for one compacted plasmid in [`PanPlasmids`][plong.compact.PanPlasmids].

    Attributes:
        name: Plasmid accession or identifier bytes.
        length_bp: Total DNA length of the plasmid in base pairs.
        is_circular: Whether every contig in this plasmid is circular.
    """

    __slots__ = ()
    _batch: B
    _node_cls: ClassVar[type[Any]] = GeneNode
    _edge_cls: ClassVar[type[Edge]] = GeneEdge
    _type_mask: ClassVar[int] = int(GeneNode.ID.mask)

    name: Column[bytes] = Column("names", bytes)
    length_bp: Column[int] = Column("lengths_bp", int)
    is_circular: Column[bool] = Column("circular", bool)

    @property
    def contig_indices(self) -> Types.UInt32Array:
        r"""Zero-copy slice of per-ORF contig indices for this plasmid."""
        return self._node_slice(self._batch.contig_indices)

    @property
    def intervals(self) -> Intervals:
        r"""Zero-copy slice of per-ORF genomic [`Intervals`][baclib.interval.Intervals] for this plasmid."""
        return self._node_batch_slice(self._batch.intervals)

    @property
    def allele_ids(self) -> Types.UInt32Array:
        r"""Zero-copy slice of global [`CodonDeltas`][baclib.seq.codons.CodonDeltas] allele IDs for this plasmid."""
        return self._node_slice(self._batch.allele_ids)

    @property
    def protein_ids(self) -> Types.UInt32Array:
        r"""Zero-copy slice of global deduplicated protein IDs for this plasmid."""
        return self._node_slice(self._batch.protein_ids)


class PanPlasmids[T: PanPlasmid = PanPlasmid](Graphs[T], KeyedBase):
    r"""Pan-plasmid database storing gene-order graphs, compressed alleles, and protein homology.

    Each record represents one plasmid's circular or linear gene-order graph, while shared arrays
    hold deduplicated coding alleles ([`CodonDeltas`][baclib.seq.codons.CodonDeltas]), unique
    amino-acid sequences ([`Seqs`][baclib.seq.models.Seqs]), the sparse
    [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
    BLOSUM62 protein similarity matrix $H$ ([`CSRMatrix`][baclib.math.sparse.CSRMatrix]), and
    per-protein neighbor-consistency scores.

    Attributes:
        contig_indices: Per-gene 0-based source contig index.
        intervals: Per-gene genomic coordinates and strands.
        allele_ids: Per-gene index into shared `alleles`.
        protein_ids: Per-gene index into shared `proteins`.
        names: Per-plasmid identifier byte strings.
        lengths_bp: Per-plasmid total sequence length in base pairs.
        circular: Per-plasmid boolean flag indicating circular replicons.
        alleles: Shared lossless store of unique coding DNA alleles.
        proteins: Shared batch of unique translated protein sequences.
        allele_protein_ids: Maps each unique allele index to its unique protein index.
        homology: Shared sparse matrix of self-normalized BLOSUM62 scores $H$.
        protein_conservation: Per-protein neighbor-consistency score $c_u \in [0, 1]$.
        protein_plasmid_counts: Number of distinct plasmids carrying each unique protein.
        protein_copy_counts: Total gene occurrences of each unique protein across the cohort.
    """

    _node_fields: ClassVar[tuple[str, ...]] = ("contig_indices", "intervals", "allele_ids", "protein_ids")
    _record_fields: ClassVar[tuple[str, ...]] = ("names", "lengths_bp", "circular")
    _key_field: ClassVar[str] = "names"
    _key_skip_empty: ClassVar[bool] = True
    _shared_fields: ClassVar[tuple[str, ...]] = (
        "alleles",
        "proteins",
        "allele_protein_ids",
        "homology",
        "protein_conservation",
        "protein_plasmid_counts",
        "protein_copy_counts",
        "annotations",
    )
    _view_type: ClassVar[type[Any] | None] = PanPlasmid
    _type_mask: ClassVar[int] = int(GeneNode.ID.mask)
    _LEIDEN_WEIGHT_SCALE: ClassVar[float] = 1000.0

    contig_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    intervals: Intervals = field(default_factory=Intervals.empty)
    allele_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    protein_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    lengths_bp: Types.Int64Array = field(default_factory=lambda: Types.EMPTY_I64)
    circular: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    alleles: CodonDeltas = field(default_factory=CodonDeltas.empty)
    proteins: Seqs[Any] = field(default_factory=Seqs.empty)
    allele_protein_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    homology: CSRMatrix = field(default_factory=CSRMatrix.empty)
    protein_conservation: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    protein_plasmid_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    protein_copy_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    annotations: ProteinAnnotations = field(default_factory=ProteinAnnotations.empty)

    def __post_init__(self) -> None:
        if (nv := len(self.node_types)) > 0:
            for fname in ("contig_indices", "allele_ids", "protein_ids"):
                val = getattr(self, fname)
                if len(val) == 0:
                    object.__setattr__(self, fname, np.zeros(nv, dtype=np.uint32))
                elif len(val) != nv:
                    raise ValueError(f"PanPlasmids.{fname} length ({len(val)}) must match node_types ({nv}).")
            if len(self.intervals) != 0 and len(self.intervals) != nv:
                raise ValueError(f"PanPlasmids.intervals length ({len(self.intervals)}) must match node_types ({nv}).")
        if len(self.annotations) not in (0, len(self.proteins)):
            raise ValueError(
                f"PanPlasmids.annotations length ({len(self.annotations)}) must match proteins ({len(self.proteins)})."
            )
        if (ng := max(len(self.node_offsets) - 1, 0)) > 0:
            for fname, dt in (("names", "|S1"), ("lengths_bp", np.int64), ("circular", np.bool_)):
                val = getattr(self, fname)
                if len(val) == 0:
                    object.__setattr__(self, fname, np.zeros(ng, dtype=dt))
                elif len(val) != ng:
                    raise ValueError(f"PanPlasmids.{fname} length ({len(val)}) must match batch length ({ng}).")
        super().__post_init__()

    @property
    def num_alleles(self) -> int:
        r"""Number of deduplicated nucleotide alleles in `alleles`."""
        return len(self.alleles)

    @property
    def num_proteins(self) -> int:
        r"""Number of deduplicated unique protein sequences in `proteins`."""
        return len(self.proteins)

    @property
    def active_contig_indices(self) -> Types.UInt32Array:
        r"""Active slice of per-ORF contig indices for this batch or view."""
        if self.total_nodes == 0:
            return Types.EMPTY_U32
        return self.contig_indices[int(self.node_offsets[0]) : int(self.node_offsets[-1])]

    @property
    def active_intervals(self) -> Intervals:
        r"""Active slice of per-ORF `Intervals` for this batch or view."""
        return self._active_node_batch(self.intervals)

    @property
    def active_allele_ids(self) -> Types.UInt32Array:
        r"""Active slice of per-ORF `CodonDeltas` allele IDs for this batch or view."""
        if self.total_nodes == 0:
            return Types.EMPTY_U32
        return self.allele_ids[int(self.node_offsets[0]) : int(self.node_offsets[-1])]

    @property
    def active_protein_ids(self) -> Types.UInt32Array:
        r"""Active slice of per-ORF protein IDs for this batch or view."""
        if self.total_nodes == 0:
            return Types.EMPTY_U32
        return self.protein_ids[int(self.node_offsets[0]) : int(self.node_offsets[-1])]

    @property
    def node_conservation(self) -> Types.Float32Array:
        r"""Per-ORF backbone conservation score projected from `protein_conservation`."""
        if self.total_nodes == 0 or len(self.protein_conservation) == 0:
            return Types.EMPTY_F32
        return self.protein_conservation[self.active_protein_ids]

    def _plasmid_masses_f64(self) -> tuple[Types.Float64Array, Types.Float64Array]:
        r"""Compute per-plasmid `(backbone_mass, cargo_mass)` sums in float64."""
        m, total_v = len(self), self.total_nodes
        if m == 0:
            return Types.EMPTY_F64, Types.EMPTY_F64
        if total_v == 0:
            z = np.zeros(m, dtype=np.float64)
            return z, z.copy()
        has_cons = len(self.protein_conservation) > 0
        act_cons = self.node_conservation.astype(np.float64) if has_cons else np.ones(total_v, dtype=np.float64)
        pl_id = np.repeat(np.arange(m, dtype=np.int32), self.node_lengths)
        bb = np.bincount(pl_id, weights=act_cons, minlength=m)
        cg = np.bincount(pl_id, weights=np.clip(1.0 - act_cons, 0.0, 1.0), minlength=m)
        return bb, cg

    @property
    def backbone_masses(self) -> Types.Float32Array:
        r"""Per-plasmid total backbone conservation mass (`sum(c_u)` across active ORFs)."""
        bb, _ = self._plasmid_masses_f64()
        return bb.astype(np.float32)

    @property
    def cargo_masses(self) -> Types.Float32Array:
        r"""Per-plasmid total cargo mass (`sum(clip(1 - c_u, 0, 1))` across active ORFs)."""
        _, cg = self._plasmid_masses_f64()
        return cg.astype(np.float32)

    def decode_active_seqs(self) -> Seqs[Any]:
        r"""Reconstruct coding DNA [`Seqs`][baclib.seq.models.Seqs] for every active gene occurrence."""
        return Seqs.empty() if self.total_nodes == 0 else self.alleles.to_seqs(self.active_allele_ids)

    def decode_plasmid_seqs(self, index: int) -> Seqs[Any]:
        r"""Reconstruct coding DNA [`Seqs`][baclib.seq.models.Seqs] for the plasmid at `index`."""
        idx = self._resolve_index(index)
        n_s, n_e = int(self.node_offsets[idx]), int(self.node_offsets[idx + 1])
        return Seqs.empty() if n_e <= n_s else self.alleles.to_seqs(self.allele_ids[n_s:n_e])

    def active_proteins(self) -> Seqs[Any]:
        r"""Return translated amino-acid [`Seqs`][baclib.seq.models.Seqs] for all active gene occurrences."""
        return Seqs.empty() if self.total_nodes == 0 else self.proteins[self.active_protein_ids.astype(np.int32)]

    def plasmid_proteins(self, index: int) -> Seqs[Any]:
        r"""Return translated amino-acid [`Seqs`][baclib.seq.models.Seqs] for the plasmid at `index`."""
        idx = self._resolve_index(index)
        n_s, n_e = int(self.node_offsets[idx]), int(self.node_offsets[idx + 1])
        return Seqs.empty() if n_e <= n_s else self.proteins[self.protein_ids[n_s:n_e].astype(np.int32)]

    def _quotient_by_groups(self, node_groups: Types.UInt32Array) -> QuotientGraphs:
        total_v = self.total_nodes
        src_cnt = np.array([len(self)], dtype=np.uint32)
        if total_v == 0:
            e = Types.EMPTY_U32
            return QuotientGraphs(e, np.zeros(2, dtype=np.uint32), Types.ZERO_INDPTR_U32.copy(), e, e, e, e, src_cnt)

        q_nodes, inv_idx, q_nc_i64 = np.unique(node_groups, return_inverse=True, return_counts=True)
        num_q = len(q_nodes)
        q_nc = q_nc_i64.astype(np.uint32)
        g_ids = np.repeat(np.arange(len(self), dtype=np.uint64), self.node_lengths)
        uniq_pairs = np.unique((inv_idx.astype(np.uint64) << np.uint64(32)) | g_ids) >> np.uint64(32)
        q_gc = np.bincount(uniq_pairs.astype(np.int64), minlength=num_q).astype(np.uint32)

        q_ip = np.zeros(num_q + 1, dtype=np.uint32)
        q_tg = Types.EMPTY_U32
        q_ty = Types.EMPTY_U32
        u_loc, v_loc, _ = Archive.intra_contig_edges(self)
        if len(u_loc) > 0:
            u_q = inv_idx[u_loc].astype(np.int32)
            v_q = inv_idx[v_loc].astype(np.int32)
            lo = np.minimum(u_q, v_q)
            hi = np.maximum(u_q, v_q)
            c_csr = CSRMatrix.from_coo(num_q, num_q, lo, hi, np.ones(len(lo), dtype=np.float64), dup_op="sum")
            w_pack = np.clip(np.rint(c_csr.values), 1.0, float(Edge.WEIGHT.max_val)).astype(np.uint32)
            q_ip = c_csr.indptr.astype(np.uint32)
            q_tg = c_csr.indices.astype(np.uint32)
            q_ty = Edge.WEIGHT.pack_array(w_pack) | np.uint32(Edge.DIRECTED.pack(1))
        no = np.array([0, num_q], dtype=np.uint32)
        return QuotientGraphs(q_nodes.astype(np.uint32), no, q_ip, q_tg, q_ty, q_nc, q_gc, src_cnt)

    def quotient(self, node_mask: int | None = None, *, accumulate_weights: bool = False) -> QuotientGraphs:
        r"""Build a pan-graph collapsing occurrences of each identical protein into one node.

        Args:
            node_mask: Optional bitmask over `node_types`; when `None`, groups nodes by exact
                `active_protein_ids`.
            accumulate_weights: Forwarded to `Graphs.quotient` when `node_mask` is specified.

        Returns:
            [`QuotientGraphs`][baclib.graph.models.QuotientGraphs] batch linking neighboring unique proteins.
        """
        if node_mask is not None:
            return super().quotient(node_mask, accumulate_weights=accumulate_weights)
        return self._quotient_by_groups(self.active_protein_ids)

    def protein_cluster_reps(self, min_similarity: float = 0.70) -> Types.UInt32Array:
        r"""Cluster unique proteins on $H \ge \text{min\_similarity}$ via Leiden CPM, returning one representative ID per unique protein."""
        sim_f = float(min_similarity)
        if not (0.0 < sim_f <= 1.0):
            raise ValueError(f"min_similarity must be in (0.0, 1.0], got {min_similarity}.")
        if self.num_proteins == 0:
            return Types.EMPTY_U32
        if sim_f >= 1.0 or self.homology.nnz == 0:
            return np.arange(self.num_proteins, dtype=np.uint32)
        h_filt = self.homology.prune(sim_f, 0, drop_diagonal=True)
        sim_graph = Graphs.from_csr(h_filt, directed=False, weight_scale=self._LEIDEN_WEIGHT_SCALE)
        clusters = LeidenClusterer(resolution=sim_f * self._LEIDEN_WEIGHT_SCALE, objective="cpm", weighted=True)(
            sim_graph
        )
        return clusters.representatives[clusters.cluster_ids].astype(np.uint32)

    def collapse_groups(self, min_similarity: float = 0.70) -> Types.UInt32Array:
        r"""Cluster homologous proteins on $H \ge \text{min\_similarity}$ using [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) CPM."""
        reps = self.protein_cluster_reps(min_similarity)
        return Types.EMPTY_U32 if (self.total_nodes == 0 or len(reps) == 0) else reps[self.active_protein_ids]

    def collapse(self, min_similarity: float = 0.70) -> QuotientGraphs:
        r"""Transiently collapse homologous proteins via [`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer] on `homology >= min_similarity`.

        Args:
            min_similarity: Minimum self-normalized BLOSUM62 similarity and CPM cluster density in (0, 1].

        Returns:
            A collapsed [`QuotientGraphs`][baclib.graph.models.QuotientGraphs] batch whose `node_types` hold representative protein IDs.
        """
        return self._quotient_by_groups(self.collapse_groups(min_similarity))

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        r"""Concatenate [`PanPlasmids`][plong.compact.PanPlasmids] slices sharing the same allele/protein catalog.

        Args:
            batches: Iterable of `PanPlasmids` batches sharing identical `alleles` and `proteins`.
            _copy_single: Internal flag forwarded to `Graphs.concat`.

        Returns:
            Combined `PanPlasmids` batch.

        Raises:
            ValueError: If two non-empty batches have distinct allele or protein catalogs (use
                `Compactor()(plasmids, base)` to merge distinct cohorts instead).
        """
        all_b = list(batches)
        non_empty = [b for b in all_b if len(b) > 0]
        if len(non_empty) > 1:
            ref = non_empty[0]
            for other in non_empty[1:]:
                same_dict = (other.alleles is ref.alleles and other.proteins is ref.proteins) or (
                    len(other.alleles) == len(ref.alleles)
                    and len(other.proteins) == len(ref.proteins)
                    and other.alleles == ref.alleles
                    and other.proteins == ref.proteins
                )
                if not same_dict:
                    raise ValueError(
                        "Cannot directly concat PanPlasmids with distinct allele dictionaries; "
                        "use Compactor()(plasmids, base) instead."
                    )
        return super().concat(all_b, _copy_single=_copy_single)


class Compactor(Tool[Genomes | tuple[Genomes, PanPlasmids], PanPlasmids]):
    r"""Tool that compiles gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes]) into a [`PanPlasmids`][plong.compact.PanPlasmids] database.

    Deduplicates coding DNA and translated proteins, builds or extends the sparse
    [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) protein homology matrix $H$ via
    [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner], compresses coding alleles into
    lossless [`CodonDeltas`][baclib.seq.codons.CodonDeltas], and scores per-protein $5'/3'$
    neighbor consistency $c_u$.

    Attributes:
        min_aa_identity: Minimum amino-acid sequence identity in [0, 1] for retaining a homology edge.
        min_aa_coverage: Minimum aligned fraction of both proteins in [0, 1] for a homology edge.
        max_homologs: Maximum off-diagonal homologous neighbors kept per protein (0 disables cap).
        keyframe_similarity: Minimum protein similarity in [0, 1] for choosing reference keyframes
            during `CodonDeltas` compression.
        prior_weight: Pseudocount weight $w_0 \ge 0$ stabilizing conservation scores for rare genes.
        prior_purity: Neutral prior score $p_0 \in [0, 1]$ pulled toward when a gene has low degree.
        on_duplicate: Policy for duplicate plasmid names within incoming inputs or against `base`.

    References:
        - Henikoff, S., & Henikoff, J. G. (1992). Amino acid substitution matrices from protein
          blocks. *PNAS*, 89(22), 10915-10919.
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching
          for the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.
    """

    streamable: ClassVar[bool] = False
    _HOMOLOGY_K: ClassVar[int] = 7
    _HOMOLOGY_MIN_SCORE: ClassVar[int] = 1
    _HOMOLOGY_MIN_UNGAPPED: ClassVar[int] = 40
    _QUERY_TILE_SIZE: ClassVar[int] = 4096
    _ALIGN_CHUNK_SIZE: ClassVar[int] = 262_144
    _BAND_BLOCK_SIZE: ClassVar[int] = 32
    _GAP_OPEN: ClassVar[int] = 11
    _GAP_EXTEND: ClassVar[int] = 1

    min_aa_identity: float = 0.35
    min_aa_coverage: float = 0.70
    max_homologs: int = 64
    keyframe_similarity: float = 0.80
    prior_weight: float = 2.0
    prior_purity: float = 0.5
    on_duplicate: Literal["error", "skip", "keep"] = "error"

    def __post_init__(self) -> None:
        for name, val in (
            ("min_aa_identity", self.min_aa_identity),
            ("min_aa_coverage", self.min_aa_coverage),
            ("keyframe_similarity", self.keyframe_similarity),
            ("prior_purity", self.prior_purity),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}.")
        if self.max_homologs < 0 or self.prior_weight < 0.0:
            raise ValueError(
                f"max_homologs and prior_weight must be >= 0, got ({self.max_homologs}, {self.prior_weight})."
            )
        if self.on_duplicate not in ("error", "skip", "keep"):
            raise ValueError(f"on_duplicate must be 'error', 'skip', or 'keep', got {self.on_duplicate!r}.")
        super().__post_init__()

    def _reconcile_duplicates(self, plasmids: Plasmids, base: PanPlasmids | None) -> Plasmids:
        if self.on_duplicate == "keep" or len(plasmids) == 0:
            return plasmids
        base_idx = base.key_index() if (base is not None and len(base) > 0) else None
        seen: set[bytes] = set()
        dups: list[bytes] = []
        keep = np.ones(len(plasmids), dtype=np.bool_)
        for i, raw_name in enumerate(plasmids.names.tolist()):
            name = bytes(raw_name)
            if (base_idx is not None and name in base_idx) or name in seen:
                dups.append(name)
                keep[i] = False
            else:
                seen.add(name)
        if not dups:
            return plasmids
        if self.on_duplicate == "error":
            sample = ", ".join(d.decode("utf-8", errors="replace") for d in dups[:5])
            extra = f" (+{len(dups) - 5} more)" if len(dups) > 5 else ""
            raise ValueError(f"Duplicate plasmid name(s) detected: {sample}{extra}.")
        return plasmids[keep]

    @staticmethod
    def _finalize_homology_csr(
        n_q: int,
        n_t: int,
        rows: Types.Int32Array,
        cols: Types.Int32Array,
        vals: Types.Float64Array,
        *,
        max_homologs: int,
        is_self: bool,
        diag: Types.Float64Array | None,
    ) -> CSRMatrix:
        csr = (
            CSRMatrix.from_coo(n_q, n_t, rows, cols, vals, dup_op="max", drop_diagonal=is_self)
            if len(rows) > 0
            else CSRMatrix.empty(n_q, n_t)
        )
        if max_homologs > 0 and csr.nnz > 0:
            csr = csr.prune(0.0, int(max_homologs), drop_diagonal=is_self)
        if is_self and diag is not None:
            csr = csr.with_diagonal(diag)
        return csr

    @classmethod
    def build_homology_matrix(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any] | None = None,
        *,
        min_aa_identity: float = 0.35,
        min_aa_coverage: float = 0.70,
        max_homologs: int = 64,
        include_diagonal: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[CSRMatrix, int, int, int]:
        r"""Build a sparse self-normalized BLOSUM62 protein homology matrix $H$.

        Prefilters candidate pairs with reduced-alphabet minimizers ($k = 7$), fast-scores ungapped
        high-identity hits, and runs banded BLOSUM62 alignment on remaining candidates.

        Args:
            queries: Query amino-acid [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Optional target protein batch (`None` performs symmetric all-vs-all on `queries`).
            min_aa_identity: Minimum pairwise amino-acid identity in [0, 1].
            min_aa_coverage: Minimum bidirectional alignment span coverage in [0, 1].
            max_homologs: Maximum off-diagonal hits kept per query row (0 keeps all hits).
            include_diagonal: When `True` in self mode, populate the diagonal with 1.0.
            on_progress: Optional callback receiving progress strings during tiling and alignment.

        Returns:
            Tuple `(homology, n_candidates, n_fastpath, n_aligned)` containing the sparse
            [`CSRMatrix`][baclib.math.sparse.CSRMatrix] and candidate, fast-path, and DP pair counts.
        """
        is_self = targets is None
        eff_targets = queries if is_self else targets
        n_q, n_t = len(queries), len(eff_targets)
        if n_q == 0 or n_t == 0:
            return CSRMatrix.empty(n_q, n_t), 0, 0, 0

        mat = SubstitutionMatrix.BLOSUM62
        q_self = mat.self_scores(queries)
        t_self = q_self if is_self else mat.self_scores(eff_targets)
        diag = np.where(q_self > 0, 1.0, 0.0).astype(np.float64) if (is_self and include_diagonal) else None

        empty_csr = (
            CSRMatrix.empty(n_q, n_t).with_diagonal(diag)
            if (is_self and diag is not None)
            else CSRMatrix.empty(n_q, n_t)
        )
        if is_self and n_q <= 1:
            return empty_csr, 0, 0, 0
        if on_progress is not None:
            on_progress(f"homology · indexing {n_t:,} unique proteins (MMSEQS k={cls._HOMOLOGY_K})...")
        seeder = MinimizerSeeder(alphabet=Alphabet.MMSEQS, k=cls._HOMOLOGY_K, w=1, canonical=False)
        q_seeds = seeder(queries)
        t_seeds = q_seeds if is_self else seeder(eff_targets)
        if q_seeds.total_elements == 0 or t_seeds.total_elements == 0:
            return empty_csr, 0, 0, 0
        t_seeds.sorted_soa()
        finder = AnchorFinder(
            k=cls._HOMOLOGY_K,
            min_score=cls._HOMOLOGY_MIN_SCORE,
            min_ungapped_score=cls._HOMOLOGY_MIN_UNGAPPED,
            min_coverage=min_aa_coverage,
            upper_triangle=False,
            mode="aggregate",
            matrix=mat,
        )
        row_cap = max(64, max_homologs + (max_homologs // 2)) if max_homologs > 0 else 0
        q_denom, t_denom = np.maximum(1, q_self).astype(np.float64), np.maximum(1, t_self).astype(np.float64)
        n_tiles = (n_q + cls._QUERY_TILE_SIZE - 1) // cls._QUERY_TILE_SIZE

        cand_q_parts: list[Types.UInt32Array] = []
        cand_t_parts: list[Types.UInt32Array] = []
        cand_sc_parts: list[Types.UInt32Array] = []
        cand_off_parts: list[Types.Int32Array] = []

        with StepEvent.progress("homology · prefilter", total=n_q, unit="proteins") as bar:
            if bar.enabled:
                bar.update(0)
            for tile_idx, q_lo in enumerate(range(0, n_q, cls._QUERY_TILE_SIZE)):
                q_hi = min(q_lo + cls._QUERY_TILE_SIZE, n_q)
                if on_progress is not None:
                    on_progress(f"homology · prefiltering tile {tile_idx + 1}/{n_tiles} ({q_hi:,}/{n_q:,} proteins)...")
                anc = finder(q_seeds[q_lo:q_hi], t_seeds, queries=queries[q_lo:q_hi], targets=eff_targets)
                if bar.enabled:
                    bar.update(q_hi)
                if len(anc) == 0:
                    continue
                gq, gt, sc, off = anc.query_indices + np.uint32(q_lo), anc.target_indices, anc.scores, anc.offsets
                if is_self:
                    keep_ns = gq != gt
                    if not bool(np.all(keep_ns)):
                        gq, gt, sc, off = gq[keep_ns], gt[keep_ns], sc[keep_ns], off[keep_ns]
                    if len(gq) == 0:
                        continue
                if row_cap > 0 and len(gq) > row_cap:
                    ug_sim = (2.0 * sc.astype(np.float64)) / (q_denom[gq] + t_denom[gt])
                    order = np.lexsort((-ug_sim, gq))
                    gq_s = gq[order]
                    starts = np.r_[0, np.flatnonzero(gq_s[1:] != gq_s[:-1]) + 1]
                    counts = np.diff(np.r_[starts, len(gq_s)])
                    if int(counts.max()) > row_cap:
                        sel = order[(np.arange(len(gq_s), dtype=np.int64) - np.repeat(starts, counts)) < row_cap]
                        gq, gt, sc, off = gq[sel], gt[sel], sc[sel], off[sel]
                cand_q_parts.append(gq)
                cand_t_parts.append(gt)
                cand_sc_parts.append(sc)
                cand_off_parts.append(off)

        if not cand_q_parts:
            return empty_csr, 0, 0, 0

        cand_q = np.concatenate(cand_q_parts) if len(cand_q_parts) > 1 else cand_q_parts[0]
        cand_t = np.concatenate(cand_t_parts) if len(cand_t_parts) > 1 else cand_t_parts[0]
        cand_sc = np.concatenate(cand_sc_parts) if len(cand_sc_parts) > 1 else cand_sc_parts[0]
        cand_off = np.concatenate(cand_off_parts) if len(cand_off_parts) > 1 else cand_off_parts[0]
        del q_seeds, t_seeds, cand_q_parts, cand_t_parts, cand_sc_parts, cand_off_parts
        if is_self:
            swap = cand_q > cand_t
            if bool(np.any(swap)):
                u_arr = np.where(swap, cand_t, cand_q).astype(np.uint32, copy=False)
                v_arr = np.where(swap, cand_q, cand_t).astype(np.uint32, copy=False)
                cand_off = np.where(swap, -cand_off, cand_off).astype(np.int32, copy=False)
                cand_q, cand_t = u_arr, v_arr
            dedup_ord = np.lexsort((-cand_sc.astype(np.int64), cand_t, cand_q))
            cq_s, ct_s = cand_q[dedup_ord], cand_t[dedup_ord]
            uniq_m = np.r_[True, (cq_s[1:] != cq_s[:-1]) | (ct_s[1:] != ct_s[:-1])]
            if not bool(np.all(uniq_m)):
                sel_u = dedup_ord[uniq_m]
                cand_q, cand_t, cand_sc, cand_off = cand_q[sel_u], cand_t[sel_u], cand_sc[sel_u], cand_off[sel_u]

        n_candidates = len(cand_q)
        ql, tl = queries.lengths[cand_q], eff_targets.lengths[cand_t]
        su, sv = q_self[cand_q], t_self[cand_t]
        two_gap_pen = 2 * (cls._GAP_OPEN + cls._GAP_EXTEND)
        if min_aa_identity <= 0.85 and min_aa_coverage <= 0.85:
            fast_mask = (
                (ql == tl)
                & (ql >= 40)
                & (cand_off == 0)
                & ((np.minimum(su, sv) - cand_sc.astype(np.int32)) <= two_gap_pen)
            )
        else:
            fast_mask = np.zeros(n_candidates, dtype=np.bool_)

        row_parts: list[Types.Int32Array] = []
        col_parts: list[Types.Int32Array] = []
        val_parts: list[Types.Float64Array] = []

        n_fast = int(np.count_nonzero(fast_mask))
        if n_fast > 0:
            fq, ft = cand_q[fast_mask], cand_t[fast_mask]
            f_denom = np.maximum((su[fast_mask] + sv[fast_mask]).astype(np.float64), 1.0)
            w_fast = np.clip((2.0 * cand_sc[fast_mask].astype(np.float64)) / f_denom, 0.0, 1.0)
            pos_f = w_fast > 0.0
            if bool(np.any(pos_f)):
                fr, fc, fw = fq[pos_f].astype(np.int32), ft[pos_f].astype(np.int32), w_fast[pos_f]
                row_parts.append(fr)
                col_parts.append(fc)
                val_parts.append(fw)
                if is_self:
                    row_parts.append(fc)
                    col_parts.append(fr)
                    val_parts.append(fw)

        dp_idx = np.flatnonzero(~fast_mask)
        n_dp = len(dp_idx)
        if n_dp > 0:
            aligner = PairwiseAligner(
                matrix=mat,
                gap_open=cls._GAP_OPEN,
                gap_extend=cls._GAP_EXTEND,
                mode="banded",
                block_size=cls._BAND_BLOCK_SIZE,
                emit_cigar=False,
            )
            n_chunks = (n_dp + cls._ALIGN_CHUNK_SIZE - 1) // cls._ALIGN_CHUNK_SIZE
            with StepEvent.progress("homology · align", total=n_dp, unit="pairs") as bar:
                if bar.enabled:
                    bar.update(0)
                for c_idx, s in enumerate(range(0, n_dp, cls._ALIGN_CHUNK_SIZE)):
                    e = min(s + cls._ALIGN_CHUNK_SIZE, n_dp)
                    if on_progress is not None:
                        on_progress(
                            f"homology · aligning chunk {c_idx + 1}/{n_chunks} ({e:,}/{n_dp:,} candidate pairs)..."
                        )
                    sub = dp_idx[s:e]
                    guide = Anchors(
                        query_indices=cand_q[sub],
                        target_indices=cand_t[sub],
                        scores=cand_sc[sub],
                        offsets=cand_off[sub],
                    )
                    alns = aligner(queries, eff_targets, guide=guide, emit_cigar=False)
                    if bar.enabled:
                        bar.update(e)
                    if len(alns) == 0:
                        continue
                    aq, at = alns.query_indices, alns.target_indices
                    tot = alns.matches + alns.mismatches + alns.gaps
                    q_span = (alns.query_intervals.ends - alns.query_intervals.starts).astype(np.float64)
                    t_span = (alns.target_intervals.ends - alns.target_intervals.starts).astype(np.float64)
                    lq, lt = queries.lengths[aq].astype(np.float64), eff_targets.lengths[at].astype(np.float64)
                    cov_ok = (
                        (lq > 0.0)
                        & (lt > 0.0)
                        & (np.minimum(q_span / np.maximum(lq, 1.0), t_span / np.maximum(lt, 1.0)) >= min_aa_coverage)
                    )
                    id_ok = (tot > 0) & (
                        (alns.matches.astype(np.float64) / np.maximum(tot.astype(np.float64), 1.0)) >= min_aa_identity
                    )
                    denom = (q_self[aq] + t_self[at]).astype(np.float64)
                    keep = cov_ok & id_ok & (alns.scores > 0) & (denom > 0.0)
                    if not bool(np.any(keep)):
                        continue
                    w = np.clip((2.0 * alns.scores[keep].astype(np.float64)) / denom[keep], 0.0, 1.0)
                    pos_w = w > 0.0
                    if not bool(np.any(pos_w)):
                        continue
                    kr, kc, kw = aq[keep][pos_w].astype(np.int32), at[keep][pos_w].astype(np.int32), w[pos_w]
                    row_parts.extend((kr, kc) if is_self else (kr,))
                    col_parts.extend((kc, kr) if is_self else (kc,))
                    val_parts.extend((kw, kw) if is_self else (kw,))

        rows = np.concatenate(row_parts) if row_parts else Types.EMPTY_I32
        cols = np.concatenate(col_parts) if col_parts else Types.EMPTY_I32
        vals = np.concatenate(val_parts) if val_parts else Types.EMPTY_F64
        h_csr = cls._finalize_homology_csr(
            n_q, n_t, rows, cols, vals, max_homologs=max_homologs, is_self=is_self, diag=diag
        )
        return h_csr, n_candidates, n_fast, n_dp

    def _build_homology_matrix(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any] | None = None,
        *,
        include_diagonal: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[CSRMatrix, int, int, int]:
        return type(self).build_homology_matrix(
            queries,
            targets,
            min_aa_identity=self.min_aa_identity,
            min_aa_coverage=self.min_aa_coverage,
            max_homologs=self.max_homologs,
            include_diagonal=include_diagonal,
            on_progress=on_progress,
        )

    def _build_keyframe_hints(
        self,
        a_old: int,
        u_old: int,
        allele_protein_ids: Types.UInt32Array,
        allele_lengths_bp: Types.Int32Array,
        homology: CSRMatrix,
    ) -> Types.Int32Array:
        a_total = len(allele_protein_ids)
        a_new = a_total - a_old
        if a_new <= 0:
            return Types.EMPTY_I32

        u_total = homology.n_rows
        idx_all = np.arange(a_total, dtype=np.int32)
        is_old = idx_all < np.int32(a_old)
        neg_len_new = np.where(is_old, np.int32(0), -allele_lengths_bp)
        order = np.lexsort((idx_all, neg_len_new, (~is_old).astype(np.int8), allele_protein_ids))
        u_sorted = allele_protein_ids[order]
        first = np.r_[0, np.flatnonzero(u_sorted[1:] != u_sorted[:-1]) + 1]
        prot_rep = np.full(u_total, -1, dtype=np.int32)
        prot_rep[u_sorted[first]] = order[first]

        best_prot_hint = np.full(u_total, -1, dtype=np.int32)
        if homology.nnz > 0 and u_total > 0:
            sim_floor = float(self.keyframe_similarity)
            r_u = np.repeat(np.arange(u_total, dtype=np.int32), np.diff(homology.indptr))
            c_v = homology.indices
            vals = homology.values
            rep_r = prot_rep[r_u]
            rep_c = prot_rep[c_v]
            valid = (
                (r_u >= np.int32(u_old))
                & (r_u != c_v)
                & (vals >= sim_floor)
                & (rep_r >= np.int32(a_old))
                & (rep_c >= 0)
            )
            if bool(np.any(valid)):
                r_u, c_v, vals, rep_r, rep_c = r_u[valid], c_v[valid], vals[valid], rep_r[valid], rep_c[valid]
                lr, lc = allele_lengths_bp[rep_r], allele_lengths_bp[rep_c]
                earlier = (c_v < np.int32(u_old)) | (lc > lr) | ((lc == lr) & (c_v < r_u))
                if bool(np.any(earlier)):
                    r_u, c_v, vals, rep_c = r_u[earlier], c_v[earlier], vals[earlier], rep_c[earlier]
                    e_ord = np.lexsort((c_v, -vals, r_u))
                    rs = r_u[e_ord]
                    rf = np.r_[0, np.flatnonzero(rs[1:] != rs[:-1]) + 1]
                    best_prot_hint[rs[rf]] = rep_c[e_ord[rf]]

        new_idx = np.arange(a_old, a_total, dtype=np.int32)
        new_u = allele_protein_ids[a_old:]
        rep_for_new = prot_rep[new_u]
        return np.where(rep_for_new != new_idx, rep_for_new, best_prot_hint[new_u]).astype(np.int32)

    def _compute_conservation(
        self,
        pan: PanPlasmids,
        homology: CSRMatrix,
        num_proteins: int,
    ) -> tuple[Types.Float32Array, Types.UInt32Array, Types.UInt32Array]:
        if num_proteins == 0:
            return Types.EMPTY_F32, Types.EMPTY_U32, Types.EMPTY_U32

        act_p = pan.active_protein_ids
        copy_counts = (
            np.bincount(act_p, minlength=num_proteins).astype(np.uint32)
            if len(act_p) > 0
            else np.zeros(num_proteins, dtype=np.uint32)
        )
        if len(act_p) > 0:
            pl_ids = np.repeat(np.arange(len(pan), dtype=np.uint64), pan.node_lengths)
            uniq_pp = np.unique((act_p.astype(np.uint64) << np.uint64(32)) | pl_ids) >> np.uint64(32)
            plasmid_counts = np.bincount(uniq_pp.astype(np.int64), minlength=num_proteins).astype(np.uint32)
        else:
            plasmid_counts = np.zeros(num_proteins, dtype=np.uint32)

        n_s, n_e = int(pan.node_offsets[0]), int(pan.node_offsets[-1])
        total_v = n_e - n_s
        e_s, e_e = (int(pan.edge_indptr[n_s]), int(pan.edge_indptr[n_e])) if total_v > 0 else (0, 0)
        quad = np.zeros(2 * num_proteins, dtype=np.float64)
        deg = np.zeros(2 * num_proteins, dtype=np.float64)
        if total_v > 0 and e_e > e_s:
            u_loc = np.repeat(np.arange(total_v, dtype=np.int32), np.diff(pan.edge_indptr[n_s : n_e + 1]))
            v_loc = pan.edge_targets[e_s:e_e].astype(np.int32) - n_s
            et = pan.edge_types[e_s:e_e]
            keep = (v_loc >= 0) & (v_loc < total_v) & (GeneEdge.IS_CROSS_CONTIG.extract_array(et) == np.uint32(0))
            if bool(np.any(keep)):
                ext_rows = (act_p[u_loc[keep]].astype(np.int32) << 1) | GeneEdge.SRC_3P.extract_array(et[keep]).astype(
                    np.int32
                )
                f_mat = CSRMatrix.from_coo(
                    2 * num_proteins,
                    num_proteins,
                    ext_rows,
                    act_p[v_loc[keep]].astype(np.int32),
                    np.ones(len(ext_rows), dtype=np.float64),
                    dup_op="sum",
                )
                fh = PlusTimes.spgemm(f_mat, homology, mask=f_mat)
                quad = (f_mat * fh).row_sums()
                deg = f_mat.row_sums()

        w0 = float(self.prior_weight)
        p0 = float(self.prior_purity)
        denom = deg * deg + w0
        purity = np.where(denom > 0.0, (quad + w0 * p0) / np.where(denom > 0.0, denom, 1.0), p0)
        ext_geom = np.sqrt(np.clip(purity[0::2] * purity[1::2], 0.0, 1.0))
        mult = copy_counts.astype(np.float64) / np.maximum(plasmid_counts, np.uint32(1)).astype(np.float64)
        mult = np.where(copy_counts > 0, mult, 1.0)
        conservation = np.clip(ext_geom / mult, 0.0, 1.0).astype(np.float32)
        return conservation, plasmid_counts, copy_counts

    @staticmethod
    def _build_incoming_pan(
        plasmids: Plasmids,
        allele_ids: Types.UInt32Array,
        protein_ids: Types.UInt32Array,
        contig_offset: int,
        shared_kwargs: dict[str, Any],
    ) -> PanPlasmids:
        n_s, n_e = int(plasmids.node_offsets[0]), int(plasmids.node_offsets[-1])
        total_v = n_e - n_s
        e_s, e_e = (int(plasmids.edge_indptr[n_s]), int(plasmids.edge_indptr[n_e])) if total_v > 0 else (0, 0)
        no = (plasmids.node_offsets - np.uint32(n_s)).astype(np.uint32, copy=False)
        ip = (
            (plasmids.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.uint32, copy=False)
            if total_v > 0
            else Types.ZERO_INDPTR_U32.copy()
        )
        tg = (plasmids.edge_targets[e_s:e_e].astype(np.int64) - n_s).astype(np.uint32) if e_e > e_s else Types.EMPTY_U32
        cidx = (
            (plasmids.contig_indices[n_s:n_e] + np.uint32(contig_offset))
            if (total_v > 0 and len(plasmids.contig_indices) > 0)
            else Types.EMPTY_U32
        )
        return PanPlasmids(
            node_types=plasmids.node_types[n_s:n_e] if total_v > 0 else Types.EMPTY_U32,
            node_offsets=no,
            edge_indptr=ip,
            edge_targets=tg,
            edge_types=plasmids.edge_types[e_s:e_e] if e_e > e_s else Types.EMPTY_U32,
            contig_indices=cidx,
            intervals=plasmids.active_intervals if total_v > 0 else Intervals.empty(),
            allele_ids=allele_ids,
            protein_ids=protein_ids,
            names=plasmids.names,
            lengths_bp=plasmids.lengths_bp,
            circular=plasmids.circular,
            **shared_kwargs,
        )

    def __call__(
        self,
        plasmids: Plasmids,
        base: PanPlasmids | None = None,
        *,
        on_progress: Callable[[str], None] | None = None,
    ) -> PanPlasmids:
        r"""Compile gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes]) into a new or incrementally extended [`PanPlasmids`][plong.compact.PanPlasmids] database.

        Args:
            plasmids: Incoming [`Genomes`][baclib.seq.genome.Genomes] batch.
            base: Optional existing [`PanPlasmids`][plong.compact.PanPlasmids] database to extend.
            on_progress: Optional callback receiving progress strings across steps and homology tiles.

        Returns:
            Compacted [`PanPlasmids`][plong.compact.PanPlasmids] database.

        Raises:
            TypeError: If `plasmids` is not `Genomes` or `base` is neither `PanPlasmids` nor `None`.
            ValueError: If duplicate plasmid names are encountered under `on_duplicate="error"`.
        """
        if not isinstance(plasmids, Genomes):
            raise TypeError(f"Compactor expects a Genomes batch, got {type(plasmids).__name__}.")
        if base is not None and not isinstance(base, PanPlasmids):
            raise TypeError(f"Compactor base must be PanPlasmids or None, got {type(base).__name__}.")
        t0 = time.perf_counter()
        if on_progress is not None:
            on_progress("ingest · checking incoming plasmids...")
        base_pan, n_before = base, len(plasmids)
        plasmids = self._reconcile_duplicates(plasmids, base_pan)
        StepEvent.emit(
            "ingest",
            t0,
            {
                "n_incoming": len(plasmids),
                "n_skipped": n_before - len(plasmids),
                "n_base": 0 if base_pan is None else len(base_pan),
                "n_incoming_orfs": plasmids.total_nodes,
            },
        )

        if len(plasmids) == 0:
            return base_pan if base_pan is not None else PanPlasmids.empty()

        if plasmids.total_nodes == 0:
            shared_empty: dict[str, Any] = (
                {f: getattr(base_pan, f) for f in PanPlasmids._shared_fields} if base_pan is not None else {}
            )
            inc_zero = self._build_incoming_pan(plasmids, Types.EMPTY_U32, Types.EMPTY_U32, 0, shared_empty)
            return inc_zero if (base_pan is None or len(base_pan) == 0) else PanPlasmids.concat([base_pan, inc_zero])

        t0 = time.perf_counter()
        if on_progress is not None:
            on_progress(f"deduplicate · hashing {plasmids.total_nodes:,} ORFs & translating unique alleles...")
        base_dna = base_pan.alleles.to_seqs() if (base_pan is not None and len(base_pan.alleles) > 0) else None
        a_old = 0 if base_dna is None else len(base_dna)
        unique_dna, in_allele_ids, _ = plasmids.active_seqs.deduplicate(base=base_dna)
        a_total = len(unique_dna)
        a_new = a_total - a_old

        if a_new > 0:
            all_in_prots = plasmids.translate()
            is_new = in_allele_ids >= np.uint32(a_old)
            _, first_pos = np.unique(in_allele_ids[is_new], return_index=True)
            new_allele_prots = all_in_prots[np.flatnonzero(is_new)[first_pos].astype(np.int32)]
            del all_in_prots

            base_prots = base_pan.proteins if (base_pan is not None and len(base_pan.proteins) > 0) else None
            u_old = 0 if base_prots is None else len(base_prots)
            merged_proteins, new_ap_ids, _ = new_allele_prots.deduplicate(base=base_prots)
            u_total, u_new = len(merged_proteins), len(merged_proteins) - u_old
            merged_ap_ids = (
                np.concatenate((base_pan.allele_protein_ids, new_ap_ids))
                if (base_pan is not None and a_old > 0)
                else new_ap_ids
            )
        else:
            assert base_pan is not None
            merged_proteins, merged_ap_ids = base_pan.proteins, base_pan.allele_protein_ids
            u_old = u_total = len(merged_proteins)
            u_new = 0

        in_protein_ids = merged_ap_ids[in_allele_ids]
        StepEvent.emit(
            "deduplicate",
            t0,
            {"n_alleles": a_total, "n_new_alleles": a_new, "n_proteins": u_total, "n_new_proteins": u_new},
        )

        t0, n_cand, n_fast, n_dp = time.perf_counter(), 0, 0, 0
        if u_new == 0:
            merged_h = base_pan.homology if base_pan is not None else CSRMatrix.empty(0, 0)
        else:
            new_prots = merged_proteins[u_old:]
            h_new, n_cand, n_fast, n_dp = self._build_homology_matrix(
                new_prots, include_diagonal=True, on_progress=on_progress
            )
            if u_old == 0 or base_pan is None:
                merged_h = h_new
            else:
                h_cross, c_cand, c_fast, c_dp = self._build_homology_matrix(
                    new_prots, merged_proteins[:u_old], include_diagonal=False, on_progress=on_progress
                )
                n_cand, n_fast, n_dp = n_cand + c_cand, n_fast + c_fast, n_dp + c_dp
                merged_h = CSRMatrix.bmat([[base_pan.homology, h_cross.T], [h_cross, h_new]])
        StepEvent.emit(
            "homology",
            t0,
            {
                "n_proteins": u_total,
                "n_candidates": n_cand,
                "n_fastpath": n_fast,
                "n_aligned": n_dp,
                "homology_nnz": merged_h.nnz,
            },
        )

        t0 = time.perf_counter()
        if on_progress is not None:
            on_progress(f"codons · compressing {a_new:,} new alleles into keyframe deltas...")
        if a_new == 0:
            assert base_pan is not None
            merged_alleles = base_pan.alleles
        else:
            hints = self._build_keyframe_hints(a_old, u_old, merged_ap_ids, unique_dna.lengths, merged_h)
            if base_pan is None or a_old == 0:
                merged_alleles = CodonDeltas.from_seqs(
                    unique_dna, keyframe_hints=hints, min_aa_identity=self.keyframe_similarity
                )
            else:
                merged_alleles = base_pan.alleles.append(
                    unique_dna[a_old:], keyframe_hints=hints, min_aa_identity=self.keyframe_similarity
                )
        StepEvent.emit("codons", t0, {"n_alleles": len(merged_alleles), "n_keyframes": len(merged_alleles.keyframes)})

        t0 = time.perf_counter()
        if on_progress is not None:
            on_progress(f"conservation · scoring extremity color-flow across {u_total:,} proteins...")
        base_anns = base_pan.annotations if base_pan is not None else ProteinAnnotations.empty()
        merged_anns = _Annotations.merge_compacted(
            plasmids, in_protein_ids, base_anns, u_old, u_total, merged_proteins.ids
        )
        shared_stub: dict[str, Any] = {
            "alleles": merged_alleles,
            "proteins": merged_proteins,
            "allele_protein_ids": merged_ap_ids,
            "homology": merged_h,
            "protein_conservation": np.zeros(u_total, dtype=np.float32),
            "protein_plasmid_counts": np.zeros(u_total, dtype=np.uint32),
            "protein_copy_counts": np.zeros(u_total, dtype=np.uint32),
            "annotations": merged_anns,
        }
        contig_off = (
            int(base_pan.active_contig_indices.max()) + 1 if (base_pan is not None and base_pan.total_nodes > 0) else 0
        )
        incoming_pan = self._build_incoming_pan(plasmids, in_allele_ids, in_protein_ids, contig_off, shared_stub)
        combined = (
            incoming_pan
            if (base_pan is None or len(base_pan) == 0)
            else PanPlasmids.concat([base_pan.replace(**shared_stub), incoming_pan])
        )

        cons, p_counts, c_counts = self._compute_conservation(combined, merged_h, u_total)
        result = combined.replace(
            protein_conservation=cons, protein_plasmid_counts=p_counts, protein_copy_counts=c_counts
        )
        StepEvent.emit(
            "conservation",
            t0,
            {
                "n_plasmids": len(result),
                "n_nodes": result.total_nodes,
                "median_conservation": round(float(np.median(cons)), 4) if len(cons) > 0 else 0.0,
            },
        )
        return result
