r"""Precomputed pan-gene neighborhood priors ([`PanPriors`][plong.prior.PanPriors] and [`PriorBuilder`][plong.prior.PriorBuilder]).

Compiles a [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database into a compact,
`.bacz`-serializable orthologous-family synteny prior scaled to full PLSDB cohorts (50,000+
plasmids) without storing per-plasmid coordinate tapes or pairwise homology matrices, while
retaining deduplicated [`CodonDeltas`][baclib.seq.codons.CodonDeltas] coding alleles for
nucleotide-level indel polishing:

1. **Orthologous family collapse**: clusters proteins on $H \ge \text{min\_similarity}$ via
   [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) CPM (`PanPlasmids.collapse_groups`),
   keeping one representative amino-acid sequence per orthologous family $f \in [0, F)$.
2. **Directional multi-hop pole transitions (`pl_prior_build_transitions`)**: walks $h = 1 \dots H$
   hops along every contig (including circular wrap-around on single-contig plasmids) in parallel
   Rust, computing $5'/3'$ Shannon entropies $H(p)$, empirical-Bayes pole specificities $\psi(p)$,
   collinear and inverted log-odds scores $(S_{\text{col}}, S_{\text{inv}})$, and empirical physical
   gap distributions $(\mu_{\text{bp}}, \sigma_{\text{bp}})$.
3. **Pan-community co-membership embeddings**: partitions the plasmid cohort on IDF-weighted
   backbone family cosine similarity via `LeidenClusterer` and stores each family's top-4
   L2-normalized community weights `(comm_top_ids, comm_top_weights)`.
"""

import time
from collections.abc import Sequence
from dataclasses import field
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar, Self

import numpy as np
from baclib.bitfield import BitField, BitPacked
from baclib.client.seqhub import ProteinAnnotations
from baclib.graph.clustering import LeidenClusterer
from baclib.graph.models import Graphs
from baclib.hashing import KeyedBase
from baclib.io.tabular import TabularWriter
from baclib.math.sparse import CSRMatrix, PlusTimes
from baclib.pipeline import Tool
from baclib.seq.codons import CodonDeltas
from baclib.seq.models import Seq, Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types

from plong._ann import _Annotations
from plong._native.prior import NativePrior
from plong.compact import PanPlasmids
from plong.io import StepEvent


class PriorEdge(BitPacked, total_bits=32):
    r"""32-bit bit-packed pan-gene synteny transition word (`TARGET_FAMILY`, `SRC_3P`, `TGT_3P`).

    Packs the 30-bit target orthologous family index alongside 1-bit source exit (`0 = 5'`,
    `1 = 3'`) and target entry (`0 = 5'`, `1 = 3'`) pole flags into a single `uint32` word.
    """

    __slots__ = ()
    TARGET_FAMILY = BitField(shift=0, width=30)
    SRC_3P = BitField(shift=30, width=1)
    TGT_3P = BitField(shift=31, width=1)


class PanPrior(View["PanPriors"]):
    r"""Zero-copy cursor over one orthologous protein family and its outgoing multi-hop transitions.

    Attributes:
        name: Family identifier bytes (for example `b"fam_000000"`).
        protein: Representative amino-acid sequence cursor ([`Seq`][baclib.seq.models.Seq]).
        plasmid_count: Number of distinct source plasmids carrying this family.
        copy_count: Total gene occurrences of this family across the source cohort.
        member_count: Number of unique `PanPlasmids` protein alleles collapsed into this family.
        conservation: Occurrence-weighted neighbor conservation score $c_f \in [0, 1]$.
        entropy_5p: Outgoing 1-hop Shannon entropy $H(5')$ on the family's $5'$ pole.
        entropy_3p: Outgoing 1-hop Shannon entropy $H(3')$ on the family's $3'$ pole.
        specificity_5p: Empirical-Bayes pole specificity $\psi(5') \in [0, 1]$.
        specificity_3p: Empirical-Bayes pole specificity $\psi(3') \in [0, 1]$.
    """

    __slots__ = ()
    _batch: PanPriors
    name: Column[bytes] = Column("names", bytes)
    protein: Column[Seq] = Column("proteins")
    plasmid_count: Column[int] = Column("plasmid_counts", int)
    copy_count: Column[int] = Column("copy_counts", int)
    member_count: Column[int] = Column("member_counts", int)
    conservation: Column[float] = Column("conservation", float)
    entropy_5p: Column[float] = Column("entropy_5p", float)
    entropy_3p: Column[float] = Column("entropy_3p", float)
    specificity_5p: Column[float] = Column("specificity_5p", float)
    specificity_3p: Column[float] = Column("specificity_3p", float)

    @property
    def comm_top_ids(self) -> Types.Int32Array:
        r"""Zero-copy top-4 pan-community IDs (`-1` for unused slots)."""
        return self._batch.comm_top_ids[self._index]

    @property
    def comm_top_weights(self) -> Types.Float32Array:
        r"""Zero-copy top-4 L2-normalized pan-community co-membership weights."""
        return self._batch.comm_top_weights[self._index]

    @property
    def edges(self) -> Types.UInt32Array:
        r"""Zero-copy packed [`PriorEdge`][plong.prior.PriorEdge] words for outgoing transitions."""
        off = int(self._batch.offsets[self._index])
        return self._batch.edges[off : off + int(self._batch.lengths[self._index])]

    @property
    def collinear_scores(self) -> Types.Float32Array:
        r"""Zero-copy specificity-weighted collinear transition log-odds $S_{\text{col}}$."""
        off = int(self._batch.offsets[self._index])
        return self._batch.collinear_scores[off : off + int(self._batch.lengths[self._index])]

    @property
    def inverted_scores(self) -> Types.Float32Array:
        r"""Zero-copy attenuated inverted transition log-odds $S_{\text{inv}}$."""
        off = int(self._batch.offsets[self._index])
        return self._batch.inverted_scores[off : off + int(self._batch.lengths[self._index])]

    @property
    def mean_gaps_bp(self) -> Types.Float32Array:
        r"""Zero-copy empirical mean physical separation (bp) along each transition."""
        off = int(self._batch.offsets[self._index])
        return self._batch.mean_gaps_bp[off : off + int(self._batch.lengths[self._index])]

    @property
    def std_gaps_bp(self) -> Types.Float32Array:
        r"""Zero-copy empirical standard deviation of physical separation (bp)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.std_gaps_bp[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of stored outgoing multi-hop transitions for this family."""
        return int(self._batch.lengths[self._index])


class PanPriors(RaggedBatch[PanPrior], KeyedBase):
    r"""Precomputed orthologous-family synteny prior compiled from [`PanPlasmids`][plong.compact.PanPlasmids].

    Each row represents one Leiden-collapsed orthologous protein family with its representative
    protein sequence, cohort counts, directional $5'/3'$ entropies and specificities, top-4
    pan-community co-membership weights, and ragged outgoing multi-hop transitions.

    Attributes:
        names: Unique family identifier byte strings.
        proteins: Representative amino-acid sequences aligned 1-to-1 with family rows.
        plasmid_counts: Number of distinct source plasmids carrying each family.
        copy_counts: Total gene occurrences of each family across the cohort.
        member_counts: Number of unique `PanPlasmids` protein alleles collapsed into each family.
        conservation: Occurrence-weighted neighbor conservation score $c_f \in [0, 1]$.
        entropy_5p: Outgoing 1-hop Shannon entropy $H(5')$ per family.
        entropy_3p: Outgoing 1-hop Shannon entropy $H(3')$ per family.
        specificity_5p: Empirical-Bayes pole specificity $\psi(5') \in [0, 1]$.
        specificity_3p: Empirical-Bayes pole specificity $\psi(3') \in [0, 1]$.
        comm_top_ids: Fixed `(F, 4)` array of top pan-community IDs (`-1` when unused).
        comm_top_weights: Fixed `(F, 4)` array of L2-normalized pan-community weights.
        edges: Ragged 32-bit [`PriorEdge`][plong.prior.PriorEdge] transition words (`TARGET_FAMILY`,
            `SRC_3P`, `TGT_3P`).
        collinear_scores: Ragged collinear multi-hop log-odds scores.
        inverted_scores: Ragged attenuated inverted multi-hop log-odds scores.
        mean_gaps_bp: Ragged empirical mean physical bp gaps.
        std_gaps_bp: Ragged empirical bp-gap standard deviations.
        offsets: Per-family start offsets into ragged transition arrays.
        lengths: Per-family transition counts.
        alleles: Shared lossless [`CodonDeltas`][baclib.seq.codons.CodonDeltas] coding alleles
            retained from the compiled cohort for indel-only database polishing.
        meta: Shared 4-element `int64` metadata
            `[num_source_plasmids, num_communities, max_hops, max_source_plasmid_bp]`.
    """

    COMM_WIDTH: ClassVar[int] = 4
    _ragged_fields: ClassVar[tuple[str, ...]] = (
        "edges",
        "collinear_scores",
        "inverted_scores",
        "mean_gaps_bp",
        "std_gaps_bp",
    )
    _shared_fields: ClassVar[tuple[str, ...]] = ("alleles", "meta", "annotations")
    _key_field: ClassVar[str] = "names"
    _key_skip_empty: ClassVar[bool] = True

    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    proteins: Seqs[Any] = field(default_factory=Seqs.empty)
    plasmid_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    copy_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    member_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    conservation: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    entropy_5p: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    entropy_3p: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    specificity_5p: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    specificity_3p: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    comm_top_ids: Types.Int32Array[int, int] = field(default_factory=lambda: np.empty((0, 4), dtype=np.int32))
    comm_top_weights: Types.Float32Array[int, int] = field(default_factory=lambda: np.empty((0, 4), dtype=np.float32))
    edges: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    collinear_scores: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    inverted_scores: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    mean_gaps_bp: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    std_gaps_bp: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    alleles: CodonDeltas = field(default_factory=CodonDeltas.empty)
    meta: Types.Int64Array = field(default_factory=lambda: np.zeros(4, dtype=np.int64))
    annotations: ProteinAnnotations = field(default_factory=ProteinAnnotations.empty)

    def __post_init__(self) -> None:
        w = self.COMM_WIDTH
        if self.comm_top_ids.shape == (0, 0):
            object.__setattr__(self, "comm_top_ids", np.empty((0, w), dtype=np.int32))
        if self.comm_top_weights.shape == (0, 0):
            object.__setattr__(self, "comm_top_weights", np.empty((0, w), dtype=np.float32))
        if self.comm_top_ids.shape[1] != w:
            raise ValueError(f"PanPriors.comm_top_ids must have shape (F, {w}), got {self.comm_top_ids.shape}.")
        if self.comm_top_weights.shape[1] != w:
            raise ValueError(f"PanPriors.comm_top_weights must have shape (F, {w}), got {self.comm_top_weights.shape}.")
        if len(self.meta) == 0:
            object.__setattr__(self, "meta", np.zeros(4, dtype=np.int64))
        elif len(self.meta) != 4:
            raise ValueError(f"PanPriors.meta must have length 4, got {len(self.meta)}.")
        if len(self.annotations) not in (0, len(self.names)):
            raise ValueError(
                f"PanPriors.annotations length ({len(self.annotations)}) must match families ({len(self.names)})."
            )
        super().__post_init__()

    @classmethod
    def empty(cls) -> Self:
        r"""Return an empty 0-family [`PanPriors`][plong.prior.PanPriors] preserving `(0, 4)` 2D column shapes."""
        w = cls.COMM_WIDTH
        return cls(
            comm_top_ids=np.empty((0, w), dtype=np.int32),
            comm_top_weights=np.empty((0, w), dtype=np.float32),
            meta=np.zeros(4, dtype=np.int64),
        )

    @property
    def num_families(self) -> int:
        r"""Number of collapsed orthologous protein families."""
        return len(self)

    @property
    def num_transitions(self) -> int:
        r"""Total number of stored multi-hop transitions across active families."""
        return int(np.sum(self.lengths, dtype=np.int64)) if len(self) > 0 else 0

    @property
    def num_alleles(self) -> int:
        r"""Number of deduplicated coding DNA alleles stored in `alleles`."""
        return len(self.alleles)

    @property
    def num_source_plasmids(self) -> int:
        r"""Number of source plasmids in the compiled pan-plasmid cohort."""
        return int(self.meta[0]) if len(self.meta) >= 1 else 0

    @property
    def num_communities(self) -> int:
        r"""Number of pan-plasmid communities estimated during prior compilation."""
        return int(self.meta[1]) if len(self.meta) >= 2 else 0

    @property
    def max_hops(self) -> int:
        r"""Maximum multi-hop window $H$ used to build transitions."""
        return int(self.meta[2]) if len(self.meta) >= 3 else 0

    @property
    def max_source_plasmid_bp(self) -> int:
        r"""Maximum plasmid length in bp across the compiled pan-plasmid cohort."""
        return int(self.meta[3]) if len(self.meta) >= 4 else 0


class PriorBuilder(Tool[PanPlasmids, PanPriors]):
    r"""Compile a [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database into [`PanPriors`][plong.prior.PanPriors].

    Attributes:
        min_similarity: Minimum BLOSUM62 similarity and CPM resolution in (0, 1] for collapsing
            orthologous protein families on `PanPlasmids.homology`.
        max_hops: Maximum gene-order hop distance $H \ge 1$ walked along each contig.
        hop_decay: Geometric hop weight decay $\gamma \in (0, 1]$ ($w_h = \gamma^{h-1}$).
        inv_discount: Attenuation factor $\alpha_{\text{inv}} \in [0, 1]$ applied to inverted
            (opposite-pole) transitions.
        shrinkage_tau: Empirical-Bayes prior pseudocount $\tau_0 \ge 0$ in pole specificity $\psi(p)$.
        max_transitions_per_pole: Maximum outgoing transitions retained per physical family pole.
        community_resolution: CPM Leiden resolution for pan-plasmid community co-membership weights.
        seed: Random seed for reproducible Leiden community partitioning.
    """

    streamable: ClassVar[bool] = False
    _LEIDEN_WEIGHT_SCALE: ClassVar[float] = 1000.0

    min_similarity: float = 0.80
    max_hops: int = 6
    hop_decay: float = 0.65
    inv_discount: float = 0.45
    shrinkage_tau: float = 1.5
    max_transitions_per_pole: int = 64
    community_resolution: float = 0.25
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < float(self.min_similarity) <= 1.0):
            raise ValueError(f"min_similarity must be in (0.0, 1.0], got {self.min_similarity}.")
        if int(self.max_hops) < 1:
            raise ValueError(f"max_hops must be >= 1, got {self.max_hops}.")
        if not (0.0 < float(self.hop_decay) <= 1.0):
            raise ValueError(f"hop_decay must be in (0.0, 1.0], got {self.hop_decay}.")
        if not (0.0 <= float(self.inv_discount) <= 1.0):
            raise ValueError(f"inv_discount must be in [0.0, 1.0], got {self.inv_discount}.")
        if float(self.shrinkage_tau) < 0.0:
            raise ValueError(f"shrinkage_tau must be >= 0.0, got {self.shrinkage_tau}.")
        if int(self.max_transitions_per_pole) < 1:
            raise ValueError(f"max_transitions_per_pole must be >= 1, got {self.max_transitions_per_pole}.")
        if not (0.0 < float(self.community_resolution) <= 1.0):
            raise ValueError(f"community_resolution must be in (0.0, 1.0], got {self.community_resolution}.")
        super().__post_init__()

    def _compute_communities(
        self,
        m_plasmids: int,
        n_fam: int,
        pf_pl: Types.Int32Array,
        pf_fam: Types.Int32Array,
        plasmid_counts: Types.UInt32Array,
        conservation: Types.Float32Array,
    ) -> tuple[Types.Int32Array[int, int], Types.Float32Array[int, int], int]:
        w = PanPriors.COMM_WIDTH
        comm_ids = np.full((n_fam, w), -1, dtype=np.int32)
        comm_wts = np.zeros((n_fam, w), dtype=np.float32)
        if m_plasmids == 0 or n_fam == 0 or len(pf_pl) == 0:
            return comm_ids, comm_wts, 0

        if m_plasmids == 1:
            pl_comm = np.zeros(1, dtype=np.int32)
            n_comm = 1
        else:
            idf = np.log((m_plasmids + 1.0) / (plasmid_counts.astype(np.float64) + 1.0)) + 1.0
            cons_w = np.maximum(conservation.astype(np.float64), 0.15)
            fam_w = idf * cons_w
            # Bound SpGEMM density on large cohorts by excluding ultra-promiscuous low-conservation mobile hubs.
            keep_pf = np.ones(len(pf_pl), dtype=np.bool_)
            if m_plasmids >= 200:
                max_df = max(200, int(0.15 * m_plasmids))
                keep_pf = (plasmid_counts[pf_fam] <= np.uint32(max_df)) | (conservation[pf_fam] >= np.float32(0.25))
                if not bool(np.any(keep_pf)):
                    keep_pf = np.ones(len(pf_pl), dtype=np.bool_)
            r_sel = pf_pl[keep_pf]
            c_sel = pf_fam[keep_pf]
            v_sel = fam_w[c_sel]
            x_mat = CSRMatrix.from_coo(m_plasmids, n_fam, r_sel, c_sel, v_sel, dup_op="max")
            row_sq = np.bincount(r_sel, weights=v_sel * v_sel, minlength=m_plasmids)
            sim_pl = PlusTimes.spgemm(x_mat, x_mat.T, drop_diagonal=True).normalize_similarity(
                row_sq,
                row_sq,
                metric="cosine",
                threshold=0.15,
                max_keep=64,
                drop_diagonal=True,
            )
            if sim_pl.nnz == 0:
                pl_comm = np.arange(m_plasmids, dtype=np.int32)
                n_comm = m_plasmids
            else:
                sim_graph = Graphs.from_csr(sim_pl, directed=False, weight_scale=self._LEIDEN_WEIGHT_SCALE)
                cl = LeidenClusterer(
                    resolution=float(self.community_resolution) * self._LEIDEN_WEIGHT_SCALE,
                    objective="cpm",
                    weighted=True,
                    seed=int(self.seed),
                )(sim_graph)
                pl_comm = cl.cluster_ids.astype(np.int32, copy=False)
                n_comm = int(len(cl))

        comm_sizes = np.maximum(np.bincount(pl_comm, minlength=n_comm).astype(np.float64), 1.0)
        fc_mat = CSRMatrix.from_coo(
            n_fam, n_comm, pf_fam, pl_comm[pf_pl], np.ones(len(pf_fam), dtype=np.float64), dup_op="sum"
        )
        ip, idx, vals = fc_mat.indptr, fc_mat.indices, fc_mat.values
        for f in range(n_fam):
            rs, re = int(ip[f]), int(ip[f + 1])
            if re <= rs:
                continue
            c_row = idx[rs:re]
            w_row = vals[rs:re] / np.sqrt(comm_sizes[c_row])
            norm = float(np.sqrt(np.sum(w_row * w_row)))
            if norm <= 0.0:
                continue
            w_norm = w_row / norm
            take = min(w, len(c_row))
            order = np.argsort(-w_norm)[:take]
            comm_ids[f, :take] = c_row[order].astype(np.int32)
            comm_wts[f, :take] = w_norm[order].astype(np.float32)
        return comm_ids, comm_wts, n_comm

    def __call__(
        self,
        pan: PanPlasmids,
        /,
    ) -> PanPriors:
        r"""Compile a [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database into [`PanPriors`][plong.prior.PanPriors].

        Args:
            pan: Source [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database.

        Returns:
            Compiled [`PanPriors`][plong.prior.PanPriors] container ready for `.bacz` storage or
            [`PlasmidAssembler`][plong.assemble.PlasmidAssembler].
        """
        t0 = time.perf_counter()
        m_pl = len(pan)
        max_bp = int(np.max(pan.lengths_bp)) if m_pl > 0 else 0
        if m_pl == 0 or pan.total_nodes == 0 or pan.num_proteins == 0:
            out = PanPriors.empty().replace(meta=np.array([m_pl, 0, int(self.max_hops), max_bp], dtype=np.int64))
            StepEvent.emit("transitions", t0, {"n_plasmids": m_pl, "n_families": 0, "n_transitions": 0})
            return out

        t_col = time.perf_counter()
        rep_per_prot = pan.protein_cluster_reps(float(self.min_similarity))
        act_pids = pan.active_protein_ids
        rep_per_node = rep_per_prot[act_pids]
        uniq_reps, occ_fam_i64 = np.unique(rep_per_node, return_inverse=True)
        n_fam = len(uniq_reps)
        occ_fam = occ_fam_i64.astype(np.uint32, copy=False)

        prot_to_fam = np.full(pan.num_proteins, -1, dtype=np.int32)
        prot_to_fam[act_pids] = occ_fam.astype(np.int32, copy=False)
        valid_p = prot_to_fam >= 0
        member_counts = np.bincount(prot_to_fam[valid_p], minlength=n_fam).astype(np.uint32)
        copy_counts = np.bincount(occ_fam, minlength=n_fam).astype(np.uint32)

        pl_of_occ = np.repeat(np.arange(m_pl, dtype=np.uint64), pan.node_lengths)
        uniq_pf = np.unique((occ_fam.astype(np.uint64) << np.uint64(32)) | pl_of_occ)
        pf_fam = (uniq_pf >> np.uint64(32)).astype(np.int32)
        pf_pl = (uniq_pf & np.uint64(0xFFFFFFFF)).astype(np.int32)
        plasmid_counts = np.bincount(pf_fam, minlength=n_fam).astype(np.uint32)

        if len(pan.protein_conservation) == pan.num_proteins:
            cons_sum = np.bincount(
                occ_fam,
                weights=pan.protein_conservation[act_pids].astype(np.float64),
                minlength=n_fam,
            )
            conservation = (cons_sum / np.maximum(copy_counts.astype(np.float64), 1.0)).astype(np.float32)
        else:
            conservation = np.ones(n_fam, dtype=np.float32)

        fam_names = np.array([f"fam_{i:06d}".encode("ascii") for i in range(n_fam)], dtype="S")
        rep_seqs = pan.proteins[uniq_reps.astype(np.int32)]
        rep_proteins = Seqs(
            ids=fam_names,
            seqs=rep_seqs.seqs,
            offsets=rep_seqs.offsets,
            lengths=rep_seqs.lengths,
        )
        StepEvent.emit(
            "collapse",
            t_col,
            {"n_proteins": pan.num_proteins, "n_families": n_fam},
        )

        t_comm = time.perf_counter()
        comm_ids, comm_wts, n_comm = self._compute_communities(m_pl, n_fam, pf_pl, pf_fam, plasmid_counts, conservation)
        StepEvent.emit("communities", t_comm, {"n_communities": n_comm})

        t_tr = time.perf_counter()
        rel_offsets = (pan.node_offsets - pan.node_offsets[0]).astype(np.uint32, copy=False)
        (
            ent_5p,
            ent_3p,
            spec_5p,
            spec_3p,
            edges,
            col_scores,
            inv_scores,
            mean_gaps,
            std_gaps,
            offsets,
            lengths,
        ) = NativePrior.build_transitions(
            rel_offsets,
            pan.circular,
            pan.lengths_bp,
            pan.active_contig_indices,
            pan.active_intervals,
            occ_fam,
            n_fam,
            plasmid_counts,
            copy_counts,
            max_hops=int(self.max_hops),
            hop_decay=float(self.hop_decay),
            inv_discount=float(self.inv_discount),
            shrinkage_tau=float(self.shrinkage_tau),
            max_transitions_per_pole=int(self.max_transitions_per_pole),
        )
        if len(pan.alleles) == 0 or pan.total_nodes == 0:
            priors_alleles = CodonDeltas.empty()
        else:
            used_aids = np.unique(pan.active_allele_ids)
            if len(used_aids) == len(pan.alleles):
                priors_alleles = pan.alleles
            else:
                sub_al = pan.alleles[used_aids.astype(np.int32)]
                if len(sub_al) == 0:
                    priors_alleles = CodonDeltas.empty()
                else:
                    used_kf, inv_kf = np.unique(sub_al.keyframe_ids, return_inverse=True)
                    priors_alleles = sub_al.replace(
                        keyframe_ids=inv_kf.astype(np.uint32),
                        keyframes=sub_al.keyframes[used_kf.astype(np.int32)],
                    )

        fam_annotations = _Annotations.collapse_for_families(
            pan.annotations, prot_to_fam, uniq_reps.astype(np.uint32), fam_names
        )
        out = PanPriors(
            names=fam_names,
            proteins=rep_proteins,
            plasmid_counts=plasmid_counts,
            copy_counts=copy_counts,
            member_counts=member_counts,
            conservation=conservation,
            entropy_5p=ent_5p,
            entropy_3p=ent_3p,
            specificity_5p=spec_5p,
            specificity_3p=spec_3p,
            comm_top_ids=comm_ids,
            comm_top_weights=comm_wts,
            edges=edges,
            collinear_scores=col_scores,
            inverted_scores=inv_scores,
            mean_gaps_bp=mean_gaps,
            std_gaps_bp=std_gaps,
            offsets=offsets,
            lengths=lengths,
            alleles=priors_alleles,
            meta=np.array([m_pl, n_comm, int(self.max_hops), max_bp], dtype=np.int64),
            annotations=fam_annotations,
        )
        StepEvent.emit(
            "transitions",
            t_tr,
            {
                "n_families": n_fam,
                "n_transitions": out.num_transitions,
                "elapsed_total_s": round(time.perf_counter() - t0, 4),
            },
        )
        return out


class PanPriorsTsvWriter(TabularWriter[PanPrior, PanPriors]):
    r"""TSV writer for [`PanPriors`][plong.prior.PanPriors] archives supporting `families` and `transitions` tables."""

    DEFAULT_TABLE: ClassVar[str] = "families"
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "families": (
            "family",
            "protein_len",
            "plasmid_count",
            "copy_count",
            "member_count",
            "conservation",
            "entropy_5p",
            "entropy_3p",
            "specificity_5p",
            "specificity_3p",
            "n_transitions",
            "top_community",
            "top_community_weight",
        ),
        "transitions": (
            "src_family",
            "src_end",
            "target_family",
            "target_end",
            "collinear_score",
            "inverted_score",
            "mean_gap_bp",
            "std_gap_bp",
        ),
    }

    __slots__ = ("_table",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        table: str | None = None,
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
    ) -> None:
        eff_table = self.DEFAULT_TABLE if table is None else table
        if eff_table not in self.TABLES:
            valid = ", ".join(self.TABLES)
            raise ValueError(f"Unsupported table {eff_table!r} for {type(self).__name__}; choose from {valid}.")
        self._table: str = eff_table
        super().__init__(
            handle,
            columns=columns,
            header=header,
            sep=sep,
            na_rep=na_rep,
            float_precision=float_precision,
        )

    @property
    def table(self) -> str:
        r"""Active table view name (`families` or `transitions`)."""
        return self._table

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        base = self.TABLES[self._table]
        if self._table != "families":
            return base
        if batch is None:
            return ()
        if isinstance(batch, PanPriors) and _Annotations.num_annotated(batch.annotations) > 0:
            return (*base, *_Annotations.ANNOTATION_COLS)
        return base

    def _validate_requested_columns(self, requested: tuple[str, ...], available: tuple[str, ...]) -> None:
        eff_avail = (
            (*self.TABLES[self._table], *_Annotations.ANNOTATION_COLS) if self._table == "families" else available
        )
        super()._validate_requested_columns(requested, eff_avail)

    def _extract_columns(self, batch: PanPriors, names: tuple[str, ...]) -> dict[str, Any]:
        if self._table == "families":
            return self._extract_families(batch, names, na_rep=self._na_rep)
        return self._extract_transitions(batch, names)

    @staticmethod
    def _extract_families(batch: PanPriors, names: tuple[str, ...], *, na_rep: bytes = b"NA") -> dict[str, Any]:
        n = len(batch)
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "family":
                    out[name] = batch.names
                case "protein_len":
                    out[name] = batch.proteins.lengths if n > 0 else Types.EMPTY_I32
                case "plasmid_count":
                    out[name] = batch.plasmid_counts
                case "copy_count":
                    out[name] = batch.copy_counts
                case "member_count":
                    out[name] = batch.member_counts
                case "conservation":
                    out[name] = batch.conservation
                case "entropy_5p":
                    out[name] = batch.entropy_5p
                case "entropy_3p":
                    out[name] = batch.entropy_3p
                case "specificity_5p":
                    out[name] = batch.specificity_5p
                case "specificity_3p":
                    out[name] = batch.specificity_3p
                case "n_transitions":
                    out[name] = batch.lengths
                case "top_community":
                    out[name] = batch.comm_top_ids[:, 0] if n > 0 else Types.EMPTY_I32
                case "top_community_weight":
                    out[name] = batch.comm_top_weights[:, 0] if n > 0 else Types.EMPTY_F32
        out.update(_Annotations.extract_tsv_columns(batch.annotations, n, names, na_rep=na_rep))
        return out

    @staticmethod
    def _extract_transitions(batch: PanPriors, names: tuple[str, ...]) -> dict[str, Any]:
        if len(batch) == 0 or batch.num_transitions == 0:
            empty_map: dict[str, Any] = {
                "src_family": Types.EMPTY_BYTES,
                "src_end": Types.EMPTY_BYTES,
                "target_family": Types.EMPTY_BYTES,
                "target_end": Types.EMPTY_BYTES,
                "collinear_score": Types.EMPTY_F32,
                "inverted_score": Types.EMPTY_F32,
                "mean_gap_bp": Types.EMPTY_F32,
                "std_gap_bp": Types.EMPTY_F32,
            }
            return {k: empty_map[k] for k in names}
        s, e = batch.active_bounds
        src_idx = RaggedBatch.expand_offsets_u32(batch.offsets - batch.offsets[0], batch.lengths)
        ew = batch.edges[s:e]
        src_ends = PriorEdge.SRC_3P.extract_array(ew)
        tgt_fams = PriorEdge.TARGET_FAMILY.extract_array(ew)
        tgt_ends = PriorEdge.TGT_3P.extract_array(ew)
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "src_family":
                    out[name] = batch.names[src_idx]
                case "src_end":
                    out[name] = np.where(src_ends != np.uint32(0), b"3'", b"5'")
                case "target_family":
                    if bool(np.all(tgt_fams < np.uint32(len(batch)))):
                        out[name] = batch.names[tgt_fams]
                    else:
                        out[name] = np.array(
                            [f"fam_{int(t):06d}".encode("ascii") for t in tgt_fams.tolist()], dtype="S"
                        )
                case "target_end":
                    out[name] = np.where(tgt_ends != np.uint32(0), b"3'", b"5'")
                case "collinear_score":
                    out[name] = batch.collinear_scores[s:e]
                case "inverted_score":
                    out[name] = batch.inverted_scores[s:e]
                case "mean_gap_bp":
                    out[name] = batch.mean_gaps_bp[s:e]
                case "std_gap_bp":
                    out[name] = batch.std_gaps_bp[s:e]
        return out
