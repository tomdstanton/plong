r"""Flat node and link graph tables for Arrow export and visualization ([`GraphTables`][plong.tables.GraphTables]).

This module converts any `plong` stage archive (`Genomes`, [`PanPlasmids`][plong.compact.PanPlasmids],
`QuotientGraphs`, [`PlasmidComparisons`][plong.compare.PlasmidComparisons],
[`PlasmidClusters`][plong.cluster.PlasmidClusters], or [`SearchHits`][plong.search.SearchHits])
into flat node and edge batches ([`PanPoints`][plong.tables.PanPoints] /
[`PanLinks`][plong.tables.PanLinks] for gene-level graphs and
[`PlasmidPoints`][plong.tables.PlasmidPoints] / [`PlasmidLinks`][plong.tables.PlasmidLinks] for
plasmid-level networks) without importing `pyarrow` or `cosmograph`.

In bipartite `constellation` mode, plasmids connect to their protein groups with spoke weight
$w(p, g) = \max(c_g, 0.10)$ and edge kind `"backbone"` when $c_g \ge 0.50$ or `"cargo"` when
$c_g < 0.50$, making conserved backbones and mobile bridges visually distinct.

Examples:
    Build a Stage-2 pan-graph node and link table in memory:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.compact import Compactor
    from plong.extract import Extractor
    from plong.tables import GraphTables

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    pan = (Extractor(gene_finder=GeneFinder(meta=True)) | Compactor())(
        Seqs.from_parts([b"p_01 [topology=circular]"], [dna])
    )
    points, links = GraphTables.from_pan(pan, mode="pan")
    assert len(points) == 2 and len(links) >= 1
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Never, final

import numpy as np
from baclib.graph.models import Edge, QuotientGraph, QuotientGraphs
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types

from plong.cluster import PlasmidClusterFlags, PlasmidClusters
from plong.compact import PanPlasmids
from plong.compare import PlasmidComparisonFlags, PlasmidComparisons
from plong.io import Archive
from plong.search import SearchHitFlags, SearchHits


class PanPoint(View["PanPoints"]):
    r"""Read-only cursor for one gene, protein, or plasmid-hub node in [`PanPoints`][plong.tables.PanPoints].

    Attributes:
        id: 0-based dense integer node ID.
        label: UTF-8 node display label bytes.
        plasmid_id: Source plasmid index (`-1` for shared protein or orthogroup nodes).
        protein_id: Representative unique protein index (`0xFFFFFFFF` for plasmid hubs).
        plasmid_count: Number of distinct plasmids carrying this node's protein/group.
        copy_count: Total occurrences of this node's protein/group across the cohort.
        multiplicity: Mean copies per plasmid (`copy_count / max(plasmid_count, 1)`).
        conservation: Neighbor-consistency score $c_u \in [0, 1]$.
        length_aa: Representative protein length in amino acids (`0` for plasmid hubs).
    """

    __slots__ = ()
    _batch: PanPoints
    id: Column[int] = Column("ids", int)
    label: Column[bytes] = Column("labels", bytes)
    plasmid_id: Column[int] = Column("plasmid_ids", int)
    protein_id: Column[int] = Column("protein_ids", int)
    plasmid_count: Column[int] = Column("plasmid_counts", int)
    copy_count: Column[int] = Column("copy_counts", int)
    multiplicity: Column[float] = Column("multiplicities", float)
    conservation: Column[float] = Column("conservations", float)
    length_aa: Column[int] = Column("lengths_aa", int)


class PanPoints(Batch[PanPoint]):
    r"""Columnar node table for Stage-1, Stage-2, and Quotient gene-level graphs.

    Attributes:
        ids: Dense 0-based node IDs (`uint32`).
        labels: Fixed-width UTF-8 node labels.
        plasmid_ids: Source plasmid indices (`int32`, `-1` for collapsed protein nodes).
        protein_ids: Representative protein IDs (`uint32`).
        plasmid_counts: Distinct plasmid counts per node (`uint32`).
        copy_counts: Total occurrence counts per node (`uint32`).
        multiplicities: Mean copy number per plasmid (`float32`).
        conservations: Neighbor-consistency scores $c_u$ (`float32`).
        lengths_aa: Amino-acid lengths (`uint32`).
    """

    ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    labels: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    plasmid_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    protein_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    plasmid_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    copy_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    multiplicities: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    conservations: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    lengths_aa: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)


class PanLink(View["PanLinks"]):
    r"""Read-only cursor for one edge in [`PanLinks`][plong.tables.PanLinks].

    Attributes:
        source: 0-based source node index into [`PanPoints`][plong.tables.PanPoints].
        target: 0-based target node index into [`PanPoints`][plong.tables.PanPoints].
        weight: Numeric edge weight (edge multiplicity, BLOSUM62 score, or spoke weight).
        kind: Edge category bytes (`b"synteny"`, `b"homology"`, `b"backbone"`, or `b"cargo"`).
        orientation: Packed orientation code (`0`=codirectional, `1`=convergent, `2`=divergent, `255`=non-synteny).
    """

    __slots__ = ()
    _batch: PanLinks
    source: Column[int] = Column("sources", int)
    target: Column[int] = Column("targets", int)
    weight: Column[float] = Column("weights", float)
    kind: Column[bytes] = Column("kinds", bytes)
    orientation: Column[int] = Column("orientations", int)


class PanLinks(Batch[PanLink]):
    r"""Columnar edge table paired with [`PanPoints`][plong.tables.PanPoints].

    Attributes:
        sources: Source node indices (`uint32`).
        targets: Target node indices (`uint32`).
        weights: Numeric edge weights (`float32`).
        kinds: Fixed-width edge category labels (`synteny`, `homology`, `backbone`, `cargo`).
        orientations: Orientation codes (`uint8`).
    """

    sources: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    targets: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    weights: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    kinds: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    orientations: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)


class PlasmidPoint(View["PlasmidPoints"]):
    r"""Read-only cursor for one plasmid vertex in [`PlasmidPoints`][plong.tables.PlasmidPoints].

    Attributes:
        id: 0-based plasmid vertex ID.
        label: Plasmid accession or query name bytes.
        length_bp: Plasmid length in base pairs.
        gene_count: Predicted gene count.
        is_circular: Circularity indicator (`1` circular, `0` linear).
        backbone_mass: Total backbone conservation mass $M^{\text{bb}}_p$.
        degree: Number of incident edges in the current view.
        community_id: Tier-1 community ID (`-1` when not clustered, or query/target group in search mode).
        subtype_id: Tier-2 structural subtype ID (`-1` when not clustered).
        outbreak_id: Tier-3 outbreak clone ID (`-1` when not clustered).
        role: Packed `uint8` [`PlasmidClusterFlags`][plong.cluster.PlasmidClusterFlags] or search role mask.
    """

    __slots__ = ()
    _batch: PlasmidPoints
    id: Column[int] = Column("ids", int)
    label: Column[bytes] = Column("labels", bytes)
    length_bp: Column[int] = Column("lengths_bp", int)
    gene_count: Column[int] = Column("gene_counts", int)
    is_circular: Column[bool] = Column("circular", bool)
    backbone_mass: Column[float] = Column("backbone_masses", float)
    degree: Column[int] = Column("degrees", int)
    community_id: Column[int] = Column("community_ids", int)
    subtype_id: Column[int] = Column("subtype_ids", int)
    outbreak_id: Column[int] = Column("outbreak_ids", int)
    role: Column[int] = Column("roles", int)


class PlasmidPoints(Batch[PlasmidPoint]):
    r"""Columnar plasmid vertex table for Stage-3 comparison, Stage-4 cluster, and search-hit graphs.

    Attributes:
        ids: Dense 0-based vertex IDs (`uint32`).
        labels: Fixed-width plasmid name labels.
        lengths_bp: Plasmid lengths in base pairs (`int64`).
        gene_counts: Predicted gene counts (`uint32`).
        circular: Circularity flags stored as `uint8` (`0` or `1`).
        backbone_masses: Per-plasmid backbone masses (`float32`).
        degrees: Incident edge counts in the active view (`uint32`).
        community_ids: Tier-1 community IDs (`int32`).
        subtype_ids: Tier-2 subtype IDs (`int32`).
        outbreak_ids: Tier-3 outbreak clone IDs (`int32`).
        roles: Packed `uint8` role masks.
    """

    ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    labels: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    lengths_bp: Types.Int64Array = field(default_factory=lambda: Types.EMPTY_I64)
    gene_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    circular: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    backbone_masses: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    degrees: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    community_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    subtype_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    outbreak_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    roles: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)


class PlasmidLink(View["PlasmidLinks"]):
    r"""Read-only cursor for one plasmid similarity edge in [`PlasmidLinks`][plong.tables.PlasmidLinks].

    Attributes:
        source: 0-based source vertex index into [`PlasmidPoints`][plong.tables.PlasmidPoints].
        target: 0-based target vertex index into [`PlasmidPoints`][plong.tables.PlasmidPoints].
        weight: Primary display weight for the active view.
        kind: Edge category label bytes (for example `b"backbone"`, `b"contain"`, `b"cargo"`, `b"hit"`).
        backbone_sim: Symmetric backbone similarity $S_{\text{bb}}$.
        containment: Maximum directional containment $C_{\max}$.
        cargo_sim: Collinear mobile-cargo similarity $S_{\text{cg}}$.
        synteny_sim: Collinear neighbor-step fraction $S_{\text{syn}}$.
        matched_genes: Aligned homologous gene count.
        inversions: Strand inversion count.
        nt_diffs: Total coding nucleotide differences.
        ds: Whole-plasmid synonymous substitution rate $d_S$.
        ani: Coding nucleotide identity.
    """

    __slots__ = ()
    _batch: PlasmidLinks
    source: Column[int] = Column("sources", int)
    target: Column[int] = Column("targets", int)
    weight: Column[float] = Column("weights", float)
    kind: Column[bytes] = Column("kinds", bytes)
    backbone_sim: Column[float] = Column("backbone_sims", float)
    containment: Column[float] = Column("containments", float)
    cargo_sim: Column[float] = Column("cargo_sims", float)
    synteny_sim: Column[float] = Column("synteny_sims", float)
    matched_genes: Column[int] = Column("matched_genes", int)
    inversions: Column[int] = Column("inversions", int)
    nt_diffs: Column[int] = Column("nt_diffs", int)
    ds: Column[float] = Column("ds", float)
    ani: Column[float] = Column("anis", float)


class PlasmidLinks(Batch[PlasmidLink]):
    r"""Columnar plasmid similarity edge table paired with [`PlasmidPoints`][plong.tables.PlasmidPoints].

    Attributes:
        sources: Source vertex indices (`uint32`).
        targets: Target vertex indices (`uint32`).
        weights: Primary view edge weights (`float32`).
        kinds: Fixed-width edge category labels.
        backbone_sims: Symmetric backbone similarities (`float32`).
        containments: Maximum directional containments (`float32`).
        cargo_sims: Collinear cargo similarities (`float32`).
        synteny_sims: Collinear synteny fractions (`float32`).
        matched_genes: Aligned homologous gene counts (`uint32`).
        inversions: Strand inversion counts (`uint32`).
        nt_diffs: Coding nucleotide difference counts (`uint32`).
        ds: Whole-plasmid synonymous substitution rates (`float32`).
        anis: Coding nucleotide identities (`float32`).
    """

    sources: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    targets: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    weights: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    kinds: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    backbone_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    containments: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    cargo_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    synteny_sims: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    matched_genes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    inversions: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    nt_diffs: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    ds: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    anis: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)


@final
class GraphTables:
    r"""Static helpers converting Stage 1–4, quotient, and search databases into flat node/link tables."""

    _HOMOLOGY_ORIENTATION: ClassVar[int] = 255
    _BACKBONE_CONSERVATION_MIN: ClassVar[float] = 0.50
    _MIN_SPOKE_WEIGHT: ClassVar[float] = 0.10
    _NO_SEQ_ID: ClassVar[int] = 0xFFFFFFFF

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Prevent instantiation of static namespace."""
        raise TypeError("GraphTables is a static namespace and cannot be instantiated.")

    @staticmethod
    def _concat_pan_links(parts: list[PanLinks]) -> PanLinks:
        non_empty = [p for p in parts if len(p) > 0]
        if not non_empty:
            return PanLinks.empty()
        return non_empty[0] if len(non_empty) == 1 else PanLinks.concat(non_empty)

    @staticmethod
    def _synteny_pan_links(
        act_p: Types.UInt32Array,
        u_loc: Types.Int32Array,
        v_loc: Types.Int32Array,
        orient: Types.UInt8Array,
    ) -> PanLinks:
        if len(u_loc) == 0:
            return PanLinks.empty()
        pu, pv = act_p[u_loc], act_p[v_loc]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        keys = (
            (lo.astype(np.uint64) << np.uint64(34)) | (hi.astype(np.uint64) << np.uint64(2)) | orient.astype(np.uint64)
        )
        uniq_k, counts = np.unique(keys, return_counts=True)
        return PanLinks(
            sources=(uniq_k >> np.uint64(34)).astype(np.uint32),
            targets=((uniq_k >> np.uint64(2)) & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            weights=counts.astype(np.float32),
            kinds=np.full(len(uniq_k), b"synteny", dtype="|S8"),
            orientations=(uniq_k & np.uint64(3)).astype(np.uint8),
        )

    @classmethod
    def _exact_homology_ring_links(
        cls,
        act_p: Types.UInt32Array,
        p_ids: Types.Int32Array,
    ) -> tuple[PanLinks, Types.Int32Array, Types.UInt32Array]:
        order = np.argsort(act_p, kind="stable").astype(np.int32)
        s_p = act_p[order]
        same_next = s_p[:-1] == s_p[1:]
        src_c = order[:-1][same_next].astype(np.uint32)
        tgt_c = order[1:][same_next].astype(np.uint32)
        diff_pl = p_ids[src_c] != p_ids[tgt_c]
        if not bool(np.any(diff_pl)):
            return PanLinks.empty(), order, s_p
        n_same = int(np.count_nonzero(diff_pl))
        links = PanLinks(
            sources=src_c[diff_pl],
            targets=tgt_c[diff_pl],
            weights=np.ones(n_same, dtype=np.float32),
            kinds=np.full(n_same, b"homology", dtype="|S8"),
            orientations=np.full(n_same, cls._HOMOLOGY_ORIENTATION, dtype=np.uint8),
        )
        return links, order, s_p

    @staticmethod
    def _quotient_links(q: QuotientGraph) -> PanLinks:
        num_q = len(q)
        if num_q == 0 or len(q.edge_targets) == 0:
            return PanLinks.empty()
        q_src = np.repeat(np.arange(num_q, dtype=np.uint32), np.diff(q.edge_indptr))
        return PanLinks(
            sources=q_src,
            targets=q.edge_targets,
            weights=Edge.WEIGHT.extract_array(q.edge_types).astype(np.float32),
            kinds=np.full(len(q_src), b"synteny", dtype="|S8"),
            orientations=np.zeros(len(q_src), dtype=np.uint8),
        )

    @classmethod
    def _build_bipartite_constellation(
        cls,
        plasmid_names: Types.BytesArray,
        plasmid_lengths_bp: Types.Int64Array,
        node_lengths: Types.UInt32Array,
        group_rep_ids: Types.UInt32Array,
        group_labels: Types.BytesArray,
        group_conservations: Types.Float32Array,
        group_lengths_aa: Types.UInt32Array,
        orf_group_idx: Types.UInt32Array,
    ) -> tuple[PanPoints, PanLinks]:
        m, g = len(plasmid_names), len(group_rep_ids)
        if m == 0:
            return PanPoints.empty(), PanLinks.empty()

        pl_orf_cnt = node_lengths.astype(np.uint32)
        pl_aa_est = np.clip(plasmid_lengths_bp // 3, 0, np.iinfo(np.uint32).max).astype(np.uint32)
        if g == 0 or len(orf_group_idx) == 0:
            pts_only = PanPoints(
                ids=np.arange(m, dtype=np.uint32),
                labels=plasmid_names,
                plasmid_ids=np.arange(m, dtype=np.int32),
                protein_ids=np.zeros(m, dtype=np.uint32),
                plasmid_counts=np.maximum(pl_orf_cnt, np.uint32(1)),
                copy_counts=pl_orf_cnt,
                multiplicities=np.ones(m, dtype=np.float32),
                conservations=np.ones(m, dtype=np.float32),
                lengths_aa=pl_aa_est,
            )
            return pts_only, PanLinks.empty()

        pl_of_orf = np.repeat(np.arange(m, dtype=np.uint64), node_lengths)
        g_copy_cnt = np.bincount(orf_group_idx.astype(np.int64), minlength=g).astype(np.uint32)
        uniq_pk = np.unique((pl_of_orf << np.uint64(32)) | orf_group_idx.astype(np.uint64))
        edge_pl = (uniq_pk >> np.uint64(32)).astype(np.uint32)
        edge_g = (uniq_pk & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        g_pl_cnt = np.bincount(edge_g.astype(np.int64), minlength=g).astype(np.uint32)
        g_mult = (g_copy_cnt.astype(np.float32) / np.maximum(g_pl_cnt, np.uint32(1)).astype(np.float32)).astype(
            np.float32
        )

        max_w = max(max(plasmid_names.dtype.itemsize, 1), max(group_labels.dtype.itemsize, 1))
        labels = np.concatenate([plasmid_names.astype(f"|S{max_w}"), group_labels.astype(f"|S{max_w}")])
        points = PanPoints(
            ids=np.arange(m + g, dtype=np.uint32),
            labels=labels,
            plasmid_ids=np.concatenate([np.arange(m, dtype=np.int32), np.full(g, -1, dtype=np.int32)]),
            protein_ids=np.concatenate([np.zeros(m, dtype=np.uint32), group_rep_ids.astype(np.uint32, copy=False)]),
            plasmid_counts=np.concatenate([np.maximum(pl_orf_cnt, np.uint32(1)), g_pl_cnt]),
            copy_counts=np.concatenate([pl_orf_cnt, g_copy_cnt]),
            multiplicities=np.concatenate([np.ones(m, dtype=np.float32), g_mult]),
            conservations=np.concatenate([np.ones(m, dtype=np.float32), group_conservations]),
            lengths_aa=np.concatenate([pl_aa_est, group_lengths_aa.astype(np.uint32, copy=False)]),
        )
        e_cons = group_conservations[edge_g]
        is_bb = e_cons >= np.float32(cls._BACKBONE_CONSERVATION_MIN)
        links = PanLinks(
            sources=edge_pl,
            targets=(np.uint32(m) + edge_g).astype(np.uint32),
            weights=np.maximum(e_cons, np.float32(cls._MIN_SPOKE_WEIGHT)).astype(np.float32),
            kinds=np.where(is_bb, b"backbone", b"cargo").astype("|S8"),
            orientations=np.where(is_bb, np.uint8(0), np.uint8(cls._HOMOLOGY_ORIENTATION)),
        )
        return points, links

    @classmethod
    def from_genomes(
        cls,
        genomes: Genomes,
        requested_views: Sequence[str],
        *,
        include_homology: bool = True,
    ) -> tuple[
        dict[str, tuple[PanPoints, PanLinks, Types.UInt32Array, Types.UInt32Array]],
        Seqs[Any],
        Seqs[Any],
    ]:
        r"""Build gene-level graph tables from a Stage-1 `Genomes` batch for one or more view modes.

        Args:
            genomes: Stage-1 `baclib.seq.genome.Genomes` batch.
            requested_views: View keys chosen from `"plasmids"`, `"pan"`, and `"constellation"`.
            include_homology: When `True`, add exact-protein identity links in `"plasmids"` mode.

        Returns:
            Tuple `(views_map, unique_proteins, unique_dna)` where `views_map` maps each view key
            to `(PanPoints, PanLinks, aa_ids, dna_ids)`.
        """
        total_v = genomes.total_nodes
        if total_v == 0:
            empty_map: dict[str, tuple[PanPoints, PanLinks, Types.UInt32Array, Types.UInt32Array]] = {}
            for vk in requested_views:
                if vk == "constellation" and len(genomes) > 0:
                    c_pts, c_lnk = cls._build_bipartite_constellation(
                        genomes.names,
                        genomes.lengths_bp,
                        genomes.node_lengths,
                        Types.EMPTY_U32,
                        Types.EMPTY_BYTES,
                        Types.EMPTY_F32,
                        Types.EMPTY_U32,
                        Types.EMPTY_U32,
                    )
                    pad = np.full(len(genomes), np.uint32(cls._NO_SEQ_ID), dtype=np.uint32)
                    empty_map[vk] = (c_pts, c_lnk, pad, pad)
                else:
                    empty_map[vk] = (PanPoints.empty(), PanLinks.empty(), Types.EMPTY_U32, Types.EMPTY_U32)
            return empty_map, Seqs.empty(), Seqs.empty()

        uniq_dna, act_a, _ = genomes.active_seqs.deduplicate()
        uniq_prots, act_p, _ = genomes.translate().deduplicate()
        u_cnt = len(uniq_prots)
        prot_rep = np.zeros(u_cnt, dtype=np.uint32)
        if u_cnt > 0:
            prot_rep[act_p[::-1]] = act_a[::-1]
        copy_counts = np.bincount(act_p, minlength=u_cnt).astype(np.uint32)
        p_ids_u64 = np.repeat(np.arange(len(genomes), dtype=np.uint64), genomes.node_lengths)
        uniq_pp = np.unique((act_p.astype(np.uint64) << np.uint64(32)) | p_ids_u64) >> np.uint64(32)
        plasmid_counts = np.bincount(uniq_pp.astype(np.int64), minlength=u_cnt).astype(np.uint32)
        mult = (copy_counts.astype(np.float32) / np.maximum(plasmid_counts, np.uint32(1)).astype(np.float32)).astype(
            np.float32
        )
        cons = (np.float32(1.0) / np.maximum(mult, np.float32(1.0))).astype(np.float32)
        u_loc, v_loc, et = Archive.intra_contig_edges(genomes)
        orient = Archive.edge_orientations_u8(et)

        out: dict[str, tuple[PanPoints, PanLinks, Types.UInt32Array, Types.UInt32Array]] = {}
        if "plasmids" in requested_views:
            p_ids = p_ids_u64.astype(np.int32)
            pts = PanPoints(
                ids=np.arange(total_v, dtype=np.uint32),
                labels=genomes.names[p_ids],
                plasmid_ids=p_ids,
                protein_ids=act_p,
                plasmid_counts=plasmid_counts[act_p],
                copy_counts=copy_counts[act_p],
                multiplicities=mult[act_p],
                conservations=cons[act_p],
                lengths_aa=uniq_prots.lengths[act_p].astype(np.uint32),
            )
            parts: list[PanLinks] = []
            if len(u_loc) > 0:
                parts.append(
                    PanLinks(
                        sources=u_loc.astype(np.uint32),
                        targets=v_loc.astype(np.uint32),
                        weights=np.ones(len(u_loc), dtype=np.float32),
                        kinds=np.full(len(u_loc), b"synteny", dtype="|S8"),
                        orientations=orient,
                    )
                )
            if include_homology and total_v > 1:
                hom_links, _, _ = cls._exact_homology_ring_links(act_p, p_ids)
                parts.append(hom_links)
            out["plasmids"] = (pts, cls._concat_pan_links(parts), act_p, act_a)

        if "pan" in requested_views:
            u_ids = np.arange(u_cnt, dtype=np.uint32)
            pts_pan = PanPoints(
                ids=u_ids,
                labels=uniq_prots.ids,
                plasmid_ids=np.full(u_cnt, -1, dtype=np.int32),
                protein_ids=u_ids,
                plasmid_counts=plasmid_counts,
                copy_counts=copy_counts,
                multiplicities=mult,
                conservations=cons,
                lengths_aa=uniq_prots.lengths.astype(np.uint32),
            )
            out["pan"] = (pts_pan, cls._synteny_pan_links(act_p, u_loc, v_loc, orient), u_ids, prot_rep)

        if "constellation" in requested_views:
            u_ids = np.arange(u_cnt, dtype=np.uint32)
            pts_c, lnk_c = cls._build_bipartite_constellation(
                genomes.names,
                genomes.lengths_bp,
                genomes.node_lengths,
                u_ids,
                uniq_prots.ids,
                cons,
                uniq_prots.lengths.astype(np.uint32),
                act_p,
            )
            pad = np.full(len(genomes), np.uint32(cls._NO_SEQ_ID), dtype=np.uint32)
            out["constellation"] = (pts_c, lnk_c, np.concatenate([pad, u_ids]), np.concatenate([pad, prot_rep]))
        return out, uniq_prots, uniq_dna

    @classmethod
    def _pan_mode_tables(cls, pan: PanPlasmids, *, include_homology: bool) -> tuple[PanPoints, PanLinks]:
        u_cnt = pan.num_proteins
        if u_cnt == 0:
            return PanPoints.empty(), PanLinks.empty()
        ids = np.arange(u_cnt, dtype=np.uint32)
        p_cnt, c_cnt = pan.protein_plasmid_counts, pan.protein_copy_counts
        mult = (c_cnt.astype(np.float32) / np.maximum(p_cnt, np.uint32(1)).astype(np.float32)).astype(np.float32)
        points = PanPoints(
            ids=ids,
            labels=pan.proteins.ids,
            plasmid_ids=np.full(u_cnt, -1, dtype=np.int32),
            protein_ids=ids,
            plasmid_counts=p_cnt,
            copy_counts=c_cnt,
            multiplicities=mult,
            conservations=pan.protein_conservation,
            lengths_aa=pan.proteins.lengths.astype(np.uint32),
        )
        u_loc, v_loc, et = Archive.intra_contig_edges(pan)
        link_parts: list[PanLinks] = [
            cls._synteny_pan_links(pan.active_protein_ids, u_loc, v_loc, Archive.edge_orientations_u8(et))
        ]
        if include_homology and pan.homology.nnz > 0:
            rows = np.repeat(np.arange(pan.homology.n_rows, dtype=np.uint32), np.diff(pan.homology.indptr))
            cols = pan.homology.indices.astype(np.uint32)
            keep_h = rows < cols
            if bool(np.any(keep_h)):
                n_h = int(np.count_nonzero(keep_h))
                link_parts.append(
                    PanLinks(
                        sources=rows[keep_h],
                        targets=cols[keep_h],
                        weights=pan.homology.values[keep_h].astype(np.float32),
                        kinds=np.full(n_h, b"homology", dtype="|S8"),
                        orientations=np.full(n_h, cls._HOMOLOGY_ORIENTATION, dtype=np.uint8),
                    )
                )
        return points, cls._concat_pan_links(link_parts)

    @classmethod
    def _collapsed_mode_tables(cls, pan: PanPlasmids, *, min_similarity: float) -> tuple[PanPoints, PanLinks]:
        q = pan.collapse(min_similarity=min_similarity)[0]
        num_q = len(q)
        if num_q == 0:
            return PanPoints.empty(), PanLinks.empty()
        rep_p, p_cnt, c_cnt = q.node_types, q.graph_counts, q.node_counts
        mult = (c_cnt.astype(np.float32) / np.maximum(p_cnt, np.uint32(1)).astype(np.float32)).astype(np.float32)
        points = PanPoints(
            ids=np.arange(num_q, dtype=np.uint32),
            labels=pan.proteins.ids[rep_p],
            plasmid_ids=np.full(num_q, -1, dtype=np.int32),
            protein_ids=rep_p,
            plasmid_counts=p_cnt,
            copy_counts=c_cnt,
            multiplicities=mult,
            conservations=pan.protein_conservation[rep_p],
            lengths_aa=pan.proteins.lengths[rep_p].astype(np.uint32),
        )
        return points, cls._quotient_links(q)

    @classmethod
    def _plasmids_mode_tables(
        cls,
        pan: PanPlasmids,
        *,
        min_similarity: float,
        include_homology: bool,
    ) -> tuple[PanPoints, PanLinks]:
        total_v = pan.total_nodes
        if total_v == 0:
            return PanPoints.empty(), PanLinks.empty()
        p_ids = np.repeat(np.arange(len(pan), dtype=np.int32), pan.node_lengths)
        act_p = pan.active_protein_ids
        p_cnt, c_cnt = pan.protein_plasmid_counts[act_p], pan.protein_copy_counts[act_p]
        mult = (c_cnt.astype(np.float32) / np.maximum(p_cnt, np.uint32(1)).astype(np.float32)).astype(np.float32)
        points = PanPoints(
            ids=np.arange(total_v, dtype=np.uint32),
            labels=pan.names[p_ids],
            plasmid_ids=p_ids,
            protein_ids=act_p,
            plasmid_counts=p_cnt,
            copy_counts=c_cnt,
            multiplicities=mult,
            conservations=pan.protein_conservation[act_p],
            lengths_aa=pan.proteins.lengths[act_p].astype(np.uint32),
        )
        link_parts: list[PanLinks] = []
        u_loc, v_loc, et = Archive.intra_contig_edges(pan)
        if len(u_loc) > 0:
            link_parts.append(
                PanLinks(
                    sources=u_loc.astype(np.uint32),
                    targets=v_loc.astype(np.uint32),
                    weights=np.ones(len(u_loc), dtype=np.float32),
                    kinds=np.full(len(u_loc), b"synteny", dtype="|S8"),
                    orientations=Archive.edge_orientations_u8(et),
                )
            )
        if include_homology and total_v > 1:
            exact_links, order, s_p = cls._exact_homology_ring_links(act_p, p_ids)
            link_parts.append(exact_links)
            if pan.homology.nnz > 0:
                first_occ = np.full(pan.num_proteins, -1, dtype=np.int32)
                uniq_p, first_pos = np.unique(s_p, return_index=True)
                first_occ[uniq_p] = order[first_pos]
                h_rows = np.repeat(np.arange(pan.homology.n_rows, dtype=np.int32), np.diff(pan.homology.indptr))
                h_cols, h_vals = pan.homology.indices, pan.homology.values
                keep_h = (
                    (h_rows < h_cols)
                    & (h_vals >= float(min_similarity))
                    & (first_occ[h_rows] >= 0)
                    & (first_occ[h_cols] >= 0)
                )
                if bool(np.any(keep_h)):
                    occ_u, occ_v = first_occ[h_rows[keep_h]], first_occ[h_cols[keep_h]]
                    diff_h = p_ids[occ_u] != p_ids[occ_v]
                    if bool(np.any(diff_h)):
                        n_xh = int(np.count_nonzero(diff_h))
                        link_parts.append(
                            PanLinks(
                                sources=occ_u[diff_h].astype(np.uint32),
                                targets=occ_v[diff_h].astype(np.uint32),
                                weights=h_vals[keep_h][diff_h].astype(np.float32),
                                kinds=np.full(n_xh, b"homology", dtype="|S8"),
                                orientations=np.full(n_xh, cls._HOMOLOGY_ORIENTATION, dtype=np.uint8),
                            )
                        )
        return points, cls._concat_pan_links(link_parts)

    @classmethod
    def _constellation_mode_tables(cls, pan: PanPlasmids, *, min_similarity: float) -> tuple[PanPoints, PanLinks]:
        if len(pan) == 0:
            return PanPoints.empty(), PanLinks.empty()
        if pan.total_nodes == 0 or pan.num_proteins == 0:
            return cls._build_bipartite_constellation(
                pan.names,
                pan.lengths_bp,
                pan.node_lengths,
                Types.EMPTY_U32,
                Types.EMPTY_BYTES,
                Types.EMPTY_F32,
                Types.EMPTY_U32,
                Types.EMPTY_U32,
            )
        node_groups = pan.collapse_groups(min_similarity)
        rep_p, inv_g = np.unique(node_groups, return_inverse=True)
        rep_u32 = rep_p.astype(np.uint32)
        return cls._build_bipartite_constellation(
            pan.names,
            pan.lengths_bp,
            pan.node_lengths,
            rep_u32,
            pan.proteins.ids[rep_u32],
            pan.protein_conservation[rep_u32],
            pan.proteins.lengths[rep_u32].astype(np.uint32),
            inv_g.astype(np.uint32),
        )

    @classmethod
    def from_pan(
        cls,
        pan: PanPlasmids,
        mode: Literal["pan", "collapsed", "constellation", "plasmids"] = "pan",
        *,
        min_similarity: float = 0.70,
        include_homology: bool = True,
    ) -> tuple[PanPoints, PanLinks]:
        r"""Convert a Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] database into `(PanPoints, PanLinks)`.

        Args:
            pan: Stage-2 `PanPlasmids` database.
            mode: Graph layout (`"pan"`, `"collapsed"`, `"constellation"`, or `"plasmids"`).
            min_similarity: Minimum BLOSUM62 similarity for Leiden grouping (`"collapsed"` / `"constellation"`)
                or inter-plasmid homology links (`"plasmids"`).
            include_homology: Whether to emit homology edges alongside synteny edges.

        Returns:
            Tuple `(points, links)` of [`PanPoints`][plong.tables.PanPoints] and [`PanLinks`][plong.tables.PanLinks].

        Raises:
            ValueError: If `mode` is unsupported.
        """
        if mode == "pan":
            return cls._pan_mode_tables(pan, include_homology=include_homology)
        if mode == "collapsed":
            return cls._collapsed_mode_tables(pan, min_similarity=min_similarity)
        if mode == "constellation":
            return cls._constellation_mode_tables(pan, min_similarity=min_similarity)
        if mode == "plasmids":
            return cls._plasmids_mode_tables(pan, min_similarity=min_similarity, include_homology=include_homology)
        raise ValueError(
            f"Unsupported table projection mode: {mode!r}; expected 'pan', 'collapsed', 'constellation', or 'plasmids'."
        )

    @classmethod
    def from_quotient(cls, obj: QuotientGraphs | QuotientGraph) -> tuple[PanPoints, PanLinks]:
        r"""Convert a collapsed `QuotientGraph` or `QuotientGraphs` batch into `(PanPoints, PanLinks)`.

        Args:
            obj: `baclib.graph.models.QuotientGraph` or `QuotientGraphs` instance.

        Returns:
            Tuple `(points, links)` of [`PanPoints`][plong.tables.PanPoints] and [`PanLinks`][plong.tables.PanLinks].
        """
        if isinstance(obj, QuotientGraphs):
            if len(obj) == 0:
                return PanPoints.empty(), PanLinks.empty()
            q: QuotientGraph = obj[0]
        else:
            q = obj
        num_q = len(q)
        if num_q == 0:
            return PanPoints.empty(), PanLinks.empty()
        n_types, p_cnt, c_cnt = q.node_types, q.graph_counts, q.node_counts
        mult = (c_cnt.astype(np.float32) / np.maximum(p_cnt, np.uint32(1)).astype(np.float32)).astype(np.float32)
        cons = (np.float32(1.0) / np.maximum(mult, np.float32(1.0))).astype(np.float32)
        labels = np.array([f"group_{int(t)}".encode("ascii") for t in n_types.tolist()], dtype="|S24")
        pts = PanPoints(
            ids=np.arange(num_q, dtype=np.uint32),
            labels=labels,
            plasmid_ids=np.full(num_q, -1, dtype=np.int32),
            protein_ids=n_types,
            plasmid_counts=p_cnt,
            copy_counts=c_cnt,
            multiplicities=mult,
            conservations=cons,
            lengths_aa=np.zeros(num_q, dtype=np.uint32),
        )
        return pts, cls._quotient_links(q)

    @classmethod
    def from_comparisons(
        cls,
        comparisons: PlasmidComparisons,
        mode: Literal["backbone", "cargo", "outbreak"] = "backbone",
        *,
        min_similarity: float | None = None,
        max_nt_diffs: int = 15,
    ) -> tuple[PlasmidPoints, PlasmidLinks]:
        r"""Convert Stage-3 [`PlasmidComparisons`][plong.compare.PlasmidComparisons] into `(PlasmidPoints, PlasmidLinks)`.

        Args:
            comparisons: Stage-3 comparison database.
            mode: Edge filter (`"backbone"`, `"cargo"`, or `"outbreak"`).
            min_similarity: Optional similarity cutoff (`0.25` for `"backbone"`, `0.15` for `"cargo"`).
            max_nt_diffs: Maximum coding nucleotide differences retained in `"outbreak"` mode.

        Returns:
            Tuple `(points, links)` of [`PlasmidPoints`][plong.tables.PlasmidPoints] and
            [`PlasmidLinks`][plong.tables.PlasmidLinks].

        Raises:
            ValueError: If `mode` is not `"backbone"`, `"cargo"`, or `"outbreak"`.
        """
        if mode not in ("backbone", "cargo", "outbreak"):
            raise ValueError(f"Unsupported Stage-3 table mode {mode!r}; expected 'backbone', 'cargo', or 'outbreak'.")
        m = comparisons.num_plasmids
        if m == 0:
            return PlasmidPoints.empty(), PlasmidLinks.empty()

        eff_sim = (0.25 if mode == "backbone" else 0.15) if min_similarity is None else float(min_similarity)
        links = PlasmidLinks.empty()
        degrees = np.zeros(m, dtype=np.uint32)
        if len(comparisons) > 0:
            dec = comparisons.decomps
            div = comparisons.divergences
            if mode == "backbone":
                asym = (comparisons.flags & np.uint8(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT)) != np.uint8(0)
                keep = (dec.backbone_sims >= np.float32(eff_sim)) | (
                    asym & (dec.containments >= np.float32(max(eff_sim, 0.80)))
                )
                is_a = asym[keep]
                weights = np.where(is_a, dec.containments[keep], dec.backbone_sims[keep]).astype(np.float32)
                kinds = np.where(is_a, b"contain", b"backbone").astype("|S8")
            elif mode == "cargo":
                keep = dec.cargo_sims >= np.float32(eff_sim)
                weights = dec.cargo_sims[keep].astype(np.float32)
                kinds = np.full(int(np.count_nonzero(keep)), b"cargo", dtype="|S8")
            else:
                keep = (comparisons.matched_genes >= np.uint32(1)) & (
                    div.nt_diffs <= np.uint32(max(0, int(max_nt_diffs)))
                )
                if min_similarity is not None:
                    keep &= np.isfinite(div.anis) & (div.anis >= np.float32(eff_sim))
                weights = np.nan_to_num(div.anis[keep], nan=0.0).astype(np.float32)
                kinds = np.full(int(np.count_nonzero(keep)), b"outbreak", dtype="|S8")

            src = comparisons.query_indices[keep].astype(np.uint32, copy=False)
            tgt = comparisons.target_indices[keep].astype(np.uint32, copy=False)
            if len(src) > 0:
                links = PlasmidLinks(
                    sources=src,
                    targets=tgt,
                    weights=weights,
                    kinds=kinds,
                    backbone_sims=dec.backbone_sims[keep],
                    containments=dec.containments[keep],
                    cargo_sims=dec.cargo_sims[keep],
                    synteny_sims=dec.synteny_sims[keep],
                    matched_genes=comparisons.matched_genes[keep],
                    inversions=dec.inversions[keep],
                    nt_diffs=div.nt_diffs[keep],
                    ds=div.ds[keep],
                    anis=div.anis[keep],
                )
                degrees = (
                    np.bincount(src.astype(np.int64), minlength=m) + np.bincount(tgt.astype(np.int64), minlength=m)
                ).astype(np.uint32)

        pl = comparisons.plasmids
        lbl = pl.names if len(pl) == m else np.array([f"plasmid_{i}".encode() for i in range(m)], dtype="S")
        bp = pl.lengths_bp if len(pl) == m else np.zeros(m, dtype=np.int64)
        gc = pl.gene_counts if len(pl) == m else np.zeros(m, dtype=np.uint32)
        circ = pl.circular.astype(np.uint8) if len(pl) == m else np.zeros(m, dtype=np.uint8)
        bbm = pl.backbone_masses if len(pl) == m else np.zeros(m, dtype=np.float32)
        neg1 = np.full(m, -1, dtype=np.int32)
        z_u8 = np.zeros(m, dtype=np.uint8)
        return PlasmidPoints(
            np.arange(m, dtype=np.uint32), lbl, bp, gc, circ, bbm, degrees, neg1, neg1, neg1, z_u8
        ), links

    @classmethod
    def from_clusters(
        cls,
        clusters: PlasmidClusters,
        mode: Literal["communities", "subtypes", "outbreaks"] = "communities",
    ) -> tuple[PlasmidPoints, PlasmidLinks]:
        r"""Convert Stage-4 [`PlasmidClusters`][plong.cluster.PlasmidClusters] into `(PlasmidPoints, PlasmidLinks)`.

        Args:
            clusters: Stage-4 clustering archive.
            mode: Clustering tier to display (`"communities"`, `"subtypes"`, or `"outbreaks"`).

        Returns:
            Tuple `(points, links)` with vertices carrying 3-tier IDs and role flags.

        Raises:
            ValueError: If `mode` is not `"communities"`, `"subtypes"`, or `"outbreaks"`.
        """
        if mode not in ("communities", "subtypes", "outbreaks"):
            raise ValueError(
                f"Unsupported Stage-4 table mode {mode!r}; expected 'communities', 'subtypes', or 'outbreaks'."
            )
        m = clusters.num_plasmids
        if m == 0:
            return PlasmidPoints.empty(), PlasmidLinks.empty()

        asgn = clusters.assignments
        ed = clusters.edges
        links = PlasmidLinks.empty()
        degrees = np.zeros(m, dtype=np.uint32)
        if len(ed) > 0:
            s_i = ed.sources.astype(np.int32, copy=False)
            t_i = ed.targets.astype(np.int32, copy=False)
            same_c = asgn.community_ids[s_i] == asgn.community_ids[t_i]
            same_s = asgn.subtype_ids[s_i] == asgn.subtype_ids[t_i]
            same_o = asgn.outbreak_ids[s_i] == asgn.outbreak_ids[t_i]
            is_asym = (ed.edge_flags & np.uint8(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT)) != np.uint8(0)
            is_coint_ep = ((asgn.flags[s_i] & np.uint8(PlasmidClusterFlags.COINTEGRATE)) != np.uint8(0)) | (
                (asgn.flags[t_i] & np.uint8(PlasmidClusterFlags.COINTEGRATE)) != np.uint8(0)
            )
            if mode == "communities":
                prim = same_c & (~is_asym) & (ed.backbone_sims > np.float32(0.0))
                sec = (~prim) & (ed.containments >= np.float32(0.70)) & (same_c | is_coint_ep)
                keep = prim | sec
                is_sec = sec[keep]
                weights = np.where(is_sec, ed.containments[keep], ed.backbone_sims[keep]).astype(np.float32)
                kinds = np.where(is_sec, b"contain", b"backbone").astype("|S8")
            elif mode == "subtypes":
                prim = same_s & (~is_asym) & (ed.backbone_sims > np.float32(0.0))
                sec = same_c & (~same_s) & (ed.backbone_sims >= np.float32(0.25))
                keep = prim | sec
                is_sec = sec[keep]
                weights = ed.backbone_sims[keep].astype(np.float32)
                kinds = np.where(is_sec, b"contain", b"backbone").astype("|S8")
            else:
                prim = same_o
                sec = same_s & (~same_o)
                keep = prim | sec
                is_sec = sec[keep]
                weights = np.where(is_sec, ed.backbone_sims[keep], np.nan_to_num(ed.anis[keep], nan=1.0)).astype(
                    np.float32
                )
                kinds = np.where(is_sec, b"cargo", b"outbreak").astype("|S8")

            src = ed.sources[keep].astype(np.uint32, copy=False)
            tgt = ed.targets[keep].astype(np.uint32, copy=False)
            if len(src) > 0:
                links = PlasmidLinks(
                    sources=src,
                    targets=tgt,
                    weights=weights,
                    kinds=kinds,
                    backbone_sims=ed.backbone_sims[keep],
                    containments=ed.containments[keep],
                    cargo_sims=ed.cargo_sims[keep],
                    synteny_sims=ed.synteny_sims[keep],
                    matched_genes=ed.matched_genes[keep],
                    inversions=ed.inversions[keep],
                    nt_diffs=ed.nt_diffs[keep],
                    ds=ed.ds[keep],
                    anis=ed.anis[keep],
                )
                degrees = (
                    np.bincount(src.astype(np.int64), minlength=m) + np.bincount(tgt.astype(np.int64), minlength=m)
                ).astype(np.uint32)

        pl = asgn.plasmids
        lbl = pl.names if len(pl) == m else np.array([f"plasmid_{i}".encode() for i in range(m)], dtype="S")
        bp = pl.lengths_bp if len(pl) == m else np.zeros(m, dtype=np.int64)
        gc = pl.gene_counts if len(pl) == m else np.zeros(m, dtype=np.uint32)
        circ = pl.circular.astype(np.uint8) if len(pl) == m else np.zeros(m, dtype=np.uint8)
        bbm = pl.backbone_masses if len(pl) == m else np.zeros(m, dtype=np.float32)
        pts = PlasmidPoints(
            ids=np.arange(m, dtype=np.uint32),
            labels=lbl,
            lengths_bp=bp,
            gene_counts=gc,
            circular=circ,
            backbone_masses=bbm,
            degrees=degrees,
            community_ids=asgn.community_ids,
            subtype_ids=asgn.subtype_ids,
            outbreak_ids=asgn.outbreak_ids,
            roles=asgn.flags,
        )
        return pts, links

    @classmethod
    def from_search(
        cls,
        hits: SearchHits,
        *,
        min_similarity: float | None = None,
    ) -> tuple[PlasmidPoints, PlasmidLinks]:
        r"""Convert [`SearchHits`][plong.search.SearchHits] into a bipartite query-to-database graph.

        Args:
            hits: Query-vs-database search hit archive.
            min_similarity: Optional cutoff on `max(backbone_sim, containment, query_coverage)`.

        Returns:
            Tuple `(points, links)` pairing matched query contigs with matched database plasmids.
        """
        if len(hits) == 0:
            return PlasmidPoints.empty(), PlasmidLinks.empty()

        dec = hits.decomps
        if min_similarity is None:
            keep = np.ones(len(hits), dtype=np.bool_)
        else:
            score = np.maximum(np.maximum(dec.backbone_sims, hits.query_coverages), dec.cargo_sims)
            keep = score >= np.float32(min_similarity)
        if not bool(np.any(keep)):
            return PlasmidPoints.empty(), PlasmidLinks.empty()

        sub_q = hits.query_indices[keep]
        sub_t = hits.target_indices[keep]
        hit_q, first_q = np.unique(sub_q, return_index=True)
        hit_t = np.unique(sub_t).astype(np.uint32, copy=False)
        n_q, n_t = len(hit_q), len(hit_t)
        m_tot = n_q + n_t

        div = hits.divergences
        src = np.searchsorted(hit_q, sub_q).astype(np.uint32)
        tgt = (np.searchsorted(hit_t, sub_t) + n_q).astype(np.uint32)
        sub_flags = hits.flags[keep]
        is_pl = (sub_flags & np.uint8(SearchHitFlags.PLASMID_HIT)) != np.uint8(0)
        weights = np.where(
            is_pl,
            np.maximum(dec.backbone_sims[keep], hits.query_coverages[keep]),
            np.maximum(dec.cargo_sims[keep], np.float32(0.10)),
        ).astype(np.float32)
        kinds = np.where(is_pl, b"backbone", b"cargo").astype("|S8")
        links = PlasmidLinks(
            sources=src,
            targets=tgt,
            weights=weights,
            kinds=kinds,
            backbone_sims=dec.backbone_sims[keep],
            containments=hits.query_coverages[keep],
            cargo_sims=dec.cargo_sims[keep],
            synteny_sims=dec.synteny_sims[keep],
            matched_genes=hits.matched_genes[keep],
            inversions=dec.inversions[keep],
            nt_diffs=div.nt_diffs[keep],
            ds=div.ds[keep],
            anis=div.anis[keep],
        )
        degrees = (
            np.bincount(src.astype(np.int64), minlength=m_tot) + np.bincount(tgt.astype(np.int64), minlength=m_tot)
        ).astype(np.uint32)

        t = hits.targets
        q_names_sel = hits.query_names[keep][first_q]
        q_labels = [b"[Q] " + bytes(nm) for nm in q_names_sel.tolist()]
        t_labels = [b"[DB] " + bytes(t.names[int(idx)]) for idx in hit_t.tolist()]
        labels = np.array(q_labels + t_labels, dtype="S")
        lengths_bp = np.concatenate([hits.query_lengths_bp[keep][first_q], t.lengths_bp[hit_t]]).astype(
            np.int64, copy=False
        )
        gene_counts = np.concatenate([hits.query_gene_counts[keep][first_q], t.gene_counts[hit_t]]).astype(
            np.uint32, copy=False
        )
        circular = np.concatenate(
            [hits.query_circular[keep][first_q].astype(np.uint8), t.circular[hit_t].astype(np.uint8)]
        ).astype(np.uint8, copy=False)
        bb_masses = np.concatenate([np.zeros(n_q, dtype=np.float32), t.backbone_masses[hit_t]]).astype(
            np.float32, copy=False
        )

        q_is_pl = np.isin(hit_q, hits.plasmid_query_indices)
        q_comm = np.where(q_is_pl, np.int32(2), np.int32(1)).astype(np.int32)
        t_comm = np.full(n_t, np.int32(3), dtype=np.int32)
        comm_ids = np.concatenate([q_comm, t_comm]).astype(np.int32, copy=False)
        neg1 = np.full(m_tot, -1, dtype=np.int32)
        q_roles = np.zeros(n_q, dtype=np.uint8)
        np.bitwise_or.at(q_roles, src, sub_flags)
        roles = np.concatenate([q_roles, np.zeros(n_t, dtype=np.uint8)]).astype(np.uint8, copy=False)
        return PlasmidPoints(
            ids=np.arange(m_tot, dtype=np.uint32),
            labels=labels,
            lengths_bp=lengths_bp,
            gene_counts=gene_counts,
            circular=circular,
            backbone_masses=bb_masses,
            degrees=degrees,
            community_ids=comm_ids,
            subtype_ids=neg1,
            outbreak_ids=neg1,
            roles=roles,
        ), links
