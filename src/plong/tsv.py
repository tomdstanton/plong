r"""Tab-separated (TSV) writers and auto-dispatch exporter for plong `.bacz` archives.

Each plong result container has a matching `TabularWriter` subclass backed
by baclib's parallel [Rust](https://www.rust-lang.org/) tabular formatter:

- [`AssembliesTsvWriter`][plong.tsv.AssembliesTsvWriter]: assembly graphs
  ([`Assemblies`][baclib.seq.assembly.Assemblies]; `plasmids`, `unitigs`, or `links` table).
- [`PlasmidsTsvWriter`][plong.tsv.PlasmidsTsvWriter]: gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes];
  `plasmids` or `orfs` table).
- [`PanPlasmidsTsvWriter`][plong.tsv.PanPlasmidsTsvWriter]: pan-plasmid databases ([`PanPlasmids`][plong.compact.PanPlasmids];
  `plasmids` or `proteins` table).
- [`ComparisonsTsvWriter`][plong.tsv.ComparisonsTsvWriter]: pairwise comparisons
  ([`PlasmidComparisons`][plong.compare.PlasmidComparisons]).
- [`ClustersTsvWriter`][plong.tsv.ClustersTsvWriter]: plasmid clusters
  ([`PlasmidClusters`][plong.cluster.PlasmidClusters]; `assignments`, `communities`, or `edges` table).
- [`SearchHitsTsvWriter`][plong.tsv.SearchHitsTsvWriter]: [`SearchHits`][plong.search.SearchHits]
  query-vs-database hits.
- [`PlongTsv`][plong.tsv.PlongTsv]: auto-detects the archive type, streams Row Groups out of core
  for row-aligned tables, loads shared-catalog tables (`proteins`, `assignments`, `edges`) once so
  multi-Row-Group archives never repeat rows, and transparently writes plain, compressed, or stdout
  (`-`) output.

All writers format booleans as lowercase `true`/`false`, missing or NaN values as `NA`
(configurable via `na_rep`), floats with fixed decimal precision (`float_precision`), and `IntFlag`
bitmasks as pipe-separated flag names (`NONE` when zero).

Examples:
    Serialize extracted `Genomes` plasmids directly to TSV bytes and select a reordered column subset:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.extract import Extractor
    from plong.tsv import PlasmidsTsvWriter

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    orf = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    genomes = Extractor(gene_finder=GeneFinder(meta=True))(
        Seqs.from_parts([b"p_01 [topology=circular]"], [sp + sd + orf + sp])
    )
    lines = PlasmidsTsvWriter.to_bytes(genomes, columns=["plasmid", "gene_count", "is_circular"]).decode().splitlines()
    assert lines == ["plasmid\tgene_count\tis_circular", "p_01\t1\ttrue"]
    ```
"""

import time
from collections.abc import Buffer, Mapping, Sequence
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, Never, final

import numpy as np
from baclib.io.tabular import TabularWriter
from baclib.seq.assembly import Assemblies, Assembly, ContigEdge, ContigNode
from baclib.seq.genome import GeneNode, Genome, Genomes
from baclib.struct import Batch, View
from baclib.types import Types

from plong._ann import _Annotations
from plong.cluster import CommunityFlags, PlasmidCluster, PlasmidClusterFlags, PlasmidClusters
from plong.compact import PanPlasmid, PanPlasmids
from plong.compare import PlasmidComparison, PlasmidComparisonFlags, PlasmidComparisons
from plong.io import Archive, StepEvent
from plong.prior import PanPriors, PanPriorsTsvWriter
from plong.search import SearchHit, SearchHitFlags, SearchHits


class _MultiTableTsvWriter[T: View[Any], B: Batch[Any]](TabularWriter[T, B]):
    r"""Shared multi-table `TabularWriter` base validating `table` against `TABLES`."""

    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {}
    DEFAULT_TABLE: ClassVar[str] = ""
    _ANNOTATED_TABLES: ClassVar[frozenset[str]] = frozenset()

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
        r"""Active table view name."""
        return self._table

    def _has_annotations(self, batch: Any) -> bool:
        del batch
        return False

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        base = self.TABLES[self._table]
        if self._table not in self._ANNOTATED_TABLES:
            return base
        if batch is None:
            return ()
        return (*base, *_Annotations.ANNOTATION_COLS) if self._has_annotations(batch) else base

    def _validate_requested_columns(self, requested: tuple[str, ...], available: tuple[str, ...]) -> None:
        eff_avail = (
            (*self.TABLES[self._table], *_Annotations.ANNOTATION_COLS)
            if self._table in self._ANNOTATED_TABLES
            else available
        )
        super()._validate_requested_columns(requested, eff_avail)


class PlasmidsTsvWriter(_MultiTableTsvWriter[Genome, Genomes]):
    r"""TSV writer for gene-order graph ([`Genomes`][baclib.seq.genome.Genomes]) archives supporting `plasmids` and `orfs` tables."""

    DEFAULT_TABLE: ClassVar[str] = "plasmids"
    _ANNOTATED_TABLES: ClassVar[frozenset[str]] = frozenset({"orfs"})
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "plasmids": ("plasmid", "length_bp", "gene_count", "is_circular"),
        "orfs": ("plasmid", "orf_id", "contig_index", "start", "end", "strand", "length_bp", "is_partial"),
    }

    def _has_annotations(self, batch: Any) -> bool:
        return (
            isinstance(batch, Genomes)
            and _Annotations.num_annotated(_Annotations.from_features(batch.active_features)) > 0
        )

    def _extract_columns(self, batch: Genomes[Any], names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "orfs":
            return self._extract_orfs(batch, names, na_rep=self._na_rep)
        return self._extract_plasmids(batch, names)

    @staticmethod
    def _extract_plasmids(batch: Genomes[Any], names: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "plasmid":
                    out[name] = batch.names
                case "length_bp":
                    out[name] = batch.lengths_bp
                case "gene_count":
                    out[name] = batch.node_lengths
                case "is_circular":
                    out[name] = batch.circular
        return out

    @staticmethod
    def _extract_orfs(batch: Genomes[Any], names: tuple[str, ...], *, na_rep: bytes = b"NA") -> dict[str, Any]:
        total_v = batch.total_nodes
        if total_v == 0:
            empty_map: dict[str, Any] = {
                "plasmid": Types.EMPTY_BYTES,
                "orf_id": Types.EMPTY_BYTES,
                "contig_index": Types.EMPTY_U32,
                "start": Types.EMPTY_I32,
                "end": Types.EMPTY_I32,
                "strand": Types.EMPTY_BYTES,
                "length_bp": Types.EMPTY_I32,
                "is_partial": Types.EMPTY_BOOL,
            }
            out = {n: empty_map[n] for n in names if n in empty_map}
            out.update(_Annotations.extract_tsv_columns(_Annotations.empty_n(0), 0, names, na_rep=na_rep))
            return out

        want = set(names)
        ivs = batch.active_intervals if want & {"start", "end", "strand", "length_bp"} else None
        has_ivs = ivs is not None and len(ivs) == total_v
        out = {}
        for name in names:
            match name:
                case "plasmid":
                    out[name] = np.repeat(batch.names, batch.node_lengths)
                case "orf_id":
                    seqs = batch.active_seqs
                    out[name] = (
                        seqs.ids
                        if len(seqs) == total_v
                        else [f"orf_{i + 1:05d}".encode("ascii") for i in range(total_v)]
                    )
                case "contig_index":
                    out[name] = batch.contig_indices[int(batch.node_offsets[0]) : int(batch.node_offsets[-1])]
                case "start":
                    out[name] = ivs.starts if (has_ivs and ivs is not None) else np.zeros(total_v, dtype=np.int32)
                case "end":
                    out[name] = ivs.ends if (has_ivs and ivs is not None) else np.zeros(total_v, dtype=np.int32)
                case "strand":
                    out[name] = (
                        np.where(ivs.strands < 0, b"-", b"+")
                        if (has_ivs and ivs is not None)
                        else np.full(total_v, b"+", dtype="|S1")
                    )
                case "length_bp":
                    out[name] = ivs.lengths if (has_ivs and ivs is not None) else np.zeros(total_v, dtype=np.int32)
                case "is_partial":
                    out[name] = GeneNode.IS_PARTIAL.extract_array(batch.active_node_types) != np.uint32(0)
        if want & set(_Annotations.ANNOTATION_COLS):
            anns = (
                _Annotations.from_features(batch.active_features)
                if len(batch.active_features) == total_v
                else _Annotations.empty_n(0)
            )
            out.update(_Annotations.extract_tsv_columns(anns, total_v, names, na_rep=na_rep))
        return out


class PanPlasmidsTsvWriter(_MultiTableTsvWriter[PanPlasmid, PanPlasmids]):
    r"""TSV writer for pan-plasmid ([`PanPlasmids`][plong.compact.PanPlasmids]) archives (`plasmids` and `proteins` tables)."""

    DEFAULT_TABLE: ClassVar[str] = "plasmids"
    _ANNOTATED_TABLES: ClassVar[frozenset[str]] = frozenset({"proteins"})
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "plasmids": ("plasmid", "length_bp", "gene_count", "is_circular", "backbone_mass", "cargo_mass"),
        "proteins": (
            "protein_id",
            "representative_id",
            "length_aa",
            "plasmid_count",
            "copy_count",
            "conservation",
            "homolog_count",
        ),
    }

    def _has_annotations(self, batch: Any) -> bool:
        return isinstance(batch, PanPlasmids) and _Annotations.num_annotated(batch.annotations) > 0

    def _extract_columns(self, batch: PanPlasmids[Any], names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "proteins":
            return self._extract_proteins(batch, names, na_rep=self._na_rep)
        return self._extract_plasmids(batch, names)

    @staticmethod
    def _extract_plasmids(batch: PanPlasmids[Any], names: tuple[str, ...]) -> dict[str, Any]:
        want = set(names)
        bb_f64: Types.Float64Array | None = None
        cg_f64: Types.Float64Array | None = None
        if want & {"backbone_mass", "cargo_mass"}:
            bb_f64, cg_f64 = batch._plasmid_masses_f64()
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "plasmid":
                    out[name] = batch.names
                case "length_bp":
                    out[name] = batch.lengths_bp
                case "gene_count":
                    out[name] = batch.node_lengths
                case "is_circular":
                    out[name] = batch.circular
                case "backbone_mass":
                    assert bb_f64 is not None
                    out[name] = bb_f64.astype(np.float32)
                case "cargo_mass":
                    assert cg_f64 is not None
                    out[name] = cg_f64.astype(np.float32)
        return out

    @staticmethod
    def _extract_proteins(batch: PanPlasmids[Any], names: tuple[str, ...], *, na_rep: bytes = b"NA") -> dict[str, Any]:
        u = batch.num_proteins
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "protein_id":
                    out[name] = np.arange(u, dtype=np.uint32)
                case "representative_id":
                    out[name] = batch.proteins.ids
                case "length_aa":
                    out[name] = batch.proteins.lengths
                case "plasmid_count":
                    out[name] = (
                        batch.protein_plasmid_counts
                        if len(batch.protein_plasmid_counts) == u
                        else np.zeros(u, dtype=np.uint32)
                    )
                case "copy_count":
                    out[name] = (
                        batch.protein_copy_counts
                        if len(batch.protein_copy_counts) == u
                        else np.zeros(u, dtype=np.uint32)
                    )
                case "conservation":
                    out[name] = (
                        batch.protein_conservation
                        if len(batch.protein_conservation) == u
                        else np.zeros(u, dtype=np.float32)
                    )
                case "homolog_count":
                    h = batch.homology
                    if u > 0 and h.nnz > 0 and h.n_rows > 0:
                        r_u = np.repeat(np.arange(h.n_rows, dtype=np.int32), np.diff(h.indptr))
                        counts = np.bincount(r_u[r_u != h.indices], minlength=u)[:u].astype(np.uint32)
                        out[name] = counts
                    else:
                        out[name] = np.zeros(u, dtype=np.uint32)
        out.update(_Annotations.extract_tsv_columns(batch.annotations, u, names, na_rep=na_rep))
        return out


class ComparisonsTsvWriter(TabularWriter[PlasmidComparison, PlasmidComparisons]):
    r"""TSV writer for pairwise [`PlasmidComparisons`][plong.compare.PlasmidComparisons] metrics.

    Attributes:
        COLUMNS: Default schema covering query/target metadata, structural similarity,
            rearrangements, coding divergence, and pipe-joined `PlasmidComparisonFlags`.
    """

    COLUMNS: ClassVar[tuple[str, ...]] = (
        "query",
        "target",
        "query_length_bp",
        "target_length_bp",
        "query_genes",
        "target_genes",
        "matched_genes",
        "backbone_sim",
        "containment",
        "min_containment",
        "cargo_sim",
        "synteny_sim",
        "inversions",
        "indel_blocks",
        "aligned_codons",
        "nt_diffs",
        "indel_bp",
        "syn_diffs",
        "nonsyn_diffs",
        "dn",
        "ds",
        "ani",
        "flags",
    )

    def _extract_columns(self, batch: PlasmidComparisons, names: tuple[str, ...]) -> Mapping[str, Any]:
        n = len(batch)
        q_idx, t_idx = batch.query_indices, batch.target_indices
        pl = batch.plasmids
        has_meta = len(pl) > 0
        dec, div = batch.decomps, batch.divergences
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "query":
                    out[name] = pl.names[q_idx] if has_meta else [str(int(i)).encode("ascii") for i in q_idx]
                case "target":
                    out[name] = pl.names[t_idx] if has_meta else [str(int(i)).encode("ascii") for i in t_idx]
                case "query_length_bp":
                    out[name] = pl.lengths_bp[q_idx] if has_meta else np.zeros(n, dtype=np.int64)
                case "target_length_bp":
                    out[name] = pl.lengths_bp[t_idx] if has_meta else np.zeros(n, dtype=np.int64)
                case "query_genes":
                    out[name] = pl.gene_counts[q_idx] if has_meta else np.zeros(n, dtype=np.uint32)
                case "target_genes":
                    out[name] = pl.gene_counts[t_idx] if has_meta else np.zeros(n, dtype=np.uint32)
                case "matched_genes":
                    out[name] = batch.matched_genes
                case "backbone_sim":
                    out[name] = dec.backbone_sims
                case "containment":
                    out[name] = dec.containments
                case "min_containment":
                    out[name] = dec.min_containments
                case "cargo_sim":
                    out[name] = dec.cargo_sims
                case "synteny_sim":
                    out[name] = dec.synteny_sims
                case "inversions":
                    out[name] = dec.inversions
                case "indel_blocks":
                    out[name] = dec.indel_blocks
                case "aligned_codons":
                    out[name] = div.aligned_codons
                case "nt_diffs":
                    out[name] = div.nt_diffs
                case "indel_bp":
                    out[name] = div.indel_bp
                case "syn_diffs":
                    out[name] = div.syn_diffs
                case "nonsyn_diffs":
                    out[name] = div.nonsyn_diffs
                case "dn":
                    out[name] = div.dn
                case "ds":
                    out[name] = div.ds
                case "ani":
                    out[name] = div.anis
                case "flags":
                    out[name] = self.format_flags(batch.flags, PlasmidComparisonFlags)
        return out


class ClustersTsvWriter(_MultiTableTsvWriter[PlasmidCluster, PlasmidClusters]):
    r"""TSV writer for [`PlasmidClusters`][plong.cluster.PlasmidClusters] archives (`assignments`, `communities`, `edges`)."""

    DEFAULT_TABLE: ClassVar[str] = "assignments"
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "assignments": (
            "plasmid",
            "length_bp",
            "gene_count",
            "is_circular",
            "community_id",
            "community_rep",
            "subtype_id",
            "subtype_rep",
            "outbreak_id",
            "outbreak_rep",
            "parent_plasmid",
            "flags",
        ),
        "communities": (
            "community_id",
            "representative",
            "member_count",
            "n_subtypes",
            "n_outbreaks",
            "mean_sim",
            "flags",
            "members",
        ),
        "edges": (
            "source",
            "target",
            "matched_genes",
            "backbone_sim",
            "containment",
            "cargo_sim",
            "synteny_sim",
            "inversions",
            "nt_diffs",
            "ds",
            "ani",
            "flags",
        ),
    }

    __slots__ = ("_community_offset",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        table: Literal["assignments", "communities", "edges"] = "assignments",
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
    ) -> None:
        self._community_offset: int = 0
        super().__init__(
            handle,
            table=table,
            columns=columns,
            header=header,
            sep=sep,
            na_rep=na_rep,
            float_precision=float_precision,
        )

    def _extract_columns(self, batch: PlasmidClusters, names: tuple[str, ...]) -> Mapping[str, Any]:
        match self._table:
            case "communities":
                return self._extract_communities(batch, names)
            case "edges":
                return self._extract_edges(batch, names)
            case _:
                return self._extract_assignments(batch, names)

    @staticmethod
    def _lookup_names(names: Types.BytesArray, indices: Types.Int32Array | Types.UInt32Array) -> Any:
        if len(names) > 0:
            return names[indices]
        return [str(int(i)).encode("ascii") for i in indices]

    def _extract_assignments(self, batch: PlasmidClusters, names: tuple[str, ...]) -> dict[str, Any]:
        asg = batch.assignments
        m = len(asg)
        pl = asg.plasmids
        has_meta = len(pl) == m and m > 0
        want = set(names)
        sub_reps = batch.subtypes.representatives if "subtype_rep" in want else Types.EMPTY_I32
        out_reps = batch.outbreaks.representatives if "outbreak_rep" in want else Types.EMPTY_I32
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "plasmid":
                    out[name] = pl.names if has_meta else [str(i).encode("ascii") for i in range(m)]
                case "length_bp":
                    out[name] = pl.lengths_bp if has_meta else np.zeros(m, dtype=np.int64)
                case "gene_count":
                    out[name] = pl.gene_counts if has_meta else np.zeros(m, dtype=np.uint32)
                case "is_circular":
                    out[name] = pl.circular if has_meta else np.zeros(m, dtype=np.bool_)
                case "community_id":
                    out[name] = asg.community_ids
                case "community_rep":
                    rep_idx = batch.representatives[asg.community_ids] if m > 0 else Types.EMPTY_I32
                    out[name] = self._lookup_names(pl.names, rep_idx)
                case "subtype_id":
                    out[name] = asg.subtype_ids
                case "subtype_rep":
                    rep_idx = sub_reps[asg.subtype_ids] if m > 0 else Types.EMPTY_I32
                    out[name] = self._lookup_names(pl.names, rep_idx)
                case "outbreak_id":
                    out[name] = asg.outbreak_ids
                case "outbreak_rep":
                    rep_idx = out_reps[asg.outbreak_ids] if m > 0 else Types.EMPTY_I32
                    out[name] = self._lookup_names(pl.names, rep_idx)
                case "parent_plasmid":
                    p_idx = asg.parent_indices
                    if len(pl.names) > 0:
                        out[name] = [bytes(pl.names[int(i)]).rstrip(b"\x00") if int(i) >= 0 else None for i in p_idx]
                    else:
                        out[name] = [str(int(i)).encode("ascii") if int(i) >= 0 else None for i in p_idx]
                case "flags":
                    out[name] = self.format_flags(asg.flags, PlasmidClusterFlags)
        return out

    def _extract_communities(self, batch: PlasmidClusters, names: tuple[str, ...]) -> dict[str, Any]:
        k = len(batch)
        c_off = self._community_offset
        self._community_offset += k
        pl = batch.plasmids
        has_meta = len(pl.names) > 0
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "community_id":
                    out[name] = np.arange(c_off, c_off + k, dtype=np.int32)
                case "representative":
                    out[name] = self._lookup_names(pl.names, batch.representatives)
                case "member_count":
                    out[name] = batch.lengths
                case "n_subtypes":
                    out[name] = batch.n_subtypes
                case "n_outbreaks":
                    out[name] = batch.n_outbreaks
                case "mean_sim":
                    out[name] = batch.mean_sims
                case "flags":
                    out[name] = self.format_flags(batch.flags, CommunityFlags)
                case "members":
                    offs, lens, mem = batch.offsets, batch.lengths, batch.members
                    if has_meta:
                        names_b = [bytes(nm).rstrip(b"\x00") for nm in pl.names]
                        out[name] = [
                            b",".join(names_b[int(m_i)] for m_i in mem[int(off) : int(off) + int(ln)])
                            for off, ln in zip(offs, lens, strict=True)
                        ]
                    else:
                        out[name] = [
                            b",".join(str(int(m_i)).encode("ascii") for m_i in mem[int(off) : int(off) + int(ln)])
                            for off, ln in zip(offs, lens, strict=True)
                        ]
        return out

    def _extract_edges(self, batch: PlasmidClusters, names: tuple[str, ...]) -> dict[str, Any]:
        ed = batch.edges
        pl = batch.plasmids
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "source":
                    out[name] = self._lookup_names(pl.names, ed.sources)
                case "target":
                    out[name] = self._lookup_names(pl.names, ed.targets)
                case "matched_genes":
                    out[name] = ed.matched_genes
                case "backbone_sim":
                    out[name] = ed.backbone_sims
                case "containment":
                    out[name] = ed.containments
                case "cargo_sim":
                    out[name] = ed.cargo_sims
                case "synteny_sim":
                    out[name] = ed.synteny_sims
                case "inversions":
                    out[name] = ed.inversions
                case "nt_diffs":
                    out[name] = ed.nt_diffs
                case "ds":
                    out[name] = ed.ds
                case "ani":
                    out[name] = ed.anis
                case "flags":
                    out[name] = self.format_flags(ed.edge_flags, PlasmidComparisonFlags)
        return out


class SearchHitsTsvWriter(TabularWriter[SearchHit, SearchHits]):
    r"""TSV writer for [`SearchHits`][plong.search.SearchHits] query-vs-database results.

    Attributes:
        COLUMNS: Default schema covering query/target metadata, directional coverages,
            structural similarity, coding divergence, and pipe-joined `SearchHitFlags`.
    """

    COLUMNS: ClassVar[tuple[str, ...]] = (
        "query",
        "target",
        "query_length_bp",
        "target_length_bp",
        "query_genes",
        "target_genes",
        "query_circular",
        "target_circular",
        "matched_genes",
        "query_coverage",
        "target_coverage",
        "backbone_sim",
        "containment",
        "min_containment",
        "cargo_sim",
        "synteny_sim",
        "inversions",
        "indel_blocks",
        "aligned_codons",
        "nt_diffs",
        "indel_bp",
        "syn_diffs",
        "nonsyn_diffs",
        "dn",
        "ds",
        "ani",
        "flags",
    )

    def _extract_columns(self, batch: SearchHits, names: tuple[str, ...]) -> Mapping[str, Any]:
        n = len(batch)
        t_idx = batch.target_indices
        tg = batch.targets
        has_meta = len(tg) > 0
        dec, div = batch.decomps, batch.divergences
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "query":
                    out[name] = batch.query_names
                case "target":
                    out[name] = tg.names[t_idx] if has_meta else [str(int(i)).encode("ascii") for i in t_idx]
                case "query_length_bp":
                    out[name] = batch.query_lengths_bp
                case "target_length_bp":
                    out[name] = tg.lengths_bp[t_idx] if has_meta else np.zeros(n, dtype=np.int64)
                case "query_genes":
                    out[name] = batch.query_gene_counts
                case "target_genes":
                    out[name] = tg.gene_counts[t_idx] if has_meta else np.zeros(n, dtype=np.uint32)
                case "query_circular":
                    out[name] = batch.query_circular
                case "target_circular":
                    out[name] = tg.circular[t_idx] if has_meta else np.zeros(n, dtype=np.bool_)
                case "matched_genes":
                    out[name] = batch.matched_genes
                case "query_coverage":
                    out[name] = batch.query_coverages
                case "target_coverage":
                    out[name] = batch.target_coverages
                case "backbone_sim":
                    out[name] = dec.backbone_sims
                case "containment":
                    out[name] = dec.containments
                case "min_containment":
                    out[name] = dec.min_containments
                case "cargo_sim":
                    out[name] = dec.cargo_sims
                case "synteny_sim":
                    out[name] = dec.synteny_sims
                case "inversions":
                    out[name] = dec.inversions
                case "indel_blocks":
                    out[name] = dec.indel_blocks
                case "aligned_codons":
                    out[name] = div.aligned_codons
                case "nt_diffs":
                    out[name] = div.nt_diffs
                case "indel_bp":
                    out[name] = div.indel_bp
                case "syn_diffs":
                    out[name] = div.syn_diffs
                case "nonsyn_diffs":
                    out[name] = div.nonsyn_diffs
                case "dn":
                    out[name] = div.dn
                case "ds":
                    out[name] = div.ds
                case "ani":
                    out[name] = div.anis
                case "flags":
                    out[name] = self.format_flags(batch.flags, SearchHitFlags)
        return out


class AssembliesTsvWriter(_MultiTableTsvWriter[Assembly, Assemblies]):
    r"""TSV writer for assembly graph ([`Assemblies`][baclib.seq.assembly.Assemblies]) archives (`plasmids`, `unitigs`, and `links` tables)."""

    DEFAULT_TABLE: ClassVar[str] = "plasmids"
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "plasmids": (
            "plasmid",
            "sample",
            "n_unitigs",
            "n_links",
            "n_walks",
            "total_bp",
            "mean_depth",
            "gc",
            "is_circular",
        ),
        "unitigs": (
            "plasmid",
            "unitig",
            "length_bp",
            "depth",
            "kmer_count",
            "gc",
            "is_circular",
            "is_tip",
            "is_branch",
        ),
        "links": ("plasmid", "source_unitig", "source_strand", "target_unitig", "target_strand", "cigar"),
    }

    @staticmethod
    def _plasmid_names(batch: Assemblies) -> list[bytes]:
        n = len(batch)
        if len(batch.names) == n and n > 0:
            return [bytes(nm) if bytes(nm) else f"asm_{i}".encode("ascii") for i, nm in enumerate(batch.names.tolist())]
        return [f"asm_{i}".encode("ascii") for i in range(n)]

    def _extract_columns(self, batch: Assemblies, names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "unitigs":
            return self._extract_unitigs(batch, names)
        if self._table == "links":
            return self._extract_links(batch, names)
        return self._extract_plasmids(batch, names)

    @classmethod
    def _extract_plasmids(cls, batch: Assemblies, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        pl_names = cls._plasmid_names(batch)
        n0, n1 = (int(batch.node_offsets[0]), int(batch.node_offsets[-1])) if n > 0 else (0, 0)
        u_lens = batch.contig_lengths[n0:n1] if n1 > n0 else Types.EMPTY_I32
        u_depths = batch.depths[n0:n1] if n1 > n0 else Types.EMPTY_F32
        u_gc = batch.gc_contents() if n1 > n0 else Types.EMPTY_F32
        circ_u = batch.is_circular_nodes if n1 > n0 else Types.EMPTY_BOOL
        tip_u = (
            ContigNode.IS_TIP.extract_array(batch.active_node_types) != np.uint32(0) if n1 > n0 else Types.EMPTY_BOOL
        )
        sample_b = bytes(batch.color_sets.names[0]) if len(batch.color_sets.names) > 0 else b""
        n_links = (
            (batch.edge_indptr[batch.node_offsets[1:]] - batch.edge_indptr[batch.node_offsets[:-1]]).astype(np.int32)
            if n > 0
            else Types.EMPTY_I32
        )
        n_walks = (
            (batch.path_offsets[1:] - batch.path_offsets[:-1]).astype(np.int32)
            if (n > 0 and len(batch.path_offsets) == n + 1)
            else np.zeros(n, dtype=np.int32)
        )
        total_bp, mean_depth = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float32)
        gc_out, is_circ = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.bool_)
        for i in range(n):
            s, e = int(batch.node_offsets[i]) - n0, int(batch.node_offsets[i + 1]) - n0
            if e <= s:
                continue
            ls = u_lens[s:e].astype(np.float64)
            tot = float(np.sum(ls))
            total_bp[i] = int(tot)
            if tot > 0.0:
                mean_depth[i] = np.float32(np.sum(u_depths[s:e].astype(np.float64) * ls) / tot)
                gc_out[i] = np.float32(np.sum(u_gc[s:e].astype(np.float64) * ls) / tot)
            cnt = e - s
            is_circ[i] = bool(circ_u[s]) if cnt == 1 else (not bool(np.any(tip_u[s:e])) and int(n_links[i]) >= cnt)
        cols: dict[str, Any] = {
            "plasmid": pl_names,
            "sample": [sample_b] * n,
            "n_unitigs": batch.node_lengths,
            "n_links": n_links,
            "n_walks": n_walks,
            "total_bp": total_bp,
            "mean_depth": mean_depth,
            "gc": gc_out,
            "is_circular": is_circ,
        }
        return {name: cols[name] for name in names if name in cols}

    @classmethod
    def _extract_unitigs(cls, batch: Assemblies, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        n0, n1 = (int(batch.node_offsets[0]), int(batch.node_offsets[-1])) if n > 0 else (0, 0)
        pl_names = np.array(cls._plasmid_names(batch), dtype="S") if n > 0 else Types.EMPTY_BYTES
        nt = batch.active_node_types if n1 > n0 else Types.EMPTY_U32
        cols: dict[str, Any] = {
            "plasmid": np.repeat(pl_names, batch.node_lengths.astype(np.intp)) if n > 0 else Types.EMPTY_BYTES,
            "unitig": batch.active_contigs.ids if n1 > n0 else Types.EMPTY_BYTES,
            "length_bp": batch.contig_lengths[n0:n1] if n1 > n0 else Types.EMPTY_I32,
            "depth": batch.depths[n0:n1] if n1 > n0 else Types.EMPTY_F32,
            "kmer_count": batch.kmer_counts[n0:n1] if n1 > n0 else Types.EMPTY_U32,
            "gc": batch.gc_contents() if n1 > n0 else Types.EMPTY_F32,
            "is_circular": batch.is_circular_nodes if n1 > n0 else Types.EMPTY_BOOL,
            "is_tip": ContigNode.IS_TIP.extract_array(nt) != np.uint32(0),
            "is_branch": ContigNode.IS_BRANCH.extract_array(nt) != np.uint32(0),
        }
        return {name: cols[name] for name in names if name in cols}

    @classmethod
    def _extract_links(cls, batch: Assemblies, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        n0, n1 = (int(batch.node_offsets[0]), int(batch.node_offsets[-1])) if n > 0 else (0, 0)
        e0, e1 = (int(batch.edge_indptr[n0]), int(batch.edge_indptr[n1])) if n > 0 else (0, 0)
        total_v, n_e = n1 - n0, e1 - e0
        if n_e <= 0 or total_v <= 0:
            return {name: Types.EMPTY_BYTES for name in names}
        pl_names = np.array(cls._plasmid_names(batch), dtype="S")
        e_counts = (batch.edge_indptr[batch.node_offsets[1:]] - batch.edge_indptr[batch.node_offsets[:-1]]).astype(
            np.intp
        )
        ip = batch.edge_indptr[n0 : n1 + 1] - np.uint32(e0)
        src_l = np.repeat(np.arange(total_v, dtype=np.int32), np.diff(ip).astype(np.intp))
        tgt_l = (batch.edge_targets[e0:e1] - np.uint32(n0)).astype(np.int32, copy=False)
        u_ids, et = batch.active_contigs.ids, batch.edge_types[e0:e1]
        cols: dict[str, Any] = {
            "plasmid": np.repeat(pl_names, e_counts),
            "source_unitig": u_ids[src_l],
            "source_strand": np.where(ContigEdge.SRC_REV.extract_array(et) != np.uint64(0), b"-", b"+"),
            "target_unitig": u_ids[tgt_l],
            "target_strand": np.where(ContigEdge.TGT_REV.extract_array(et) != np.uint64(0), b"-", b"+"),
            "cigar": batch.edge_cigars[e0:e1].to_bytes_list(),
        }
        return {name: cols[name] for name in names if name in cols}


@final
class PlongTsv:
    r"""Auto-dispatching TSV exporter for any plong `.bacz` archive or in-memory `Batch`."""

    _SHARED_TABLES: ClassVar[tuple[tuple[type[Any], frozenset[str]], ...]] = (
        (PanPlasmids, frozenset({"proteins"})),
        (PanPriors, frozenset({"transitions"})),
        (PlasmidClusters, frozenset({"assignments", "edges"})),
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Prevent instantiation of static exporter namespace."""
        raise TypeError("PlongTsv is a static namespace and cannot be instantiated.")

    @staticmethod
    def parse_columns(columns: Sequence[str] | None) -> tuple[str, ...] | None:
        r"""Split repeatable or comma-separated column names into a validated tuple."""
        if columns is None:
            return None
        parsed: list[str] = []
        for entry in columns:
            for part in entry.split(","):
                name = part.strip()
                if not name:
                    raise ValueError(f"Empty column name in column list: {columns!r}.")
                parsed.append(name)
        if not parsed:
            raise ValueError("At least one column name is required when columns is specified.")
        return tuple(parsed)

    @staticmethod
    def writer_for(batch_cls: type[Any]) -> tuple[type[TabularWriter[Any, Any]], tuple[str, ...], str]:
        r"""Resolve `(writer_cls, valid_tables, default_table)` for a plong or baclib `Batch` subclass."""
        if issubclass(batch_cls, Assemblies):
            return AssembliesTsvWriter, ("plasmids", "unitigs", "links"), "plasmids"
        if issubclass(batch_cls, PanPriors):
            return PanPriorsTsvWriter, ("families", "transitions"), "families"
        if issubclass(batch_cls, PanPlasmids):
            return PanPlasmidsTsvWriter, ("plasmids", "proteins"), "plasmids"
        if issubclass(batch_cls, Genomes):
            return PlasmidsTsvWriter, ("plasmids", "orfs"), "plasmids"
        if issubclass(batch_cls, PlasmidComparisons):
            return ComparisonsTsvWriter, ("comparisons",), "comparisons"
        if issubclass(batch_cls, PlasmidClusters):
            return ClustersTsvWriter, ("assignments", "communities", "edges"), "assignments"
        if issubclass(batch_cls, SearchHits):
            return SearchHitsTsvWriter, ("hits",), "hits"
        if issubclass(batch_cls, Batch):
            return TabularWriter, ("default",), "default"
        raise TypeError(f"Unsupported archive batch type for TSV export: {batch_cls.__name__}.")

    @classmethod
    def _is_shared_table(cls, batch_cls: type[Any], table: str) -> bool:
        return any(issubclass(batch_cls, owner) and table in tables for owner, tables in cls._SHARED_TABLES)

    @classmethod
    def _resolve_columns_for_summary(
        cls,
        writer_cls: type[TabularWriter[Any, Any]],
        table: str,
        parsed_cols: tuple[str, ...] | None,
        sample_batch: Batch[Any] | None = None,
    ) -> list[str]:
        if parsed_cols is not None:
            return list(parsed_cols)
        tables = getattr(writer_cls, "TABLES", None)
        if isinstance(tables, Mapping) and table in tables:
            return list(tables[table])
        if writer_cls.COLUMNS:
            return list(writer_cls.COLUMNS)
        if sample_batch is not None:
            return list(TabularWriter._discover_batch_columns(sample_batch))
        return []

    @classmethod
    def _export_batch(
        cls,
        batch: Batch[Any],
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        input_label: str,
        table: str | None,
        parsed_cols: tuple[str, ...] | None,
        header: bool,
        sep: bytes | str,
        na_rep: bytes | str,
        float_precision: int,
        compression: str | None,
        t0: float,
        wait0: float = 0.0,
    ) -> dict[str, Any]:
        batch_cls = type(batch)
        writer_cls, valid_tables, default_table = cls.writer_for(batch_cls)
        eff_table = default_table if table is None else table
        if eff_table not in valid_tables:
            valid = ", ".join(valid_tables)
            raise ValueError(f"Unsupported table {eff_table!r} for {batch_cls.__name__}; choose from {valid}.")
        writer_kwargs: dict[str, Any] = {
            "columns": parsed_cols,
            "header": header,
            "sep": sep,
            "na_rep": na_rep,
            "float_precision": float_precision,
        }
        if len(valid_tables) > 1:
            writer_kwargs["table"] = eff_table
        if isinstance(dest, (str, Path)) and str(dest) != "-":
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
        with writer_cls.from_file(dest, compression=compression, **writer_kwargs) as writer:
            n_bytes = writer.write(batch)
            resolved_cols = list(writer.columns or ())
        return {
            "input": input_label,
            "batch_type": batch_cls.__name__,
            "table": eff_table,
            "output": str(dest) if isinstance(dest, (str, Path)) else "<stream>",
            "columns": resolved_cols,
            "bytes_written": int(n_bytes),
            "elapsed_s": Archive.active_elapsed_s(t0, wait0=wait0),
        }

    @classmethod
    def export(
        cls,
        source: str | Path | Buffer | IO[bytes] | BufferedIOBase | RawIOBase | Batch[Any],
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase = "-",
        *,
        table: str | None = None,
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
        compression: str | None = None,
    ) -> dict[str, Any]:
        r"""Export a `.bacz` archive (`Path`, stdin, stream, or buffer) or `Batch` to TSV or stdout (`-`).

        Streams Row Groups out of core for row-aligned tables (`plasmids`, `unitigs`, `links`, `orfs`,
        `comparisons`, `communities`, `hits`), while loading shared-catalog tables (`proteins`,
        `assignments`, `edges`) once so multi-Row-Group stores never duplicate shared rows.
        """
        t0, wait0 = time.perf_counter(), Archive.stdin_wait_s()
        parsed_cols = cls.parse_columns(columns)
        eff_dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase = "-" if Archive.is_stdout(dest) else dest

        if isinstance(source, Batch):
            return cls._export_batch(
                source,
                eff_dest,
                input_label=type(source).__name__,
                table=table,
                parsed_cols=parsed_cols,
                header=header,
                sep=sep,
                na_rep=na_rep,
                float_precision=float_precision,
                compression=compression,
                t0=t0,
                wait0=wait0,
            )

        if Archive.is_stdin(source):
            input_label = "stdin"
        elif isinstance(source, (bytes, bytearray, memoryview)):
            input_label = "<buffer>"
        elif isinstance(source, (str, Path)):
            input_label = str(Path(source))
        else:
            input_label = "<stream>"

        with Archive.open_bacz_reader(source) as rdr:
            batch_cls = rdr.batch_type
            writer_cls, valid_tables, default_table = cls.writer_for(batch_cls)
            eff_table = default_table if table is None else table
            if eff_table not in valid_tables:
                valid = ", ".join(valid_tables)
                raise ValueError(f"Unsupported table {eff_table!r} for {batch_cls.__name__}; choose from {valid}.")

            if cls._is_shared_table(batch_cls, eff_table):
                return cls._export_batch(
                    rdr.load(),
                    eff_dest,
                    input_label=input_label,
                    table=eff_table,
                    parsed_cols=parsed_cols,
                    header=header,
                    sep=sep,
                    na_rep=na_rep,
                    float_precision=float_precision,
                    compression=compression,
                    t0=t0,
                    wait0=wait0,
                )

            writer_kwargs: dict[str, Any] = {
                "columns": parsed_cols,
                "header": header,
                "sep": sep,
                "na_rep": na_rep,
                "float_precision": float_precision,
            }
            if len(valid_tables) > 1:
                writer_kwargs["table"] = eff_table
            if isinstance(eff_dest, (str, Path)) and str(eff_dest) != "-":
                Path(eff_dest).parent.mkdir(parents=True, exist_ok=True)

            n_bytes = 0
            wrote_any = False
            in_pipe = Archive.is_stdin(source) or not isinstance(
                source, (str, Path, bytes, bytearray, memoryview, Batch)
            )
            with (
                writer_cls.from_file(eff_dest, compression=compression, **writer_kwargs) as writer,
                StepEvent.progress("export", unit="rows", streaming_stdin=in_pipe) as bar,
            ):
                for chunk in rdr.iter_batches(batch_size=None):
                    wrote_any = True
                    n_bytes += writer.write(chunk)
                    if bar.enabled:
                        bar.update(advance=len(chunk))
                if not wrote_any:
                    n_bytes += writer.write(rdr.load(limit=0))
                resolved_cols = list(
                    writer.columns or cls._resolve_columns_for_summary(writer_cls, eff_table, parsed_cols)
                )

        return {
            "input": input_label,
            "batch_type": batch_cls.__name__,
            "table": eff_table,
            "output": str(eff_dest) if isinstance(eff_dest, (str, Path)) else "<stream>",
            "columns": resolved_cols,
            "bytes_written": int(n_bytes),
            "elapsed_s": Archive.active_elapsed_s(t0, wait0=wait0),
        }
