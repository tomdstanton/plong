r"""Tab-separated (`TSV`) writers and auto-dispatch exporter for `plong` `.bacz` archives.

Each `plong` result container has a matching `baclib.io.tsv.TsvWriter` subclass backed by
`baclib`'s parallel Rust tabular formatter:

- [`PlasmidsTsvWriter`][plong.tsv.PlasmidsTsvWriter]: Stage-1 `Genomes` (`plasmids` or `orfs` table).
- [`PanPlasmidsTsvWriter`][plong.tsv.PanPlasmidsTsvWriter]: Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids]
  (`plasmids` or `proteins` table).
- [`ComparisonsTsvWriter`][plong.tsv.ComparisonsTsvWriter]: Stage-3
  [`PlasmidComparisons`][plong.compare.PlasmidComparisons] pairwise metrics.
- [`ClustersTsvWriter`][plong.tsv.ClustersTsvWriter]: Stage-4
  [`PlasmidClusters`][plong.cluster.PlasmidClusters] (`assignments`, `communities`, or `edges` table).
- [`SearchHitsTsvWriter`][plong.tsv.SearchHitsTsvWriter]: [`SearchHits`][plong.search.SearchHits]
  query-vs-database hits.
- [`PlongTsv`][plong.tsv.PlongTsv]: auto-detects the archive type, streams Row Groups out of core
  for row-aligned tables, loads shared-catalog tables (`proteins`, `assignments`, `edges`) once so
  multi-Row-Group archives never repeat rows, and transparently writes plain, `.gz`, `.bz2`, `.xz`,
  `.zst`, or `stdout` (`"-"`).

All writers format booleans as lowercase `true`/`false`, missing or `NaN` values as `NA`
(configurable via `na_rep`), floats with fixed decimal precision (`float_precision`), and `IntFlag`
bitmasks as pipe-separated flag names (`NONE` when zero).

Examples:
    Serialize Stage-1 plasmids directly to TSV bytes and select a reordered column subset:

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
from typing import IO, Any, ClassVar, Literal, Never, cast, final

import numpy as np
from baclib.io.base import PeekableReader
from baclib.io.tsv import TsvWriter
from baclib.seq.genome import GeneNode, Genome, Genomes
from baclib.struct import Batch
from baclib.types import Types

from plong.cluster import CommunityFlags, PlasmidCluster, PlasmidClusterFlags, PlasmidClusters
from plong.compact import PanPlasmid, PanPlasmids
from plong.compare import PlasmidComparison, PlasmidComparisonFlags, PlasmidComparisons
from plong.io import Archive
from plong.search import SearchHit, SearchHitFlags, SearchHits


class PlasmidsTsvWriter(TsvWriter[Genome, Genomes]):
    r"""TSV writer for Stage-1 `Genomes` (`Plasmids`) archives supporting `plasmids` and `orfs` tables.

    Attributes:
        TABLES: Mapping from supported table names (`"plasmids"`, `"orfs"`) to default column tuples.

    Args:
        handle: Open writable binary stream receiving serialized TSV bytes.
        table: Table view (`"plasmids"` for one row per plasmid or `"orfs"` for one row per ORF).
        columns: Optional ordered subset of column names to emit.
        header: Whether to write the column header line once before data rows.
        sep: Column delimiter bytes or UTF-8 string (defaults to `b"\t"`).
        na_rep: Placeholder token for missing or non-finite values (defaults to `b"NA"`).
        float_precision: Number of decimal places for floating-point values (`0..15`).

    Raises:
        ValueError: If `table` is not `"plasmids"` or `"orfs"`, or if `columns` names an unknown column.
    """

    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "plasmids": ("plasmid", "length_bp", "gene_count", "is_circular"),
        "orfs": ("plasmid", "orf_id", "contig_index", "start", "end", "strand", "length_bp", "is_partial"),
    }

    __slots__ = ("_table",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        table: Literal["plasmids", "orfs"] = "plasmids",
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
    ) -> None:
        if table not in self.TABLES:
            valid = ", ".join(self.TABLES)
            raise ValueError(f"Unsupported table {table!r} for {type(self).__name__}; choose from {valid}.")
        self._table: str = table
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
        r"""Active table view (`"plasmids"` or `"orfs"`)."""
        return self._table

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        return self.TABLES[self._table]

    def _extract_columns(self, batch: Genomes[Any], names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "orfs":
            return self._extract_orfs(batch, names)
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
    def _extract_orfs(batch: Genomes[Any], names: tuple[str, ...]) -> dict[str, Any]:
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
            return {name: empty_map[name] for name in names}

        want = set(names)
        ivs = batch.active_intervals if want & {"start", "end", "strand", "length_bp"} else None
        has_ivs = ivs is not None and len(ivs) == total_v
        out: dict[str, Any] = {}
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
        return out


class PanPlasmidsTsvWriter(TsvWriter[PanPlasmid, PanPlasmids]):
    r"""TSV writer for Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] archives (`plasmids` and `proteins` tables).

    Attributes:
        TABLES: Mapping from supported table names (`"plasmids"`, `"proteins"`) to default column tuples.

    Args:
        handle: Open writable binary stream receiving serialized TSV bytes.
        table: Table view (`"plasmids"` for per-plasmid summaries or `"proteins"` for the unique protein catalog).
        columns: Optional ordered subset of column names to emit.
        header: Whether to write the column header line once before data rows.
        sep: Column delimiter bytes or UTF-8 string (defaults to `b"\t"`).
        na_rep: Placeholder token for missing or non-finite values (defaults to `b"NA"`).
        float_precision: Number of decimal places for floating-point values (`0..15`).

    Raises:
        ValueError: If `table` is not `"plasmids"` or `"proteins"`, or if `columns` names an unknown column.
    """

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

    __slots__ = ("_table",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        table: Literal["plasmids", "proteins"] = "plasmids",
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
    ) -> None:
        if table not in self.TABLES:
            valid = ", ".join(self.TABLES)
            raise ValueError(f"Unsupported table {table!r} for {type(self).__name__}; choose from {valid}.")
        self._table: str = table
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
        r"""Active table view (`"plasmids"` or `"proteins"`)."""
        return self._table

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        return self.TABLES[self._table]

    def _extract_columns(self, batch: PanPlasmids[Any], names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "proteins":
            return self._extract_proteins(batch, names)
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
    def _extract_proteins(batch: PanPlasmids[Any], names: tuple[str, ...]) -> dict[str, Any]:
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
                        off_diag = r_u != h.indices
                        counts = np.bincount(r_u[off_diag], minlength=u)[:u].astype(np.uint32)
                        out[name] = counts
                    else:
                        out[name] = np.zeros(u, dtype=np.uint32)
        return out


class ComparisonsTsvWriter(TsvWriter[PlasmidComparison, PlasmidComparisons]):
    r"""TSV writer for Stage-3 [`PlasmidComparisons`][plong.compare.PlasmidComparisons] pairwise metrics.

    Attributes:
        COLUMNS: Default 23-column schema covering query/target metadata, structural similarity,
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


class ClustersTsvWriter(TsvWriter[PlasmidCluster, PlasmidClusters]):
    r"""TSV writer for Stage-4 [`PlasmidClusters`][plong.cluster.PlasmidClusters] (`assignments`, `communities`, `edges`).

    Attributes:
        TABLES: Mapping from `"assignments"`, `"communities"`, and `"edges"` to their default column tuples.

    Args:
        handle: Open writable binary stream receiving serialized TSV bytes.
        table: Table view (`"assignments"`, `"communities"`, or `"edges"`).
        columns: Optional ordered subset of column names to emit.
        header: Whether to write the column header line once before data rows.
        sep: Column delimiter bytes or UTF-8 string (defaults to `b"\t"`).
        na_rep: Placeholder token for missing or non-finite values (defaults to `b"NA"`).
        float_precision: Number of decimal places for floating-point values (`0..15`).

    Raises:
        ValueError: If `table` is unsupported or `columns` names an unknown column.
    """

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

    __slots__ = ("_table", "_community_offset")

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
        if table not in self.TABLES:
            valid = ", ".join(self.TABLES)
            raise ValueError(f"Unsupported table {table!r} for {type(self).__name__}; choose from {valid}.")
        self._table: str = table
        self._community_offset: int = 0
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
        r"""Active table view (`"assignments"`, `"communities"`, or `"edges"`)."""
        return self._table

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        return self.TABLES[self._table]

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


class SearchHitsTsvWriter(TsvWriter[SearchHit, SearchHits]):
    r"""TSV writer for [`SearchHits`][plong.search.SearchHits] query-vs-database results.

    Attributes:
        COLUMNS: Default 27-column schema covering query/target metadata, directional coverages,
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


@final
class PlongTsv:
    r"""Auto-dispatching TSV exporter for any `plong` `.bacz` archive or in-memory `Batch`."""

    _SHARED_TABLES: ClassVar[tuple[tuple[type[Any], frozenset[str]], ...]] = (
        (PanPlasmids, frozenset({"proteins"})),
        (PlasmidClusters, frozenset({"assignments", "edges"})),
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Prevent instantiation of static exporter namespace."""
        raise TypeError("PlongTsv is a static namespace and cannot be instantiated.")

    @staticmethod
    def parse_columns(columns: Sequence[str] | None) -> tuple[str, ...] | None:
        r"""Split repeatable or comma-separated column names into a validated tuple.

        Args:
            columns: Optional sequence of column names or comma-delimited column lists.

        Returns:
            Ordered tuple of trimmed column names, or `None` when `columns` is `None`.

        Raises:
            ValueError: If an empty column name is encountered.
        """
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
    def writer_for(batch_cls: type[Any]) -> tuple[type[TsvWriter[Any, Any]], tuple[str, ...], str]:
        r"""Resolve `(writer_cls, valid_tables, default_table)` for a `plong` or `baclib` `Batch` subclass.

        Args:
            batch_cls: Concrete `Batch` class stored in a `.bacz` archive or passed in memory.

        Returns:
            Tuple `(writer_cls, valid_tables, default_table)`.

        Raises:
            TypeError: If `batch_cls` is not a `Batch` subclass.
        """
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
            return TsvWriter, ("default",), "default"
        raise TypeError(f"Unsupported archive batch type for TSV export: {batch_cls.__name__}.")

    @classmethod
    def _is_shared_table(cls, batch_cls: type[Any], table: str) -> bool:
        return any(issubclass(batch_cls, owner) and table in tables for owner, tables in cls._SHARED_TABLES)

    @classmethod
    def _resolve_columns_for_summary(
        cls,
        writer_cls: type[TsvWriter[Any, Any]],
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
            return list(TsvWriter._discover_batch_columns(sample_batch))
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
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }

    @classmethod
    def export(
        cls,
        source: str | Path | Buffer | Batch[Any],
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
        r"""Export a `.bacz` archive (`Path`, `stdin`, or buffer) or `Batch` to TSV or `stdout` (`"-"`).

        Row-aligned tables stream Row Groups out-of-core through `BaseWriter.from_store`, while shared-catalog
        tables (`proteins`, `assignments`, `edges`) load the archive once so multi-Row-Group stores never repeat
        shared rows.

        Args:
            source: Path to a `.bacz` archive, `"-"` for `stdin`, a `.bacz` byte buffer, or a loaded `Batch`.
            dest: Destination file path, `"-"` for `stdout`, or open writable binary stream. Compression is
                inferred automatically from `.gz`, `.bz2`, `.xz`, or `.zst` suffixes unless `compression` is set.
            table: Optional table view name for multi-table archives (`plasmids`, `orfs`, `proteins`,
                `assignments`, `communities`, `edges`).
            columns: Optional subset or reordering of column names (repeatable or comma-separated).
            header: Whether to emit the column header line.
            sep: Column delimiter bytes or UTF-8 string (defaults to `b"\t"`).
            na_rep: Placeholder token for missing or non-finite values (defaults to `b"NA"`).
            float_precision: Number of decimal places for floating-point values (`0..15`).
            compression: Optional explicit compression codec (`"gz"`, `"bz2"`, `"xz"`, `"zst"`).

        Returns:
            Summary dictionary with `input`, `batch_type`, `table`, `output`, `columns`, `bytes_written`, and
            `elapsed_s`.
        """
        t0 = time.perf_counter()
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
            )

        raw_source: str | Path | Buffer
        raw_comp: bool | None = None
        if Archive.is_stdin(source):
            sniffed = Archive.sniff_stdin()
            if isinstance(sniffed, PeekableReader):
                sniffed.close()
                raise ValueError("Expected a binary .bacz archive on stdin, got non-BACZ content.")
            raw_source, raw_comp = sniffed
            input_label = "stdin"
        elif isinstance(source, (bytes, bytearray, memoryview)):
            raw_source = source
            input_label = "<buffer>"
        else:
            in_path = Path(cast(str | Path, source))
            if not in_path.is_file():
                raise FileNotFoundError(f"Database archive does not exist: {in_path}")
            raw_source = in_path
            input_label = str(in_path)

        try:
            store = Archive.open_store(raw_source, compressed=raw_comp)
        except TypeError:
            loaded = Archive.load(raw_source, compressed=raw_comp)
            if not isinstance(loaded, Batch):
                raise TypeError(f"Unsupported archive object for TSV export: {type(loaded).__name__}.") from None
            return cls._export_batch(
                loaded,
                eff_dest,
                input_label=input_label,
                table=table,
                parsed_cols=parsed_cols,
                header=header,
                sep=sep,
                na_rep=na_rep,
                float_precision=float_precision,
                compression=compression,
                t0=t0,
            )

        with store:
            batch_cls = store.batch_type
            writer_cls, valid_tables, default_table = cls.writer_for(batch_cls)
            eff_table = default_table if table is None else table
            if eff_table not in valid_tables:
                valid = ", ".join(valid_tables)
                raise ValueError(f"Unsupported table {eff_table!r} for {batch_cls.__name__}; choose from {valid}.")

            if cls._is_shared_table(batch_cls, eff_table):
                return cls._export_batch(
                    store.to_batch(),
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

            n_bytes = writer_cls.from_store(store, eff_dest, compression=compression, **writer_kwargs)
            sample: Batch[Any] | None = None
            if writer_cls is TsvWriter and parsed_cols is None:
                sample = store.read_range(0, 1) if store.n_rows > 0 else store.to_batch()
            resolved_cols = cls._resolve_columns_for_summary(writer_cls, eff_table, parsed_cols, sample)

        return {
            "input": input_label,
            "batch_type": batch_cls.__name__,
            "table": eff_table,
            "output": str(eff_dest) if isinstance(eff_dest, (str, Path)) else "<stream>",
            "columns": resolved_cols,
            "bytes_written": int(n_bytes),
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
