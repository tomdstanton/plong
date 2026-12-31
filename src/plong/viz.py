r"""Optional interactive visualization and [Apache Arrow](https://arrow.apache.org/) / [Parquet](https://parquet.apache.org/) export (`plong[viz]`).

[`Visualizer`][plong.viz.Visualizer] inspects any plong `.bacz` archive, [GFA](https://gfa-spec.github.io/GFA-spec/)
graph, or in-memory container ([`Assemblies`][baclib.seq.assembly.Assemblies],
[`Genomes`][baclib.seq.genome.Genomes], [`PanPlasmids`][plong.compact.PanPlasmids],
[`PlasmidComparisons`][plong.compare.PlasmidComparisons],
[`PlasmidClusters`][plong.cluster.PlasmidClusters], [`SearchHits`][plong.search.SearchHits], or
[`QuotientGraphs`][baclib.graph.models.QuotientGraphs]), converts it into Arrow tables via
[`GraphTables`][plong.tables.GraphTables], and exports Parquet files, notebook
[Cosmograph](https://cosmograph.app/) widgets, or standalone [WebGL](https://en.wikipedia.org/wiki/WebGL) HTML viewers.

Examples:
    Convert an extracted `Genomes` batch to Arrow node and edge tables:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.extract import Extractor
    from plong.viz import Visualizer

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    orf = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    genomes = Extractor(gene_finder=GeneFinder(meta=True))(
        Seqs.from_parts([b"p_01 [topology=circular]"], [sp + sd + orf + sp])
    )
    points, links = Visualizer(mode="plasmids").to_arrow(genomes)
    assert points.num_rows == 1 and links.num_rows >= 0
    ```
"""

from collections.abc import Callable
from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from baclib.client.seqhub import ProteinAnnotations
from baclib.graph.models import QuotientGraph, QuotientGraphs
from baclib.io.auto import BioIO
from baclib.io.base import BioFormat
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types
from cosmograph import cosmo

from plong._ann import _Annotations
from plong._viz_html import _VizHtml
from plong.cluster import PlasmidClusters
from plong.compact import PanPlasmids
from plong.compare import PlasmidComparisons
from plong.extract import Extractor
from plong.io import Archive
from plong.search import SearchHits
from plong.tables import GraphTables, PanLinks, PanPoints, PlasmidLinks, PlasmidPoints, TableLinkInfo

type VizTarget = (
    str
    | Path
    | Assemblies
    | PanPlasmids
    | Genomes
    | PlasmidComparisons
    | PlasmidClusters
    | SearchHits
    | QuotientGraphs
    | QuotientGraph
    | VizInspection
)


class VizViewSpec(Struct):
    r"""Resolved Apache Arrow graph view ready for Parquet export, Cosmograph widgets, or HTML bundling."""

    key: str
    label: str
    points: pa.Table
    links: pa.Table
    point_color_by: str
    point_size_by: str
    point_label_by: str
    link_color_by: str
    link_width_by: str
    aa_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    dna_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)


class VizInspection(Struct):
    r"""Resolved visualization bundle returned by [`Visualizer.inspect`][plong.viz.Visualizer.inspect]."""

    kind: str
    badge: str
    batch_type: str
    title: str
    summary_metrics: dict[str, int | float | str]
    default_view: str
    views: dict[str, VizViewSpec]
    notes: tuple[str, ...] = ()
    aa_seqs: Seqs[Any] = field(default_factory=Seqs.empty)
    dna_seqs: Seqs[Any] = field(default_factory=Seqs.empty)
    aa_annotations: ProteinAnnotations = field(default_factory=ProteinAnnotations.empty)


class Visualizer(Struct):
    r"""Auto-detecting Arrow, Parquet, [Cosmograph](https://cosmograph.app/) widget, and WebGL HTML viewer for plong.

    Automatically detects assembly graphs ([`Assemblies`][baclib.seq.assembly.Assemblies]),
    gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes]), pan-plasmid databases
    ([`PanPlasmids`][plong.compact.PanPlasmids]), pairwise comparisons
    ([`PlasmidComparisons`][plong.compare.PlasmidComparisons]), plasmid clusters
    ([`PlasmidClusters`][plong.cluster.PlasmidClusters]), search hits
    ([`SearchHits`][plong.search.SearchHits]), and quotient graphs
    ([`QuotientGraphs`][baclib.graph.models.QuotientGraphs]) from `.bacz` / `.gfa` paths or objects.

    Attributes:
        mode: Graph view mode (`"auto"` chooses all switchable views appropriate for the detected archive).
        min_similarity: Optional similarity cutoff overriding each view's default threshold.
        include_homology: Whether to emit homology edges alongside synteny edges on gene views.
        max_ring_orfs: Maximum total ORFs before `mode="auto"` omits uncollapsed plasmid rings.
        point_color_by: Optional override for node color column (`None` selects the view default).
        point_size_by: Optional override for node size column (`None` selects the view default).
        point_label_by: Node column mapped to hover labels.
        link_color_by: Edge column mapped to link color.
        link_width_by: Edge column mapped to link width.
    """

    _NO_SEQ_ID: ClassVar[int] = 0xFFFFFFFF

    mode: Literal[
        "auto",
        "assembly",
        "pan",
        "collapsed",
        "constellation",
        "plasmids",
        "backbone",
        "cargo",
        "outbreak",
        "communities",
        "subtypes",
        "outbreaks",
        "hits",
    ] = "auto"
    min_similarity: float | None = None
    include_homology: bool = True
    max_ring_orfs: int = 50_000
    point_color_by: str | None = None
    point_size_by: str | None = None
    point_label_by: str = "labels"
    link_color_by: str = "kinds"
    link_width_by: str = "weights"

    @staticmethod
    def _batches_to_arrow(
        points: PanPoints | PlasmidPoints,
        links: PanLinks | PlasmidLinks,
    ) -> tuple[pa.Table, pa.Table]:
        p_tbl, l_tbl = pa.table(points), pa.table(links)
        if (p_label_idx := p_tbl.schema.get_field_index("labels")) >= 0:
            p_tbl = p_tbl.set_column(p_label_idx, "labels", pa.array(points.labels.astype(str), type=pa.string()))
        l_tbl = l_tbl.append_column(
            "kinds",
            pa.DictionaryArray.from_arrays(
                pa.array(TableLinkInfo.kind_codes(links.infos)),
                pa.array(TableLinkInfo.KIND_NAMES, type=pa.string()),
            ).dictionary_decode(),
        )
        return p_tbl, l_tbl

    @classmethod
    def load_target(
        cls,
        target: VizTarget,
    ) -> tuple[
        Assemblies
        | PanPlasmids
        | Genomes
        | PlasmidComparisons
        | PlasmidClusters
        | SearchHits
        | QuotientGraphs
        | QuotientGraph,
        str,
    ]:
        r"""Resolve a `.bacz`/`.gfa` path or in-memory object into `(container, title)`."""
        if isinstance(target, (str, Path)):
            is_in = Archive.is_stdin(target)
            p = Path(target)
            if not is_in and Archive.is_gfa_path(p):
                obj: Any = BioIO.read(p, Assemblies, fmt=BioFormat.GFA)
            else:
                obj = Archive.load(target)
            title = "stdin" if is_in else p.name
        else:
            obj = target
            title = type(target).__name__

        if not isinstance(
            obj,
            (
                Assemblies,
                PanPlasmids,
                Genomes,
                PlasmidComparisons,
                PlasmidClusters,
                SearchHits,
                QuotientGraphs,
                QuotientGraph,
            ),
        ):
            raise TypeError(
                f"Unsupported object type for visualization: {type(obj).__name__}; "
                "expected Assemblies, Genomes, PanPlasmids, PlasmidComparisons, PlasmidClusters, SearchHits, QuotientGraphs, or QuotientGraph."
            )
        return obj, title

    @classmethod
    def _enrich_points_with_annotations(
        cls,
        p_tbl: pa.Table,
        aa_ids: Types.UInt32Array,
        aa_annotations: ProteinAnnotations | None,
    ) -> pa.Table:
        n = p_tbl.num_rows
        if (
            aa_annotations is None
            or n == 0
            or len(aa_ids) != n
            or len(aa_annotations) == 0
            or _Annotations.num_annotated(aa_annotations) == 0
        ):
            return p_tbl
        n_a = len(aa_annotations)
        valid = aa_ids < np.uint32(n_a)
        idx_safe = np.where(valid, aa_ids, np.uint32(0)).astype(np.int32)
        accs = np.where(valid, aa_annotations.accessions[idx_safe], np.bytes_(b""))
        descs = np.where(valid, aa_annotations.descriptions[idx_safe], np.bytes_(b""))
        raw_sc = np.where(valid, aa_annotations.scores[idx_safe], np.float32(np.nan))
        raw_fi = np.where(valid, aa_annotations.fidents[idx_safe], np.float32(np.nan))
        sc_clean = np.where(np.isfinite(raw_sc), raw_sc, np.float32(0.0)).astype(np.float32)
        fi_clean = np.where(np.isfinite(raw_fi), raw_fi, np.float32(0.0)).astype(np.float32)

        acc_strs = [bytes(x).decode("utf-8", errors="replace") for x in accs.tolist()]
        desc_strs = [bytes(x).decode("utf-8", errors="replace") for x in descs.tolist()]
        if (lbl_idx := p_tbl.schema.get_field_index("labels")) >= 0:
            base_lbls = p_tbl["labels"].to_pylist()
            new_lbls: list[str] = []
            for base_l, acc_s, desc_s in zip(base_lbls, acc_strs, desc_strs, strict=True):
                if desc_s or acc_s:
                    short_d = (desc_s[:59] + "…") if len(desc_s) > 60 else desc_s
                    if short_d and acc_s:
                        new_lbls.append(f"{base_l} · {short_d} [{acc_s}]")
                    elif short_d:
                        new_lbls.append(f"{base_l} · {short_d}")
                    else:
                        new_lbls.append(f"{base_l} · [{acc_s}]")
                else:
                    new_lbls.append(base_l)
            p_tbl = p_tbl.set_column(lbl_idx, "labels", pa.array(new_lbls, type=pa.string()))
        return (
            p_tbl.append_column("accessions", pa.array(acc_strs, type=pa.string()))
            .append_column("descriptions", pa.array(desc_strs, type=pa.string()))
            .append_column("annotation_scores", pa.array(sc_clean, type=pa.float32()))
            .append_column("fidents", pa.array(fi_clean, type=pa.float32()))
        )

    def _make_view_spec(
        self,
        key: str,
        label: str,
        points: PanPoints | PlasmidPoints,
        links: PanLinks | PlasmidLinks,
        *,
        default_color_by: str,
        default_size_by: str,
        aa_ids: Types.UInt32Array = Types.EMPTY_U32,
        dna_ids: Types.UInt32Array = Types.EMPTY_U32,
        aa_annotations: ProteinAnnotations | None = None,
    ) -> VizViewSpec:
        p_tbl, l_tbl = self._batches_to_arrow(points, links)
        p_tbl = self._enrich_points_with_annotations(p_tbl, aa_ids, aa_annotations)
        return VizViewSpec(
            key=key,
            label=label,
            points=p_tbl,
            links=l_tbl,
            point_color_by=self.point_color_by or default_color_by,
            point_size_by=self.point_size_by or default_size_by,
            point_label_by=self.point_label_by,
            link_color_by=self.link_color_by,
            link_width_by=self.link_width_by,
            aa_ids=aa_ids,
            dna_ids=dna_ids,
        )

    def inspect(self, target: VizTarget, *, title: str | None = None) -> VizInspection:
        r"""Detect the archive kind of `target` and build all applicable Arrow graph views.

        Args:
            target: Path to any plong `.bacz` / `.gfa` archive or supported in-memory container.
            title: Optional display title override (uses filename or container class name when `None`).

        Returns:
            [`VizInspection`][plong.viz.VizInspection] containing detected container metadata and view tables.

        Raises:
            TypeError: If `target` is not a supported archive or batch type.
            ValueError: If `self.mode` is incompatible with the detected archive kind.
        """
        if isinstance(target, VizInspection):
            return target
        obj, resolved_title = self.load_target(target)
        disp_title = resolved_title if title is None else title
        notes: list[str] = []

        if isinstance(obj, Assemblies):
            if self.mode not in ("auto", "assembly", "plasmids"):
                raise ValueError(f"Mode {self.mode!r} is not supported for Assemblies.")
            asm_pts, asm_lnks, asm_dna = GraphTables.from_assemblies(obj)
            views_a: dict[str, VizViewSpec] = {}
            aa_seqs_a = Seqs.empty()
            aa_anns_a = ProteinAnnotations.empty()
            dna_seqs_a = obj.active_contigs
            if self.mode in ("auto", "assembly"):
                views_a["assembly"] = self._make_view_spec(
                    "assembly",
                    f"Unitigs ({obj.total_nodes})",
                    asm_pts,
                    asm_lnks,
                    default_color_by="plasmid_ids",
                    default_size_by="lengths_aa",
                    dna_ids=asm_dna,
                )
            if self.mode in ("auto", "plasmids") and obj.total_nodes > 0:
                g_proj = Extractor(gene_finder=GeneFinder(meta=True))(obj)
                if g_proj.total_nodes <= self.max_ring_orfs:
                    gtbl, aa_seqs_a, g_dna = GraphTables.from_genomes(
                        g_proj, ("plasmids",), include_homology=self.include_homology
                    )
                    aa_anns_a = _Annotations.annotations_for_unique_proteins(g_proj, aa_seqs_a, gtbl["plasmids"][2])
                    n_base_dna = len(dna_seqs_a)
                    g_dna_ids = gtbl["plasmids"][3]
                    shifted_dna = np.where(
                        g_dna_ids == np.uint32(self._NO_SEQ_ID),
                        np.uint32(self._NO_SEQ_ID),
                        g_dna_ids + np.uint32(n_base_dna),
                    ).astype(np.uint32)
                    dna_seqs_a = Seqs.concat([dna_seqs_a, g_dna]) if len(g_dna) > 0 else dna_seqs_a
                    views_a["plasmids"] = self._make_view_spec(
                        "plasmids",
                        "Gene Rings",
                        gtbl["plasmids"][0],
                        gtbl["plasmids"][1],
                        default_color_by="plasmid_ids",
                        default_size_by="lengths_aa",
                        aa_ids=gtbl["plasmids"][2],
                        dna_ids=shifted_dna,
                        aa_annotations=aa_anns_a,
                    )
            def_v = "assembly" if "assembly" in views_a else "plasmids"
            asm_metrics: dict[str, int | float | str] = {
                "n_plasmids": len(obj),
                "n_unitigs": obj.total_nodes,
                "n_edges": obj.total_edges,
                "total_bp": int(np.sum(obj.contig_lengths)) if obj.total_nodes > 0 else 0,
            }
            if (n_ann_a := _Annotations.num_annotated(aa_anns_a)) > 0:
                asm_metrics["n_annotated"] = n_ann_a
            return VizInspection(
                kind="assemblies",
                badge="Assembly Graph · Assemblies",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics=asm_metrics,
                default_view=def_v,
                views=views_a,
                aa_seqs=aa_seqs_a,
                dna_seqs=dna_seqs_a,
                aa_annotations=aa_anns_a,
            )

        if self.mode == "assembly":
            raise ValueError("Mode 'assembly' requires an Assemblies archive or `.gfa` graph.")

        if isinstance(obj, SearchHits):
            if self.mode not in ("auto", "hits"):
                raise ValueError(f"Mode {self.mode!r} is not supported for SearchHits.")
            hit_spec = self._make_view_spec(
                "hits",
                f"Search Hits ({len(obj)})",
                *GraphTables.from_search(obj, min_similarity=self.min_similarity),
                default_color_by="community_ids",
                default_size_by="lengths_bp",
            )
            return VizInspection(
                kind="search",
                badge="Search Hits · SearchHits",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={
                    "n_matched_queries": len(obj.hit_query_indices),
                    "n_plasmid_matches": len(obj.plasmid_query_indices),
                    "n_hits": len(obj),
                },
                default_view="hits",
                views={"hits": hit_spec},
            )

        if self.mode == "hits":
            raise ValueError("Mode 'hits' requires a SearchHits database.")

        if isinstance(obj, PlasmidClusters):
            if self.mode not in ("auto", "communities", "subtypes", "outbreaks"):
                raise ValueError(f"Mode {self.mode!r} is not supported for PlasmidClusters.")
            s4_order: list[Literal["communities", "subtypes", "outbreaks"]] = (
                ["communities", "subtypes", "outbreaks"] if self.mode == "auto" else [self.mode]
            )
            s4_color = {"communities": "community_ids", "subtypes": "subtype_ids", "outbreaks": "outbreak_ids"}
            s4_lbl = {
                "communities": f"Communities ({len(obj)})",
                "subtypes": f"Subtypes ({obj.num_subtypes})",
                "outbreaks": f"Outbreaks ({obj.num_outbreaks})",
            }
            s4_views: dict[str, VizViewSpec] = {
                vk: self._make_view_spec(
                    vk,
                    s4_lbl[vk],
                    *GraphTables.from_clusters(obj, mode=vk),
                    default_color_by=s4_color[vk],
                    default_size_by="lengths_bp",
                )
                for vk in s4_order
            }
            return VizInspection(
                kind="clusters",
                badge="Plasmid Clusters · PlasmidClusters",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={
                    "n_plasmids": obj.num_plasmids,
                    "n_communities": len(obj),
                    "n_subtypes": obj.num_subtypes,
                    "n_outbreaks": obj.num_outbreaks,
                },
                default_view=s4_order[0],
                views=s4_views,
            )

        if self.mode in ("communities", "subtypes", "outbreaks"):
            raise ValueError(f"Mode {self.mode!r} requires a PlasmidClusters archive.")

        if isinstance(obj, PlasmidComparisons):
            if self.mode not in ("auto", "backbone", "cargo", "outbreak"):
                raise ValueError(f"Mode {self.mode!r} is not supported for PlasmidComparisons.")
            s3_order: list[Literal["backbone", "cargo", "outbreak"]] = (
                ["backbone", "cargo", "outbreak"] if self.mode == "auto" else [self.mode]
            )
            bb_s = 0.25 if self.min_similarity is None else float(self.min_similarity)
            cg_s = 0.15 if self.min_similarity is None else float(self.min_similarity)
            s3_lbl = {
                "backbone": f"Backbone (≥{bb_s:.2f})",
                "cargo": f"Cargo (≥{cg_s:.2f})",
                "outbreak": "Outbreak (≤15 SNPs)",
            }
            s3_views: dict[str, VizViewSpec] = {
                vk: self._make_view_spec(
                    vk,
                    s3_lbl[vk],
                    *GraphTables.from_comparisons(obj, mode=vk, min_similarity=self.min_similarity),
                    default_color_by="degrees",
                    default_size_by="lengths_bp",
                )
                for vk in s3_order
            }
            return VizInspection(
                kind="comparisons",
                badge="Pairwise Comparisons · PlasmidComparisons",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={"n_plasmids": obj.num_plasmids, "n_pairs": len(obj)},
                default_view=s3_order[0],
                views=s3_views,
            )

        if self.mode in ("backbone", "cargo", "outbreak"):
            raise ValueError(f"Mode {self.mode!r} requires a PlasmidComparisons archive.")

        if isinstance(obj, PanPlasmids):
            eff_sim = 0.70 if self.min_similarity is None else float(self.min_similarity)
            if self.mode == "auto":
                order: list[Literal["pan", "collapsed", "constellation", "plasmids"]] = [
                    "pan",
                    "collapsed",
                    "constellation",
                ]
                if obj.total_nodes <= self.max_ring_orfs:
                    order.append("plasmids")
                else:
                    notes.append(f"Skipped plasmid rings ({obj.total_nodes:,} > {self.max_ring_orfs:,} ORFs)")
                default_view = "pan"
            else:
                order = [self.mode]
                default_view = self.mode

            labels_map = {
                "pan": "Pan-Graph",
                "collapsed": f"Collapsed ({eff_sim:.2f})",
                "constellation": f"Constellation ({eff_sim:.2f})",
                "plasmids": "Plasmid Rings",
            }
            prot_rep = np.zeros(obj.num_proteins, dtype=np.uint32)
            if obj.num_alleles > 0 and obj.num_proteins > 0:
                prot_rep[obj.allele_protein_ids[::-1]] = np.arange(obj.num_alleles - 1, -1, -1, dtype=np.uint32)
            views: dict[str, VizViewSpec] = {}
            for vk in order:
                pts, lnk = GraphTables.from_pan(
                    obj,
                    mode=vk,
                    min_similarity=eff_sim,
                    include_homology=self.include_homology,
                )
                if vk == "plasmids":
                    v_aa, v_dna = obj.active_protein_ids, obj.active_allele_ids
                elif vk == "pan":
                    v_aa, v_dna = np.arange(obj.num_proteins, dtype=np.uint32), prot_rep
                elif vk == "constellation":
                    m_pl = len(obj)
                    rep_aa = pts.protein_ids[m_pl:]
                    rep_dna = (
                        prot_rep[rep_aa]
                        if (len(rep_aa) > 0 and len(prot_rep) > 0)
                        else np.zeros(len(rep_aa), dtype=np.uint32)
                    )
                    pad = np.full(m_pl, np.uint32(self._NO_SEQ_ID), dtype=np.uint32)
                    v_aa = np.concatenate([pad, rep_aa]) if len(pts) > 0 else Types.EMPTY_U32
                    v_dna = np.concatenate([pad, rep_dna]) if len(pts) > 0 else Types.EMPTY_U32
                else:
                    v_aa = pts.protein_ids
                    v_dna = prot_rep[v_aa] if (len(v_aa) > 0 and len(prot_rep) > 0) else Types.EMPTY_U32
                views[vk] = self._make_view_spec(
                    vk,
                    labels_map[vk],
                    pts,
                    lnk,
                    default_color_by="plasmid_ids" if vk == "plasmids" else "conservations",
                    default_size_by="lengths_aa" if vk == "plasmids" else "plasmid_counts",
                    aa_ids=v_aa,
                    dna_ids=v_dna,
                    aa_annotations=obj.annotations,
                )
            pan_metrics: dict[str, int | float | str] = {
                "n_plasmids": len(obj),
                "n_orfs": obj.total_nodes,
                "n_alleles": obj.num_alleles,
                "n_proteins": obj.num_proteins,
                "homology_nnz": obj.homology.nnz,
            }
            if (n_ann_p := _Annotations.num_annotated(obj.annotations)) > 0:
                pan_metrics["n_annotated"] = n_ann_p
            return VizInspection(
                kind="pan",
                badge="Pan-Plasmid DB · PanPlasmids",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics=pan_metrics,
                default_view=default_view,
                views=views,
                notes=tuple(notes),
                aa_seqs=obj.proteins,
                dna_seqs=obj.alleles.to_seqs(),
                aa_annotations=obj.annotations,
            )

        if isinstance(obj, Genomes):
            if self.mode == "collapsed":
                raise ValueError(
                    "Mode 'collapsed' requires a PanPlasmids database; run `plong compact` first "
                    "or use `--mode plasmids` / `--mode pan`."
                )
            if self.mode == "auto":
                if obj.total_nodes <= self.max_ring_orfs:
                    g_order: tuple[str, ...] = ("plasmids", "pan")
                    default_view = "plasmids"
                else:
                    g_order = ("pan",)
                    default_view = "pan"
                    notes.append(f"Skipped plasmid rings ({obj.total_nodes:,} > {self.max_ring_orfs:,} ORFs)")
            else:
                g_order = (self.mode,)
                default_view = self.mode

            tables, uniq_prots, uniq_dna = GraphTables.from_genomes(
                obj, g_order, include_homology=self.include_homology
            )
            g_anns = _Annotations.annotations_for_unique_proteins(
                obj, uniq_prots, tables["plasmids"][2] if "plasmids" in tables else None
            )
            g_lbl = {"plasmids": "Plasmid Rings", "pan": "Exact Pan-Graph", "constellation": "Constellation"}
            g_views: dict[str, VizViewSpec] = {
                vk: self._make_view_spec(
                    vk,
                    g_lbl[vk],
                    tables[vk][0],
                    tables[vk][1],
                    default_color_by=(
                        "plasmid_ids"
                        if vk == "plasmids"
                        else ("conservations" if vk == "constellation" else "plasmid_counts")
                    ),
                    default_size_by="lengths_aa" if vk == "plasmids" else "plasmid_counts",
                    aa_ids=tables[vk][2],
                    dna_ids=tables[vk][3],
                    aa_annotations=g_anns,
                )
                for vk in g_order
            }
            g_metrics: dict[str, int | float | str] = {
                "n_plasmids": len(obj),
                "n_orfs": obj.total_nodes,
                "n_circular": int(np.count_nonzero(obj.circular)) if len(obj) > 0 else 0,
                "total_bp": int(np.sum(obj.lengths_bp)) if len(obj) > 0 else 0,
            }
            if (n_ann_g := _Annotations.num_annotated(g_anns)) > 0:
                g_metrics["n_annotated"] = n_ann_g
            return VizInspection(
                kind="genomes",
                badge="Gene Graphs · Genomes",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics=g_metrics,
                default_view=default_view,
                views=g_views,
                notes=tuple(notes),
                aa_seqs=uniq_prots,
                dna_seqs=uniq_dna,
                aa_annotations=g_anns,
            )

        if self.mode in ("plasmids", "constellation"):
            raise ValueError(f"Mode {self.mode!r} is not supported for a collapsed QuotientGraph.")
        q_spec = self._make_view_spec(
            "quotient",
            "Quotient Graph",
            *GraphTables.from_quotient(obj),
            default_color_by="plasmid_counts",
            default_size_by="plasmid_counts",
        )
        return VizInspection(
            kind="quotient",
            badge="Quotient Graph · QuotientGraph",
            batch_type=type(obj).__name__,
            title=disp_title,
            summary_metrics={"n_groups": q_spec.points.num_rows, "n_links": q_spec.links.num_rows},
            default_view="quotient",
            views={"quotient": q_spec},
        )

    def to_arrow(self, target: VizTarget) -> tuple[pa.Table, pa.Table]:
        r"""Export the primary resolved view of `target` as Apache Arrow `(points, links)` tables."""
        insp = self.inspect(target)
        spec = insp.views[insp.default_view]
        return spec.points, spec.links

    def write_parquet(
        self,
        target: VizTarget,
        output_dir: str | Path,
        *,
        prefix: str = "pan",
    ) -> tuple[Path, Path]:
        r"""Write `<prefix>_points.parquet` and `<prefix>_links.parquet` for the primary view."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        p_tbl, l_tbl = self.to_arrow(target)
        p_path, l_path = out_dir / f"{prefix}_points.parquet", out_dir / f"{prefix}_links.parquet"
        pq.write_table(p_tbl, p_path)
        pq.write_table(l_tbl, l_path)
        return p_path, l_path

    def widget(self, target: VizTarget, **cosmo_kwargs: Any) -> Any:
        r"""Create an interactive Cosmograph notebook widget for the primary view of `target`."""
        insp = self.inspect(target)
        spec = insp.views[insp.default_view]
        p_df = spec.points.to_pandas()
        l_df = spec.links.to_pandas()
        params: dict[str, Any] = {
            "point_id_by": "ids",
            "point_index_by": "ids",
            "point_color_by": spec.point_color_by,
            "point_size_by": spec.point_size_by,
            "point_label_by": spec.point_label_by,
            "link_source_by": "sources",
            "link_source_index_by": "sources",
            "link_target_by": "targets",
            "link_target_index_by": "targets",
            "link_color_by": spec.link_color_by,
            "link_width_by": spec.link_width_by,
        }
        params.update(cosmo_kwargs)
        return cosmo(points=p_df, links=l_df, **params)

    def to_html(
        self,
        target: VizTarget,
        output: str | Path | None = None,
        *,
        title: str | None = None,
        **cosmo_kwargs: Any,
    ) -> str:
        r"""Build a self-contained single-file Cosmograph WebGL HTML viewer for `target`."""
        insp = self.inspect(target, title=title)
        doc = _VizHtml.build_html(insp, **cosmo_kwargs)
        if output is not None:
            out_path = Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(doc, encoding="utf-8")
        return doc

    def serve(
        self,
        target: VizTarget,
        *,
        output: str | Path | None = None,
        port: int = 0,
        open_browser: bool = True,
        keep_alive: bool = False,
        startup_timeout_s: float = 15.0,
        title: str | None = None,
        on_listen: Callable[[str], None] | None = None,
        **cosmo_kwargs: Any,
    ) -> dict[str, Any]:
        r"""Serve the interactive Cosmograph HTML viewer over localhost (127.0.0.1) and optionally open a browser."""
        insp = self.inspect(target, title=title)
        doc = _VizHtml.build_html(insp, **cosmo_kwargs)
        return _VizHtml.serve_html(
            insp,
            doc,
            output=output,
            port=port,
            open_browser=open_browser,
            keep_alive=keep_alive,
            startup_timeout_s=startup_timeout_s,
            on_listen=on_listen,
        )

    def __call__(self, target: VizTarget, **cosmo_kwargs: Any) -> Any:
        r"""Alias for [`widget`][plong.viz.Visualizer.widget]."""
        return self.widget(target, **cosmo_kwargs)
