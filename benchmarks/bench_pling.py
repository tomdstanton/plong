"""Run the pling paper benchmarks against plong and export JSON/CSV assets for docs."""

import csv
import json
import math
import platform
import resource
import statistics
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, ClassVar, final

import numpy as np
from baclib.client.ncbi import NcbiNuccoreClient
from baclib.client.plsdb import PlsdbClient
from baclib.io.fasta import FastaWriter
from baclib.io.newick import NewickReader
from baclib.math.clustering import Clusters, PartitionComparison, PartitionComparisons
from baclib.phylo.inference import UPGMA, RobinsonFoulds
from baclib.phylo.models import DistanceMatrices
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types
from clio.arg import Arg
from clio.cli import Cli

from plong.cluster import Clusterer, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisonFlags, PlasmidComparisons
from plong.extract import Extractor
from plong.io import Archive
from plong.pipeline import PlongPipeline


class MethodScore(View["MethodScores"]):
    """Cursor view of one method's addenbrookes accuracy, core genes, and host-tree transfer counts."""

    __slots__ = ()
    _batch: MethodScores
    method: Column[str] = Column("methods", lambda v: bytes(v).decode("utf-8", errors="replace"))
    n_multi_clusters: Column[int] = Column("n_multi_clusters", int)
    median_core_pct: Column[float] = Column("median_core_pcts", float)
    core_iqr_pct: Column[float] = Column("core_iqr_pcts", float)
    cross_genus_clusters: Column[int] = Column("cross_genus_clusters", int)
    cross_clade_clusters: Column[int] = Column("cross_clade_clusters", int)

    @property
    def comparison(self) -> PartitionComparison:
        """Partition comparison cursor for this method."""
        return self._batch.comparisons[self._index]


class MethodScores(Batch[MethodScore]):
    """SoA batch of addenbrookes benchmark scores across methods."""

    methods: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    comparisons: PartitionComparisons = field(default_factory=PartitionComparisons.empty)
    n_multi_clusters: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    median_core_pcts: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    core_iqr_pcts: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    cross_genus_clusters: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    cross_clade_clusters: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)


class PsdPair(View["PsdPairs"]):
    """Cursor view of one PSD example pair (PSD_A, PSD_B, or PSD_C)."""

    __slots__ = ()
    _batch: PsdPairs
    case_id: Column[str] = Column("case_ids", lambda v: bytes(v).decode("utf-8", errors="replace"))
    query: Column[str] = Column("queries", lambda v: bytes(v).decode("utf-8", errors="replace"))
    target: Column[str] = Column("targets", lambda v: bytes(v).decode("utf-8", errors="replace"))
    query_kb: Column[float] = Column("query_kbs", float)
    target_kb: Column[float] = Column("target_kbs", float)
    backbone_sim: Column[float] = Column("backbone_sims", float)
    containment: Column[float] = Column("containments", float)
    min_containment: Column[float] = Column("min_containments", float)
    cargo_sim: Column[float] = Column("cargo_sims", float)
    inversions: Column[int] = Column("inversions", int)
    asymmetric: Column[bool] = Column("asymmetrics", bool)
    same_community: Column[bool] = Column("same_communities", bool)
    same_subtype: Column[bool] = Column("same_subtypes", bool)


class PsdPairs(Batch[PsdPair]):
    """SoA batch of PSD example pair outcomes."""

    case_ids: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    queries: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    targets: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    query_kbs: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    target_kbs: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    backbone_sims: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    containments: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    min_containments: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    cargo_sims: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    inversions: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    asymmetrics: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    same_communities: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    same_subtypes: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)


class StageTiming(View["StageTimings"]):
    """Cursor view of per-stage runtime and peak memory for one dataset."""

    __slots__ = ()
    _batch: StageTimings
    dataset: Column[str] = Column("datasets", lambda v: bytes(v).decode("utf-8", errors="replace"))
    n_plasmids: Column[int] = Column("n_plasmids", int)
    extract_s: Column[float] = Column("extract_s", float)
    compact_s: Column[float] = Column("compact_s", float)
    compare_s: Column[float] = Column("compare_s", float)
    cluster_s: Column[float] = Column("cluster_s", float)
    total_s: Column[float] = Column("total_s", float)
    peak_rss_mb: Column[float] = Column("peak_rss_mb", float)


class StageTimings(Batch[StageTiming]):
    """SoA batch of per-stage runtimes and peak memory across benchmarked datasets."""

    datasets: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    n_plasmids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    extract_s: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    compact_s: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    compare_s: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    cluster_s: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    total_s: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    peak_rss_mb: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)


class RussianDollSummary(Struct):
    """Summary of plong clustering on PSD_D (6 plasmids) and russian_doll (62 plasmids)."""

    n_plasmids: int
    elapsed_s: float
    n_communities: int
    n_subtypes: int
    n_outbreaks: int
    largest_community: int
    largest_subtype: int
    fig4_communities: int
    fig4_subtypes: int
    fig5_communities: int
    fig5_subtypes: int
    psd_d_communities: int
    psd_d_subtypes: int
    figshare_methods: tuple[str, ...] = ()
    figshare_comparisons: PartitionComparisons = field(default_factory=PartitionComparisons.empty)


class BenchmarkReport(Struct):
    """Complete output of one benchmark run."""

    python_version: str
    platform_label: str
    addenbrookes_scores: MethodScores
    community_rfs: Types.Float64Array
    psd_pairs: PsdPairs
    russian_doll: RussianDollSummary
    timings: StageTimings


@final
class PlingDatasets:
    """Loader for local tests/benchmarks/pling files and optional downloaded caches."""

    REPO_ROOT: ClassVar[Path] = Path(__file__).resolve().parent.parent
    PLING_DIR: ClassVar[Path] = REPO_ROOT / "tests" / "benchmarks" / "pling"
    CACHE_DIR: ClassVar[Path] = REPO_ROOT / "tests" / "data" / "benchmarks" / "pling"
    ASSETS_DIR: ClassVar[Path] = REPO_ROOT / "docs" / "assets" / "benchmarks"
    FIGSHARE_API_URL: ClassVar[str] = "https://api.figshare.com/v2/articles/26871001"
    CLADE_DIST_THRESHOLD: ClassVar[float] = 0.001

    @classmethod
    def resolve_fasta(cls, rel_path: str) -> Path:
        """Resolve a path from a pling manifest, falling back to fastas/russian_doll for PSD_A."""
        direct = cls.PLING_DIR / rel_path.strip()
        if direct.is_file():
            return direct
        fallback = cls.PLING_DIR / "fastas" / "russian_doll" / Path(rel_path.strip()).name
        if fallback.is_file():
            return fallback
        raise FileNotFoundError(f"Could not find benchmark FASTA: {rel_path}")

    @classmethod
    def read_fasta_manifest(cls, rel_manifest: str) -> tuple[Path, ...]:
        """Read a line-delimited FASTA manifest relative to tests/benchmarks/pling."""
        manifest = cls.PLING_DIR / rel_manifest
        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return tuple(cls.resolve_fasta(ln) for ln in lines)

    @staticmethod
    def encode_labels(
        names: Sequence[str],
        mapping: dict[str, str],
        *,
        singleton_tokens: tuple[str, ...] = (),
    ) -> Types.Int32Array:
        """Encode string cluster labels into an int32 array, setting unclustered items to -1."""
        out = np.full(len(names), -1, dtype=np.int32)
        codes: dict[str, int] = {}
        for idx, name in enumerate(names):
            raw = mapping.get(name)
            if raw is None or raw == "" or raw in singleton_tokens:
                continue
            code = codes.get(raw)
            if code is None:
                code = len(codes)
                codes[raw] = code
            out[idx] = code
        return out

    @classmethod
    def load_addenbrookes(
        cls,
    ) -> tuple[tuple[Path, ...], tuple[str, ...], Types.Int32Array, dict[str, Types.Int32Array]]:
        """Load FASTAs, truth labels, and competitor outputs for the 193-plasmid addenbrookes set."""
        fasta_paths = cls.read_fasta_manifest("fastas/addenbrookes.txt")
        clusters_dir = cls.PLING_DIR / "clusters" / "addenbrookes"

        pling_sub: dict[str, str] = {}
        pling_comm: dict[str, str] = {}
        with (clusters_dir / "pling.tsv").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                pid = row["plasmid"].strip()
                sub = row["type"].strip()
                pling_sub[pid] = sub
                pling_comm[pid] = sub.split("_subcommunity_")[0]

        names = tuple(sorted(pling_sub.keys()))

        truth_map: dict[str, str] = {}
        with (clusters_dir / "truth_clusters.txt").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                truth_map[row["plasmid"].strip()] = row["sample"].strip()

        mob_prim: dict[str, str] = {}
        mob_sec: dict[str, str] = {}
        with (clusters_dir / "MOB-suite.txt").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                pid = row["sample_id"].strip()
                mob_prim[pid] = row["primary_cluster_id"].strip()
                mob_sec[pid] = row["secondary_cluster_id"].strip()

        mge_map: dict[str, str] = {}
        with (clusters_dir / "mge_cluster.csv").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mge_map[row["Sample_Name"].strip()] = str(row["Standard_Cluster"]).strip()

        truth_labels = cls.encode_labels(names, truth_map)
        baselines = {
            "pling (subcommunity)": cls.encode_labels(names, pling_sub),
            "pling (community)": cls.encode_labels(names, pling_comm),
            "MOB-suite (secondary)": cls.encode_labels(names, mob_sec),
            "MOB-suite (primary)": cls.encode_labels(names, mob_prim),
            "mge-cluster": cls.encode_labels(names, mge_map, singleton_tokens=("-1", "-")),
        }
        return fasta_paths, names, truth_labels, baselines

    @classmethod
    def fetch_figshare_russian_doll(cls) -> Path:
        """Download and unpack Figshare article 26871001 into the local benchmark cache."""
        out_dir = cls.CACHE_DIR / "figshare"
        out_dir.mkdir(parents=True, exist_ok=True)
        marker = out_dir / ".done"
        if marker.is_file():
            return out_dir

        with urllib.request.urlopen(cls.FIGSHARE_API_URL, timeout=60) as resp:
            article = json.loads(resp.read().decode("utf-8"))

        for finfo in article.get("files", ()):
            fname = str(finfo.get("name", ""))
            dl_url = str(finfo.get("download_url", ""))
            if not fname or not dl_url:
                continue
            dest = out_dir / fname
            if not dest.is_file():
                urllib.request.urlretrieve(dl_url, dest)
            lower = fname.lower()
            if lower.endswith((".tar.gz", ".tgz", ".tar")):
                with tarfile.open(dest, "r:*") as tf:
                    tf.extractall(out_dir, filter="data")
            elif lower.endswith(".zip"):
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(out_dir)

        marker.write_text("ok\n", encoding="utf-8")
        return out_dir

    @classmethod
    def load_figshare_russian_doll_labels(
        cls, figshare_dir: Path, plasmid_names: Sequence[str]
    ) -> dict[str, Types.Int32Array]:
        """Parse any russian_doll cluster tables found under the unpacked Figshare cache."""
        found: dict[str, Types.Int32Array] = {}
        name_set = set(plasmid_names)
        for path in sorted(figshare_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in (".tsv", ".txt", ".csv"):
                continue
            if "russian" not in str(path).lower():
                continue
            delim = "," if path.suffix.lower() == ".csv" else "\t"
            try:
                with path.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh, delimiter=delim)
                    cols = set(reader.fieldnames or ())
                    if {"plasmid", "type"}.issubset(cols):
                        sub_m: dict[str, str] = {}
                        comm_m: dict[str, str] = {}
                        for row in reader:
                            p = row["plasmid"].strip()
                            if p in name_set:
                                sub = row["type"].strip()
                                sub_m[p] = sub
                                comm_m[p] = sub.split("_subcommunity_")[0]
                        if len(sub_m) >= len(name_set) // 2:
                            found["pling (subcommunity)"] = cls.encode_labels(plasmid_names, sub_m)
                            found["pling (community)"] = cls.encode_labels(plasmid_names, comm_m)
                    elif {"sample_id", "secondary_cluster_id"}.issubset(cols):
                        sec_m = {
                            row["sample_id"].strip(): row["secondary_cluster_id"].strip()
                            for row in reader
                            if row["sample_id"].strip() in name_set
                        }
                        if len(sec_m) >= len(name_set) // 2:
                            found["MOB-suite (secondary)"] = cls.encode_labels(plasmid_names, sec_m)
                    elif {"Sample_Name", "Standard_Cluster"}.issubset(cols):
                        mge_m = {
                            row["Sample_Name"].strip(): str(row["Standard_Cluster"]).strip()
                            for row in reader
                            if row["Sample_Name"].strip() in name_set
                        }
                        if len(mge_m) >= len(name_set) // 2:
                            found["mge-cluster"] = cls.encode_labels(plasmid_names, mge_m, singleton_tokens=("-1", "-"))
            except OSError, UnicodeDecodeError, csv.Error:
                continue
        return found

    @classmethod
    def ensure_runtime_fasta(cls, cohort: str, size: int) -> Path:
        """Fetch and cache a PLSDB runtime evaluation FASTA set (incf or type_blind, 300 or 1500)."""
        out_dir = cls.CACHE_DIR / "runtime"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cohort}_{size}.fna"
        if out_path.is_file() and out_path.stat().st_size > 0:
            return out_path

        manifest = cls.PLING_DIR / "runtime_evals" / f"{cohort}_samples_{size}.txt"
        accessions = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]

        batches: list[Seqs] = []
        seen: set[str] = set()
        with PlsdbClient() as client:
            for start in range(0, len(accessions), 150):
                seqs = client.fetch_seqs(accessions[start : start + 150], allow_missing=True)
                if len(seqs) > 0:
                    batches.append(seqs)
                    for raw_id in seqs.ids.tolist():
                        seen.add(raw_id.decode("utf-8", errors="replace").split()[0])

        raw_chunks: list[bytes] = []
        missing = [acc for acc in accessions if acc not in seen]
        if missing:
            with NcbiNuccoreClient() as ncbi:
                for acc in missing:
                    raw = ncbi.fetch_fasta_bytes(acc)
                    if raw:
                        raw_chunks.append(raw if raw.endswith(b"\n") else raw + b"\n")

        with out_path.open("wb") as fh:
            if batches:
                merged = batches[0] if len(batches) == 1 else Seqs.concat(batches)
                FastaWriter(fh).write(merged)
            for chunk_b in raw_chunks:
                fh.write(chunk_b)
        return out_path


@final
class CoreGenomeEval:
    """Compute per-cluster median core gene fraction (%) from Stage-2 PanPlasmids."""

    @staticmethod
    def summarize_many(
        pan: PanPlasmids,
        ordered_names: Sequence[str],
        label_matrix: Types.Int32Array[int, int],
        *,
        min_similarity: float = 0.70,
    ) -> tuple[Types.UInt32Array, Types.Float64Array, Types.Float64Array]:
        """Return (n_multi_clusters, median_core_pcts, core_iqr_pcts) arrays for M label rows."""
        pan_names = [nm.decode("utf-8", errors="replace").split()[0] for nm in pan.names.tolist()]
        name_to_pan = {nm: idx for idx, nm in enumerate(pan_names)}

        groups = pan.collapse_groups(min_similarity)
        intervals = pan.active_intervals
        orf_bp = (intervals.ends - intervals.starts).astype(np.int64)
        node_offs = pan.node_offsets
        lengths_bp = pan.lengths_bp

        m = label_matrix.shape[0]
        n_multi_arr = np.zeros(m, dtype=np.uint32)
        med_arr = np.zeros(m, dtype=np.float64)
        iqr_arr = np.zeros(m, dtype=np.float64)

        for row_i in range(m):
            by_cluster: dict[int, list[int]] = defaultdict(list)
            for item_idx, lbl in enumerate(label_matrix[row_i].tolist()):
                if lbl >= 0:
                    pan_i = name_to_pan.get(ordered_names[item_idx])
                    if pan_i is not None:
                        by_cluster[lbl].append(pan_i)

            cluster_medians: list[float] = []
            for members in by_cluster.values():
                m_cnt = len(members)
                if m_cnt < 2:
                    continue
                group_plasmids: dict[int, int] = defaultdict(int)
                group_len_sum: dict[int, int] = defaultdict(int)
                group_occ: dict[int, int] = defaultdict(int)
                for p_idx in members:
                    s_i, e_i = int(node_offs[p_idx]), int(node_offs[p_idx + 1])
                    if e_i <= s_i:
                        continue
                    seen_in_p: set[int] = set()
                    for g_id, g_len in zip(groups[s_i:e_i].tolist(), orf_bp[s_i:e_i].tolist(), strict=True):
                        group_len_sum[g_id] += g_len
                        group_occ[g_id] += 1
                        seen_in_p.add(g_id)
                    for g_id in seen_in_p:
                        group_plasmids[g_id] += 1

                avg_core_bp = sum(
                    group_len_sum[g_id] / group_occ[g_id] for g_id, p_cnt in group_plasmids.items() if p_cnt == m_cnt
                )
                rel_pcts = [
                    min(100, math.floor((avg_core_bp / max(int(lengths_bp[p_idx]), 1)) * 100.0)) for p_idx in members
                ]
                cluster_medians.append(float(statistics.median(rel_pcts)))

            if cluster_medians:
                arr = np.array(cluster_medians, dtype=np.float64)
                q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0]).tolist()
                n_multi_arr[row_i] = len(cluster_medians)
                med_arr[row_i] = float(q50)
                iqr_arr[row_i] = float(q75 - q25)
        return n_multi_arr, med_arr, iqr_arr


@final
class PhyloEval:
    """Host chromosome tree transfer counts and within-community Robinson-Foulds checks."""

    @staticmethod
    def _load_host_tree(path: Path) -> tuple[dict[str, int], Types.Float64Array[int, int]]:
        trees, taxa = NewickReader.parse_with_taxa(path.read_bytes())
        leaf_verts = np.flatnonzero(trees.is_leaf)
        tids = trees.taxon_ids[leaf_verts]
        host_to_vert: dict[str, int] = {}
        for v_idx, tid in zip(leaf_verts.tolist(), tids.tolist(), strict=True):
            if tid > 0:
                label = taxa[tid - 1].decode("utf-8", errors="replace").strip().removesuffix(".fna")
                host_to_vert[label] = v_idx
        return host_to_vert, trees.patristic_distances(tips_only=False)

    @classmethod
    def host_transfer_counts(
        cls,
        ordered_names: Sequence[str],
        label_matrix: Types.Int32Array[int, int],
        ecoli_tree_path: Path,
        kleb_tree_path: Path,
        *,
        clade_dist_threshold: float = PlingDatasets.CLADE_DIST_THRESHOLD,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        """Count multi-member clusters spanning both host genera or distant clades on host trees."""
        ecoli_map, ecoli_dist = cls._load_host_tree(ecoli_tree_path)
        kleb_map, kleb_dist = cls._load_host_tree(kleb_tree_path)

        m = label_matrix.shape[0]
        cross_genus = np.zeros(m, dtype=np.uint32)
        cross_clade = np.zeros(m, dtype=np.uint32)
        for row_i in range(m):
            by_cluster: dict[int, list[str]] = defaultdict(list)
            for idx, lbl in enumerate(label_matrix[row_i].tolist()):
                if lbl >= 0:
                    by_cluster[lbl].append(ordered_names[idx])

            cg = cc = 0
            for members in by_cluster.values():
                if len(members) < 2:
                    continue
                hosts = {mem.split("_")[0] for mem in members}
                e_verts = [ecoli_map[h] for h in hosts if h in ecoli_map]
                k_verts = [kleb_map[h] for h in hosts if h in kleb_map]
                if e_verts and k_verts:
                    cg += 1
                    cc += 1
                    continue
                max_d = 0.0
                if len(e_verts) >= 2:
                    max_d = max(max_d, float(np.max(ecoli_dist[np.ix_(e_verts, e_verts)])))
                if len(k_verts) >= 2:
                    max_d = max(max_d, float(np.max(kleb_dist[np.ix_(k_verts, k_verts)])))
                if max_d > clade_dist_threshold:
                    cc += 1
            cross_genus[row_i] = cg
            cross_clade[row_i] = cc
        return cross_genus, cross_clade

    @staticmethod
    def within_community_rfs(cmp: PlasmidComparisons, clusters: PlasmidClusters) -> Types.Float64Array:
        """Return normalized unrooted Robinson-Foulds distances between structural and ANI UPGMA trees."""
        q, t, dec, div = cmp.query_indices, cmp.target_indices, cmp.decomps, cmp.divergences
        rf_pipe = UPGMA() | RobinsonFoulds(normalize=True, unrooted=True)

        rfs: list[float] = []
        for cid in range(len(clusters)):
            size = int(clusters.lengths[cid])
            if size < 4 or size > 50:
                continue
            members = clusters.members[clusters.offsets[cid] : clusters.offsets[cid] + size].tolist()
            pos = {m: i for i, m in enumerate(members)}
            d_struct = np.ones((size, size), dtype=np.float64)
            d_ani = np.ones((size, size), dtype=np.float64)
            np.fill_diagonal(d_struct, 0.0)
            np.fill_diagonal(d_ani, 0.0)

            in_c = np.isin(q, members) & np.isin(t, members)
            for e_idx in np.flatnonzero(in_c).tolist():
                a, b = pos[int(q[e_idx])], pos[int(t[e_idx])]
                s_val = float(dec.backbone_sims[e_idx]) * (0.5 + 0.5 * float(dec.synteny_sims[e_idx]))
                if math.isfinite(s_val):
                    d_struct[a, b] = d_struct[b, a] = min(1.0, max(0.0, 1.0 - s_val))
                ani_val = float(div.anis[e_idx])
                if math.isfinite(ani_val):
                    d_ani[a, b] = d_ani[b, a] = min(1.0, max(0.0, 1.0 - ani_val))

            tids = np.arange(1, size + 1, dtype=np.uint32)
            dms = DistanceMatrices.from_dense([d_struct, d_ani], taxon_ids=tids)
            rfs.append(float(rf_pipe(dms).to_dense(0)[0, 1]))
        return np.array(rfs, dtype=np.float64) if rfs else Types.EMPTY_F64


@final
class PlingBenchmarkSuite:
    """Runner and JSON/CSV asset exporter for the pling benchmark suite."""

    @staticmethod
    def peak_rss_mb() -> float:
        """Return process peak RSS in megabytes."""
        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0

    @classmethod
    def run_pipeline_timed(
        cls,
        dataset_name: str,
        inputs: Path | Sequence[Path],
    ) -> tuple[PanPlasmids, PlasmidComparisons, PlasmidClusters, StageTimings]:
        """Run extract, compact, compare, and cluster step-by-step and record stage timings."""
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        stage1 = Extractor()(Archive.read_fasta(inputs))
        extract_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pan = Compactor()(stage1)
        compact_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        cmp = Comparator()(pan)
        compare_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        clusters = Clusterer()(cmp)
        cluster_s = time.perf_counter() - t0

        timing = StageTimings(
            datasets=np.array([dataset_name.encode("utf-8")], dtype="S"),
            n_plasmids=np.array([clusters.num_plasmids], dtype=np.uint32),
            extract_s=np.array([extract_s], dtype=np.float64),
            compact_s=np.array([compact_s], dtype=np.float64),
            compare_s=np.array([compare_s], dtype=np.float64),
            cluster_s=np.array([cluster_s], dtype=np.float64),
            total_s=np.array([time.perf_counter() - t_start], dtype=np.float64),
            peak_rss_mb=np.array([cls.peak_rss_mb()], dtype=np.float64),
        )
        return pan, cmp, clusters, timing

    @staticmethod
    def eval_psd_pairs(case_ids: Sequence[str]) -> PsdPairs:
        """Evaluate PSD example pairs into a PsdPairs SoA batch."""
        m = len(case_ids)
        c_ids: list[bytes] = []
        q_names: list[bytes] = []
        t_names: list[bytes] = []
        q_kbs = np.empty(m, dtype=np.float64)
        t_kbs = np.empty(m, dtype=np.float64)
        bbs = np.zeros(m, dtype=np.float64)
        conts = np.zeros(m, dtype=np.float64)
        mconts = np.zeros(m, dtype=np.float64)
        cargos = np.zeros(m, dtype=np.float64)
        invs = np.zeros(m, dtype=np.uint32)
        asyms = np.zeros(m, dtype=np.bool_)
        same_c = np.zeros(m, dtype=np.bool_)
        same_s = np.zeros(m, dtype=np.bool_)

        pipe = PlongPipeline()
        for i, case_id in enumerate(case_ids):
            paths = PlingDatasets.read_fasta_manifest(f"fastas/{case_id}.txt")
            pan = pipe.to_pan()(Archive.read_fasta(paths))
            raw_cmp = Comparator(min_prefilter_sim=0.0, min_similarity=0.0, min_matched_genes=1)(pan)
            clusters = (pipe.comparator | pipe.clusterer)(pan)
            names = [nm.decode("utf-8", errors="replace").split()[0] for nm in raw_cmp.plasmids.names.tolist()]
            c_ids.append(case_id.encode("utf-8"))
            q_names.append(names[0].encode("utf-8"))
            t_names.append(names[1].encode("utf-8"))
            q_kbs[i] = float(raw_cmp.plasmids.lengths_bp[0]) / 1000.0
            t_kbs[i] = float(raw_cmp.plasmids.lengths_bp[1]) / 1000.0
            if len(raw_cmp) > 0:
                bbs[i] = float(raw_cmp.decomps.backbone_sims[0])
                conts[i] = float(raw_cmp.decomps.containments[0])
                mconts[i] = float(raw_cmp.decomps.min_containments[0])
                cargos[i] = float(raw_cmp.decomps.cargo_sims[0])
                invs[i] = int(raw_cmp.decomps.inversions[0])
                asyms[i] = bool(int(raw_cmp.flags[0]) & int(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT))
            same_c[i] = bool(clusters.assignments.community_ids[0] == clusters.assignments.community_ids[1])
            same_s[i] = bool(clusters.assignments.subtype_ids[0] == clusters.assignments.subtype_ids[1])

        return PsdPairs(
            case_ids=np.array(c_ids, dtype="S"),
            queries=np.array(q_names, dtype="S"),
            targets=np.array(t_names, dtype="S"),
            query_kbs=q_kbs,
            target_kbs=t_kbs,
            backbone_sims=bbs,
            containments=conts,
            min_containments=mconts,
            cargo_sims=cargos,
            inversions=invs,
            asymmetrics=asyms,
            same_communities=same_c,
            same_subtypes=same_s,
        )

    @classmethod
    def eval_russian_doll(cls, *, fetch_figshare: bool = False) -> tuple[RussianDollSummary, StageTimings]:
        """Run plong on russian_doll (62 plasmids) and PSD_D (6 plasmids)."""
        rd_paths = PlingDatasets.read_fasta_manifest("fastas/russian_doll.txt")
        psd_d_paths = PlingDatasets.read_fasta_manifest("fastas/PSD_D.txt")
        fig4_names = {
            p.stem
            for p in PlingDatasets.read_fasta_manifest("clusters/cluster_lists/russian_doll_alignments/figure_4.txt")
        }
        fig5_names = {
            p.stem
            for p in PlingDatasets.read_fasta_manifest("clusters/cluster_lists/russian_doll_alignments/figure_5.txt")
        }

        _, _, rd_clusters, rd_rt = cls.run_pipeline_timed("russian_doll (62)", rd_paths)
        elapsed_s = float(rd_rt.total_s[0])

        rd_names = [nm.decode("utf-8", errors="replace").split()[0] for nm in rd_clusters.plasmids.names.tolist()]
        cids = rd_clusters.assignments.community_ids.tolist()
        sids = rd_clusters.assignments.subtype_ids.tolist()

        fig4_idx = [i for i, nm in enumerate(rd_names) if nm in fig4_names]
        fig5_idx = [i for i, nm in enumerate(rd_names) if nm in fig5_names]
        psd_d_clusters = PlongPipeline()(Archive.read_fasta(psd_d_paths))

        figshare_methods: tuple[str, ...] = ()
        figshare_cmps = PartitionComparisons.empty()
        if fetch_figshare:
            fdir = PlingDatasets.fetch_figshare_russian_doll()
            ref_maps = PlingDatasets.load_figshare_russian_doll_labels(fdir, rd_names)
            if ref_maps:
                figshare_methods = tuple(ref_maps.keys())
                ref_mat = np.stack([ref_maps[k] for k in figshare_methods], axis=0)
                pred_mat = np.stack(
                    [
                        rd_clusters.assignments.community_ids
                        if "community)" in k
                        else rd_clusters.assignments.subtype_ids
                        for k in figshare_methods
                    ],
                    axis=0,
                )
                figshare_cmps = Clusters.compare_labels(ref_mat, pred_mat, unassigned_as_singletons=True)

        sub_lengths = rd_clusters.subtypes.lengths
        return (
            RussianDollSummary(
                n_plasmids=rd_clusters.num_plasmids,
                elapsed_s=elapsed_s,
                n_communities=len(rd_clusters),
                n_subtypes=rd_clusters.num_subtypes,
                n_outbreaks=rd_clusters.num_outbreaks,
                largest_community=int(rd_clusters.lengths.max()) if len(rd_clusters) > 0 else 0,
                largest_subtype=int(sub_lengths.max()) if len(sub_lengths) > 0 else 0,
                fig4_communities=len({cids[i] for i in fig4_idx}),
                fig4_subtypes=len({sids[i] for i in fig4_idx}),
                fig5_communities=len({cids[i] for i in fig5_idx}),
                fig5_subtypes=len({sids[i] for i in fig5_idx}),
                psd_d_communities=len(psd_d_clusters),
                psd_d_subtypes=psd_d_clusters.num_subtypes,
                figshare_methods=figshare_methods,
                figshare_comparisons=figshare_cmps,
            ),
            rd_rt,
        )

    @classmethod
    def run_all(
        cls,
        *,
        fetch_figshare: bool = False,
        runtime_300: bool = False,
        runtime_1500: bool = False,
    ) -> BenchmarkReport:
        """Execute offline pling benchmarks and any requested downloaded suites."""
        fasta_paths, plasmid_names, truth_labels, baselines = PlingDatasets.load_addenbrookes()
        pan, cmp, clusters, adden_rt = cls.run_pipeline_timed("addenbrookes (193)", fasta_paths)

        pl_names = [nm.decode("utf-8", errors="replace").split()[0] for nm in clusters.plasmids.names.tolist()]
        pl_idx = {nm: i for i, nm in enumerate(pl_names)}
        order = np.array([pl_idx[nm] for nm in plasmid_names], dtype=np.int32)

        ordered_methods: tuple[tuple[str, Types.Int32Array], ...] = (
            ("truth", truth_labels),
            ("pling (subcommunity)", baselines["pling (subcommunity)"]),
            ("MOB-suite (secondary)", baselines["MOB-suite (secondary)"]),
            ("plong (subtype)", clusters.assignments.subtype_ids[order]),
            ("plong (outbreak)", clusters.assignments.outbreak_ids[order]),
            ("MOB-suite (primary)", baselines["MOB-suite (primary)"]),
            ("pling (community)", baselines["pling (community)"]),
            ("plong (community)", clusters.assignments.community_ids[order]),
            ("mge-cluster", baselines["mge-cluster"]),
        )
        method_names = np.array([name.encode("utf-8") for name, _ in ordered_methods], dtype="S")
        label_matrix = np.stack([lbl for _, lbl in ordered_methods], axis=0)

        comparisons = Clusters.compare_labels(truth_labels, label_matrix, unassigned_as_singletons=True)
        n_multi, med_core, iqr_core = CoreGenomeEval.summarize_many(pan, plasmid_names, label_matrix)
        x_genus, x_clade = PhyloEval.host_transfer_counts(
            plasmid_names,
            label_matrix,
            PlingDatasets.PLING_DIR / "tree_vis" / "ecoli_cpe.tree",
            PlingDatasets.PLING_DIR / "tree_vis" / "kleb_cpe.tree",
        )
        scores = MethodScores(
            methods=method_names,
            comparisons=comparisons,
            n_multi_clusters=n_multi,
            median_core_pcts=med_core,
            core_iqr_pcts=iqr_core,
            cross_genus_clusters=x_genus,
            cross_clade_clusters=x_clade,
        )

        community_rfs = PhyloEval.within_community_rfs(cmp, clusters)
        psd_pairs = cls.eval_psd_pairs(("PSD_A", "PSD_B", "PSD_C"))
        rd_res, rd_rt = cls.eval_russian_doll(fetch_figshare=fetch_figshare)

        timing_parts: list[StageTimings] = [rd_rt, adden_rt]
        for size, enabled in ((300, runtime_300), (1500, runtime_1500)):
            if not enabled:
                continue
            for cohort in ("incf", "type_blind"):
                fa_path = PlingDatasets.ensure_runtime_fasta(cohort, size)
                _, _, _, rt = cls.run_pipeline_timed(f"{cohort}_{size}", fa_path)
                timing_parts.append(rt)
        timings = timing_parts[0] if len(timing_parts) == 1 else StageTimings.concat(timing_parts)

        return BenchmarkReport(
            python_version=f"Python {platform.python_version()} ({platform.python_implementation()})",
            platform_label=f"{platform.system()} {platform.release()} ({platform.machine()})",
            addenbrookes_scores=scores,
            community_rfs=community_rfs,
            psd_pairs=psd_pairs,
            russian_doll=rd_res,
            timings=timings,
        )

    @staticmethod
    def _write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            writer.writerows(rows)

    @staticmethod
    def _load_pytest_stage_stats(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
        if not path.is_file():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        out: dict[tuple[str, str], tuple[float, float]] = {}
        for entry in payload.get("benchmarks", ()):
            if entry.get("group") != "stages":
                continue
            extra = entry.get("extra_info", {})
            stats = entry.get("stats", {})
            dataset = str(extra.get("dataset", ""))
            stage = str(extra.get("stage", ""))
            if dataset and stage and "median" in stats:
                out[(dataset, stage)] = (float(stats["median"]), float(stats.get("iqr", 0.0)))
        return out

    @classmethod
    def export_assets(
        cls,
        report: BenchmarkReport,
        assets_dir: Path = PlingDatasets.ASSETS_DIR,
    ) -> None:
        """Write benchmark summary JSON and table-reader CSV files under docs/assets/benchmarks/."""
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "summary.json").write_text(
            f"{json.dumps(cls.to_json_dict(report), indent=2)}\n",
            encoding="utf-8",
        )

        adden_rows = [
            (
                f"**{s.method}**" if s.method.startswith("plong") else s.method,
                f"`{s.comparison.n_pred}`",
                f"`{s.comparison.split_join}` (`{100.0 * s.comparison.van_dongen_frac:.1f}%`)",
                f"`{s.comparison.split_error}`",
                f"`{s.comparison.join_error}`",
                f"`{s.comparison.bcubed_precision:.4f}`",
                f"`{s.comparison.bcubed_recall:.4f}`",
                f"`{s.comparison.bcubed_f1:.4f}`",
                f"`{s.comparison.v_measure:.4f}`",
                f"`{s.comparison.ari:.4f}`",
            )
            for s in report.addenbrookes_scores
            if s.method != "truth"
        ]
        cls._write_csv(
            assets_dir / "addenbrookes_accuracy.csv",
            (
                "Method",
                "Clusters",
                "Split-Join",
                "Splits",
                "False merges",
                "BCubed Prec",
                "BCubed Rec",
                "BCubed F1",
                "V-Measure",
                "ARI",
            ),
            adden_rows,
        )

        core_rows = [
            (
                f"**{s.method}**" if s.method.startswith("plong") else s.method,
                f"`{s.n_multi_clusters}`",
                f"`{s.median_core_pct:.1f}%`",
                f"`{s.core_iqr_pct:.1f}%`",
                f"`{s.cross_genus_clusters}`",
                f"`{s.cross_clade_clusters}`",
            )
            for s in report.addenbrookes_scores
        ]
        cls._write_csv(
            assets_dir / "addenbrookes_core_genes.csv",
            (
                "Method",
                "Multi-member clusters",
                "Median core genes (%)",
                "Core IQR (%)",
                "Cross-genus clusters",
                "Cross-clade clusters",
            ),
            core_rows,
        )

        psd_rows = [
            (
                f"`{p.case_id}`",
                f"`{p.query}` ({p.query_kb:.1f} kb) vs `{p.target}` ({p.target_kb:.1f} kb)",
                f"`{p.backbone_sim:.3f}`",
                f"`{p.containment:.3f}`",
                f"`{p.min_containment:.3f}`",
                f"`{p.inversions}`",
                "`Yes`" if p.asymmetric else "`No`",
                "`Yes`" if p.same_community else "`No`",
                "`Yes`" if p.same_subtype else "`No`",
            )
            for p in report.psd_pairs
        ]
        cls._write_csv(
            assets_dir / "psd_pairs.csv",
            (
                "Case",
                "Pair",
                "Backbone sim",
                "Containment",
                "Min containment",
                "Inversions",
                "Asymmetric",
                "Same community",
                "Same subtype",
            ),
            psd_rows,
        )

        bench_stats = cls._load_pytest_stage_stats(assets_dir / "pytest_benchmark.json")
        stage_rows: list[tuple[str, ...]] = []
        for r in report.timings:
            ds_key = r.dataset.split(" ", 1)[0]
            if (ds_key, "end_to_end") in bench_stats:
                ext_ms = bench_stats[(ds_key, "extract")][0] * 1000.0
                cmpct_ms = bench_stats[(ds_key, "compact")][0] * 1000.0
                cmp_ms = bench_stats[(ds_key, "compare")][0] * 1000.0
                clu_ms = bench_stats[(ds_key, "cluster")][0] * 1000.0
                e2e_s, e2e_iqr_s = bench_stats[(ds_key, "end_to_end")]
                iqr_cell = f"`{e2e_iqr_s:.3f}`"
            else:
                ext_ms = r.extract_s * 1000.0
                cmpct_ms = r.compact_s * 1000.0
                cmp_ms = r.compare_s * 1000.0
                clu_ms = r.cluster_s * 1000.0
                e2e_s = r.total_s
                iqr_cell = "`—`"
            stage_rows.append(
                (
                    f"`{r.dataset}`",
                    f"`{r.n_plasmids}`",
                    f"`{ext_ms:.1f}`",
                    f"`{cmpct_ms:.1f}`",
                    f"`{cmp_ms:.1f}`",
                    f"`{clu_ms:.1f}`",
                    f"**`{e2e_s:.3f}`**",
                    iqr_cell,
                    f"`{r.peak_rss_mb:.1f}`",
                )
            )
        cls._write_csv(
            assets_dir / "stage_summary.csv",
            (
                "Dataset",
                "Plasmids",
                "Extract (ms)",
                "Compact (ms)",
                "Compare (ms)",
                "Cluster (ms)",
                "End-to-End Median (s)",
                "End-to-End IQR (s)",
                "Peak RSS (MB)",
            ),
            stage_rows,
        )

    @staticmethod
    def to_json_dict(report: BenchmarkReport) -> dict[str, Any]:
        """Convert BenchmarkReport into a plain JSON-serializable dictionary."""
        rfs = report.community_rfs
        rd = report.russian_doll
        return {
            "python_version": report.python_version,
            "platform": report.platform_label,
            "addenbrookes": [
                {
                    "method": s.method,
                    "n_clusters": s.comparison.n_pred,
                    "split_join": s.comparison.split_join,
                    "split_error": s.comparison.split_error,
                    "join_error": s.comparison.join_error,
                    "van_dongen_frac": round(s.comparison.van_dongen_frac, 6),
                    "bcubed_precision": round(s.comparison.bcubed_precision, 6),
                    "bcubed_recall": round(s.comparison.bcubed_recall, 6),
                    "bcubed_f1": round(s.comparison.bcubed_f1, 6),
                    "v_measure": round(s.comparison.v_measure, 6),
                    "ari": round(s.comparison.ari, 6),
                    "n_multi_clusters": s.n_multi_clusters,
                    "median_core_pct": round(s.median_core_pct, 2),
                    "core_iqr_pct": round(s.core_iqr_pct, 2),
                    "cross_genus_clusters": s.cross_genus_clusters,
                    "cross_clade_clusters": s.cross_clade_clusters,
                }
                for s in report.addenbrookes_scores
            ],
            "within_community_rf": {
                "n_communities": len(rfs),
                "mean_rf": round(float(np.mean(rfs)), 4) if len(rfs) > 0 else 0.0,
                "median_rf": round(float(np.median(rfs)), 4) if len(rfs) > 0 else 0.0,
                "min_rf": round(float(np.min(rfs)), 4) if len(rfs) > 0 else 0.0,
                "max_rf": round(float(np.max(rfs)), 4) if len(rfs) > 0 else 0.0,
            },
            "psd_pairs": [
                {
                    "case_id": p.case_id,
                    "query": p.query,
                    "target": p.target,
                    "backbone_sim": round(p.backbone_sim, 4),
                    "containment": round(p.containment, 4),
                    "min_containment": round(p.min_containment, 4),
                    "inversions": p.inversions,
                    "asymmetric": p.asymmetric,
                    "same_community": p.same_community,
                    "same_subtype": p.same_subtype,
                }
                for p in report.psd_pairs
            ],
            "russian_doll": {
                "n_plasmids": rd.n_plasmids,
                "elapsed_s": round(rd.elapsed_s, 3),
                "n_communities": rd.n_communities,
                "n_subtypes": rd.n_subtypes,
                "n_outbreaks": rd.n_outbreaks,
                "largest_community": rd.largest_community,
                "largest_subtype": rd.largest_subtype,
                "fig4_communities": rd.fig4_communities,
                "fig4_subtypes": rd.fig4_subtypes,
                "fig5_communities": rd.fig5_communities,
                "fig5_subtypes": rd.fig5_subtypes,
                "psd_d_communities": rd.psd_d_communities,
                "psd_d_subtypes": rd.psd_d_subtypes,
                "figshare_comparisons": {
                    name: {
                        "split_join": rd.figshare_comparisons[i].split_join,
                        "split_error": rd.figshare_comparisons[i].split_error,
                        "join_error": rd.figshare_comparisons[i].join_error,
                        "bcubed_f1": round(rd.figshare_comparisons[i].bcubed_f1, 4),
                        "ari": round(rd.figshare_comparisons[i].ari, 4),
                    }
                    for i, name in enumerate(rd.figshare_methods)
                },
            },
            "runtimes": [
                {
                    "dataset": r.dataset,
                    "n_plasmids": r.n_plasmids,
                    "extract_s": round(r.extract_s, 3),
                    "compact_s": round(r.compact_s, 3),
                    "compare_s": round(r.compare_s, 3),
                    "cluster_s": round(r.cluster_s, 3),
                    "total_s": round(r.total_s, 3),
                    "peak_rss_mb": round(r.peak_rss_mb, 1),
                }
                for r in report.timings
            ],
        }


@dataclass(frozen=True, slots=True)
class RunPlingBenchmarks:
    """Run the pling paper benchmarks on plong and print or export results.

    Args:
        export_assets: Write CSV and JSON benchmark tables to docs/assets/benchmarks/.
        fetch_figshare: Download russian_doll reference outputs from Figshare.
        runtime_300: Download and time the 300-plasmid PLSDB runtime sets.
        runtime_1500: Download and time the 1500-plasmid PLSDB runtime sets.
    """

    export_assets: Annotated[
        bool,
        Arg(short="-e", help="Write CSV and JSON benchmark tables to docs/assets/benchmarks/."),
    ] = False
    fetch_figshare: Annotated[bool, Arg(help="Download russian_doll outputs from Figshare.")] = False
    runtime_300: Annotated[bool, Arg(help="Run 300-plasmid PLSDB runtime benchmarks.")] = False
    runtime_1500: Annotated[bool, Arg(help="Run 1500-plasmid PLSDB runtime benchmarks.")] = False

    def __call__(self) -> dict[str, Any]:
        """Run the selected benchmark suites and return structured results."""
        report = PlingBenchmarkSuite.run_all(
            fetch_figshare=self.fetch_figshare,
            runtime_300=self.runtime_300,
            runtime_1500=self.runtime_1500,
        )
        if "--json" not in sys.argv:
            print("=== Addenbrookes (193 plasmids) ===")
            print(
                f"{'Method':24s} {'k':>4s} {'SJ':>4s} {'Split':>5s} {'Merge':>5s} "
                f"{'BC-F1':>7s} {'V-Meas':>7s} {'ARI':>7s} {'Core%':>6s}"
            )
            for s in report.addenbrookes_scores:
                if s.method == "truth":
                    continue
                c = s.comparison
                print(
                    f"{s.method:24s} {c.n_pred:4d} {c.split_join:4d} {c.split_error:5d} {c.join_error:5d} "
                    f"{c.bcubed_f1:7.4f} {c.v_measure:7.4f} {c.ari:7.4f} {s.median_core_pct:5.1f}%"
                )
            print("\n=== PSD Example Pairs ===")
            for p in report.psd_pairs:
                print(
                    f"{p.case_id}: {p.query} vs {p.target} | bb={p.backbone_sim:.3f} cont={p.containment:.3f} "
                    f"asym={p.asymmetric} same_comm={p.same_community} same_sub={p.same_subtype}"
                )
            rd = report.russian_doll
            print(
                f"\n=== russian_doll ({rd.n_plasmids} plasmids, {rd.elapsed_s:.2f}s) ===\n"
                f"communities={rd.n_communities} (max={rd.largest_community}), "
                f"subtypes={rd.n_subtypes} (max={rd.largest_subtype}), "
                f"fig4_subtypes={rd.fig4_subtypes}, fig5_subtypes={rd.fig5_subtypes}, "
                f"psd_d_subtypes={rd.psd_d_subtypes}"
            )
            print("\n=== Runtime ===")
            for r in report.timings:
                print(
                    f"{r.dataset}: total={r.total_s:.2f}s "
                    f"(extract={r.extract_s:.2f}s, compact={r.compact_s:.2f}s, "
                    f"compare={r.compare_s:.2f}s, cluster={r.cluster_s:.2f}s, rss={r.peak_rss_mb:.1f} MB)"
                )

        if self.export_assets:
            PlingBenchmarkSuite.export_assets(report)
            if "--json" not in sys.argv:
                print(f"\nExported benchmark assets to {PlingDatasets.ASSETS_DIR}")

        return PlingBenchmarkSuite.to_json_dict(report)


if __name__ == "__main__":
    Cli(prog="bench-pling", command=RunPlingBenchmarks, enable_agent_flags=True).run()
