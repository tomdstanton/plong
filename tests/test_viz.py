r"""Unit tests for Stage-1/Stage-2/Quotient visualization (`PanPoints`, `PanLinks`, `Visualizer`, HTML, server)."""

import base64
import json
import re
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from baclib.interval import Intervals
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs

from plong.cluster import Clusterer
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator
from plong.tables import GraphTables, PanLink, PanLinks, PanPoint, PanPoints
from plong.viz import Visualizer


class VizFixtureBuilder:
    r"""Compact multi-plasmid `Genomes` and `PanPlasmids` fixture builder for visualization tests."""

    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT TGT GAT GAA TTT GGT CAT ATT AAA CTG ATG AAT CCT CAA CGT TCT ACT GTT TGG TAT".split()
    )

    @classmethod
    def _cds(cls, seed: int, n_codons: int = 120) -> bytes:
        rng = np.random.default_rng(seed)
        return (
            b"ATG"
            + b"".join(cls._CODONS[int(i)] for i in rng.integers(0, len(cls._CODONS), size=n_codons - 2))
            + b"TAA"
        )

    @classmethod
    def _mutate(cls, seq: bytes, n_mut: int = 30) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        idx_map = {c: i for i, c in enumerate(cls._CODONS)}
        for p in range(10, 10 + n_mut):
            codons[p] = cls._CODONS[(idx_map.get(codons[p], 0) + 4) % len(cls._CODONS)]
        return b"".join(codons)

    @classmethod
    def make_genomes(cls) -> Genomes:
        g_a = cls._cds(501)
        g_a_hom = cls._mutate(g_a, n_mut=32)
        g_b = cls._cds(502)
        g_c = cls._cds(503)
        g_d = cls._cds(504)

        seqs = [g_a, g_b, g_c, g_a_hom, g_b, g_d]
        ids = [b"p1_0", b"p1_1", b"p1_2", b"p2_0", b"p2_1", b"p2_2"]
        starts = np.array([100, 600, 1100, 100, 600, 1100], dtype=np.int32)
        ends = starts + np.array([len(s) for s in seqs], dtype=np.int32)
        strands = np.array([1, 1, -1, 1, 1, 1], dtype=np.int8)
        orfs = Orfs(
            intervals=Intervals(starts, ends, strands),
            seqs=Seqs.from_parts(ids, seqs),
            contig_indices=np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32),
            is_partial=np.zeros(6, dtype=np.bool_),
        )
        return orfs.to_genomes(
            n_contigs=2,
            contig_lengths=np.array([1800, 1800], dtype=np.int32),
            circular=np.array([True, True], dtype=np.bool_),
            genome_offsets=np.array([0, 3, 6], dtype=np.uint32),
            names=np.array([b"pl_alpha", b"pl_beta"], dtype="|S8"),
        )

    @classmethod
    def make_pan(cls) -> PanPlasmids:
        return Compactor()(cls.make_genomes())


class TestPanTablesAndVisualizer:
    def test_to_tables_modes_and_row_views(self) -> None:
        pan = VizFixtureBuilder.make_pan()

        pts_pan, lnk_pan = GraphTables.from_pan(pan, mode="pan", include_homology=True)
        assert isinstance(pts_pan, PanPoints)
        assert isinstance(lnk_pan, PanLinks)
        assert len(pts_pan) == pan.num_proteins
        assert isinstance(pts_pan[0], PanPoint)
        assert isinstance(lnk_pan[0], PanLink)
        assert np.all(pts_pan.plasmid_ids == -1)
        kinds_pan = set(lnk_pan.kinds.astype(str).tolist())
        assert "synteny" in kinds_pan
        assert "homology" in kinds_pan

        _, lnk_no_hom = GraphTables.from_pan(pan, mode="pan", include_homology=False)
        assert set(lnk_no_hom.kinds.astype(str).tolist()) == {"synteny"}

        pts_coll, lnk_coll = GraphTables.from_pan(pan, mode="collapsed", min_similarity=0.50)
        assert len(pts_coll) < len(pts_pan)
        assert len(lnk_coll) > 0

        pts_con, lnk_con = GraphTables.from_pan(pan, mode="constellation", min_similarity=0.50)
        assert len(pts_con) == len(pan) + len(pts_coll)
        assert pts_con.plasmid_ids[: len(pan)].tolist() == [0, 1]
        assert np.all(pts_con.plasmid_ids[len(pan) :] == -1)
        assert np.all(lnk_con.sources < len(pan))
        assert np.all(lnk_con.targets >= len(pan))
        assert set(lnk_con.kinds.astype(str).tolist()) <= {"backbone", "cargo"}

        pts_pl, lnk_pl = GraphTables.from_pan(pan, mode="plasmids", min_similarity=0.50, include_homology=True)
        assert len(pts_pl) == pan.total_nodes
        assert set(pts_pl.plasmid_ids.tolist()) == {0, 1}
        assert "synteny" in set(lnk_pl.kinds.astype(str).tolist())
        assert "homology" in set(lnk_pl.kinds.astype(str).tolist())

        bad_mode: Any = "unknown"
        with pytest.raises(ValueError, match="Unsupported table projection mode"):
            GraphTables.from_pan(pan, mode=bad_mode)

    def test_visualizer_arrow_parquet_and_cosmograph_widget(self, tmp_path: Path) -> None:
        pan = VizFixtureBuilder.make_pan()
        viz = Visualizer(mode="pan", include_homology=True)

        p_tbl, l_tbl = viz.to_arrow(pan)
        assert isinstance(p_tbl, pa.Table)
        assert isinstance(l_tbl, pa.Table)
        assert p_tbl.num_rows == pan.num_proteins
        assert pa.types.is_string(p_tbl.schema.field("labels").type)
        assert pa.types.is_string(l_tbl.schema.field("kinds").type)
        assert all("\x00" not in s for s in p_tbl["labels"].to_pylist())
        assert all("\x00" not in s for s in l_tbl["kinds"].to_pylist())
        assert set(l_tbl["kinds"].to_pylist()) <= {"synteny", "homology"}

        p_path, l_path = viz.write_parquet(pan, tmp_path / "cosmo", prefix="incn")
        assert p_path.name == "incn_points.parquet"
        assert l_path.name == "incn_links.parquet"
        assert pq.read_table(p_path).equals(p_tbl)
        assert pq.read_table(l_path).equals(l_tbl)

        widget = viz(pan, show_labels=True)
        assert widget._ipc_points is not None
        assert widget._ipc_links is not None
        assert len(widget._ipc_points) > 0
        assert len(widget._ipc_links) > 0
        assert widget.point_color_by == "conservations"
        assert widget.link_color_by == "kinds"
        assert widget.show_labels is True

    def test_stage_auto_detection_stage1_quotient_and_max_ring_guard(self, tmp_path: Path) -> None:
        genomes = VizFixtureBuilder.make_genomes()
        s1_path = tmp_path / "stage1.bacz"
        genomes.save(s1_path)

        insp1 = Visualizer().inspect(s1_path)
        assert insp1.stage == "stage1"
        assert insp1.batch_type == "Genomes"
        assert insp1.default_view == "plasmids"
        assert list(insp1.views.keys()) == ["plasmids", "pan"]
        pl_spec = insp1.views["plasmids"]
        assert pl_spec.points.num_rows == genomes.total_nodes
        assert {"synteny", "homology"} <= set(pl_spec.links["kinds"].to_pylist())
        assert insp1.views["pan"].points.num_rows == 5

        with pytest.raises(ValueError, match="Stage-2 PanPlasmids"):
            Visualizer(mode="collapsed").inspect(s1_path)

        insp1_con = Visualizer(mode="constellation").inspect(s1_path)
        assert insp1_con.default_view == "constellation"
        c1_spec = insp1_con.views["constellation"]
        assert c1_spec.points.num_rows == len(genomes) + 5
        assert c1_spec.aa_ids[: len(genomes)].tolist() == [0xFFFFFFFF, 0xFFFFFFFF]

        pan = Compactor()(genomes)
        q_coll = pan.collapse(min_similarity=0.50)
        q_path = tmp_path / "quotient.bacz"
        q_coll.save(q_path)
        insp_q = Visualizer().inspect(q_path)
        assert insp_q.stage == "quotient"
        assert insp_q.default_view == "quotient"
        assert insp_q.views["quotient"].points.num_rows == q_coll.total_nodes

        guarded = Visualizer(mode="auto", max_ring_orfs=2).inspect(pan)
        assert "plasmids" not in guarded.views
        assert list(guarded.views.keys()) == ["pan", "collapsed", "constellation"]
        assert len(guarded.notes) == 1
        assert guarded.views["constellation"].aa_ids[: len(pan)].tolist() == [0xFFFFFFFF, 0xFFFFFFFF]

        explicit = Visualizer(mode="plasmids", max_ring_orfs=2).inspect(pan)
        assert list(explicit.views.keys()) == ["plasmids"]

    def test_standalone_html_arrow_ipc_and_ephemeral_server(self, tmp_path: Path) -> None:
        pan = VizFixtureBuilder.make_pan()
        s2_path = tmp_path / "stage2.bacz"
        pan.save(s2_path)

        html_path = tmp_path / "pan.html"
        doc = Visualizer(min_similarity=0.50).to_html(s2_path, output=html_path)
        assert html_path.is_file()
        assert "Stage 2 · PanPlasmids" in doc
        assert doc.lower().count("</script>") == 1

        m = re.search(r"const PAYLOAD = (\{.*?\});\n", doc)
        assert m is not None
        payload = json.loads(m.group(1))
        assert payload["default_view"] == "pan"
        assert payload["view_order"] == ["pan", "collapsed", "constellation", "plasmids"]
        pan_v = payload["views"]["pan"]
        decoded_pts = pa.ipc.open_stream(base64.b64decode(pan_v["points_b64"])).read_all()
        decoded_lnk = pa.ipc.open_stream(base64.b64decode(pan_v["links_all_b64"])).read_all()
        assert decoded_pts.num_rows == pan.num_proteins
        assert decoded_lnk.num_rows == pan_v["n_links"]
        assert pan_v["has_homology"] is True

        fetched: dict[str, Any] = {}

        def _hit_server(url: str) -> None:
            def _worker() -> None:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    fetched["status"] = resp.status
                    fetched["body"] = resp.read().decode("utf-8")
                req = urllib.request.Request(f"{url}__plong_ready", data=b"1", method="POST")
                with urllib.request.urlopen(req, timeout=5) as beacon:
                    fetched["beacon_status"] = beacon.status

            threading.Thread(target=_worker, daemon=True).start()

        srv = Visualizer().serve(pan, open_browser=False, startup_timeout_s=5.0, on_listen=_hit_server)
        assert srv["ready_received"] is True
        assert srv["detected_stage"] == "stage2"
        assert fetched["status"] == 200
        assert 'id="cosmo-root"' in fetched["body"]
        assert fetched["beacon_status"] == 204

    def test_stage3_comparisons_viz_auto_detection_html_and_parquet(self, tmp_path: Path) -> None:
        pan = VizFixtureBuilder.make_pan()
        cmp_batch = Comparator(min_prefilter_sim=0.0, min_gain=0.0)(pan)
        s3_path = tmp_path / "stage3.bacz"
        cmp_batch.save(s3_path)

        insp = Visualizer().inspect(s3_path)
        assert insp.stage == "stage3"
        assert insp.batch_type == "PlasmidComparisons"
        assert insp.default_view == "backbone"
        assert list(insp.views.keys()) == ["backbone", "cargo", "outbreak"]
        assert insp.views["backbone"].points.num_rows == len(pan)
        assert insp.views["backbone"].links.num_rows >= 1

        with pytest.raises(ValueError, match="Stage-3 PlasmidComparisons"):
            Visualizer(mode="pan").inspect(s3_path)
        with pytest.raises(ValueError, match="Stage-3 PlasmidComparisons"):
            Visualizer(mode="backbone").inspect(pan)

        html_out = tmp_path / "stage3.html"
        doc = Visualizer().to_html(s3_path, output=html_out)
        assert html_out.is_file()
        assert "Stage 3 · PlasmidComparisons" in doc
        pts_pq, lnk_pq = Visualizer(mode="backbone").write_parquet(s3_path, tmp_path / "pq", prefix="s3")
        assert pq.read_table(pts_pq).num_rows == len(pan)
        assert pq.read_table(lnk_pq).num_rows == insp.views["backbone"].links.num_rows

    def test_stage4_clusters_viz_auto_detection_html_and_parquet(self, tmp_path: Path) -> None:
        pan = VizFixtureBuilder.make_pan()
        cmp_batch = Comparator(min_prefilter_sim=0.0, min_gain=0.0)(pan)
        clusters = Clusterer()(cmp_batch)
        s4_path = tmp_path / "stage4.bacz"
        clusters.save(s4_path)

        insp = Visualizer().inspect(s4_path)
        assert insp.stage == "stage4"
        assert insp.batch_type == "PlasmidClusters"
        assert insp.default_view == "communities"
        assert list(insp.views.keys()) == ["communities", "subtypes", "outbreaks"]
        assert insp.views["communities"].points.num_rows == len(pan)
        assert insp.views["communities"].point_color_by == "community_ids"

        with pytest.raises(ValueError, match="Stage-4 PlasmidClusters"):
            Visualizer(mode="pan").inspect(s4_path)
        with pytest.raises(ValueError, match="Stage-4 PlasmidClusters"):
            Visualizer(mode="communities").inspect(pan)

        html_out = tmp_path / "stage4.html"
        doc = Visualizer().to_html(s4_path, output=html_out)
        assert html_out.is_file() and "Stage 4 · PlasmidClusters" in doc
        pts_pq, _ = Visualizer(mode="subtypes").write_parquet(s4_path, tmp_path / "pq4", prefix="s4")
        assert pq.read_table(pts_pq).num_rows == len(pan)
