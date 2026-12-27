r"""End-to-end CLI tests for `plong` (`pyclio` `Extract`, `Compact`, `Viz`, and `Info` commands)."""

import json
from pathlib import Path

import numpy as np
import pytest
from baclib.seq.genome import Genomes

from plong.cli import App
from plong.cluster import PlasmidClusters
from plong.compact import PanPlasmids
from plong.compare import PlasmidComparisons


class CliFixtureBuilder:
    r"""Minimal coding plasmid FASTA fixture builder for CLI tests."""

    _SD: bytes = b"AAGGAGGTGATAA"
    _SPACER: bytes = b"GCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT" * 2
    _ORF_A: bytes = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    _ORF_B: bytes = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"

    @classmethod
    def write_sample_fasta(cls, path: Path) -> None:
        seq = cls._SPACER + cls._SD + cls._ORF_A + cls._SPACER + cls._SD + cls._ORF_B + cls._SPACER
        path.write_bytes(b">plasmid_1\n" + seq + b"\n>plasmid_2\n" + seq + b"\n")


class TestPlongCli:
    def test_app_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="static CLI namespace"):
            App()

    def test_info_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        App.main(["info"])
        assert "plong" in capsys.readouterr().out

        with pytest.raises(SystemExit) as ver_exc:
            App.main(["--version"])
        assert ver_exc.value.code == 0
        assert "plong" in capsys.readouterr().out

        App.main(["info", "--json"])
        payload = json.loads(capsys.readouterr().out.strip())
        assert payload["ok"] is True
        assert payload["messages"] == []
        assert payload["result"]["name"] == "plong"

    def test_extract_schema_and_dry_run(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        fa = tmp_path / "input.fna"
        out = tmp_path / "out.bacz"
        CliFixtureBuilder.write_sample_fasta(fa)

        with pytest.raises(SystemExit) as exc_info:
            App.main(["extract", "--schema"])
        assert exc_info.value.code == 0
        schema_out = json.loads(capsys.readouterr().out.strip())
        assert "parameters" in schema_out or "properties" in json.dumps(schema_out)

        App.main(["extract", str(fa), "-o", str(out), "--topology", "circular", "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out.strip())
        assert dry["ok"] is True
        assert not out.exists()

    def test_extract_end_to_end_json_and_per_file(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        in_dir = tmp_path / "cohort"
        in_dir.mkdir()
        fa1 = in_dir / "bin_one.fna"
        CliFixtureBuilder.write_sample_fasta(fa1)

        out_rec = tmp_path / "by_rec.bacz"
        App.main(["extract", str(fa1), "-o", str(out_rec), "-t", "circular", "--json"])
        env = json.loads(capsys.readouterr().out.strip())
        assert env["ok"] is True
        res = env["result"]
        assert res["n_plasmids"] == 2
        assert res["n_circular"] == 2
        assert res["n_orfs"] == 4
        assert out_rec.is_file()

        loaded = Genomes.load(out_rec)
        assert len(loaded) == 2
        assert loaded.total_nodes == 4

        out_file = tmp_path / "by_file.bacz"
        App.main(["extract", str(in_dir), "-o", str(out_file), "--per-file", "--json"])
        env_file = json.loads(capsys.readouterr().out.strip())
        assert env_file["ok"] is True
        assert env_file["result"]["n_plasmids"] == 1
        assert Genomes.load(out_file).names.tolist() == [b"bin_one"]

        out_meta = tmp_path / "meta.bacz"
        App.main(["extract", str(fa1), "-o", str(out_meta), "-t", "circular", "--meta", "--json"])
        env_meta = json.loads(capsys.readouterr().out.strip())
        assert env_meta["ok"] is True
        assert Genomes.load(out_meta).total_nodes == 4

        out_stream = tmp_path / "stream.bacz"
        App.main(
            ["extract", str(fa1), "-o", str(out_stream), "-t", "circular", "--meta", "--batch-size", "1", "--json"]
        )
        env_st = json.loads(capsys.readouterr().out.strip())
        assert env_st["ok"] is True
        assert env_st["result"]["n_plasmids"] == 2
        assert env_st["result"]["n_orfs"] == 4
        st_g, mt_g = Genomes.load(out_stream), Genomes.load(out_meta)
        assert st_g.names.tolist() == mt_g.names.tolist()
        assert np.array_equal(st_g.contig_indices, mt_g.contig_indices)
        assert np.array_equal(st_g.node_offsets, mt_g.node_offsets)
        assert np.array_equal(st_g.edge_targets, mt_g.edge_targets)
        assert st_g.intervals == mt_g.intervals
        assert np.array_equal(st_g.seqs.seqs, mt_g.seqs.seqs)

        with pytest.raises(ValueError, match="requires --meta"):
            App.main(["extract", str(fa1), "-o", str(tmp_path / "bad_stream.bacz"), "--batch-size", "1"])
        capsys.readouterr()

    def test_compact_schema_dry_run_and_incremental(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fa1 = tmp_path / "cohort1.fna"
        CliFixtureBuilder.write_sample_fasta(fa1)
        g_bacz = tmp_path / "genomes.bacz"
        App.main(["extract", str(fa1), "-o", str(g_bacz), "-t", "circular", "--json"])
        capsys.readouterr()

        with pytest.raises(SystemExit) as exc_info:
            App.main(["compact", "--schema"])
        assert exc_info.value.code == 0
        schema_out = json.loads(capsys.readouterr().out.strip())
        assert "parameters" in schema_out or "properties" in json.dumps(schema_out)

        dry_out = tmp_path / "dry.bacz"
        App.main(["compact", str(g_bacz), "-o", str(dry_out), "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out.strip())
        assert dry["ok"] is True
        assert not dry_out.exists()

        pan_from_bacz = tmp_path / "pan_from_bacz.bacz"
        App.main(["compact", str(g_bacz), "-o", str(pan_from_bacz), "--json"])
        env_b = json.loads(capsys.readouterr().out.strip())
        assert env_b["ok"] is True
        assert env_b["result"]["n_plasmids"] == 2
        assert env_b["result"]["n_orfs"] == 4
        assert env_b["result"]["n_alleles"] == 2
        assert pan_from_bacz.is_file()

        pan_from_fa = tmp_path / "pan_from_fa.bacz"
        App.main(["compact", str(fa1), "-o", str(pan_from_fa), "-t", "circular", "--json"])
        env_f = json.loads(capsys.readouterr().out.strip())
        assert env_f["ok"] is True
        assert PanPlasmids.load(pan_from_fa) == PanPlasmids.load(pan_from_bacz)

        fa2 = tmp_path / "cohort2.fna"
        seq = CliFixtureBuilder._SPACER + CliFixtureBuilder._SD + CliFixtureBuilder._ORF_A + CliFixtureBuilder._SPACER
        fa2.write_bytes(b">plasmid_2\n" + seq + b"\n>plasmid_3\n" + seq + b"\n")
        pan_inc = tmp_path / "pan_inc.bacz"
        App.main(
            [
                "compact",
                str(fa2),
                "-o",
                str(pan_inc),
                "-b",
                str(pan_from_bacz),
                "--on-duplicate",
                "skip",
                "-t",
                "circular",
                "--json",
            ]
        )
        env_inc = json.loads(capsys.readouterr().out.strip())
        assert env_inc["ok"] is True
        assert env_inc["result"]["n_plasmids"] == 3
        assert PanPlasmids.load(pan_inc).names.tolist() == [b"plasmid_1", b"plasmid_2", b"plasmid_3"]

    def test_viz_cli_auto_detects_genomes_and_pan(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fa = tmp_path / "cohort.fna"
        CliFixtureBuilder.write_sample_fasta(fa)
        g_bacz = tmp_path / "genomes.bacz"
        pan_bacz = tmp_path / "pan.bacz"
        App.main(["extract", str(fa), "-o", str(g_bacz), "-t", "circular", "--json"])
        App.main(["compact", str(g_bacz), "-o", str(pan_bacz), "--json"])
        capsys.readouterr()

        with pytest.raises(SystemExit) as exc_info:
            App.main(["viz", "--schema"])
        assert exc_info.value.code == 0
        schema_out = json.loads(capsys.readouterr().out.strip())
        assert "parameters" in schema_out or "properties" in json.dumps(schema_out)

        dry_html = tmp_path / "dry.html"
        App.main(["viz", str(g_bacz), "-o", str(dry_html), "--no-open", "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out.strip())
        assert dry["ok"] is True
        assert not dry_html.exists()

        g_html = tmp_path / "genomes.html"
        pq_dir = tmp_path / "parquet"
        App.main(["viz", str(g_bacz), "-o", str(g_html), "--parquet-dir", str(pq_dir), "--no-open", "--json"])
        env1 = json.loads(capsys.readouterr().out.strip())
        assert env1["ok"] is True
        res1 = env1["result"]
        assert res1["detected_kind"] == "genomes"
        assert res1["default_view"] == "plasmids"
        assert res1["views"] == ["plasmids", "pan"]
        assert g_html.is_file()
        assert (pq_dir / "genomes_points.parquet").is_file()
        assert (pq_dir / "genomes_links.parquet").is_file()

        pan_html = tmp_path / "pan.html"
        App.main(["viz", str(pan_bacz), "-o", str(pan_html), "--no-open", "--json"])
        env2 = json.loads(capsys.readouterr().out.strip())
        assert env2["ok"] is True
        res2 = env2["result"]
        assert res2["detected_kind"] == "pan"
        assert res2["default_view"] == "pan"
        assert "collapsed" in res2["views"]
        assert "constellation" in res2["views"]
        assert pan_html.is_file()

    def test_compare_cli_and_comparisons_clusters_viz(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        fa = tmp_path / "cohort.fna"
        CliFixtureBuilder.write_sample_fasta(fa)
        pan_bacz = tmp_path / "pan.bacz"
        App.main(["compact", str(fa), "-o", str(pan_bacz), "-t", "circular", "--json"])
        capsys.readouterr()

        with pytest.raises(SystemExit) as exc_info:
            App.main(["compare", "--schema"])
        assert exc_info.value.code == 0
        schema_out = json.loads(capsys.readouterr().out.strip())
        assert "parameters" in schema_out or "properties" in json.dumps(schema_out)

        dry_bacz = tmp_path / "dry_cmp.bacz"
        App.main(["compare", str(pan_bacz), "-o", str(dry_bacz), "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out.strip())
        assert dry["ok"] is True
        assert not dry_bacz.exists()

        cmp_bacz = tmp_path / "comparisons.bacz"
        App.main(["compare", str(pan_bacz), "-o", str(cmp_bacz), "--json"])
        env = json.loads(capsys.readouterr().out.strip())
        assert env["ok"] is True
        res = env["result"]
        assert res["n_plasmids"] == 2
        assert res["n_pairs"] == 1
        assert res["n_identical_pairs"] == 1
        assert res["stored_alignments"] == 2
        loaded = PlasmidComparisons.load(cmp_bacz)
        assert len(loaded) == 1
        assert loaded[0].decomp.backbone_sim == pytest.approx(1.0, abs=1e-4)

        cmp_q = tmp_path / "comparisons_noaln.bacz"
        App.main(["compare", str(pan_bacz), "-o", str(cmp_q), "-q", "plasmid_1", "--no-alignments", "--json"])
        env_q = json.loads(capsys.readouterr().out.strip())
        assert env_q["ok"] is True
        assert env_q["result"]["n_pairs"] == 1
        assert env_q["result"]["stored_alignments"] == 0

        cmp_html = tmp_path / "comparisons.html"
        App.main(["viz", str(cmp_bacz), "-o", str(cmp_html), "--no-open", "--json"])
        env_v = json.loads(capsys.readouterr().out.strip())
        assert env_v["ok"] is True
        assert env_v["result"]["detected_kind"] == "comparisons"
        assert env_v["result"]["default_view"] == "backbone"
        assert env_v["result"]["views"] == ["backbone", "cargo", "outbreak"]
        assert cmp_html.is_file()

        cl_bacz = tmp_path / "clusters.bacz"
        App.main(["cluster", str(cmp_bacz), "-o", str(cl_bacz), "--json"])
        env_c = json.loads(capsys.readouterr().out.strip())
        assert env_c["ok"] is True
        assert env_c["result"]["n_plasmids"] == 2
        assert env_c["result"]["n_communities"] == 1
        assert env_c["result"]["n_subtypes"] == 1
        assert env_c["result"]["n_outbreaks"] == 1
        assert env_c["result"]["n_hubs"] == 0
        assert len(PlasmidClusters.load(cl_bacz)) == 1

        App.main(
            [
                "cluster",
                str(cmp_bacz),
                "-o",
                str(tmp_path / "dry4.bacz"),
                "--max-subtype-indels",
                "4",
                "--dry-run",
                "--json",
            ]
        )
        env_dry4 = json.loads(capsys.readouterr().out.strip())
        assert env_dry4["ok"] is True

        cl_html = tmp_path / "clusters.html"
        App.main(["viz", str(cl_bacz), "-o", str(cl_html), "--no-open", "--json"])
        env_v4 = json.loads(capsys.readouterr().out.strip())
        assert env_v4["ok"] is True
        assert env_v4["result"]["detected_kind"] == "clusters"
        assert env_v4["result"]["views"] == ["communities", "subtypes", "outbreaks"]
        assert cl_html.is_file()
