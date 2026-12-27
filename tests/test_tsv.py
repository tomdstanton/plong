r"""Tests for `plong.tsv` writers (`PlongTsv` and archive-specific `TsvWriter` subclasses) and `plong tsv` CLI."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from baclib.interval import Intervals, Strand
from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.io.zstd import SeekableZstd
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs

from plong.cli import App
from plong.cluster import Clusterer, PlasmidClusterFlags, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor, Plasmids
from plong.search import Searcher, SearchHitFlags, SearchHits
from plong.tsv import (
    ClustersTsvWriter,
    ComparisonsTsvWriter,
    PanPlasmidsTsvWriter,
    PlasmidsTsvWriter,
    PlongTsv,
    SearchHitsTsvWriter,
)


class _TsvFixtures:
    """Compact synthetic plasmid cohort spanning all archive types plus search hits."""

    _SD: bytes = b"AAGGAGGTGATAA"
    _SPACER: bytes = b"GCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT" * 2
    _ORFS: tuple[bytes, ...] = (
        b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA",
        b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA",
        b"ATG" + (b"AAAGACCTGATCGTTGCTGAAATCAAAGCTGACCTGGTTGAAGCTATCAAACTGGAAGCT" * 8) + b"TAA",
        b"ATG" + (b"CGTATCAAAGCTGAAGTTGACCTGGTTAAAGAAATCCTGAAAGCTGCTGACGAAATCAAA" * 8) + b"TAA",
    )

    @classmethod
    def make_dna(cls, indices: tuple[int, ...]) -> bytes:
        parts = [cls._SPACER]
        for idx in indices:
            parts.extend((cls._SD, cls._ORFS[idx], cls._SPACER))
        return b"".join(parts)

    @classmethod
    def build_all(cls) -> tuple[Seqs, Plasmids, PanPlasmids, PlasmidComparisons, PlasmidClusters, SearchHits]:
        seqs = Seqs.from_parts(
            [
                b"p_a1 [topology=circular]",
                b"p_a2 [topology=circular]",
                b"p_frag [topology=linear]",
                b"p_b1 [topology=circular]",
            ],
            [
                cls.make_dna((0, 1, 2, 3)),
                cls.make_dna((0, 1, 2, 3)),
                cls.make_dna((0, 1)),
                cls.make_dna((2, 3)),
            ],
        )
        ext = Extractor(gene_finder=GeneFinder(meta=True), circular=None)
        genomes = ext(seqs)
        pan = Compactor()(genomes)
        comps = Comparator(min_prefilter_sim=0.0, min_gain=0.0)(pan)
        clusters = Clusterer(min_backbone_sim=0.30, fragment_containment=0.50)(comps)
        hits = Searcher(min_prefilter_sim=0.0, min_gain=0.0)(genomes, pan)
        return seqs, genomes, pan, comps, clusters, hits


class TestPlongTsvWriters:
    """Verify all five `plong` TSV writers, secondary tables, formatting, and error handling."""

    def test_all_five_writers_and_secondary_tables(self) -> None:
        _, genomes, pan, comps, clusters, hits = _TsvFixtures.build_all()

        # Genomes: plasmids + orfs
        s1_pl = PlasmidsTsvWriter.to_bytes(genomes).decode().splitlines()
        assert s1_pl[0] == "plasmid\tlength_bp\tgene_count\tis_circular"
        assert len(s1_pl) == 1 + len(genomes)
        assert s1_pl[1].startswith("p_a1\t") and s1_pl[1].endswith("\ttrue")
        assert s1_pl[3].startswith("p_frag\t") and s1_pl[3].endswith("\tfalse")

        s1_orf = PlasmidsTsvWriter.to_bytes(genomes, table="orfs").decode().splitlines()
        assert s1_orf[0] == "plasmid\torf_id\tcontig_index\tstart\tend\tstrand\tlength_bp\tis_partial"
        assert len(s1_orf) == 1 + genomes.total_nodes
        assert s1_orf[1].split("\t")[5] in ("+", "-")

        # PanPlasmids: plasmids + proteins
        s2_pl = PanPlasmidsTsvWriter.to_bytes(pan).decode().splitlines()
        assert s2_pl[0] == "plasmid\tlength_bp\tgene_count\tis_circular\tbackbone_mass\tcargo_mass"
        assert len(s2_pl) == 1 + len(pan)

        s2_pr = PanPlasmidsTsvWriter.to_bytes(pan, table="proteins").decode().splitlines()
        assert (
            s2_pr[0]
            == "protein_id\trepresentative_id\tlength_aa\tplasmid_count\tcopy_count\tconservation\thomolog_count"
        )
        assert len(s2_pr) == 1 + pan.num_proteins

        # PlasmidComparisons: comparisons
        s3 = ComparisonsTsvWriter.to_bytes(comps).decode().splitlines()
        assert s3[0].startswith("query\ttarget\tquery_length_bp\t") and s3[0].endswith("\tani\tflags")
        assert len(s3) == 1 + len(comps)
        # Identical p_a1 vs p_a2 pair has IDENTICAL_ALLELES flag and finite/NA dN/dS handling
        a1_a2 = [ln.split("\t") for ln in s3[1:] if ln.startswith("p_a1\tp_a2\t")]
        assert len(a1_a2) == 1 and "IDENTICAL_ALLELES" in a1_a2[0][-1]

        # PlasmidClusters: assignments + communities + edges
        s4_asg = ClustersTsvWriter.to_bytes(clusters).decode().splitlines()
        assert s4_asg[0] == (
            "plasmid\tlength_bp\tgene_count\tis_circular\tcommunity_id\tcommunity_rep\t"
            "subtype_id\tsubtype_rep\toutbreak_id\toutbreak_rep\tparent_plasmid\tflags"
        )
        assert len(s4_asg) == 1 + clusters.num_plasmids
        by_name = {ln.split("\t")[0]: ln.split("\t") for ln in s4_asg[1:]}
        assert by_name["p_a1"][10] == "NA"
        assert "COMMUNITY_REP" in by_name["p_a1"][11] or "COMMUNITY_REP" in by_name["p_a2"][11]
        if int(clusters.assignments.parent_indices[2]) >= 0:
            assert by_name["p_frag"][10] in ("p_a1", "p_a2")
            assert "FRAGMENT" in by_name["p_frag"][11]

        s4_comm = ClustersTsvWriter.to_bytes(clusters, table="communities").decode().splitlines()
        assert (
            s4_comm[0]
            == "community_id\trepresentative\tmember_count\tn_subtypes\tn_outbreaks\tmean_sim\tflags\tmembers"
        )
        assert len(s4_comm) == 1 + len(clusters)
        assert "," in s4_comm[1].split("\t")[-1]

        s4_edge = ClustersTsvWriter.to_bytes(clusters, table="edges").decode().splitlines()
        assert s4_edge[0] == (
            "source\ttarget\tmatched_genes\tbackbone_sim\tcontainment\tcargo_sim\t"
            "synteny_sim\tinversions\tnt_diffs\tds\tani\tflags"
        )
        assert len(s4_edge) == 1 + len(clusters.edges)

        # Search hits
        sh = SearchHitsTsvWriter.to_bytes(hits).decode().splitlines()
        assert sh[0].startswith("query\ttarget\tquery_length_bp\t") and sh[0].endswith("\tani\tflags")
        assert len(sh) == 1 + len(hits)
        assert any("PLASMID_HIT" in ln.split("\t")[-1] for ln in sh[1:])

    def test_columns_formatting_na_flags_and_errors(self) -> None:
        _, genomes, pan, comps, clusters, hits = _TsvFixtures.build_all()

        # Column subsetting, reordering, header=False, custom precision & na_rep
        sub_lines = (
            ComparisonsTsvWriter.to_bytes(
                comps,
                columns=["flags", "ani", "target", "query"],
                header=False,
                float_precision=2,
                na_rep=b".",
            )
            .decode()
            .splitlines()
        )
        assert len(sub_lines) == len(comps)
        first_cols = sub_lines[0].split("\t")
        assert len(first_cols) == 4 and first_cols[2] != "target"

        # Explicit NaN -> NA / custom na_rep and 0-flag -> NONE
        mod_div = comps.divergences
        nan_dn = mod_div.dn.copy()
        nan_dn[0] = np.float32(np.nan)
        nan_comps = PlasmidComparisons(
            query_indices=comps.query_indices[:1],
            target_indices=comps.target_indices[:1],
            matched_genes=comps.matched_genes[:1],
            flags=np.array([0], dtype=np.uint8),
            decomps=comps.decomps[:1],
            divergences=type(mod_div)(
                aligned_codons=mod_div.aligned_codons[:1],
                nt_diffs=mod_div.nt_diffs[:1],
                indel_bp=mod_div.indel_bp[:1],
                syn_diffs=mod_div.syn_diffs[:1],
                nonsyn_diffs=mod_div.nonsyn_diffs[:1],
                dn=nan_dn[:1],
                ds=mod_div.ds[:1],
                anis=mod_div.anis[:1],
            ),
            query_nodes=comps.query_nodes[: int(comps.lengths[0])],
            target_nodes=comps.target_nodes[: int(comps.lengths[0])],
            offsets=np.array([0], dtype=np.int32),
            lengths=comps.lengths[:1],
            plasmids=comps.plasmids,
        )
        row = ComparisonsTsvWriter.to_bytes(nan_comps, columns=["dn", "flags"], na_rep="MISSING").decode().splitlines()
        assert row == ["dn\tflags", "MISSING\tNONE"]

        # Multi-bit IntFlag pipe formatting
        all_bits = np.array([int(PlasmidClusterFlags.COMMUNITY_REP | PlasmidClusterFlags.SUBTYPE_REP)], dtype=np.uint8)
        assert ClustersTsvWriter.format_flags(all_bits, PlasmidClusterFlags) == [b"COMMUNITY_REP|SUBTYPE_REP"]
        hit_bits = np.array([0, int(SearchHitFlags.PLASMID_HIT | SearchHitFlags.QUERY_IN_DB)], dtype=np.uint8)
        assert SearchHitsTsvWriter.format_flags(hit_bits, SearchHitFlags) == [b"NONE", b"PLASMID_HIT|QUERY_IN_DB"]

        # Validation errors
        with pytest.raises(ValueError, match="Unsupported table"):
            PlasmidsTsvWriter.to_bytes(genomes, table="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported table"):
            PanPlasmidsTsvWriter.to_bytes(pan, table="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported table"):
            ClustersTsvWriter.to_bytes(clusters, table="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown column"):
            SearchHitsTsvWriter.to_bytes(hits, columns=["query", "not_a_col"])
        with pytest.raises(ValueError, match="Empty column name"):
            PlongTsv.parse_columns(["query,,target"])


class TestPlongTsvExportAndCli:
    """Verify `PlongTsv.export` streaming, empty stores, compression, and `plong tsv` CLI."""

    def test_streaming_empty_store_compression_and_generic_batch(self, tmp_path: Path) -> None:
        _, genomes, pan, _, clusters, hits = _TsvFixtures.build_all()

        # Multi-Row-Group SearchHits .bacz
        hits_path = tmp_path / "streamed_hits.bacz"
        with BaczWriter(hits_path, SearchHits, row_group_size=4) as bw:
            bw.write(hits)
        with BatchStore.open(hits_path, SearchHits) as st:
            assert st.n_row_groups >= 2
            full_hits = st.to_batch()

        # Streamed .tsv.gz and .tsv.zst match in-memory serialization exactly (single header!)
        gz_out = tmp_path / "out" / "hits.tsv.gz"
        zst_out = tmp_path / "out" / "hits.tsv.zst"
        expected = SearchHitsTsvWriter.to_bytes(full_hits)
        res_gz = PlongTsv.export(hits_path, gz_out)
        res_zst = PlongTsv.export(hits_path, zst_out)
        assert res_gz["batch_type"] == "SearchHits" and res_gz["table"] == "hits"
        assert res_zst["bytes_written"] == len(expected)
        assert gzip.decompress(gz_out.read_bytes()) == expected
        assert bytes(SeekableZstd.decompress_file(zst_out)) == expected

        # Empty 0-row SearchHits .bacz still emits header line
        empty_path = tmp_path / "empty_hits.bacz"
        SearchHits.empty().save(empty_path)
        empty_tsv = tmp_path / "empty.tsv"
        PlongTsv.export(empty_path, empty_tsv)
        assert empty_tsv.read_text().splitlines() == ["\t".join(SearchHitsTsvWriter.COLUMNS)]

        # Shared-catalog tables (proteins, assignments) export exact counts
        pan_path, cl_path = tmp_path / "pan.bacz", tmp_path / "clusters.bacz"
        pan.save(pan_path)
        clusters.save(cl_path)
        prot_tsv, asg_tsv = tmp_path / "proteins.tsv", tmp_path / "assignments.tsv"
        PlongTsv.export(pan_path, prot_tsv, table="proteins")
        PlongTsv.export(cl_path, asg_tsv, table="assignments")
        assert len(prot_tsv.read_text().splitlines()) == 1 + pan.num_proteins
        assert len(asg_tsv.read_text().splitlines()) == 1 + clusters.num_plasmids

        # Generic baclib Batch fallback (Intervals)
        ivs = Intervals(
            starts=np.array([10, 50], dtype=np.int32),
            ends=np.array([40, 90], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        ivs_bacz, ivs_tsv = tmp_path / "ivs.bacz", tmp_path / "ivs.tsv"
        ivs.save(ivs_bacz)
        res_ivs = PlongTsv.export(ivs_bacz, ivs_tsv)
        assert res_ivs["batch_type"] == "Intervals" and res_ivs["table"] == "default"
        assert ivs_tsv.read_text().splitlines() == ["starts\tends\tstrands", "10\t40\t1", "50\t90\t-1"]

        # Unsupported table on archive raises ValueError
        g_path = tmp_path / "genomes.bacz"
        genomes.save(g_path)
        with pytest.raises(ValueError, match="Unsupported table"):
            PlongTsv.export(g_path, tmp_path / "bad.tsv", table="edges")

    def test_cli_tsv_stdout_file_compression_and_json_modes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, _, _, _, clusters, hits = _TsvFixtures.build_all()
        cl_path, hits_path = tmp_path / "clusters.bacz", tmp_path / "hits.bacz"
        clusters.save(cl_path)
        hits.save(hits_path)

        # --schema and --dry-run --json
        with pytest.raises(SystemExit) as s_exc:
            App.main(["tsv", "--schema"])
        assert s_exc.value.code == 0
        schema = json.loads(capsys.readouterr().out)
        assert "table" in schema["properties"] and "columns" in schema["properties"]

        App.main(["tsv", str(hits_path), "--dry-run", "--json"])
        dry = json.loads(capsys.readouterr().out)
        assert dry["ok"] is True and dry["dry_run"] is True

        # Default `-` stdout streaming with comma-separated and repeated `-c`
        App.main(["tsv", str(hits_path), "-c", "query,target", "-c", "ani", "--precision", "3"])
        out_lines = capsys.readouterr().out.splitlines()
        assert out_lines[0] == "query\ttarget\tani"
        assert len(out_lines) == 1 + len(hits)

        # --table communities + --no-header to stdout
        App.main(["tsv", str(cl_path), "-t", "communities", "--no-header"])
        comm_lines = capsys.readouterr().out.splitlines()
        assert len(comm_lines) == len(clusters)

        # -o file.tsv.gz with --json
        gz_out = tmp_path / "cli_hits.tsv.gz"
        App.main(["tsv", str(hits_path), "-o", str(gz_out), "--na", ".", "--json"])
        env_file = json.loads(capsys.readouterr().out)
        assert env_file["ok"] is True and env_file["result"]["table"] == "hits"
        assert gzip.decompress(gz_out.read_bytes()).decode().splitlines()[0].startswith("query\ttarget\t")

        # Default `-o -` with --json captures binary stdout rows inside AgentResult.messages without crashing
        App.main(["tsv", str(cl_path), "-c", "plasmid,community_id", "--json"])
        env_std = json.loads(capsys.readouterr().out)
        assert env_std["ok"] is True and env_std["result"]["output"] == "-"
        stdout_lines = "\n".join(m["text"] for m in env_std["messages"] if m["level"] == "stdout").splitlines()
        assert stdout_lines[0] == "plasmid\tcommunity_id"
        assert len(stdout_lines) == 1 + clusters.num_plasmids
