r"""Unit and empirical integration tests for plasmid gene-order extraction (`plong.extract`)."""

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import GeneNode, Genomes
from baclib.seq.models import Seqs

from plong.extract import Extractor, Plasmid, Plasmids
from plong.io import Archive, StepEvent
from plong.pipeline import PlongPipeline
from plong.workflow import PlongWorkflow

DATA_SEQUENCES = Path(__file__).resolve().parent / "data" / "sequences.fasta"


class SyntheticPlasmidFactory:
    r"""Deterministic synthetic prokaryotic coding plasmid builder for extraction tests."""

    _SD_SPACER: bytes = b"AAGGAGGTGATAA"
    _INTERGENIC_A: bytes = (
        b"GCTAGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT"
        b"ATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCG"
    )
    _BODY_MOTIFS: tuple[bytes, ...] = (
        b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA",
        b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC",
        b"AAAGACCTGATCGTTGCTGAAATCAAAGCTGACCTGGTTGAAGCTATCAAACTGGAAGCT",
    )
    _LOW_SPACER: bytes = b"TAATAGCTGACTAATCATTAATAGCTGACT" * 4
    _LOW_MOTIFS: tuple[bytes, ...] = (
        b"GAAATCTTGAAAGATGTTAACTTCCAAACT" * 2,
        b"GATATTGTTAAAGAATTCACTAATCTGCAA" * 2,
    )
    _HIGH_SPACER: bytes = b"TGACGCCTAGCGCCGCTGACGCCTAGCGCC" * 4
    _HIGH_MOTIFS: tuple[bytes, ...] = (
        b"GCCGAGATCCTGAAGGTGGACGCTACCCGC" * 2,
        b"CTGGACGCGGTGCGCGAGATCAAGACCGCG" * 2,
    )

    @classmethod
    def make_orf(cls, motif_idx: int, repeats: int = 8) -> bytes:
        motif = cls._BODY_MOTIFS[motif_idx % len(cls._BODY_MOTIFS)]
        return b"ATG" + (motif * repeats) + b"TAA"

    @classmethod
    def make_plasmid(cls, n_orfs: int = 4, repeats: int = 8) -> bytes:
        parts: list[bytes] = []
        for i in range(n_orfs):
            parts.append(cls._INTERGENIC_A)
            parts.append(cls._SD_SPACER)
            parts.append(cls.make_orf(i, repeats=repeats))
        parts.append(cls._INTERGENIC_A)
        return b"".join(parts)

    @classmethod
    def make_gc_plasmid(cls, regime: str, n_orfs: int = 8, repeats: int = 12) -> bytes:
        if regime == "mid":
            return cls.make_plasmid(n_orfs=n_orfs, repeats=repeats)
        spacer = cls._HIGH_SPACER if regime == "high" else cls._LOW_SPACER
        parts: list[bytes] = []
        for i in range(n_orfs):
            parts.append(spacer)
            parts.append(cls._SD_SPACER)
            if regime == "high":
                motif = cls._HIGH_MOTIFS[i % len(cls._HIGH_MOTIFS)]
            elif regime == "low_boundary" and i == n_orfs - 1:
                motif = cls._BODY_MOTIFS[0]
            else:
                motif = cls._LOW_MOTIFS[i % len(cls._LOW_MOTIFS)]
            parts.append(b"ATG" + (motif * repeats) + b"TAA")
        parts.append(spacer)
        return b"".join(parts)


class TestExtractorTopologyAndGrouping:
    def test_header_topology_sniffing_and_overrides(self, tmp_path: Path) -> None:
        seq = SyntheticPlasmidFactory.make_plasmid(n_orfs=3)
        fa_path = tmp_path / "mixed.fna"
        fa_path.write_bytes(
            b">p_circ1 length=5000 circular=true\n" + seq + b"\n"
            b">p_circ2 [topology=circular] plasmid\n" + seq + b"\n"
            b">p_lin1 circular=false\n" + seq + b"\n"
            b">p_lin2 [topology=linear]\n" + seq + b"\n"
            b">p_untagged complete sequence\n" + seq + b"\n"
        )

        seqs = Archive.read_fasta(fa_path)
        auto_res = Extractor(circular=None)(seqs)
        assert isinstance(auto_res, Genomes)
        assert len(auto_res) == 5
        assert auto_res.names.tolist() == [b"p_circ1", b"p_circ2", b"p_lin1", b"p_lin2", b"p_untagged"]
        assert auto_res.circular.tolist() == [True, True, False, False, False]
        assert np.all(auto_res.lengths_bp == len(seq))

        forced_circ = Extractor(circular=True)(seqs)
        assert forced_circ.circular.tolist() == [True, True, True, True, True]

        forced_lin = Extractor(circular=False)(seqs)
        assert forced_lin.circular.tolist() == [False, False, False, False, False]

    def test_circular_origin_spanning_orf_recovery(self) -> None:
        raw_ring = SyntheticPlasmidFactory.make_plasmid(n_orfs=4, repeats=10)
        # Rotate ring so the final ORF straddles the L -> 0 origin cut point
        cut = len(raw_ring) - 240
        rotated = raw_ring[cut:] + raw_ring[:cut]

        seqs = Seqs.from_parts([b"rot_plasmid"], [rotated])
        circ_plasmids: Plasmids = Extractor(circular=True)(seqs)
        assert len(circ_plasmids) == 1
        p0: Plasmid = circ_plasmids[0]
        assert p0.is_circular is True
        assert p0.name == b"rot_plasmid"
        assert p0.length_bp == len(rotated)
        assert len(p0) == 4
        assert np.any(p0.intervals.ends > len(rotated))
        assert not np.any(GeneNode.IS_PARTIAL.extract_array(p0.node_types))

        prots = circ_plasmids.translate()
        assert len(prots) == circ_plasmids.total_nodes
        assert np.all(prots.lengths > 60)

    def test_per_file_grouping_directory_and_gzip(self, tmp_path: Path) -> None:
        in_dir = tmp_path / "bins"
        in_dir.mkdir()

        c1 = SyntheticPlasmidFactory.make_plasmid(n_orfs=2)
        c2 = SyntheticPlasmidFactory.make_plasmid(n_orfs=3)
        (in_dir / "bin_alpha.fna").write_bytes(b">ctg1\n" + c1 + b"\n>ctg2\n" + c2 + b"\n")

        c3 = SyntheticPlasmidFactory.make_plasmid(n_orfs=3)
        with gzip.open(in_dir / "bin_beta.fasta.gz", "wb") as gz_fh:
            gz_fh.write(b">closed_1 [topology=circular]\n" + c3 + b"\n")

        by_record = PlongWorkflow(pipeline=PlongPipeline(extractor=Extractor(per_file=False))).run_files(
            in_dir, target="genomes"
        )
        assert len(by_record) == 3
        assert by_record.names.tolist() == [b"ctg1", b"ctg2", b"closed_1"]
        assert by_record.circular.tolist() == [False, False, True]

        by_file = PlongWorkflow(pipeline=PlongPipeline(extractor=Extractor(per_file=True))).run_files(
            in_dir, target="genomes"
        )
        assert len(by_file) == 2
        assert by_file.names.tolist() == [b"bin_alpha", b"bin_beta"]
        assert by_file.circular.tolist() == [False, True]
        assert by_file.lengths_bp.tolist() == [len(c1) + len(c2), len(c3)]
        assert len(by_file[0]) == 5
        assert not np.any(by_file.is_cross_contig_edges)

    def test_zero_orf_records_and_step_callbacks(self, tmp_path: Path) -> None:
        tiny_nc = b"ACGT" * 20
        coding = SyntheticPlasmidFactory.make_plasmid(n_orfs=2)
        fa = tmp_path / "with_cryptic.fa"
        fa.write_bytes(b">cryptic_0\n" + tiny_nc + b"\n>active_1\n" + coding + b"\n")

        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            plasmids = Extractor(circular=True)(Archive.read_fasta(fa))
        assert [s.step for s in steps] == ["ingest", "genes", "genomes"]
        assert steps[-1].to_dict()["metrics"]["n_zero_orf"] == 1
        assert len(plasmids) == 2
        assert len(plasmids[0]) == 0
        assert len(plasmids[1]) == 2

        all_zero = Extractor()(Seqs.from_parts([b"z1", b"z2"], [tiny_nc, tiny_nc]))
        assert len(all_zero) == 2
        assert all_zero.total_nodes == 0
        assert all_zero.names.tolist() == [b"z1", b"z2"]

    def test_bacz_persistence_slicing_concat_and_arrow(self, tmp_path: Path) -> None:
        p_a = SyntheticPlasmidFactory.make_plasmid(n_orfs=2)
        p_b = SyntheticPlasmidFactory.make_plasmid(n_orfs=3)
        seqs = Seqs.from_parts([b"pA", b"pB"], [p_a, p_b])

        plasmids = Extractor(circular=True)(seqs)
        archive = tmp_path / "cohort.bacz"
        plasmids.save(archive)
        reloaded = Genomes.load(archive)
        assert reloaded == plasmids
        assert reloaded.names.tolist() == [b"pA", b"pB"]
        assert reloaded.seqs == plasmids.seqs

        sub = plasmids[1:]
        assert len(sub) == 1
        assert sub[0].name == b"pB"
        merged = Genomes.concat([plasmids[:1], sub])
        assert merged == plasmids
        assert Genomes.from_arrow(plasmids) == plasmids

    def test_rejects_non_fasta_and_missing_paths(self, tmp_path: Path) -> None:
        bad = tmp_path / "not_fasta.fna"
        bad.write_bytes(b"LOCUS       FAKE_GBK 100 bp DNA circular\n")
        with pytest.raises(ValueError, match="Expected nucleotide FASTA"):
            Archive.read_fasta(bad)

        with pytest.raises(FileNotFoundError):
            Archive.read_fasta(tmp_path / "does_not_exist.fna")

        bad_input: Any = bad
        with pytest.raises(TypeError, match="baclib Seqs or Assemblies batch"):
            Extractor()(bad_input)

        assert not Extractor().is_streamable
        assert not Extractor(gene_finder=GeneFinder(meta=True), per_file=True).is_streamable
        assert Extractor(gene_finder=GeneFinder(meta=True)).is_streamable

    @pytest.mark.skipif(
        not DATA_SEQUENCES.is_file() or DATA_SEQUENCES.stat().st_size == 0,
        reason="Empirical PLSDB fixture not cached locally.",
    )
    def test_empirical_incn_plsdb_cohort(self, tmp_path: Path) -> None:
        steps: list[StepEvent] = []
        seqs = Archive.read_fasta(DATA_SEQUENCES)
        with StepEvent.listen(steps.append):
            plasmids = Extractor(circular=True)(seqs)
        genes_step = next(s for s in steps if s.step == "genes")
        assert int(genes_step.metrics["n_trained_models"]) >= 1
        assert len(plasmids) == len(seqs) > 0
        assert np.all(plasmids.circular)
        assert plasmids.total_nodes >= 20 * len(seqs)
        prots = plasmids.translate()
        assert len(prots) == plasmids.total_nodes

        out = tmp_path / "incn.bacz"
        plasmids.save(out)
        assert Genomes.load(out) == plasmids


class TestSmartGeneFinderTraining:
    def test_small_cohort_falls_back_to_meta(self) -> None:
        seq = SyntheticPlasmidFactory.make_plasmid(n_orfs=3)
        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            plasmids = Extractor(circular=True)(Seqs.from_parts([b"small_1", b"small_2"], [seq, seq]))
        genes_step = next(s for s in steps if s.step == "genes")
        assert genes_step.metrics["n_trained_models"] == 0
        assert genes_step.metrics["n_meta_contigs"] == 2
        assert len(plasmids) == 2
        assert np.all(plasmids.node_lengths == 3)

    def test_coprime_strided_subsample_cap(self) -> None:
        b_idx = np.arange(50, dtype=np.int32)
        lengths = np.full(50, 20_000, dtype=np.int32)
        sub = Extractor._subsample_band_indices(b_idx, lengths, 400_000)
        assert len(sub) == 20
        assert np.all(sub[:-1] < sub[1:])
        assert int(sub[0]) < 12
        assert int(sub[-1]) >= 38

    def test_multi_gc_band_training_transfer_and_outlier_meta(self) -> None:
        low_seq = SyntheticPlasmidFactory.make_gc_plasmid("low")
        high_seq = SyntheticPlasmidFactory.make_gc_plasmid("high")
        bound_seq = SyntheticPlasmidFactory.make_gc_plasmid("low_boundary")
        mid_seq = SyntheticPlasmidFactory.make_gc_plasmid("mid")

        ids: list[bytes] = []
        seq_parts: list[bytes] = []
        for i in range(16):
            ids.extend([f"low_{i}".encode("ascii"), f"high_{i}".encode("ascii")])
            seq_parts.extend([low_seq, high_seq])
        ids.extend([b"low_boundary", b"mid_outlier"])
        seq_parts.extend([bound_seq, mid_seq])

        batch = Seqs.from_parts(ids, seq_parts)
        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            plasmids = Extractor(circular=True)(batch)
        genes_step = next(s for s in steps if s.step == "genes")

        assert genes_step.metrics["n_trained_models"] == 2
        assert genes_step.metrics["n_meta_contigs"] == 1
        assert len(plasmids) == len(ids)
        assert np.all(plasmids.node_lengths >= 4)
        assert len(set(plasmids.seqs.ids.tolist())) == plasmids.total_nodes

        meta_steps: list[StepEvent] = []
        with StepEvent.listen(meta_steps.append):
            Extractor(gene_finder=GeneFinder(meta=True), circular=True)(batch)
        meta_genes = next(s for s in meta_steps if s.step == "genes")
        assert meta_genes.metrics["n_trained_models"] == 0
        assert meta_genes.metrics["n_meta_contigs"] == len(ids)
