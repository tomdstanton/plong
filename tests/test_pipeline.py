r"""Tests for `baclib.pipeline` composition (`PlongPipeline`, `ChainPipeline`, `BoundTool`, `.stream`, `.to_store`)."""

from pathlib import Path

import pytest
from baclib.io.store import BatchStore
from baclib.pipeline import BoundTool, ChainPipeline, Pipeline, Tool
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs

from plong.cluster import Clusterer, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor
from plong.io import Archive
from plong.pipeline import PlongPipeline
from plong.search import Searcher, SearchHitFlags, SearchHits


class _PipelineFixtures:
    """Minimal synthetic plasmid FASTA and `Seqs` generator for pipeline composition tests."""

    _SD: bytes = b"AAGGAGGTGATAA"
    _SPACER: bytes = b"GCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT" * 2
    _ORFS: tuple[bytes, ...] = (
        b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA",
        b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA",
        b"ATG" + (b"AAAGACCTGATCGTTGCTGAAATCAAAGCTGACCTGGTTGAAGCTATCAAACTGGAAGCT" * 8) + b"TAA",
        b"ATG" + (b"CGTATCAAAGCTGAAGTTGACCTGGTTAAAGAAATCCTGAAAGCTGCTGACGAAATCAAA" * 8) + b"TAA",
    )

    @classmethod
    def make_plasmid_dna(cls, indices: tuple[int, ...]) -> bytes:
        parts = [cls._SPACER]
        for idx in indices:
            parts.extend((cls._SD, cls._ORFS[idx], cls._SPACER))
        return b"".join(parts)

    @classmethod
    def make_seqs(cls) -> Seqs:
        return Seqs.from_parts(
            [
                b"p_a1 [topology=circular]",
                b"p_a2 [topology=circular]",
                b"p_b1 [topology=circular]",
            ],
            [
                cls.make_plasmid_dna((0, 1, 2)),
                cls.make_plasmid_dna((0, 1, 2)),
                cls.make_plasmid_dna((1, 2, 3)),
            ],
        )


class TestPlongPipelines:
    """Verify Tool types, `|` ChainPipeline, declarative PlongPipeline, BoundTool, and out-of-core streaming."""

    def test_tool_contracts_declarative_pipeline_and_bacz_roundtrip(self, tmp_path: Path) -> None:
        seqs = _PipelineFixtures.make_seqs()
        pipe = PlongPipeline(
            extractor=Extractor(circular=True),
            comparator=Comparator(min_prefilter_sim=0.0, min_gain=0.0),
        )
        assert isinstance(pipe, Pipeline) and isinstance(pipe, Tool)
        assert PlongPipeline.input_type is Seqs
        assert PlongPipeline.output_type is PlasmidClusters
        assert len(pipe.tools) == 4
        assert not pipe.is_streamable

        clusters = pipe(seqs)
        assert isinstance(clusters, PlasmidClusters)
        assert clusters.num_plasmids == 3
        assert clusters.assignments.community_ids[0] == clusters.assignments.community_ids[1]

        # Declarative pipeline matches explicit `|` ChainPipeline
        chain = pipe.extractor | pipe.compactor | pipe.comparator | pipe.clusterer
        assert isinstance(chain, ChainPipeline)
        assert chain.in_type is Seqs and chain.out_type is PlasmidClusters
        assert chain(seqs) == clusters

        # Partial helpers
        pan = pipe.to_pan()(seqs)
        cmp_batch = pipe.to_comparisons()(seqs)
        assert isinstance(pan, PanPlasmids) and len(pan) == 3
        assert isinstance(cmp_batch, PlasmidComparisons) and cmp_batch.num_plasmids == 3

        # Full PlongPipeline .bacz save/load round-trip
        pipe_path = tmp_path / "plong_pipe.bacz"
        pipe.save(pipe_path)
        restored = PlongPipeline.load(pipe_path)
        assert restored == pipe
        assert restored(seqs) == clusters

    def test_bound_compactor_and_bound_searcher_model_and_streaming(self, tmp_path: Path) -> None:
        seqs = _PipelineFixtures.make_seqs()
        ext_meta = Extractor(gene_finder=GeneFinder(meta=True), circular=True)
        assert ext_meta.is_streamable

        # Build base Stage-2 database from first 2 plasmids, then extend via BoundTool
        base_pan = (ext_meta | Compactor())(seqs[:2])
        bound_inc = Compactor().bind_targets(base_pan)
        assert isinstance(bound_inc, BoundTool)
        assert bound_inc.in_type is Genomes and bound_inc.out_type is PanPlasmids
        inc_pipe = ext_meta | bound_inc
        ext_pan = inc_pipe(seqs[2:])
        assert len(ext_pan) == 3
        assert ext_pan.names.tolist() == [b"p_a1", b"p_a2", b"p_b1"]

        # Self-contained .bacz search model: Extractor(meta=True) | Searcher().bind_targets(base_pan)
        search_pipe = ext_meta | Searcher(min_prefilter_sim=0.0, min_gain=0.0).bind_targets(base_pan)
        assert isinstance(search_pipe, ChainPipeline)
        assert search_pipe.in_type is Seqs and search_pipe.out_type is SearchHits
        assert search_pipe.is_streamable

        expected_hits = search_pipe(seqs)
        assert isinstance(expected_hits, SearchHits)
        assert expected_hits.plasmid_query_indices.tolist() == [0, 1, 2]
        assert SearchHitFlags.QUERY_IN_DB in expected_hits.for_query("p_a1")[0].flags
        assert SearchHitFlags.QUERY_IN_DB not in expected_hits.for_query("p_b1")[0].flags

        model_path = tmp_path / "plasmid_detector.bacz"
        search_pipe.save(model_path)
        loaded_model = Pipeline.load(model_path)
        assert loaded_model == search_pipe
        assert loaded_model(seqs) == expected_hits

        # Out-of-core FASTA -> SearchHits streaming via .to_store() preserves global query_indices
        fa_path = tmp_path / "queries.fna"
        fa_path.write_bytes(
            b"".join(b">" + bytes(seqs[i].id) + b"\n" + bytes(seqs[i].seq) + b"\n" for i in range(len(seqs)))
        )
        stream_hits_path = tmp_path / "streamed_hits.bacz"
        Archive.stream_to_atomic(
            search_pipe,
            Archive.iter_fasta_chunks(fa_path, batch_size=1),
            stream_hits_path,
            batch_size=1,
        )
        with BatchStore.open(stream_hits_path, SearchHits) as store:
            streamed_hits = store.to_batch()
        assert streamed_hits == expected_hits
        assert streamed_hits.query_names.tolist() == expected_hits.query_names.tolist()

        # Negative streaming guard on non-meta Extractor and non-streamable stages
        for blocked in (Extractor(), Compactor(), Comparator(), Clusterer(), PlongPipeline()):
            assert not blocked.is_streamable
            with pytest.raises(TypeError, match="not streamable"):
                blocked.to_store([seqs], tmp_path / "never.bacz")

    def test_run_files_across_all_stage_archives(self, tmp_path: Path) -> None:
        seqs = _PipelineFixtures.make_seqs()
        fa_path = tmp_path / "cohort.fna"
        fa_path.write_bytes(
            b"".join(b">" + bytes(seqs[i].id) + b"\n" + bytes(seqs[i].seq) + b"\n" for i in range(len(seqs)))
        )
        pipe = PlongPipeline(
            extractor=Extractor(circular=True),
            comparator=Comparator(min_prefilter_sim=0.0, min_gain=0.0),
        )

        s1 = pipe.run_files(fa_path, target_stage="genomes")
        s2 = pipe.run_files(fa_path, target_stage="pan")
        s3 = pipe.run_files(fa_path, target_stage="comparisons")
        s4 = pipe.run_files(fa_path, target_stage="clusters")

        p1, p2, p3 = tmp_path / "s1.bacz", tmp_path / "s2.bacz", tmp_path / "s3.bacz"
        s1.save(p1)
        s2.save(p2)
        s3.save(p3)

        assert pipe.run_files(p1, target_stage="pan") == s2
        assert pipe.run_files(p2, target_stage="comparisons") == s3
        assert pipe.run_files(p2, target_stage="clusters") == s4
        assert pipe.run_files(p3, target_stage="clusters") == s4

        with pytest.raises(TypeError, match="Stage-3 PlasmidComparisons"):
            pipe.run_files(p3, target_stage="pan")
