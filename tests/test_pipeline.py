r"""Tests for `baclib.pipeline` composition (`PlongPipeline`, `ChainPipeline`, `BoundTool`, `.stream`, `.to_store`)."""

from pathlib import Path

import pytest
from baclib.io.store import BatchStore
from baclib.pipeline import BoundTool, ChainPipeline, Pipeline, Tool
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads

from plong.assemble import PlasmidAssembler
from plong.cluster import Clusterer, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor
from plong.io import Archive, ReadIngestor
from plong.pipeline import PlongPipeline
from plong.search import Searcher, SearchHitFlags, SearchHits
from plong.workflow import PlongWorkflow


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
        assert PlongPipeline.input_type == (Seqs | Assemblies)
        assert PlongPipeline.output_type is PlasmidClusters
        assert len(pipe.tools) == 4
        assert not pipe.is_streamable

        clusters = pipe(seqs)
        assert isinstance(clusters, PlasmidClusters)
        assert clusters.num_plasmids == 3
        assert clusters.assignments.community_ids[0] == clusters.assignments.community_ids[1]

        # Declarative pipeline matches explicit `|` ChainPipeline and accepts Assemblies directly
        chain = pipe.extractor | pipe.compactor | pipe.comparator | pipe.clusterer
        assert isinstance(chain, ChainPipeline)
        assert chain.input_type == (Seqs | Assemblies) and chain.output_type is PlasmidClusters
        assert chain(seqs) == clusters
        raw_asm = Assemblies.concat([Assemblies.from_seqs(seqs[i : i + 1], circular=[True]) for i in range(len(seqs))])
        assert pipe(raw_asm).num_plasmids == 3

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

        # Build base pan-plasmid database from first 2 plasmids, then extend via BoundTool
        base_pan = (ext_meta | Compactor())(seqs[:2])
        bound_inc = Compactor().bind_targets(base_pan)
        assert isinstance(bound_inc, BoundTool)
        assert bound_inc.input_type is Genomes and bound_inc.output_type is PanPlasmids
        inc_pipe = ext_meta | bound_inc
        ext_pan = inc_pipe(seqs[2:])
        assert len(ext_pan) == 3
        assert ext_pan.names.tolist() == [b"p_a1", b"p_a2", b"p_b1"]

        # Self-contained .bacz search model: Extractor(meta=True) | Searcher().bind_targets(base_pan)
        search_pipe = ext_meta | Searcher(min_prefilter_sim=0.0, min_gain=0.0).bind_targets(base_pan)
        assert isinstance(search_pipe, ChainPipeline)
        assert search_pipe.input_type == (Seqs | Assemblies) and search_pipe.output_type is SearchHits
        assert search_pipe.is_streamable

        # PlasmidAssembler.bind_targets returns a standard BoundTool composable with `|` and `.save()`
        bound_asm = PlasmidAssembler(min_plasmid_bp=1_000, max_plasmid_bp=10_000, sample=b"p").bind_targets(base_pan)
        assert isinstance(bound_asm, BoundTool) and bound_asm.input_type == (Reads | Assemblies)
        asm_search_pipe = bound_asm | search_pipe
        assert isinstance(asm_search_pipe, ChainPipeline)
        assert asm_search_pipe.input_type == (Reads | Assemblies) and asm_search_pipe.output_type is SearchHits
        asm_hits = asm_search_pipe(Assemblies.from_seqs(seqs[:1], circular=[True]))
        assert isinstance(asm_hits, SearchHits) and len(asm_hits.plasmid_query_indices) == 1
        asm_model_p = tmp_path / "asm_search_pipe.bacz"
        asm_search_pipe.save(asm_model_p)
        assert Pipeline.load(asm_model_p) == asm_search_pipe

        # ReadIngestor subclasses Struct and round-trips through .bacz bytes
        ing = ReadIngestor(batch_size=1024, interleaved=False)
        assert ReadIngestor.from_bytes(ing.to_bytes()) == ing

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

        # Negative streaming guard on non-meta Extractor and non-streamable tools
        for blocked in (Extractor(), Compactor(), Comparator(), Clusterer(), PlongPipeline()):
            assert not blocked.is_streamable
            with pytest.raises(TypeError, match="not streamable"):
                blocked.to_store([seqs], tmp_path / "never.bacz")

    def test_run_files_across_all_archives(self, tmp_path: Path) -> None:
        seqs = _PipelineFixtures.make_seqs()
        fa_path = tmp_path / "cohort.fna"
        fa_path.write_bytes(
            b"".join(b">" + bytes(seqs[i].id) + b"\n" + bytes(seqs[i].seq) + b"\n" for i in range(len(seqs)))
        )
        wf = PlongWorkflow(
            pipeline=PlongPipeline(
                extractor=Extractor(circular=True),
                comparator=Comparator(min_prefilter_sim=0.0, min_gain=0.0),
            )
        )

        s1 = wf.run_files(fa_path, target="genomes")
        s2 = wf.run_files(fa_path, target="pan")
        s3 = wf.run_files(fa_path, target="comparisons")
        s4 = wf.run_files(fa_path, target="clusters")

        p1, p2, p3 = tmp_path / "s1.bacz", tmp_path / "s2.bacz", tmp_path / "s3.bacz"
        s1.save(p1)
        s2.save(p2)
        s3.save(p3)

        assert wf.run_files(p1, target="pan") == s2
        assert wf.run_files(p2, target="comparisons") == s3
        assert wf.run_files(p2, target="clusters") == s4
        assert wf.run_files(p3, target="clusters") == s4

        with pytest.raises(TypeError, match="PlasmidComparisons"):
            wf.run_files(p3, target="pan")
