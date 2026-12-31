r"""Real-isolate assembly regression tests on `SRR6307304.fastq.gz` and `SRR6266393.fastq.gz` (`NZ_CP025081.1`)."""

from pathlib import Path

import numpy as np
import pytest
from baclib.io.auto import BioIO
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs

from plong.assemble import PlasmidAssembler
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive, StepEvent
from plong.pipeline import PlongPipeline
from plong.prior import PanPriors, PriorBuilder
from plong.search import Searcher, SearchHits
from plong.tsv import PlongTsv
from plong.workflow import PlongWorkflow

REPO_ROOT = Path(__file__).resolve().parent.parent
SHORT_READS = REPO_ROOT / "tests" / "data" / "SRR6307304.fastq.gz"
LONG_READS = REPO_ROOT / "tests" / "data" / "SRR6266393.fastq.gz"
PAN_573 = REPO_ROOT / "tests" / "data" / "pan_573.bacz"
PRIOR_573 = REPO_ROOT / "tests" / "data" / "prior_573.bacz"
PAN_287 = REPO_ROOT / "tests" / "data" / "pan_287.bacz"
SRR10158976 = REPO_ROOT / "tests" / "data" / "SRR10158976.fastq.gz"
ADDENBROOKES = REPO_ROOT / "tests" / "benchmarks" / "pling" / "fastas" / "addenbrookes_seqs.fna"


@pytest.mark.skipif(
    not (SHORT_READS.is_file() and LONG_READS.is_file() and (PAN_573.is_file() or ADDENBROOKES.is_file())),
    reason="SRA datasets (SRR6307304.fastq.gz, SRR6266393.fastq.gz) not present",
)
class TestSgh10Assembly:
    @pytest.fixture(scope="class")
    @classmethod
    def sgh10_dbs(cls, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
        work = tmp_path_factory.mktemp("sgh10_db")
        if PAN_573.is_file():
            pan_path = PAN_573
            if PRIOR_573.is_file():
                cached_p = Archive.load(PRIOR_573)
                if isinstance(cached_p, PanPriors) and cached_p.num_alleles > 0:
                    return pan_path, PRIOR_573
            pan = Archive.load(pan_path)
            assert isinstance(pan, PanPlasmids)
        else:
            seqs = BioIO.read(ADDENBROOKES, Seqs)
            large = seqs[seqs.lengths >= 120_000]
            pan = PlongPipeline(
                extractor=Extractor(gene_finder=GeneFinder(meta=True), circular=True),
                compactor=Compactor(),
            ).to_pan()(large)
            assert isinstance(pan, PanPlasmids)
            pan_path = work / "addenbrookes_large_pan.bacz"
            Archive.save_atomic(pan, pan_path)
        priors = PriorBuilder()(pan)
        assert isinstance(priors, PanPriors)
        prior_path = work / "sgh10_prior.bacz"
        Archive.save_atomic(priors, prior_path)
        return pan_path, prior_path

    def test_sgh10_hybrid_and_short_read_pan_prior_assembly(self, sgh10_dbs: tuple[Path, Path], tmp_path: Path) -> None:
        pan_path, prior_path = sgh10_dbs

        # 1) Hybrid assembly (SRR6307304 + SRR6266393 -> auto bridge guided by PanPriors)
        out_hyb = tmp_path / "sgh10_hybrid.bacz"
        steps: list[str] = []
        with StepEvent.listen(lambda ev: steps.append(ev.step)):
            res = PlongWorkflow.assemble_files(
                prior_path,
                [SHORT_READS],
                out_hyb,
                assembler=PlasmidAssembler(
                    hybrid_mode="auto",
                    max_short_bp=300_000_000,
                    max_long_bp=200_000_000,
                ),
                long_reads=LONG_READS,
                sample="SGH10",
            )
        assert "cdbg" in steps and "bridge" in steps
        asm = Archive.load(out_hyb)
        assert isinstance(asm, Assemblies) and res["n_plasmids"] == 1

        pl_bps = [int(np.sum(asm[i].contig_lengths, dtype=np.int64)) for i in range(len(asm))]
        assert 205_000 <= pl_bps[0] <= 250_000, f"Unexpected hybrid replicon size: {pl_bps}"

        tsv_path = tmp_path / "sgh10_plasmids.tsv"
        PlongTsv.export(out_hyb, tsv_path, table="plasmids")
        rows = tsv_path.read_text(encoding="utf-8").splitlines()
        assert rows[0].startswith("plasmid\tsample\t")
        top_cols = rows[1].split("\t")
        assert int(top_cols[2]) == 1, f"Expected single circular contig for hybrid SGH10_p1, got {top_cols}"
        assert 0.48 <= float(top_cols[7]) <= 0.52, f"Unexpected hybrid GC={top_cols[7]}"
        assert top_cols[8] == "true", f"Expected hybrid SGH10_p1 circularity, got {top_cols}"

        # Downstream search against pan-plasmid database
        hits_path = tmp_path / "sgh10_hits.bacz"
        s_res = PlongWorkflow(
            pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)))
        ).search_files(pan_path, [out_hyb], hits_path, searcher=Searcher())
        assert s_res["n_queries"] == 1 and s_res["n_hits"] >= 1

        # 2) Short-read-only assembly (SRR6307304) detaches chromosome and recovers single circular NZ_CP025081.1
        out_short = tmp_path / "sgh10_short.bacz"
        PlongWorkflow.assemble_files(
            prior_path,
            [SHORT_READS],
            out_short,
            assembler=PlasmidAssembler(max_short_bp=300_000_000),
            sample="SGH10_short",
        )
        asm_s = Archive.load(out_short)
        assert isinstance(asm_s, Assemblies) and len(asm_s) == 1, f"Expected 1 plasmid, got {len(asm_s)}"
        s_bp = int(np.sum(asm_s[0].contig_lengths, dtype=np.int64))
        assert 205_000 <= s_bp <= 250_000, f"Unexpected short-read size={s_bp}"

        s_tsv = tmp_path / "sgh10_short_plasmids.tsv"
        PlongTsv.export(out_short, s_tsv, table="plasmids")
        s_top = s_tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")
        assert int(s_top[2]) <= 2, f"Expected <= 2 unitigs for short-read SGH10_p1, got {s_top}"
        assert int(s_top[4]) == 1, f"Expected 1 walk for short-read SGH10_p1, got {s_top}"
        assert 0.48 <= float(s_top[7]) <= 0.52, f"Unexpected short-read GC={s_top[7]} ({s_top})"
        assert s_top[8] == "true", f"Expected circular short-read SGH10_p1, got {s_top}"

        if PAN_573.is_file():
            s_hits_path = tmp_path / "sgh10_short_hits.bacz"
            PlongWorkflow(pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)))).search_files(
                pan_path, [out_short], s_hits_path, searcher=Searcher()
            )
            s_hits = Archive.load(s_hits_path)
            assert isinstance(s_hits, SearchHits) and len(s_hits) >= 1
            target_names = [bytes(s_hits.targets.names[int(ti)]) for ti in s_hits.target_indices.tolist()]
            ref_idx = [i for i, nm in enumerate(target_names) if nm.startswith(b"NZ_CP025081")]
            assert ref_idx, f"Expected NZ_CP025081 hit in {target_names[:10]}"
            ri = ref_idx[0]
            assert float(s_hits.target_coverages[ri]) >= 0.90
            assert float(s_hits.query_coverages[ri]) >= 0.90
            assert float(s_hits.divergences.anis[ri]) >= 0.99

    @pytest.mark.skipif(not PAN_573.is_file(), reason="tests/data/pan_573.bacz required for leave-one-out check")
    def test_sgh10_short_read_leave_one_out(self, tmp_path: Path) -> None:
        pan = Archive.load(PAN_573)
        assert isinstance(pan, PanPlasmids)
        keep = np.array([not bytes(nm).startswith(b"NZ_CP025081") for nm in pan.names.tolist()], dtype=np.bool_)
        assert int(np.count_nonzero(~keep)) >= 1
        loo_priors = PriorBuilder()(pan[keep])
        assert isinstance(loo_priors, PanPriors)

        loo_prior_path = tmp_path / "loo_prior.bacz"
        out_loo = tmp_path / "sgh10_loo_short.bacz"
        Archive.save_atomic(loo_priors, loo_prior_path)
        PlongWorkflow.assemble_files(
            loo_prior_path,
            [SHORT_READS],
            out_loo,
            assembler=PlasmidAssembler(max_short_bp=300_000_000),
            sample="SGH10_loo",
        )
        asm_loo = Archive.load(out_loo)
        assert isinstance(asm_loo, Assemblies) and len(asm_loo) == 1, f"Expected 1 LOO plasmid, got {len(asm_loo)}"
        loo_bp = int(np.sum(asm_loo[0].contig_lengths, dtype=np.int64))
        assert 205_000 <= loo_bp <= 250_000, f"Unexpected LOO size={loo_bp}"

        loo_tsv = tmp_path / "sgh10_loo_plasmids.tsv"
        PlongTsv.export(out_loo, loo_tsv, table="plasmids")
        loo_top = loo_tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")
        assert int(loo_top[2]) <= 2 and int(loo_top[4]) == 1 and loo_top[8] == "true", f"Unexpected LOO row: {loo_top}"

    @pytest.mark.skipif(not PAN_573.is_file(), reason="tests/data/pan_573.bacz required for standalone long-read check")
    def test_sgh10_standalone_long_read_assembly_and_loo(self, sgh10_dbs: tuple[Path, Path], tmp_path: Path) -> None:
        pan_path, prior_path = sgh10_dbs

        # 1) Standalone noisy ONT long-read assembly (SRR6266393.fastq.gz -> OLC + read/DB indel polish)
        out_long = tmp_path / "sgh10_long.bacz"
        steps: list[str] = []
        with StepEvent.listen(lambda ev: steps.append(ev.step)):
            PlongWorkflow.assemble_files(
                prior_path,
                [LONG_READS],
                out_long,
                assembler=PlasmidAssembler(max_long_bp=250_000_000),
                sample="SGH10_long",
            )
        assert "olc" in steps and "mdbg" not in steps and "polish" in steps
        asm_l = Archive.load(out_long)
        assert isinstance(asm_l, Assemblies) and len(asm_l) == 1, f"Expected 1 long-read plasmid, got {len(asm_l)}"
        l_bp = int(np.sum(asm_l[0].contig_lengths, dtype=np.int64))
        assert 205_000 <= l_bp <= 250_000, f"Unexpected long-read size={l_bp}"

        l_tsv = tmp_path / "sgh10_long_plasmids.tsv"
        PlongTsv.export(out_long, l_tsv, table="plasmids")
        l_top = l_tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")
        assert int(l_top[2]) == 1 and int(l_top[4]) == 1, f"Expected 1 circular unitig, got {l_top}"
        assert 0.48 <= float(l_top[7]) <= 0.52 and l_top[8] == "true", f"Unexpected long-read row: {l_top}"

        l_hits_path = tmp_path / "sgh10_long_hits.bacz"
        PlongWorkflow(pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)))).search_files(
            pan_path, [out_long], l_hits_path, searcher=Searcher()
        )
        l_hits = Archive.load(l_hits_path)
        assert isinstance(l_hits, SearchHits) and len(l_hits) >= 1
        target_names = [bytes(l_hits.targets.names[int(ti)]) for ti in l_hits.target_indices.tolist()]
        ref_idx = [i for i, nm in enumerate(target_names) if nm.startswith(b"NZ_CP025081")]
        assert ref_idx, f"Expected NZ_CP025081 hit in {target_names[:10]}"
        ri = ref_idx[0]
        assert float(l_hits.target_coverages[ri]) >= 0.75
        assert float(l_hits.divergences.anis[ri]) >= 0.96

        # 2) Leave-one-out: exclude NZ_CP025081 from pan_573.bacz (also subsets embedded CodonDeltas alleles)
        pan = Archive.load(pan_path)
        assert isinstance(pan, PanPlasmids)
        keep = np.array([not bytes(nm).startswith(b"NZ_CP025081") for nm in pan.names.tolist()], dtype=np.bool_)
        loo_priors = PriorBuilder()(pan[keep])
        assert isinstance(loo_priors, PanPriors) and 0 < loo_priors.num_alleles < pan.num_alleles

        loo_prior_path = tmp_path / "loo_long_prior.bacz"
        out_loo = tmp_path / "sgh10_loo_long.bacz"
        Archive.save_atomic(loo_priors, loo_prior_path)
        PlongWorkflow.assemble_files(
            loo_prior_path,
            [LONG_READS],
            out_loo,
            assembler=PlasmidAssembler(max_long_bp=250_000_000),
            sample="SGH10_loo_long",
        )
        asm_loo = Archive.load(out_loo)
        assert isinstance(asm_loo, Assemblies) and len(asm_loo) == 1
        loo_bp = int(np.sum(asm_loo[0].contig_lengths, dtype=np.int64))
        assert 205_000 <= loo_bp <= 250_000 and bool(asm_loo.is_circular_nodes[0])

    @pytest.mark.skipif(
        not (PAN_287.is_file() and SRR10158976.is_file()),
        reason="TaxID 287 dataset (pan_287.bacz, SRR10158976.fastq.gz) not present",
    )
    def test_srr10158976_megaplasmid_short_read_assembly(self, tmp_path: Path) -> None:
        out_path = tmp_path / "srr10158976_short.bacz"
        PlongWorkflow.assemble_files(
            PAN_287, [SRR10158976], out_path, assembler=PlasmidAssembler(), sample="SRR10158976"
        )
        asm = Archive.load(out_path)
        assert isinstance(asm, Assemblies) and len(asm) >= 1
        pl_bps = [int(np.sum(asm[i].contig_lengths, dtype=np.int64)) for i in range(len(asm))]
        assert 400_000 <= pl_bps[0] <= 450_000, f"Expected ~422 kb circular replicon, got {pl_bps}"
        assert int(asm.node_offsets[1] - asm.node_offsets[0]) == 1 and bool(asm.is_circular_nodes[0])

        hits_path = tmp_path / "srr10158976_hits.bacz"
        PlongWorkflow(pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)))).search_files(
            PAN_287, [out_path], hits_path, searcher=Searcher()
        )
        hits = Archive.load(hits_path)
        assert isinstance(hits, SearchHits) and len(hits) >= 1
        target_names = [bytes(hits.targets.names[int(ti)]) for ti in hits.target_indices.tolist()]
        ref_idx = [i for i, nm in enumerate(target_names) if nm.startswith(b"NZ_CP039989")]
        assert ref_idx, f"Expected NZ_CP039989 hit in {target_names[:10]}"
        ri = ref_idx[0]
        assert float(hits.target_coverages[ri]) >= 0.95
        assert float(hits.decomps.synteny_sims[ri]) >= 0.98
        assert float(hits.divergences.anis[ri]) >= 0.99
