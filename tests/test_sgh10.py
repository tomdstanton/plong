r"""Real-isolate plasmid assembly regression test on `SGH10` (`SRR6307304.fastq.gz` + `SRR6266393.fastq.gz`)."""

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
from plong.search import Searcher
from plong.tsv import PlongTsv

REPO_ROOT = Path(__file__).resolve().parent.parent
SHORT_READS = REPO_ROOT / "tests" / "data" / "SRR6307304.fastq.gz"
LONG_READS = REPO_ROOT / "tests" / "data" / "SRR6266393.fastq.gz"
PAN_573 = REPO_ROOT / "tests" / "data" / "pan_573.bacz"
ADDENBROOKES = REPO_ROOT / "tests" / "benchmarks" / "pling" / "fastas" / "addenbrookes_seqs.fna"


@pytest.mark.skipif(
    not (SHORT_READS.is_file() and LONG_READS.is_file() and (PAN_573.is_file() or ADDENBROOKES.is_file())),
    reason="SGH10 read datasets (SRR6307304.fastq.gz, SRR6266393.fastq.gz) not present",
)
class TestSgh10Assembly:
    @pytest.fixture(scope="class")
    @classmethod
    def sgh10_dbs(cls, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
        work = tmp_path_factory.mktemp("sgh10_db")
        if PAN_573.is_file():
            pan_path = PAN_573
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

        # 1) Hybrid assembly (interleaved MiSeq + legacy R9.4 Nanopore -> auto bridge guided by PanPriors)
        out_hyb = tmp_path / "sgh10_hybrid.bacz"
        steps: list[str] = []
        with StepEvent.listen(lambda ev: steps.append(ev.step)):
            res = PlongPipeline.assemble_files(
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
        assert isinstance(asm, Assemblies) and res["n_plasmids"] >= 1

        pl_bps = [int(np.sum(asm[i].contig_lengths, dtype=np.int64)) for i in range(len(asm))]
        assert max(pl_bps) <= 350_000
        matching = [i for i, bp in enumerate(pl_bps) if 180_000 <= bp <= 265_000]
        assert matching, f"Expected SGH10_p1 (~231.6 kbp) in assembled plasmids, got sizes={pl_bps}"

        tsv_path = tmp_path / "sgh10_plasmids.tsv"
        PlongTsv.export(out_hyb, tsv_path, table="plasmids")
        rows = tsv_path.read_text(encoding="utf-8").splitlines()
        assert rows[0].startswith("plasmid\tsample\t")
        top_cols = rows[1 + matching[0]].split("\t")
        n_unitigs_hyb = int(top_cols[2])
        gc_val = float(top_cols[7])
        assert n_unitigs_hyb == 1, f"Expected single circular contig for hybrid SGH10_p1, got {top_cols}"
        assert 0.47 <= gc_val <= 0.53, f"Unexpected SGH10_p1 GC={gc_val}"
        assert top_cols[8] == "true", f"Expected SGH10_p1 circularity, got {top_cols}"

        # Downstream search against pan-plasmid database
        hits_path = tmp_path / "sgh10_hits.bacz"
        s_res = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True))).search_files(
            pan_path, [out_hyb], hits_path, searcher=Searcher()
        )
        assert s_res["n_queries"] == len(asm) and s_res["n_hits"] >= 1

        # 2) Short-read-only pan-prior-guided assembly detaches chromosome and recovers SGH10_p1
        out_short = tmp_path / "sgh10_short.bacz"
        PlongPipeline.assemble_files(
            prior_path,
            [SHORT_READS],
            out_short,
            assembler=PlasmidAssembler(max_short_bp=300_000_000),
            sample="SGH10_short",
        )
        asm_s = Archive.load(out_short)
        assert isinstance(asm_s, Assemblies) and len(asm_s) >= 1
        s_bps = [int(np.sum(asm_s[i].contig_lengths, dtype=np.int64)) for i in range(len(asm_s))]
        assert max(s_bps) <= 350_000, f"Chromosomal contamination in short-read SGH10: sizes={s_bps}"
        assert sum(s_bps) >= 150_000, f"Low short-read SGH10 recovery: sizes={s_bps}"

        s_tsv = tmp_path / "sgh10_short_plasmids.tsv"
        PlongTsv.export(out_short, s_tsv, table="plasmids")
        s_rows = s_tsv.read_text(encoding="utf-8").splitlines()
        s_top = s_rows[1].split("\t")
        assert 0.47 <= float(s_top[7]) <= 0.53, f"Unexpected short-read SGH10 GC={s_top[7]} ({s_top})"
