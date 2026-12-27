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
from plong.io import Archive
from plong.pipeline import PlongPipeline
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
    def sgh10_db(cls, tmp_path_factory: pytest.TempPathFactory) -> Path:
        if PAN_573.is_file():
            return PAN_573
        seqs = BioIO.read(ADDENBROOKES, Seqs)
        keep = seqs.lengths >= 120_000
        large = seqs[keep]
        pan = PlongPipeline(
            extractor=Extractor(gene_finder=GeneFinder(meta=True), circular=True),
            compactor=Compactor(),
        ).to_pan()(large)
        assert isinstance(pan, PanPlasmids)
        db_path = tmp_path_factory.mktemp("sgh10_db") / "addenbrookes_large_pan.bacz"
        Archive.save_atomic(pan, db_path)
        return db_path

    def test_sgh10_hybrid_and_baited_assembly_recovers_psgh10(self, sgh10_db: Path, tmp_path: Path) -> None:
        # 1) Unbaited hybrid assembly (interleaved MiSeq + legacy R9.4 Nanopore -> auto bridge)
        out_hyb = tmp_path / "sgh10_hybrid.bacz"
        stages: list[str] = []
        res = PlongPipeline.assemble_files(
            [SHORT_READS],
            out_hyb,
            assembler=PlasmidAssembler(
                bait=False,
                hybrid_mode="auto",
                max_short_bp=300_000_000,
                max_long_bp=200_000_000,
            ),
            long_reads=LONG_READS,
            db=sgh10_db,
            sample="SGH10",
            on_stage=lambda ev: stages.append(ev.stage),
        )
        assert "cdbg" in stages and "bridge" in stages
        asm = Archive.load(out_hyb)
        assert isinstance(asm, Assemblies)
        assert res["n_plasmids"] >= 1

        # Verify pSGH10 (~231.6 kbp, GC ~0.5015) is cleanly recovered with zero chromosomal megacomponent
        pl_bps = [int(np.sum(asm[i].contig_lengths, dtype=np.int64)) for i in range(len(asm))]
        assert max(pl_bps) <= 350_000
        matching = [i for i, bp in enumerate(pl_bps) if 180_000 <= bp <= 265_000]
        assert matching, f"Expected pSGH10 (~231.6 kbp) in assembled plasmids, got sizes={pl_bps}"

        # Check GC content and circularity via AssembliesTsvWriter
        tsv_path = tmp_path / "sgh10_plasmids.tsv"
        PlongTsv.export(out_hyb, tsv_path, table="plasmids")
        rows = tsv_path.read_text(encoding="utf-8").splitlines()
        assert rows[0].startswith("plasmid\tsample\t")
        top_cols = rows[1 + matching[0]].split("\t")
        gc_val = float(top_cols[7])
        assert 0.47 <= gc_val <= 0.53, f"Unexpected pSGH10 GC={gc_val}"
        assert top_cols[8] == "true", f"Expected pSGH10 circularity, got {top_cols}"

        # Downstream search against Stage-2 database
        hits_path = tmp_path / "sgh10_hits.bacz"
        s_res = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True))).search_files(
            sgh10_db, [out_hyb], hits_path, searcher=Searcher()
        )
        assert s_res["n_queries"] == len(asm)
        assert s_res["n_hits"] >= 1

        # 2) Baited short-read assembly recovers pSGH10 sequence in seconds
        out_bait = tmp_path / "sgh10_baited.bacz"
        PlongPipeline.assemble_files(
            [SHORT_READS], out_bait, assembler=PlasmidAssembler(bait=True), db=sgh10_db, sample="SGH10_bait"
        )
        asm_b = Archive.load(out_bait)
        assert isinstance(asm_b, Assemblies)
        assert len(asm_b) >= 1
        assert max(int(np.sum(asm_b[i].contig_lengths, dtype=np.int64)) for i in range(len(asm_b))) <= 350_000
