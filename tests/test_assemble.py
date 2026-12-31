r"""Synthetic single-isolate tests for pan-gene-graph-guided plasmid assembly."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.io.auto import BioIO
from baclib.io.fastq import FastqWriter
from baclib.pipeline import BoundTool
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, SeederAssembler
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry, Reads
from baclib.seq.reads.simulate import ReadSimulator

from plong.assemble import PlasmidAssembler
from plong.cli import App
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive, ReadIngestor, StepEvent
from plong.pipeline import PlongPipeline
from plong.prior import PanPriors, PriorBuilder
from plong.tsv import PlongTsv
from plong.viz import Visualizer
from plong.workflow import PlongWorkflow


class _SynthIsolate:
    r"""Deterministic synthetic genome: chromosome + shared IS repeat + 2 DB plasmids + 0-hit cryptic plasmid."""

    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT GCC GAA GAG ATC CTG AAA AAG GTT GAC AAC CGT GGT TTC TAC CAG CCA ACT TGG ATG".split()
    )

    @classmethod
    def _rand_seq(cls, rng: np.random.Generator, length: int) -> bytes:
        n_c = (length // 3) + 2
        return b"".join(cls._CODONS[i] for i in rng.integers(0, len(cls._CODONS), size=n_c))[:length]

    @classmethod
    def _orf(cls, rng: np.random.Generator, n_codons: int = 240) -> bytes:
        body = b"".join(cls._CODONS[i] for i in rng.integers(0, len(cls._CODONS), size=n_codons))
        return b"AAGGAGGTGATAAATG" + body + b"TAA"

    @classmethod
    def build(cls, seed: int = 13) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        is_rep = (cls._rand_seq(rng, 120) + cls._orf(rng, 250) + cls._rand_seq(rng, 120))[:1_000]
        bb_orfs = [cls._orf(rng, 240) for _ in range(6)]
        part_a = b"".join(cls._rand_seq(rng, 120) + g for g in bb_orfs[:3]) + cls._rand_seq(rng, 120)
        part_b = b"".join(cls._rand_seq(rng, 120) + g for g in bb_orfs[3:]) + cls._rand_seq(rng, 120)
        # p_known contains TWO copies of `is_rep`, splitting short-read cDBG into 2 anchor unitigs across `is_rep`
        p_known = part_a + is_rep + part_b + is_rep

        small_orfs = [cls._orf(rng, 250) for _ in range(3)]
        p_small = b"".join(cls._rand_seq(rng, 120) + g for g in small_orfs) + cls._rand_seq(rng, 120)
        cryp_orfs = [cls._orf(rng, 250) for _ in range(3)]
        p_cryptic = (b"".join(cls._rand_seq(rng, 120) + g for g in cryp_orfs) + cls._rand_seq(rng, 120))[:3_200]

        chr_left = b"".join(cls._rand_seq(rng, 120) + cls._orf(rng, 240) for _ in range(8))
        chr_right = b"".join(cls._rand_seq(rng, 120) + cls._orf(rng, 240) for _ in range(8))
        chromosome = chr_left + is_rep + chr_right

        alt_a = (
            b"".join(cls._rand_seq(rng, 120) + cls._orf(rng, 220) for _ in range(3)) + is_rep + cls._rand_seq(rng, 120)
        )
        alt_b = (
            b"".join(cls._rand_seq(rng, 120) + cls._orf(rng, 220) for _ in range(3)) + is_rep + cls._rand_seq(rng, 120)
        )
        db_ids = [
            f"{n} [topology=circular]".encode("ascii")
            for n in ("ref_p1", "ref_p2", "ref_p3", "ref_s1", "ref_s2", "ref_m1", "ref_m2")
        ]
        db_seqs = Seqs.from_parts(db_ids, [part_a + part_b, p_known, p_known, p_small, p_small, alt_a, alt_b])
        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            db_seqs
        )
        assert isinstance(pan, PanPlasmids)
        return {
            "chromosome": chromosome,
            "p_known": p_known,
            "part_a": part_a,
            "part_b": part_b,
            "p_small": p_small,
            "p_cryptic": p_cryptic,
            "is_rep": is_rep,
            "db": pan,
            "priors": PriorBuilder()(pan),
        }

    @staticmethod
    def _rc(seq: bytes) -> bytes:
        return Seqs.from_parts([b"r"], [seq]).reverse_complement()[0].seq.tobytes()

    @staticmethod
    def write_paired_fastq(
        r1_path: Path,
        r2_path: Path | None,
        contigs: list[tuple[bytes, bool, int]],
        *,
        seed: int = 7,
    ) -> None:
        tpls = Seqs.from_parts([f"c{i}".encode("ascii") for i in range(len(contigs))], [c[0] for c in contigs])
        reads = ReadSimulator(
            error_model=ErrorModel.ILLUMINA,
            coverage=1.0,
            read_length=120,
            insert_mean=260.0,
            insert_std=20.0,
            seed=seed,
        )(tpls, weights=[float(c[2]) for c in contigs], circular=[c[1] for c in contigs])
        if r2_path is None:
            BioIO.write(r1_path, reads, fmt="fastq")
        else:
            FastqWriter.to_paired_files(reads, r1_path, r2_path)

    @staticmethod
    def write_long_fastq(
        path: Path,
        contigs: list[tuple[bytes, bool, int]],
        *,
        error_model: ErrorModel = ErrorModel.ONT,
        read_len: int = 3_500,
        prepend_short_frag: bool = False,
        seed: int = 99,
    ) -> None:
        tpls = Seqs.from_parts([f"l{i}".encode("ascii") for i in range(len(contigs))], [c[0] for c in contigs])
        reads = ReadSimulator(
            error_model=error_model,
            coverage=1.0,
            read_length=read_len,
            length_std=250.0,
            min_length=500,
            seed=seed,
        )(tpls, weights=[float(c[2]) for c in contigs], circular=[c[1] for c in contigs])
        if prepend_short_frag and contigs:
            frag = Reads.from_seqs(Seqs.from_parts([b"long_short_frag0"], [contigs[0][0][:500]]), default_qual=20)
            reads = Reads.concat([frag, reads])
        BioIO.write(path, reads, fmt="fastq")


@pytest.fixture(scope="module")
def synth_isolate() -> dict[str, Any]:
    return _SynthIsolate.build()


class TestPlasmidAssembly:
    @staticmethod
    def _fast_assembler(**kwargs: Any) -> PlasmidAssembler:
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=10, canonical=True)
        return PlasmidAssembler(
            assembler=Assembler(k=31, min_count=3, min_base_qual=15, max_tip_len=80, max_bubble_len=150, min_depth=3.0),
            mdbg=SeederAssembler(k=5, seeder=seeder, min_count=2, min_depth=2.0, max_tip_len=1500, max_bubble_len=1500),
            min_plasmid_bp=1_000,
            max_plasmid_bp=13_000,
            **kwargs,
        )

    def test_short_read_pan_prior_stitching_detachment_and_zero_hit_rejection(
        self, synth_isolate: dict[str, Any], tmp_path: Path
    ) -> None:
        r1, r2, inter = tmp_path / "iso1_R1.fastq", tmp_path / "iso1_R2.fastq", tmp_path / "iso1_inter.fastq"
        contigs = [
            (synth_isolate["chromosome"], False, 25),
            (synth_isolate["p_known"], True, 35),
            (synth_isolate["p_small"], True, 40),
            (synth_isolate["p_cryptic"], True, 45),
        ]
        _SynthIsolate.write_paired_fastq(r1, r2, contigs, seed=11)
        _SynthIsolate.write_paired_fastq(inter, None, contigs, seed=12)

        # Paired R1/R2 guided by PanPriors stitches p_known across dual IS repeats, keeps p_small, detaches chr, drops 0-hit p_cryptic
        out_p = tmp_path / "paired.bacz"
        res = PlongWorkflow.assemble_files(synth_isolate["priors"], [r1, r2], out_p, assembler=self._fast_assembler())
        asm = Archive.load(out_p)
        assert isinstance(asm, Assemblies) and res["sample"] == "iso1" and len(asm) == 2
        lens = sorted(int(np.sum(asm[i].contig_lengths)) for i in range(len(asm)))
        assert 2_400 <= lens[0] <= 3_400 and 6_000 <= lens[1] <= 9_000
        # p_known resolved into 1 circular contig despite two identical 1 kb IS repeats!
        assert int(asm[0].n_nodes) == 1 and bool(asm.is_circular_nodes[0])

        # Interleaved FASTQ with bound PanPriors reuse via bind_targets returns a standard BoundTool
        bound = self._fast_assembler(sample="iso_inter").bind_targets(synth_isolate["priors"])
        assert isinstance(bound, BoundTool) and isinstance(bound.bound_batch, PanPriors)
        _, reads_i = ReadIngestor().ingest_sample([inter])
        asm_i = bound(reads_i)
        assert len(asm_i) == 2

    def test_dropout_0m_scaffolding_and_dovetail_tip_closure(self, synth_isolate: dict[str, Any]) -> None:
        pa = self._fast_assembler()
        priors = synth_isolate["priors"]
        part_a, part_b = synth_isolate["part_a"], synth_isolate["part_b"]

        # 1) Unclosed syntenic coverage dropout (part_a and reverse-complemented part_b with no DNA overlap) -> 1 Assembly with 0M scaffold
        raw_drop = Assemblies.from_seqs(
            Seqs.from_parts([b"u0", b"u1"], [part_a, _SynthIsolate._rc(part_b)]), circular=[False, False]
        )
        out_drop = pa.replace(sample=b"drop")(raw_drop, priors)
        assert len(out_drop) == 1 and out_drop.total_nodes == 2 and out_drop.total_edges >= 2
        assert len(out_drop.paths) >= 1

        # 2) Short exact terminal dovetail break (25 bp overlap, no graph edges) -> closed into 1 contig
        seq_ab = part_a + part_b
        cut = len(part_a)
        raw_dove = Assemblies.from_seqs(
            Seqs.from_parts([b"d0", b"d1"], [seq_ab[: cut + 25], seq_ab[cut:]]), circular=[False, False]
        )
        out_dove = pa.replace(sample=b"dove")(raw_dove, priors)
        assert len(out_dove) == 1 and out_dove.total_nodes == 1

    def test_long_read_stamping_and_standalone_long_cli(self, synth_isolate: dict[str, Any], tmp_path: Path) -> None:
        long_fq = tmp_path / "ont_q20.fastq"
        _SynthIsolate.write_long_fastq(
            long_fq,
            [(synth_isolate["p_known"], True, 25)],
            error_model=ErrorModel.ONT,
            read_len=3_500,
            prepend_short_frag=True,
            seed=21,
        )
        _, reads = ReadIngestor().ingest_sample([long_fq])
        assert len(reads) > 1 and int(reads.lengths[0]) == 500 and bool(np.all(reads.is_long_mask))
        assert bool(np.all(reads.chemistries != int(ReadChemistry.UNKNOWN)))

        prior_path, out_bacz = tmp_path / "prior.bacz", tmp_path / "long_asm.bacz"
        Archive.save_atomic(synth_isolate["priors"], prior_path)
        argv = f"assemble {prior_path} --long {long_fq} --max-plasmid-bp 13000 --mdbg-max-tip-len 1500 --mdbg-max-bubble-len 1500 -o {out_bacz}".split()
        res = App.CLI(argv)
        assert res["n_plasmids"] >= 1 and isinstance(Archive.load(out_bacz), Assemblies)

    def test_hybrid_bridge_and_long_first_with_polish_and_rescue(
        self, synth_isolate: dict[str, Any], tmp_path: Path
    ) -> None:
        r1, r2 = tmp_path / "hyb_R1.fastq", tmp_path / "hyb_R2.fastq"
        pe_ctgs = [
            (synth_isolate["chromosome"], False, 25),
            (synth_isolate["p_known"], True, 35),
            (synth_isolate["p_small"], True, 40),
            (synth_isolate["p_cryptic"], True, 45),
        ]
        _SynthIsolate.write_paired_fastq(r1, r2, pe_ctgs, seed=31)
        r9_fq, hifi_fq = tmp_path / "hyb_r9.fastq", tmp_path / "hyb_hifi.fastq"
        r9_model = ErrorModel.from_rates(
            chemistry=ReadChemistry.ONT,
            sub_rate=0.03,
            ins_rate=0.01,
            del_rate=0.01,
            qual_5p=12.0,
            qual_mid=12.0,
            qual_3p=11.0,
        )
        _SynthIsolate.write_long_fastq(
            r9_fq,
            [(synth_isolate["chromosome"], False, 12), (synth_isolate["p_known"], True, 20)],
            error_model=r9_model,
            read_len=3_500,
            seed=32,
        )
        steps_bridge: list[str] = []
        out_bridge = tmp_path / "hyb_bridge.bacz"
        with StepEvent.listen(lambda ev: steps_bridge.append(ev.step)):
            PlongWorkflow.assemble_files(
                synth_isolate["priors"],
                [r1, r2],
                out_bridge,
                assembler=self._fast_assembler(hybrid_mode="auto"),
                long_reads=r9_fq,
            )
        assert "cdbg" in steps_bridge and "bridge" in steps_bridge
        asm_br = Archive.load(out_bridge)
        assert isinstance(asm_br, Assemblies) and len(asm_br) == 2
        assert max(int(np.sum(asm_br[i].contig_lengths)) for i in range(len(asm_br))) <= 13_000

        _SynthIsolate.write_long_fastq(
            hifi_fq,
            [(synth_isolate["p_known"], True, 20)],
            error_model=ErrorModel.PACBIO_HIFI,
            read_len=3_500,
            seed=33,
        )
        steps_lf: list[str] = []
        out_lf = tmp_path / "hyb_lf.bacz"
        with StepEvent.listen(lambda ev: steps_lf.append(ev.step)):
            PlongWorkflow.assemble_files(
                synth_isolate["db"],
                [r1, r2],
                out_lf,
                assembler=self._fast_assembler(hybrid_mode="long_first", polisher_rounds=1),
                long_reads=hifi_fq,
            )
        assert "mdbg" in steps_lf and "polish" in steps_lf and "rescue" in steps_lf
        asm_lf = Archive.load(out_lf)
        assert isinstance(asm_lf, Assemblies) and len(asm_lf) == 2
        assert any(2_400 <= int(np.sum(asm_lf[i].contig_lengths)) <= 3_400 for i in range(len(asm_lf)))

    def test_gfa_input_polish_extract_tsv_and_viz(self, synth_isolate: dict[str, Any], tmp_path: Path) -> None:
        p_mut = bytearray(synth_isolate["p_known"])
        p_mut[300] = ord("C") if p_mut[300] != ord("C") else ord("G")
        raw_asm = Assemblies.from_seqs(
            Seqs.from_parts(
                [b"u_chr", b"u_known", b"u_cryp"],
                [synth_isolate["chromosome"], bytes(p_mut), synth_isolate["p_cryptic"]],
            ),
            circular=[False, True, True],
        )
        gfa_in = tmp_path / "draft.gfa"
        BioIO.write(gfa_in, raw_asm, fmt="gfa")

        r1, r2 = tmp_path / "gfa_R1.fastq", tmp_path / "gfa_R2.fastq"
        _SynthIsolate.write_paired_fastq(r1, r2, [(synth_isolate["p_known"], True, 30)], seed=41)
        out_bacz = tmp_path / "from_gfa.bacz"
        PlongWorkflow.assemble_files(
            synth_isolate["priors"],
            [r1, r2],
            out_bacz,
            assembler=self._fast_assembler(polisher_rounds=1, rescue_unmapped_short=False),
            long_reads=gfa_in,
            sample="gfa_iso",
        )
        asm = Archive.load(out_bacz)
        # Retains only corroborated p_known (drops chromosome and 0-hit p_cryptic)
        assert isinstance(asm, Assemblies) and len(asm) == 1

        genomes = Extractor(gene_finder=GeneFinder(meta=True))(asm)
        assert len(genomes) == 1 and bool(genomes.circular[0])

        for tbl in ("plasmids", "unitigs", "links"):
            tsv_p = tmp_path / f"asm_{tbl}.tsv"
            PlongTsv.export(out_bacz, tsv_p, table=tbl)
            lines = tsv_p.read_text(encoding="utf-8").splitlines()
            assert lines[0].startswith("plasmid\t") and len(lines) >= 2

        insp = Visualizer().inspect(out_bacz)
        assert insp.kind == "assemblies" and "assembly" in insp.views and "plasmids" in insp.views
        assert insp.views["assembly"].points.num_rows == asm.total_nodes and len(insp.dna_seqs) > 0
        assert Visualizer().inspect(gfa_in).kind == "assemblies"
