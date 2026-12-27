r"""Synthetic single-isolate tests for Stage-0 plasmid assembly (`PlasmidAssembler`, `ReadIngestor`, `plong assemble`)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.io.auto import BioIO
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, SeederAssembler
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs

from plong.assemble import PlasmidAssembler
from plong.cli import App
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive, ReadIngestor
from plong.pipeline import PlongPipeline
from plong.tsv import PlongTsv
from plong.viz import Visualizer


class _SynthIsolate:
    r"""Deterministic synthetic genome (chromosome + shared IS repeat + DB plasmid + novel cryptic plasmid)."""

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
        bb_orfs = [cls._orf(rng, 240) for _ in range(5)]
        pl_core = b"".join(cls._rand_seq(rng, 120) + g for g in bb_orfs) + cls._rand_seq(rng, 120)
        p_known = pl_core + is_rep
        cryp_orfs = [cls._orf(rng, 260) for _ in range(3)]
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
            b"ref_p1 [topology=circular]",
            b"ref_p2 [topology=circular]",
            b"ref_p3 [topology=circular]",
            b"ref_m1 [topology=circular]",
            b"ref_m2 [topology=circular]",
        ]
        db_seqs = Seqs.from_parts(
            db_ids, [pl_core + cls._rand_seq(rng, 120), pl_core + cls._rand_seq(rng, 120), p_known, alt_a, alt_b]
        )
        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            db_seqs
        )
        assert isinstance(pan, PanPlasmids)
        return {"chromosome": chromosome, "p_known": p_known, "p_cryptic": p_cryptic, "is_rep": is_rep, "db": pan}

    @staticmethod
    def _rc(seq: bytes) -> bytes:
        return Seqs.from_parts([b"r"], [seq]).reverse_complement()[0].seq.tobytes()

    @classmethod
    def write_paired_fastq(
        cls,
        r1_path: Path,
        r2_path: Path | None,
        contigs: list[tuple[bytes, bool, int]],
        *,
        read_len: int = 120,
        insert_len: int = 240,
        seed: int = 7,
    ) -> None:
        rng = np.random.default_rng(seed)
        r1_lines: list[bytes] = []
        r2_lines: list[bytes] = []
        qual, rid = b"I" * read_len, 0
        for seq, is_circ, cov in contigs:
            n_len = len(seq)
            doubled = seq + seq if is_circ else seq
            n_pairs = max(1, (n_len * cov) // (2 * read_len))
            max_start = n_len if is_circ else max(1, n_len - insert_len)
            for s in rng.integers(0, max_start, size=n_pairs).tolist():
                frag = doubled[s : s + insert_len]
                if len(frag) < read_len:
                    continue
                s1, s2 = frag[:read_len], cls._rc(frag[-read_len:])
                rid += 1
                h1, h2 = f"@rd{rid}/1\n".encode("ascii"), f"@rd{rid}/2\n".encode("ascii")
                rec1 = [h1, s1 + b"\n+\n", qual + b"\n"]
                rec2 = [h2, s2 + b"\n+\n", qual + b"\n"]
                if r2_path is None:
                    r1_lines.extend(rec1 + rec2)
                else:
                    r1_lines.extend(rec1)
                    r2_lines.extend(rec2)
        r1_path.write_bytes(b"".join(r1_lines))
        if r2_path is not None:
            r2_path.write_bytes(b"".join(r2_lines))

    @classmethod
    def write_long_fastq(
        cls,
        path: Path,
        contigs: list[tuple[bytes, bool, int]],
        *,
        read_len: int = 3_500,
        phred: int = 25,
        err_rate: float = 0.0,
        prepend_short_frag: bool = False,
        seed: int = 99,
    ) -> None:
        rng = np.random.default_rng(seed)
        bases, q_ch, lines, rid = np.frombuffer(b"ACGT", dtype=np.uint8), bytes([33 + phred]), [], 0
        if prepend_short_frag and contigs:
            frag = contigs[0][0][:500]
            lines.extend([b"@long_short_frag0\n", frag + b"\n+\n", q_ch * len(frag) + b"\n"])
        for seq, is_circ, cov in contigs:
            n_len = len(seq)
            doubled = seq + seq + seq if is_circ else seq
            eff_rl = min(read_len, n_len)
            n_reads = max(4, (n_len * cov) // max(eff_rl, 1))
            max_s = n_len if is_circ else max(1, n_len - eff_rl)
            for s in rng.integers(0, max_s, size=n_reads).tolist():
                sub = bytearray(doubled[s : s + eff_rl])
                if err_rate > 0.0:
                    for idx in np.flatnonzero(rng.random(len(sub)) < err_rate).tolist():
                        sub[idx] = int(bases[int(rng.integers(0, 4))])
                raw = cls._rc(bytes(sub)) if bool(rng.integers(0, 2)) else bytes(sub)
                rid += 1
                lines.extend([f"@lr{rid}\n".encode("ascii"), raw + b"\n+\n", q_ch * len(raw) + b"\n"])
        path.write_bytes(b"".join(lines))


@pytest.fixture(scope="module")
def synth_isolate() -> dict[str, Any]:
    return _SynthIsolate.build()


class TestPlasmidAssembly:
    @staticmethod
    def _fast_assembler(**kwargs: Any) -> PlasmidAssembler:
        return PlasmidAssembler(
            assembler=Assembler(k=31, min_count=3, min_base_qual=15, max_tip_len=80, max_bubble_len=150, min_depth=3.0),
            mdbg=SeederAssembler(
                k=5,
                seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=10, canonical=True),
                min_count=2,
                min_depth=2.0,
                max_tip_len=1500,
                max_bubble_len=1500,
            ),
            min_plasmid_bp=1_000,
            max_plasmid_bp=12_000,
            **kwargs,
        )

    def test_short_read_paired_interleaved_bait_and_is26_detachment(
        self, synth_isolate: dict[str, Any], tmp_path: Path
    ) -> None:
        r1, r2, inter = tmp_path / "iso1_R1.fastq", tmp_path / "iso1_R2.fastq", tmp_path / "iso1_inter.fastq"
        contigs = [
            (synth_isolate["chromosome"], False, 25),
            (synth_isolate["p_known"], True, 35),
            (synth_isolate["p_cryptic"], True, 45),
        ]
        _SynthIsolate.write_paired_fastq(r1, r2, contigs, seed=11)
        _SynthIsolate.write_paired_fastq(inter, None, contigs, seed=12)

        # Unbaited paired R1 R2 recovers p_known + novel p_cryptic while detaching chromosome
        out_unbaited = tmp_path / "unbaited.bacz"
        res = PlongPipeline.assemble_files(
            [r1, r2], out_unbaited, assembler=self._fast_assembler(bait=False), db=synth_isolate["db"]
        )
        asm = Archive.load(out_unbaited)
        assert isinstance(asm, Assemblies) and res["sample"] == "iso1" and len(asm) >= 2
        lens = sorted(int(np.sum(asm[i].contig_lengths)) for i in range(len(asm)))
        assert all(ln <= 12_000 for ln in lens)
        assert any(2_800 <= ln <= 3_600 for ln in lens) and any(4_500 <= ln <= 7_000 for ln in lens)

        # Baited auto-interleaved FASTQ with --db-only retains Stage-2 plasmid and drops novel cryptic
        out_baited = tmp_path / "baited.bacz"
        PlongPipeline.assemble_files(
            [inter], out_baited, assembler=self._fast_assembler(bait=True, db_only=True), db=synth_isolate["db"]
        )
        asm_b = Archive.load(out_baited)
        assert isinstance(asm_b, Assemblies) and len(asm_b) == 1
        assert 4_500 <= int(np.sum(asm_b.contig_lengths)) <= 7_000

    def test_long_read_stamping_and_standalone_long_cli(self, synth_isolate: dict[str, Any], tmp_path: Path) -> None:
        long_fq = tmp_path / "ont_q25.fastq"
        _SynthIsolate.write_long_fastq(
            long_fq, [(synth_isolate["p_known"], True, 20)], read_len=3_200, phred=25, prepend_short_frag=True, seed=21
        )
        # Verify run-level stamp_long_reads marks even the 500 bp first read as IS_LONG=1
        _, reads = ReadIngestor().ingest_sample([long_fq], get_bloom_and_k=lambda: (None, 21))
        assert len(reads) > 1 and int(reads.lengths[0]) == 500 and bool(np.all(reads.is_long_mask))

        # Standalone `--long` via CLI builds Assemblies without failing TTY stdin check
        db_path, out_bacz = tmp_path / "pan.bacz", tmp_path / "long_asm.bacz"
        Archive.save_atomic(synth_isolate["db"], db_path)
        argv = [
            "assemble",
            "--long",
            str(long_fq),
            "-d",
            str(db_path),
            "--max-plasmid-bp",
            "12000",
            "--mdbg-max-tip-len",
            "1500",
            "--mdbg-max-bubble-len",
            "1500",
            "-o",
            str(out_bacz),
        ]
        res = App.CLI.run(argv)
        assert res["n_plasmids"] >= 1 and isinstance(Archive.load(out_bacz), Assemblies)

    def test_hybrid_bridge_and_long_first_with_polish_and_rescue(
        self, synth_isolate: dict[str, Any], tmp_path: Path
    ) -> None:
        r1, r2 = tmp_path / "hyb_R1.fastq", tmp_path / "hyb_R2.fastq"
        _SynthIsolate.write_paired_fastq(
            r1,
            r2,
            [
                (synth_isolate["chromosome"], False, 25),
                (synth_isolate["p_known"], True, 35),
                (synth_isolate["p_cryptic"], True, 45),
            ],
            seed=31,
        )
        # 1) Noisy Q3 R9.4-like long reads trigger adaptive `"bridge"` mode
        r9_fq = tmp_path / "hyb_r9.fastq"
        _SynthIsolate.write_long_fastq(
            r9_fq,
            [(synth_isolate["chromosome"], False, 12), (synth_isolate["p_known"], True, 20)],
            read_len=3_500,
            phred=3,
            err_rate=0.04,
            seed=32,
        )
        stages_bridge: list[str] = []
        out_bridge = tmp_path / "hyb_bridge.bacz"
        PlongPipeline.assemble_files(
            [r1, r2],
            out_bridge,
            assembler=self._fast_assembler(hybrid_mode="auto"),
            long_reads=r9_fq,
            db=synth_isolate["db"],
            on_stage=lambda ev: stages_bridge.append(ev.stage),
        )
        assert "cdbg" in stages_bridge and "bridge" in stages_bridge
        asm_br = Archive.load(out_bridge)
        assert isinstance(asm_br, Assemblies) and len(asm_br) >= 2
        assert max(int(np.sum(asm_br[i].contig_lengths)) for i in range(len(asm_br))) <= 12_000

        # 2) Clean Q25 long reads (missing p_cryptic) + short reads -> long_first + polish + cryptic rescue
        q25_fq = tmp_path / "hyb_q25.fastq"
        _SynthIsolate.write_long_fastq(
            q25_fq, [(synth_isolate["p_known"], True, 20)], read_len=3_500, phred=25, seed=33
        )
        stages_lf: list[str] = []
        out_lf = tmp_path / "hyb_lf.bacz"
        PlongPipeline.assemble_files(
            [r1, r2],
            out_lf,
            assembler=self._fast_assembler(hybrid_mode="long_first", polisher_rounds=1),
            long_reads=q25_fq,
            db=synth_isolate["db"],
            on_stage=lambda ev: stages_lf.append(ev.stage),
        )
        assert "mdbg" in stages_lf and "polish" in stages_lf and "rescue" in stages_lf
        asm_lf = Archive.load(out_lf)
        assert isinstance(asm_lf, Assemblies)
        assert any(2_800 <= int(np.sum(asm_lf[i].contig_lengths)) <= 3_600 for i in range(len(asm_lf)))

    def test_gfa_input_reference_guided_extract_tsv_and_viz(
        self, synth_isolate: dict[str, Any], tmp_path: Path
    ) -> None:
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
        out_bacz, out_fa, out_gfa = tmp_path / "from_gfa.bacz", tmp_path / "from_gfa.fna", tmp_path / "from_gfa.gfa"
        PlongPipeline.assemble_files(
            [r1, r2],
            out_bacz,
            assembler=self._fast_assembler(reference_guided=True, polisher_rounds=1, rescue_unmapped_short=False),
            long_reads=gfa_in,
            db=synth_isolate["db"],
            sample="gfa_iso",
            fasta=out_fa,
            gfa=out_gfa,
        )
        asm = Archive.load(out_bacz)
        assert isinstance(asm, Assemblies) and len(asm) == 2
        assert out_fa.is_file() and out_fa.stat().st_size > 0 and out_gfa.is_file() and out_gfa.stat().st_size > 0

        genomes = Extractor(gene_finder=GeneFinder(meta=True)).from_assemblies(asm)
        assert len(genomes) == 2 and bool(np.all(genomes.circular))

        for tbl in ("plasmids", "unitigs", "links"):
            tsv_p = tmp_path / f"asm_{tbl}.tsv"
            PlongTsv.export(out_bacz, tsv_p, table=tbl)
            lines = tsv_p.read_text(encoding="utf-8").splitlines()
            assert lines[0].startswith("plasmid\t") and len(lines) >= 2

        insp = Visualizer().inspect(out_bacz)
        assert insp.stage == "assembly" and "assembly" in insp.views and "plasmids" in insp.views
        assert insp.views["assembly"].points.num_rows == asm.total_nodes and len(insp.dna_seqs) > 0
        assert Visualizer().inspect(gfa_in).stage == "assembly"
