r"""End-to-end standard-stream `.bacz`/FASTA piping and `pyclio` TTY-guard tests."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from baclib.io.auto import BioIO
from baclib.io.codec import BaczCodec
from baclib.io.store import BatchStore
from baclib.io.zstd import SeekableZstd
from baclib.seq.assembly import Assemblies
from baclib.seq.models import Seqs

from plong.cli import App
from plong.compact import PanPlasmids
from plong.io import Archive


class _FakeBinaryStdStream:
    r"""Minimal `sys.stdin`/`sys.stdout` stand-in exposing `.buffer` and configurable `isatty()`."""

    def __init__(self, initial: bytes = b"", *, tty: bool = False) -> None:
        self.buffer = io.BytesIO(initial)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty

    def write(self, text: str) -> int:
        return self.buffer.write(text.encode("utf-8"))

    def flush(self) -> None:
        self.buffer.flush()


class _PipeFixture:
    r"""Compact circular plasmid FASTA fixtures for piping tests."""

    _SD: bytes = b"AAGGAGGTGATAA"
    _SPACER: bytes = b"GCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT" * 2
    _ORF_A: bytes = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    _ORF_B: bytes = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    _ORF_C: bytes = b"ATG" + (b"AAAGTTGACGCTATCCTGGAAGCTCTGAAACCTGTTGAAATCAAAGCTGACGTTCTGAAA" * 8) + b"TAA"

    @classmethod
    def sample_fasta_bytes(cls) -> bytes:
        seq = cls._SPACER + cls._SD + cls._ORF_A + cls._SPACER + cls._SD + cls._ORF_B + cls._SPACER
        return b">plasmid_1 [topology=circular]\n" + seq + b"\n>plasmid_2 [topology=circular]\n" + seq + b"\n"

    @classmethod
    def unrelated_fasta_bytes(cls) -> bytes:
        seq = cls._SPACER + cls._SD + cls._ORF_C + cls._SPACER
        return b">novel_unmatched\n" + seq + b"\n"

    @staticmethod
    def run_piped(
        monkeypatch: pytest.MonkeyPatch,
        argv: list[str],
        stdin_bytes: bytes = b"",
        *,
        stdin_tty: bool = False,
        stdout_tty: bool = False,
    ) -> bytes:
        fake_in = _FakeBinaryStdStream(stdin_bytes, tty=stdin_tty)
        fake_out = _FakeBinaryStdStream(b"", tty=stdout_tty)
        monkeypatch.setattr(sys, "stdin", fake_in)
        monkeypatch.setattr(sys, "stdout", fake_out)
        App.main(argv)
        return fake_out.buffer.getvalue()


class TestPlongPipes:
    def test_end_to_end_pipe_matches_file_pipeline_implicit_and_explicit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fa = tmp_path / "plasmids.fna"
        fa_bytes = _PipeFixture.sample_fasta_bytes()
        fa.write_bytes(fa_bytes)

        # Reference on-disk workflow
        s1, s2, s3, s4, ref_tsv = (
            tmp_path / "s1.bacz",
            tmp_path / "s2.bacz",
            tmp_path / "s3.bacz",
            tmp_path / "s4.bacz",
            tmp_path / "ref.tsv",
        )
        App.main(["extract", str(fa), "-t", "circular", "-o", str(s1)])
        App.main(["compact", str(s1), "-o", str(s2)])
        App.main(["compare", str(s2), "-o", str(s3)])
        App.main(["cluster", str(s3), "-o", str(s4)])
        App.main(["tsv", str(s4), "-o", str(ref_tsv)])
        expected_tsv = ref_tsv.read_bytes()

        # 1. Implicit 5-command pipe chain (zero `-` or `-o -` flags)
        b1 = _PipeFixture.run_piped(monkeypatch, ["extract", "-t", "circular"], fa_bytes)
        b2 = _PipeFixture.run_piped(monkeypatch, ["compact"], b1)
        b3 = _PipeFixture.run_piped(monkeypatch, ["compare"], b2)
        b4 = _PipeFixture.run_piped(monkeypatch, ["cluster"], b3)
        tsv_implicit = _PipeFixture.run_piped(monkeypatch, ["tsv"], b4)
        assert tsv_implicit == expected_tsv

        # 2. Explicit `-` and `-o -` chain + single-process `cluster <fa> | tsv`
        e1 = _PipeFixture.run_piped(monkeypatch, ["extract", "-", "-t", "circular", "-o", "-"], fa_bytes)
        e4 = _PipeFixture.run_piped(monkeypatch, ["cluster", "-", "-o", "-"], e1)
        tsv_explicit = _PipeFixture.run_piped(monkeypatch, ["tsv", "-", "-o", "-"], e4)
        assert tsv_explicit == expected_tsv

        auto_b4 = _PipeFixture.run_piped(monkeypatch, ["cluster", str(fa)], b"")
        auto_tsv = _PipeFixture.run_piped(monkeypatch, ["tsv"], auto_b4)
        assert auto_tsv == expected_tsv

    def test_real_subprocess_end_to_end_unix_pipe(self, tmp_path: Path) -> None:
        fa = tmp_path / "plasmids.fna"
        fa.write_bytes(_PipeFixture.sample_fasta_bytes())
        ref_b4 = tmp_path / "ref.bacz"
        ref_tsv = tmp_path / "ref.tsv"
        App.main(["cluster", str(fa), "-o", str(ref_b4)])
        App.main(["tsv", str(ref_b4), "-o", str(ref_tsv)])

        py = sys.executable
        with fa.open("rb") as fa_in:
            p1 = subprocess.Popen(
                [py, "-m", "plong.cli", "extract", "-t", "circular"], stdin=fa_in, stdout=subprocess.PIPE
            )
            p2 = subprocess.Popen([py, "-m", "plong.cli", "compact"], stdin=p1.stdout, stdout=subprocess.PIPE)
            p3 = subprocess.Popen([py, "-m", "plong.cli", "compare"], stdin=p2.stdout, stdout=subprocess.PIPE)
            p4 = subprocess.Popen([py, "-m", "plong.cli", "cluster"], stdin=p3.stdout, stdout=subprocess.PIPE)
            p5 = subprocess.Popen([py, "-m", "plong.cli", "tsv"], stdin=p4.stdout, stdout=subprocess.PIPE)
            for proc in (p1, p2, p3, p4):
                assert proc.stdout is not None
                proc.stdout.close()
            out, _ = p5.communicate(timeout=60)
            for proc in (p1, p2, p3, p4, p5):
                assert proc.wait(timeout=30) == 0
        assert out == ref_tsv.read_bytes()

    def test_zstd_fasta_vs_bacz_sniffing_streaming_search_and_viz(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fa_bytes = _PipeFixture.sample_fasta_bytes()
        fa_zst_bytes = SeekableZstd.compress(fa_bytes, frame_size=1024)
        fa_path = tmp_path / "queries.fna"
        fa_path.write_bytes(fa_bytes)

        # Build pan-plasmid database on disk and verify uncompressed .bacz stdin round-trip
        pan_path = tmp_path / "pan.bacz"
        App.main(["compact", str(fa_path), "-t", "circular", "-o", str(pan_path)])
        pan_obj = PanPlasmids.load(pan_path)
        assert b"plasmid_1" in pan_obj and pan_obj[b"plasmid_1"].name == b"plasmid_1"
        with BatchStore.open(pan_path, PanPlasmids) as pan_store:
            assert b"plasmid_1" in pan_store and pan_store[b"plasmid_1"].name == b"plasmid_1"
        raw_uncomp_pan = BaczCodec.encode_bytes(pan_obj, compress=False)
        tsv_uncomp = _PipeFixture.run_piped(monkeypatch, ["tsv"], raw_uncomp_pan)
        assert tsv_uncomp.splitlines()[0].startswith(b"plasmid\tlength_bp\t")
        assert len(tsv_uncomp.splitlines()) == 3

        # Stream .fna.zst -> extract --meta --batch-size 1 -> search --batch-size 1 -> tsv
        s1_stream = _PipeFixture.run_piped(
            monkeypatch,
            ["extract", "-t", "circular", "--meta", "--batch-size", "1"],
            fa_zst_bytes,
        )
        hits_stream = _PipeFixture.run_piped(
            monkeypatch,
            ["search", str(pan_path), "--batch-size", "1", "--min-prefilter-sim", "0.0", "--min-gain", "0.0"],
            s1_stream,
        )
        hits_tsv = _PipeFixture.run_piped(monkeypatch, ["tsv", "-c", "query,target"], hits_stream)
        lines = hits_tsv.decode().splitlines()
        assert lines[0] == "query\ttarget"
        assert len(lines) >= 3

        # 0-hit streaming search preserves schema and emits header-only TSV
        zero_hits = _PipeFixture.run_piped(
            monkeypatch,
            ["search", str(pan_path), "--meta", "--batch-size", "1"],
            _PipeFixture.unrelated_fasta_bytes(),
        )
        zero_tsv = _PipeFixture.run_piped(monkeypatch, ["tsv"], zero_hits)
        assert zero_tsv.decode().splitlines()[0].startswith("query\ttarget\t")
        assert len(zero_tsv.decode().splitlines()) == 1

        # Pipe database on stdin while passing query FASTA file path
        db_pipe_hits = _PipeFixture.run_piped(
            monkeypatch,
            ["search", "-", str(fa_path), "--min-prefilter-sim", "0.0", "--min-gain", "0.0"],
            pan_path.read_bytes(),
        )
        db_pipe_tsv = _PipeFixture.run_piped(monkeypatch, ["tsv", "-c", "query,target"], db_pipe_hits)
        assert len(db_pipe_tsv.decode().splitlines()) >= 3

        # Pipe pan-plasmid .bacz into `plong viz --no-open`
        html_out = tmp_path / "stdin_viz.html"
        pq_dir = tmp_path / "stdin_pq"
        _PipeFixture.run_piped(
            monkeypatch,
            ["viz", "--no-open", "-o", str(html_out), "--parquet-dir", str(pq_dir)],
            pan_path.read_bytes(),
        )
        assert html_out.is_file()
        assert "stdin" in html_out.read_text(encoding="utf-8")
        assert (pq_dir / "stdin_points.parquet").is_file()
        assert (pq_dir / "stdin_links.parquet").is_file()

    def test_tty_guards_and_duplicate_stream_validation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fa = tmp_path / "plasmids.fna"
        fa.write_bytes(_PipeFixture.sample_fasta_bytes())
        pan_path = tmp_path / "pan.bacz"
        cl_path = tmp_path / "clusters.bacz"
        App.main(["compact", str(fa), "-t", "circular", "-o", str(pan_path)])
        App.main(["cluster", str(pan_path), "-o", str(cl_path)])

        # Interactive TTY stdin/stdout rejections (exit code 2 ParseError)
        for argv, in_tty, out_tty in (
            (["extract"], True, False),
            (["tsv"], True, False),
            (["viz", "--no-open"], True, False),
            (["cluster", str(fa)], False, True),
            (["extract", str(fa), "-o", "-"], False, True),
        ):
            with pytest.raises(SystemExit) as exc:
                _PipeFixture.run_piped(monkeypatch, argv, stdin_tty=in_tty, stdout_tty=out_tty)
            assert exc.value.code == 2

        # `plong tsv <file.bacz>` MUST allow interactive TTY stdout
        tsv_tty_out = _PipeFixture.run_piped(monkeypatch, ["tsv", str(cl_path)], stdin_tty=True, stdout_tty=True)
        assert tsv_tty_out.splitlines()[0].startswith(b"plasmid\t")

        # --schema and --dry-run bypass TTY guards even when both stdin & stdout are TTYs
        with pytest.raises(SystemExit) as s_exc:
            _PipeFixture.run_piped(monkeypatch, ["extract", "--schema"], stdin_tty=True, stdout_tty=True)
        assert s_exc.value.code == 0

        dry_raw = _PipeFixture.run_piped(
            monkeypatch, ["cluster", "--dry-run", "--json"], stdin_tty=True, stdout_tty=True
        )
        dry_env = json.loads(dry_raw.decode())
        assert dry_env["ok"] is True and dry_env["dry_run"] is True

        # --json allows TTY stdout (captured in BytesIO), but rejects TTY stdin with JSON ParseError
        json_ok_raw = _PipeFixture.run_piped(
            monkeypatch, ["extract", str(fa), "--json"], stdin_tty=True, stdout_tty=True
        )
        json_ok = json.loads(json_ok_raw.decode())
        assert json_ok["ok"] is True and json_ok["result"]["size_bytes"] > 0

        fake_in = _FakeBinaryStdStream(b"", tty=True)
        fake_out = _FakeBinaryStdStream(b"", tty=True)
        monkeypatch.setattr(sys, "stdin", fake_in)
        monkeypatch.setattr(sys, "stdout", fake_out)
        with pytest.raises(SystemExit) as j_exc:
            App.main(["extract", "--json"])
        assert j_exc.value.code == 2
        json_err = json.loads(fake_out.buffer.getvalue().decode())
        assert json_err["ok"] is False and json_err["error"]["exit_code"] == 2

        # Duplicate stdin/stdout and --in-place on stdin DB errors
        with pytest.raises(ValueError, match="read once"):
            Archive.validate_single_stdin([Path("-")], Path("/dev/stdin"))
        with pytest.raises(ValueError, match="read once"):
            _PipeFixture.run_piped(monkeypatch, ["search", "-", "-", "-o", str(tmp_path / "x.bacz")])
        with pytest.raises(ValueError, match="read once"):
            _PipeFixture.run_piped(monkeypatch, ["compact", "-", "-b", "-", "-o", str(tmp_path / "y.bacz")])
        with pytest.raises(ValueError, match="--in-place"):
            _PipeFixture.run_piped(
                monkeypatch,
                ["search", "-", str(fa), "--in-place", "-o", str(tmp_path / "z.bacz")],
                pan_path.read_bytes(),
            )
        with pytest.raises(ValueError, match="multiple .bacz archives to stdout"):
            _PipeFixture.run_piped(monkeypatch, ["search", str(pan_path), str(fa), "-o", "-", "--dump-queries", "-"])
        # Non-BACZ stdin rejected cleanly by `plong tsv`
        with pytest.raises(ValueError, match="Expected a binary .bacz"):
            _PipeFixture.run_piped(monkeypatch, ["tsv"], b">not_a_bacz\nACGT\n")

    def test_fetch_and_assemble_tty_guards_and_pipes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fa = tmp_path / "plasmids.fna"
        fa.write_bytes(_PipeFixture.sample_fasta_bytes())
        pan_path = tmp_path / "pan.bacz"
        App.main(["compact", str(fa), "-t", "circular", "-o", str(pan_path)])

        sp, sd = _PipeFixture._SPACER, _PipeFixture._SD
        seq = sp + sd + _PipeFixture._ORF_A + sp + sd + _PipeFixture._ORF_B + sp
        gfa = tmp_path / "sample.gfa"
        BioIO.write(gfa, Assemblies.from_seqs(Seqs.from_parts([b"u0"], [seq]), circular=[True]), fmt="gfa")

        # TTY guards on fetch, prior & assemble
        for argv, in_tty, out_tty in (
            (["fetch"], False, True),
            (["prior"], True, False),
            (["assemble", str(pan_path)], True, False),
            (["assemble", str(pan_path), str(gfa)], False, True),
        ):
            with pytest.raises(SystemExit) as exc:
                _PipeFixture.run_piped(monkeypatch, argv, stdin_tty=in_tty, stdout_tty=out_tty)
            assert exc.value.code == 2

        # Standalone `plong assemble <db> --long <gfa> -o <file>` succeeds even when stdin & stdout are TTYs
        prior_path = tmp_path / "prior.bacz"
        App.main(["prior", str(pan_path), "-o", str(prior_path)])
        asm_out = tmp_path / "standalone_long.bacz"
        _PipeFixture.run_piped(
            monkeypatch,
            ["assemble", str(prior_path), "--long", str(gfa), "-o", str(asm_out)],
            stdin_tty=True,
            stdout_tty=True,
        )
        assert asm_out.is_file() and len(Archive.load(asm_out)) == 1

        # End-to-end pipe: `plong assemble <prior.bacz> <gfa> | plong search <pan.bacz> | plong tsv`
        b_asm = _PipeFixture.run_piped(monkeypatch, ["assemble", str(prior_path), str(gfa)], b"")
        b_hits = _PipeFixture.run_piped(
            monkeypatch,
            ["search", str(pan_path), "--min-prefilter-sim", "0.0", "--min-gain", "0.0"],
            b_asm,
        )
        tsv_out = _PipeFixture.run_piped(monkeypatch, ["tsv", "-c", "query,target"], b_hits)
        lines = tsv_out.decode().splitlines()
        assert lines[0] == "query\ttarget"
        assert len(lines) >= 2

    def test_piped_verbose_suppresses_spinner_and_prefixes_steps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fa, fa_bytes = tmp_path / "plasmids.fna", _PipeFixture.sample_fasta_bytes()
        fa.write_bytes(fa_bytes)
        err_ext, err_cmp, err_plain = (
            _FakeBinaryStdStream(tty=True),
            _FakeBinaryStdStream(tty=True),
            _FakeBinaryStdStream(),
        )
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setattr(sys, "stderr", err_ext)
        b_ext = _PipeFixture.run_piped(monkeypatch, ["extract", "-t", "circular", "-V"], fa_bytes)
        monkeypatch.setattr(sys, "stderr", err_cmp)
        _PipeFixture.run_piped(monkeypatch, ["compact", "-V", "-o", str(tmp_path / "pan.bacz")], b_ext, stdout_tty=True)
        monkeypatch.setattr(sys, "stderr", err_plain)
        _PipeFixture.run_piped(
            monkeypatch, ["extract", str(fa), "-t", "circular", "-V", "-o", str(tmp_path / "g.bacz")], stdin_tty=True
        )
        ext_log, cmp_log, plain_log = err_ext.buffer.getvalue(), err_cmp.buffer.getvalue(), err_plain.buffer.getvalue()
        assert b"\033[36m" in ext_log and b"extract \xc2\xb7 genes" in ext_log and b"\r\033[2K" not in ext_log
        assert b"\033[?25l" not in cmp_log and b"loading plasmid archives" not in cmp_log
        assert b"\033[36m" in cmp_log and b"compact \xc2\xb7 deduplicate" in cmp_log and b"\r\033[2K" not in cmp_log
        assert b"\r\033[2K" not in plain_log and b"genes " in plain_log and b"extract \xc2\xb7" not in plain_log
