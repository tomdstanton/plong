r"""Regression tests for zero-overhead transient `-V` progress bars across fetch, compact, search, extract, and tsv."""

import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.client.plsdb import PlsdbClient
from baclib.seq.models import Seqs
from baclib.types import Types
from clio.color import Colors

from plong.cli import App
from plong.io import StepEvent


class _FakeStd:
    r"""Minimal `sys.stdin`/`sys.stdout`/`sys.stderr` stand-in with configurable `isatty()`."""

    def __init__(self, initial: bytes = b"", *, tty: bool = False) -> None:
        self.buffer = io.BytesIO(initial)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty

    def write(self, text: str) -> int:
        return self.buffer.write(text.encode("utf-8"))

    def flush(self) -> None:
        self.buffer.flush()


class _MultiChunkPlsdbClient(PlsdbClient):
    r"""Offline `PlsdbClient` returning 4 accessions across multiple chunks for progress bar testing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        super().__init__(polite_delay=0.0, max_concurrency=1, max_retries=0)

    def filter_accessions(self, **kwargs: Any) -> Types.BytesArray:
        del kwargs
        return np.array([b"NZ_P01.1", b"NZ_P02.1", b"NZ_P03.1", b"NZ_P04.1"], dtype="S")

    def fetch_seqs(self, plasmids: Any, *, poll_interval: float = 2.0, max_wait: float = 300.0) -> Seqs[Any]:
        del poll_interval, max_wait
        accs = [a.encode("utf-8") if isinstance(a, str) else bytes(a) for a in plasmids]
        return Seqs.from_parts(accs, [b"ATG" + b"GCT" * 800 + b"TAA"] * len(accs))


class _ProgressFixture:
    r"""Synthetic circular plasmids with distinct homologous proteins triggering prefilter + DP align."""

    @staticmethod
    def write_homologous_fasta(path: Path) -> None:
        sd = b"AAGGAGGTGATAA"
        sp = b"GCTAGCTAGCATCGATCGAT" * 6
        base = b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 6
        orf1 = b"ATG" + base + b"TAA"
        # Diverged protein (~85% AA identity with 1 codon indel) forces banded DP alignment
        orf2 = b"ATG" + base[:90] + b"GAAGTT" + base[96:180] + b"ATGCTG" + base[189:] + b"TAA"
        orf3 = b"ATG" + base[:60] + b"CGTAAA" + base[66:240] + b"TTCGAA" + base[246:] + b"TAA"
        path.write_bytes(
            b">p1 [topology=circular]\n"
            + sp
            + sd
            + orf1
            + sp
            + sd
            + orf2
            + sp
            + b"\n>p2 [topology=circular]\n"
            + sp
            + sd
            + orf1
            + sp
            + sd
            + orf3
            + sp
            + b"\n"
        )


class TestVerboseProgressBars:
    def test_noop_singleton_when_unsubscribed(self) -> None:
        with StepEvent.progress("download", total=100, unit="accessions") as bar:
            assert bar is StepEvent._NOOP
            assert bar.enabled is False
            bar.update(50)

    def test_fetch_piped_stdout_renders_transient_accession_bar(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("plong.workflow.PlsdbClient", _MultiChunkPlsdbClient)
        out_pipe = _FakeStd(tty=False)
        err_tty = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdout", out_pipe)
        monkeypatch.setattr(sys, "stderr", err_tty)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("CLIO_AGENT", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv("COLUMNS", "120")

        App.CLI(["fetch", "-V", "-s", "573", "--chunk-size", "2"])
        raw = err_tty.buffer.getvalue().decode("utf-8")
        plain = Colors.strip_ansi(raw)
        assert "fetch · download" in plain
        assert "4/4 accessions" in plain and "━" in plain
        assert "\r\033[2K" in raw
        assert "plong fetch" in plain and "Output  : stdout (bacz," in plain

    def test_compact_homology_bars_standalone_piped_and_suppressed_modes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fa = tmp_path / "hom.fna"
        _ProgressFixture.write_homologous_fasta(fa)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("CLIO_AGENT", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv("COLUMNS", "120")

        # Standalone -V on TTY stderr shows both homology · prefilter and homology · align bars
        err_tty = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_tty)
        pan_out = tmp_path / "pan.bacz"
        App.CLI(["compact", str(fa), "-o", str(pan_out), "--meta", "-V"])
        plain = Colors.strip_ansi(err_tty.buffer.getvalue().decode("utf-8"))
        assert "homology · prefilter" in plain and "proteins" in plain
        assert "homology · align" in plain and "pairs" in plain
        assert "plong compact" in plain and "✔" not in plain

        # Piped stdin -> file compact -V still renders post-EOF homology bars
        err_pipe = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdin", _FakeStd(fa.read_bytes(), tty=False))
        monkeypatch.setattr(sys, "stderr", err_pipe)
        App.CLI(["compact", "-o", str(tmp_path / "pan_pipe.bacz"), "--meta", "-V"])
        pipe_plain = Colors.strip_ansi(err_pipe.buffer.getvalue().decode("utf-8"))
        assert "compact · homology · prefilter" in pipe_plain
        assert "compact · homology · align" in pipe_plain

        # Non-TTY stderr and --json emit zero progress bar glyphs
        err_ntty = _FakeStd(tty=False)
        monkeypatch.setattr(sys, "stderr", err_ntty)
        App.CLI(["compact", str(fa), "-o", str(tmp_path / "pan_ntty.bacz"), "--meta", "-V"])
        assert "━" not in err_ntty.buffer.getvalue().decode("utf-8")

        App.CLI(["compact", str(fa), "-o", str(tmp_path / "pan_json.bacz"), "--meta", "-V", "--json"])
        env = json.loads(capsys.readouterr().out.strip())
        assert env["ok"] is True
        assert all("━" not in m["text"] for m in env["messages"])

    def test_streaming_extract_search_and_tsv_stdin_suppression_and_redirected_stdout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fa = tmp_path / "hom.fna"
        _ProgressFixture.write_homologous_fasta(fa)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("CLIO_AGENT", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv("COLUMNS", "120")

        # Streaming extract from file shows plasmids throughput bar
        g_out = tmp_path / "g.bacz"
        err_ext = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_ext)
        App.CLI(["extract", str(fa), "-o", str(g_out), "--meta", "--batch-size", "1", "-V"])
        ext_plain = Colors.strip_ansi(err_ext.buffer.getvalue().decode("utf-8"))
        assert "extract  1 plasmids" in ext_plain or "extract  2 plasmids" in ext_plain

        # Streaming extract from stdin suppresses concurrent stdin progress bar
        err_ext_in = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdin", _FakeStd(fa.read_bytes(), tty=False))
        monkeypatch.setattr(sys, "stderr", err_ext_in)
        App.CLI(["extract", "-o", str(tmp_path / "g_in.bacz"), "--meta", "--batch-size", "1", "-V"])
        raw_ext_in = err_ext_in.buffer.getvalue().decode("utf-8")
        assert "\r\033[2K" not in raw_ext_in and "extract · extract" not in Colors.strip_ansi(raw_ext_in)

        # Streaming search from file shows plasmids throughput bar
        pan_out = tmp_path / "db.bacz"
        App.CLI(["compact", str(g_out), "-o", str(pan_out)])
        err_srch = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_srch)
        App.CLI(["search", str(pan_out), str(g_out), "-o", str(tmp_path / "hits.bacz"), "--batch-size", "1", "-V"])
        srch_plain = Colors.strip_ansi(err_srch.buffer.getvalue().decode("utf-8"))
        assert "search  1 plasmids" in srch_plain or "search  2 plasmids" in srch_plain

        # Redirected stdout (`plong tsv g.bacz -V > out.tsv`) emits progress counter + summary box on TTY stderr
        out_redir = _FakeStd(tty=False)
        err_tsv = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdout", out_redir)
        monkeypatch.setattr(sys, "stderr", err_tsv)
        App.CLI(["tsv", str(g_out), "-V"])
        tsv_err = Colors.strip_ansi(err_tsv.buffer.getvalue().decode("utf-8"))
        assert "tsv · export  1 rows" in tsv_err or "tsv · export  2 rows" in tsv_err
        assert "plong tsv" in tsv_err and "Output  : stdout" in tsv_err
        assert out_redir.buffer.getvalue().startswith(b"plasmid\t")

        # Interactive TTY stdout (`plong tsv g.bacz -V`) keeps stderr silent so TSV rows are never scrambled
        out_tty = _FakeStd(tty=True)
        err_tsv_tty = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdout", out_tty)
        monkeypatch.setattr(sys, "stderr", err_tsv_tty)
        App.CLI(["tsv", str(g_out), "-V"])
        assert err_tsv_tty.buffer.getvalue() == b""

        # Piped stdin `plong tsv -V < g.bacz > out.tsv` suppresses concurrent stdin progress counter
        err_tsv_in = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdin", _FakeStd(g_out.read_bytes(), tty=False))
        monkeypatch.setattr(sys, "stdout", _FakeStd(tty=False))
        monkeypatch.setattr(sys, "stderr", err_tsv_in)
        App.CLI(["tsv", "-V"])
        tsv_in_err = Colors.strip_ansi(err_tsv_in.buffer.getvalue().decode("utf-8"))
        assert "tsv · export" not in tsv_in_err and "plong tsv" in tsv_in_err
