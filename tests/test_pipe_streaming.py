r"""Regression tests for large `.bacz` OS pipe draining, CLI `-V` alignment/color, and active piped timing."""

import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.client.plsdb import PlsdbClient
from baclib.io.codec import BaczCodec
from baclib.seq.models import Seqs
from baclib.seq.reads.models import ReadChemistry, Reads
from baclib.types import Types
from clio.color import Colors
from clio.spinner import Spinner

from plong.cli import App, _CliShared
from plong.io import Archive, ReadIngestor, StepEvent, _TimedStdinReader
from plong.tsv import PlongTsv


class _FakeStd:
    r"""Minimal stream stand-in exposing `.buffer` and configurable `isatty()`."""

    def __init__(self, initial: bytes = b"", *, tty: bool = False) -> None:
        self.buffer: Any = io.BytesIO(initial)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty

    def flush(self) -> None:
        self.buffer.flush()


class _SlowReadBuffer:
    r"""Binary stream simulating an upstream pipe stalling before yielding payload bytes."""

    def __init__(self, data: bytes, delay_s: float) -> None:
        self._buf = io.BytesIO(data)
        self._delay_s = delay_s
        self._delayed = False

    def read(self, size: int = -1) -> bytes:
        if not self._delayed:
            self._delayed = True
            time.sleep(self._delay_s)
        return self._buf.read(size)


class _FdStdin:
    r"""Wrapper around an `os.fdopen` binary pipe read descriptor for `sys.stdin` monkeypatching."""

    def __init__(self, fd: int) -> None:
        self.buffer = os.fdopen(fd, "rb")

    def isatty(self) -> bool:
        return False


class _StubPlsdbClient(PlsdbClient):
    r"""Minimal offline `PlsdbClient` for testing `plong fetch -V` step labels and box formatting."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        super().__init__(polite_delay=0.0, max_concurrency=1, max_retries=0)

    def filter_accessions(self, **kwargs: Any) -> Types.BytesArray:
        del kwargs
        return np.array([b"NZ_PIPE01.1"], dtype="S")

    def fetch_seqs(self, plasmids: Any, *, poll_interval: float = 2.0, max_wait: float = 300.0) -> Seqs[Any]:
        del plasmids, poll_interval, max_wait
        return Seqs.from_parts([b"NZ_PIPE01.1"], [b"ATG" + b"GCT" * 1000 + b"TAA"])


class TestPipeStreamingAndFormatting:
    @staticmethod
    def _stream_over_os_pipe(
        payload: bytes, monkeypatch: pytest.MonkeyPatch, reader_fn: Any
    ) -> tuple[Any, list[BaseException]]:
        r_fd, w_fd = os.pipe()
        errors: list[BaseException] = []

        def _writer() -> None:
            mv = memoryview(payload)
            sent = 0
            try:
                while sent < len(mv):
                    sent += os.write(w_fd, mv[sent : sent + 65_536])
            except BaseException as exc:
                errors.append(exc)
            finally:
                os.close(w_fd)

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        fake_in = _FdStdin(r_fd)
        monkeypatch.setattr(sys, "stdin", fake_in)
        try:
            res = reader_fn()
        finally:
            fake_in.buffer.close()
            t.join(timeout=10.0)
        assert not t.is_alive(), "Pipe writer thread stalled"
        return res, errors

    def test_large_seek_table_os_pipe_drains_without_broken_pipe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 10 MB uncompressed at 1 KiB frame_size produces >80 KiB trailing seek-table frame (>64 KiB OS pipe buffer).
        seqs = Seqs.from_parts([f"p{i}".encode("ascii") for i in range(100)], [b"ACGT" * 25_000] * 100)
        payload = BaczCodec.encode_bytes(seqs, compress=True, frame_size=1024)

        loaded, errs1 = self._stream_over_os_pipe(payload, monkeypatch, lambda: Archive.load("-"))
        assert errs1 == []
        assert loaded == seqs

        def _iter_all() -> list[int]:
            with Archive.open_bacz_reader("-") as rdr:
                return [len(rg) for rg in rdr.iter_batches()]

        counts, errs2 = self._stream_over_os_pipe(payload, monkeypatch, _iter_all)
        assert errs2 == []
        assert sum(counts) == len(seqs)

    def test_step_alignment_commas_tty_stderr_color_and_no_color(self, monkeypatch: pytest.MonkeyPatch) -> None:
        err_tty = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_tty)
        monkeypatch.setattr(Colors, "ENABLED", False)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")

        cli = App.CLI
        prev_v = cli.verbose
        cli.verbose = True
        try:
            _CliShared.emit_step(
                cli, StepEvent("filter", 3.198, {"n_matched": np.int64(10321), "flag": True}), prefix="fetch"
            )
            _CliShared.emit_step(cli, StepEvent("download", 182.5731, {"total_bp": 952748517}), prefix="fetch")
            _CliShared.emit_step(cli, StepEvent("ingest", 0.002, {"n_plasmids": 7140}), prefix="extract")
            _CliShared.emit_step(cli, StepEvent("done", 0.01, {}), prefix="extract")
        finally:
            cli.verbose = prev_v

        raw = err_tty.buffer.getvalue().decode("utf-8")
        assert "\033[36m" in raw and "\r\033[2K" not in raw
        lines = [Colors.strip_ansi(ln) for ln in raw.splitlines()]
        assert len(lines) == 4
        assert len({ln.index("(") for ln in lines[:3]}) == 1
        assert "3.20 s" in lines[0] and "n_matched=10,321, flag=True" in lines[0]
        assert "182.57 s" in lines[1] and "total_bp=952,748,517" in lines[1]
        assert "2.0 ms" in lines[2] and "n_plasmids=7,140" in lines[2]
        assert lines[3].endswith("10.0 ms") and "()" not in lines[3]

        # Interactive spinner coordinates atomic \r\033[2K clear under active spinner lock
        err_live = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_live)
        cli.verbose = True
        try:
            with cli.spinner("Working"):
                _CliShared.emit_step(cli, StepEvent("genes", 0.5, {"n_orfs": 1000}))
        finally:
            cli.verbose = prev_v
        assert "\r\033[2K  \033[36mgenes" in err_live.buffer.getvalue().decode("utf-8")

        # NO_COLOR=1 keeps stderr uncolored even on a TTY
        err_nc = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_nc)
        monkeypatch.setenv("NO_COLOR", "1")
        cli.verbose = True
        try:
            _CliShared.emit_step(cli, StepEvent("genes", 0.5, {"n_orfs": 1000}), prefix="extract")
        finally:
            cli.verbose = prev_v
        assert "\033[36m" not in err_nc.buffer.getvalue().decode("utf-8")

    def test_fetch_download_label_stdout_box_active_elapsed_and_sigpipe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("plong.workflow.PlsdbClient", _StubPlsdbClient)
        out_stream = _FakeStd(tty=False)
        err_stream = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stdout", out_stream)
        monkeypatch.setattr(sys, "stderr", err_stream)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")

        App.CLI(["fetch", "-V", "-s", "573"])
        err_text = Colors.strip_ansi(err_stream.buffer.getvalue().decode("utf-8"))
        assert "fetch · filter" in err_text
        assert "fetch · download" in err_text
        assert "fetch · fetch" not in err_text
        assert "Output  : stdout (bacz," in err_text

        # Active elapsed excludes upstream stdin stall time
        seqs = Seqs.from_parts([b"p1"], [b"ACGT" * 20])
        payload = BaczCodec.encode_bytes(seqs, compress=True)
        slow_in = _FakeStd(tty=False)
        slow_in.buffer = _SlowReadBuffer(payload, delay_s=0.06)
        monkeypatch.setattr(sys, "stdin", slow_in)
        Archive.reset_stdin_wait()
        t0 = time.perf_counter()
        loaded = Archive.load("-")
        active = Archive.active_elapsed_s(t0)
        wall = time.perf_counter() - t0
        assert loaded == seqs
        assert wall >= 0.055 and active < wall - 0.04

        # Genuine BrokenPipeError exits cleanly via clio Cli.run with standard SIGPIPE exit code 141
        def _raise_pipe(*_args: Any, **_kwargs: Any) -> Any:
            raise BrokenPipeError(32, "Broken pipe")

        monkeypatch.setattr("plong.cli.PackageMeta.emit", _raise_pipe)
        with pytest.raises(SystemExit) as exc:
            App.CLI(["info"])
        assert exc.value.code == 141

    def test_spinner_gating_non_tty_json_agent_and_verbose_clear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fa = tmp_path / "p.fna"
        fa.write_text(">p1 [topology=circular]\n" + "ATG" + "GCT" * 120 + "TAA\n", encoding="utf-8")
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("CLIO_AGENT", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")

        # --json emits zero spurious spinner messages
        App.CLI(["extract", str(fa), "-o", str(tmp_path / "j.bacz"), "--meta", "--json"])
        env = json.loads(capsys.readouterr().out.strip())
        assert env["ok"] is True and env["messages"] == []

        # Non-TTY stderr without -V emits zero spinner/completion lines
        err_ntty = _FakeStd(tty=False)
        monkeypatch.setattr(sys, "stderr", err_ntty)
        App.CLI(["extract", str(fa), "-o", str(tmp_path / "n.bacz"), "--meta"])
        assert err_ntty.buffer.getvalue() == b""

        # CLIO_AGENT=1 suppresses spinner even on a TTY
        err_agent = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_agent)
        monkeypatch.setenv("CLIO_AGENT", "1")
        App.CLI(["extract", str(fa), "-o", str(tmp_path / "a.bacz"), "--meta"])
        assert err_agent.buffer.getvalue() == b""
        monkeypatch.delenv("CLIO_AGENT")

        # Interactive TTY without -V prints clean past-tense ✔ line; with -V omits ✔ above summary box
        err_ok = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_ok)
        App.CLI(["extract", str(fa), "-o", str(tmp_path / "t.bacz"), "--meta"])
        ok_last = Colors.strip_ansi(err_ok.buffer.getvalue().decode("utf-8")).rsplit("\r", 1)[-1]
        assert "✔ Extracted 1 plasmids" in ok_last and "saving · writing" not in ok_last

        err_v = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_v)
        App.CLI(["extract", str(fa), "-o", str(tmp_path / "v.bacz"), "--meta", "-V"])
        v_txt = Colors.strip_ansi(err_v.buffer.getvalue().decode("utf-8"))
        assert "plong extract" in v_txt and "✔" not in v_txt

        # Spinner(transient=True) still prints ✖ on errors
        err_fail = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_fail)
        with pytest.raises(RuntimeError), Spinner("working", enabled=True, transient=True):
            raise RuntimeError("boom")
        assert "✖" in Colors.strip_ansi(err_fail.buffer.getvalue().decode("utf-8"))

    def test_open_streams_seekable_false_active_timing_and_stamp_long_reads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        buf = io.BytesIO(b">p1\nACGT\n")
        Archive.validate_single_stdin(buf)
        assert not Archive.has_stdin(buf) and not Archive.has_stdout(buf) and buf.tell() == 0
        assert _TimedStdinReader(buf).seekable() is False

        seqs = Seqs.from_parts([b"p1"], [b"ACGT" * 20])
        payload = BaczCodec.encode_bytes(seqs, compress=True)
        raw_stream = io.BytesIO(payload)
        assert Archive.load(raw_stream) == seqs and not raw_stream.closed
        raw_stream.seek(0)
        tsv_out = io.BytesIO()
        res = PlongTsv.export(raw_stream, tsv_out)
        assert res["input"] == "<stream>" and not raw_stream.closed and b"p1" in tsv_out.getvalue()

        # Raw os.pipe() with >64 KiB seek table drains cleanly via PlongTsv.export without closing caller fd
        big = Seqs.from_parts([f"p{i}".encode("ascii") for i in range(100)], [b"ACGT" * 25_000] * 100)
        big_payload = BaczCodec.encode_bytes(big, compress=True, frame_size=1024)
        r_fd, w_fd = os.pipe()
        pipe_errs: list[BaseException] = []

        def _write_pipe() -> None:
            mv = memoryview(big_payload)
            try:
                for pos in range(0, len(mv), 65_536):
                    os.write(w_fd, mv[pos : pos + 65_536])
            except BaseException as exc:
                pipe_errs.append(exc)
            finally:
                os.close(w_fd)

        th = threading.Thread(target=_write_pipe, daemon=True)
        th.start()
        with os.fdopen(r_fd, "rb") as raw_pipe:
            pipe_res = PlongTsv.export(raw_pipe, io.BytesIO())
            assert not raw_pipe.closed and pipe_res["input"] == "<stream>"
        th.join(timeout=10.0)
        assert not th.is_alive() and pipe_errs == []

        # Piped FASTA stdin, StepEvent(wait0=...), and PlongTsv.export("-") exclude upstream stall
        slow_fa = _FakeStd(tty=False)
        slow_fa.buffer = _SlowReadBuffer(b">p1\nACGTACGT\n", delay_s=0.05)
        monkeypatch.setattr(sys, "stdin", slow_fa)
        Archive.reset_stdin_wait()
        w0, t0 = Archive.stdin_wait_s(), time.perf_counter()
        events: list[StepEvent] = []
        with StepEvent.listen(events.append):
            got = Archive.read_fasta_path(Path("-"))
            StepEvent.emit("ingest", t0, {"n": len(got)}, wait0=w0)
        wall_fa = time.perf_counter() - t0
        assert len(got) == 1 and wall_fa >= 0.045 and events[0].elapsed_s < wall_fa - 0.03

        slow_bacz = _FakeStd(tty=False)
        slow_bacz.buffer = _SlowReadBuffer(payload, delay_s=0.05)
        monkeypatch.setattr(sys, "stdin", slow_bacz)
        Archive.reset_stdin_wait()
        t_tsv = time.perf_counter()
        tsv_res = PlongTsv.export("-", io.BytesIO())
        wall_tsv = time.perf_counter() - t_tsv
        assert wall_tsv >= 0.045 and tsv_res["elapsed_s"] < wall_tsv - 0.03

        # Uniform FASTA Q40 long reads -> ONT (not HiFi); hybrid batch preserves short ILLUMINA + long ONT
        long_fa = Reads.from_seqs(Seqs.from_parts([b"l1"], [b"ACGT" * 600]), default_qual=40)
        stamped = ReadIngestor.stamp_long_reads(long_fa)
        assert bool(stamped.is_long_mask.all()) and stamped.chemistries.tolist() == [int(ReadChemistry.ONT)]

        short_r = Reads.from_seqs(Seqs.from_parts([b"s1"], [b"ACGT" * 40]), default_qual=30, is_long=False)
        long_r = Reads.from_seqs(Seqs.from_parts([b"l2"], [b"ACGT" * 600]), default_qual=40, is_long=True)
        hybrid = ReadIngestor.stamp_long_reads(Reads.concat([short_r, long_r]))
        assert hybrid.is_long_mask.tolist() == [False, True]
        assert hybrid.chemistries.tolist() == [int(ReadChemistry.ILLUMINA), int(ReadChemistry.ONT)]
