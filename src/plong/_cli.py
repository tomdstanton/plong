r"""Shared internal CLI defaults, progress hooks, and terminal summary helpers for `plong.cli`."""

import numbers
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar, Literal, Never, final

from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, SeederAssembler
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from clio.agent import AgentResult, StreamIO
from clio.cli import Cli
from clio.color import Colors
from clio.command import Command

from plong.io import Archive, StepEvent


@final
class _CliShared:
    r"""Shared CLI defaults and step-telemetry formatting helpers."""

    DEFAULT_GENE_FINDER: ClassVar[GeneFinder] = GeneFinder()
    DEFAULT_ASSEMBLER: ClassVar[Assembler] = Assembler(
        k=55, min_count=4, min_base_qual=15, max_tip_len=150, max_bubble_len=250, min_depth=4.0
    )
    DEFAULT_MDBG: ClassVar[SeederAssembler] = SeederAssembler(
        k=5,
        seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=15, canonical=True),
        min_count=2,
        min_depth=2.0,
        max_tip_len=5000,
        max_bubble_len=5000,
    )
    TOPOLOGY_MAP: ClassVar[dict[str, bool | None]] = {"auto": None, "circular": True, "linear": False}
    INTERLEAVED_MAP: ClassVar[dict[str, bool | Literal["auto"]]] = {"auto": "auto", "true": True, "false": False}

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("_CliShared is a static namespace and cannot be instantiated.")

    @staticmethod
    def resolve_read_inputs(cmd: Command, inputs: Sequence[Path], long_reads: Path | None) -> tuple[Path, ...]:
        Archive.validate_single_stdin(inputs, long_reads)
        if inputs:
            return tuple(inputs)
        if long_reads is not None:
            return ()
        cmd.guard_tty("stdin", "-", label="inputs")
        return (Path("-"),)

    @staticmethod
    def emit_step(cli: Cli | None, ev: StepEvent, *, prefix: str | None = None) -> None:
        if cli is None:
            return

        def _fmt() -> str:
            label = f"{prefix} · {ev.step}" if prefix else ev.step
            width = 22 if prefix else 18
            dur = f"{ev.elapsed_s * 1000:7.1f} ms" if ev.elapsed_s < 1.0 else f"{ev.elapsed_s:8.2f} s"
            metrics_str = ", ".join(
                f"{k}={int(v):,}" if isinstance(v, numbers.Integral) and not isinstance(v, bool) else f"{k}={v}"
                for k, v in ev.metrics.items()
            )
            suffix = f"  ({metrics_str})" if metrics_str else ""
            return f"  {Colors.cyan(f'{label:<{width}}')} {dur}{suffix}"

        cli.msg(_fmt)

    @staticmethod
    def save_archive(batch: Any, output: Path, on_prog: Callable[[str], None] | None, done_msg: str) -> int:
        if on_prog is not None:
            on_prog(f"saving · writing {output}...")
        size_bytes = Archive.save_atomic(batch, output)
        if on_prog is not None:
            on_prog(done_msg)
        return size_bytes

    @staticmethod
    def emit_box(cli: Cli | None, title: str, rows: Sequence[tuple[str, str]]) -> None:
        if cli is not None:
            width = max((len(k) for k, _ in rows), default=0)
            cli.msg(lambda: Colors.box("\n".join(f"{k:<{width}} : {v}" for k, v in rows), title=title))

    @classmethod
    def finish_archive(
        cls, cli: Cli | None, title: str, t0: float, summary: dict[str, Any], rows: Sequence[tuple[str, str]]
    ) -> dict[str, Any]:
        out = {**summary, "elapsed_s": Archive.active_elapsed_s(t0)}
        disp_out = "stdout" if Archive.is_stdout(out["output"]) else out["output"]
        cls.emit_box(
            cli,
            title,
            [
                *rows,
                ("Archive", f"{disp_out} ({out['size_bytes']:,} bytes)"),
                ("Elapsed", f"{out['elapsed_s']:.3f} s"),
            ],
        )
        return out

    @classmethod
    @contextmanager
    def live_status(
        cls, cli: Cli | None, initial: str, *, output: Any = None, inputs: Any = None
    ) -> Generator[Callable[[str], None] | None]:
        Archive.reset_stdin_wait()
        has_in = Archive.has_stdin(inputs)
        is_piped = Archive.has_stdout(output) or has_in
        if cli is None:
            with StepEvent.listen(None):
                yield None
            return
        use_spinner = (
            not is_piped and not cli.agent_mode and not AgentResult.is_capturing() and StreamIO.is_tty("stderr")
        )
        prefix = initial.split(" · ", 1)[0] if is_piped else None
        with cli.spinner(initial, enabled=use_spinner, transient=cli.verbose) as sp:

            def _on_step(ev: StepEvent) -> None:
                sp.update(f"{ev.step} · complete")
                cls.emit_step(cli, ev, prefix=prefix)

            def _on_progress(step: str, total: int | None, unit: str, streaming_stdin: bool) -> Any:
                label = f"  {prefix} · {step}" if prefix else f"  {step}"
                return cli.progress(
                    label,
                    total=total,
                    unit=unit,
                    transient=True,
                    enabled=bool(cli.verbose and not (streaming_stdin and has_in)),
                )

            with StepEvent.listen(_on_step, progress=_on_progress):
                yield sp.update if use_spinner else None
