r"""Command-line interface for plong powered by [pyclio](https://github.com/tomdstanton/clio).

Exposes eleven subcommands on [`App.CLI`][plong.cli.App]:

- [`Fetch`][plong.cli.Fetch] (`plong fetch`): fetch filtered [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 plasmid sequences as `Seqs` `.bacz` or [FASTA](https://en.wikipedia.org/wiki/FASTA_format).
- [`Prior`][plong.cli.Prior] (`plong prior`): compile a `PanPlasmids` pan-plasmid database into a `PanPriors` synteny-prior `.bacz`.
- [`Assemble`][plong.cli.Assemble] (`plong assemble`): pan-gene-graph-guided plasmid assembly into an `Assemblies` `.bacz`.
- [`Extract`][plong.cli.Extract] (`plong extract`): predict open reading frames (ORFs) and save gene-order graphs (`Genomes` `.bacz`).
- [`Compact`][plong.cli.Compact] (`plong compact`): deduplicate alleles and proteins and build a pan-plasmid database (`PanPlasmids` `.bacz`).
- [`Compare`][plong.cli.Compare] (`plong compare`): align plasmid gene orders and compute pairwise comparisons (`PlasmidComparisons` `.bacz`).
- [`Cluster`][plong.cli.Cluster] (`plong cluster`): partition plasmids into three-tier plasmid clusters (`PlasmidClusters` `.bacz`).
- [`Search`][plong.cli.Search] (`plong search`): match query contigs against a `PanPlasmids` pan-plasmid database.
- [`Tsv`][plong.cli.Tsv] (`plong tsv`): stream any `.bacz` archive to a TSV file or stdout (`-`).
- [`Viz`][plong.cli.Viz] (`plong viz`): inspect any `.bacz` archive as [Apache Arrow](https://arrow.apache.org/) / [Parquet](https://parquet.apache.org/) or an interactive [WebGL](https://en.wikipedia.org/wiki/WebGL) HTML viewer.
- [`Info`][plong.cli.Info] (`plong info`): report package metadata and version details.
"""

import importlib
import numbers
import time
import types
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Never, final

import numpy as np
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, SeederAssembler
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from clio.agent import AgentResult, StreamIO
from clio.arg import Arg
from clio.cli import Cli, PackageMeta
from clio.color import Colors
from clio.command import Command
from clio.spinner import Spinner

from plong.assemble import PlasmidAssembler
from plong.cluster import Clusterer, PlasmidClusterFlags
from plong.compact import Compactor
from plong.compare import Comparator
from plong.extract import Extractor
from plong.io import Archive, StepEvent
from plong.pipeline import PlongPipeline
from plong.prior import PriorBuilder
from plong.search import Searcher
from plong.tsv import PlongTsv


@final
class _LiveSpinner(Spinner):
    r"""`Spinner` subclass that clears silently on clean exit when `persist_on_success` is `False` (`-V`)."""

    __slots__ = ("_persist_on_success",)

    def __init__(
        self, message: str, *, agent_mode: bool | None = None, enabled: bool = True, persist_on_success: bool = True
    ) -> None:
        super().__init__(message, agent_mode=agent_mode, enabled=enabled)
        self._persist_on_success = persist_on_success

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: types.TracebackType | None
    ) -> None:
        if not self._enabled or exc_type is not None or self._persist_on_success:
            super().__exit__(exc_type, exc_val, exc_tb)
            return
        stream = self._resolve_stream()
        try:
            if self._interactive:
                self._stop_event.set()
                if self._thread is not None:
                    self._thread.join(timeout=1.0)
                    self._thread = None
        finally:
            if self._active_token is not None:
                type(self)._ACTIVE.reset(self._active_token)
                self._active_token = None
            if self._interactive:
                with self._lock:
                    try:
                        StreamIO.write(b"\r\033[2K\033[?25h", stream, end=b"")
                    except OSError:
                        pass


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
        is_piped = Archive.has_stdout(output) or Archive.has_stdin(inputs)
        if cli is None:
            with StepEvent.listen(None):
                yield None
            return
        use_spinner = (
            not is_piped and not cli.agent_mode and not AgentResult.is_capturing() and StreamIO.is_tty("stderr")
        )
        prefix = initial.split(" · ", 1)[0] if is_piped else None
        with _LiveSpinner(
            initial, agent_mode=cli.agent_mode, enabled=use_spinner, persist_on_success=not cli.verbose
        ) as sp:

            def _on_step(ev: StepEvent) -> None:
                sp.update(f"{ev.step} · complete")
                cls.emit_step(cli, ev, prefix=prefix)

            with StepEvent.listen(_on_step):
                yield sp.update if use_spinner else None


@final
class Fetch(Command):
    r"""Fetch filtered plasmid sequences from PLSDB 2025 as a `.bacz` `Seqs` stream or FASTA."""

    def __call__(
        self,
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="Output `.bacz`/FASTA path, or `-`.")
        ] = Path("-"),
        min_length: Annotated[int, Arg(group="PLSDB Filters", help="Minimum plasmid length in bp.")] = 2_000,
        max_length: Annotated[
            int, Arg(group="PLSDB Filters", help="Maximum plasmid length in bp (0 = unbounded).")
        ] = 350_000,
        topology: Annotated[
            Literal["circular", "linear", "all"],
            Arg(short="-t", group="PLSDB Filters", help="Plasmid topology filter."),
        ] = "circular",
        species: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-s", group="PLSDB Filters", help="Repeatable NCBI TaxID or species name."),
        ] = (),
        exclude: Annotated[
            Path | None,
            Arg(group="PLSDB Filters", help="Existing `.bacz` database whose accessions should be skipped."),
        ] = None,
        limit: Annotated[
            int | None, Arg(group="PLSDB Filters", help="Optional maximum number of accessions to fetch.")
        ] = None,
        chunk_size: Annotated[int, Arg(group="Streaming", help="Accessions fetched per PLSDB FASTA job.")] = 1_000,
    ) -> dict[str, Any]:
        r"""Query PLSDB 2025 and stream filtered, topology-tagged plasmid sequences to `output`."""
        with _CliShared.live_status(self.cli, "fetch · querying PLSDB 2025...", output=output) as on_prog:
            summary = PlongPipeline.fetch_plsdb(
                output,
                min_length=min_length,
                max_length=max_length,
                topology=topology,
                species=species,
                exclude=exclude,
                chunk_size=chunk_size,
                limit=limit,
                on_progress=on_prog,
            )
            if on_prog is not None:
                on_prog(f"Fetched {summary['n_kept']:,} plasmids ({summary['total_bp']:,} bp) -> {output}")
        s = summary
        disp_out = "stdout" if Archive.is_stdout(s["output"]) else s["output"]
        _CliShared.emit_box(
            self.cli,
            "plong fetch",
            [
                ("PLSDB", f"{s['n_matched_accessions']:,} matched, {s['n_excluded']:,} excluded"),
                ("Emitted", f"{s['n_kept']:,} plasmids ({s['n_circular']:,} circular, {s['total_bp']:,} bp)"),
                ("Output", f"{disp_out} ({s['format']}, {s['size_bytes']:,} bytes)"),
                ("Elapsed", f"{s['elapsed_s']:.3f} s"),
            ],
        )
        return s


@final
class Prior(Command):
    r"""Compile a `PanPlasmids` database (or upstream inputs) into a precomputed `PanPriors` synteny prior."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="`PanPlasmids`/`Genomes` `.bacz`, FASTA inputs, or `-` for stdin.",
            ),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="`PanPriors` `.bacz` output or `-`.")
        ] = Path("-"),
        min_similarity: Annotated[float, Arg(group="Prior Model", help="Leiden CPM similarity cutoff.")] = 0.80,
        max_hops: Annotated[int, Arg(group="Prior Model", help="Maximum multi-hop gene-order window.")] = 6,
        hop_decay: Annotated[float, Arg(group="Prior Model", help="Geometric per-hop weight decay.")] = 0.65,
        inv_discount: Annotated[
            float, Arg(group="Prior Model", help="Attenuation for inverted pole transitions.")
        ] = 0.45,
        community_resolution: Annotated[
            float, Arg(group="Prior Model", help="CPM resolution for pan-communities.")
        ] = 0.25,
        topology: Annotated[
            Literal["auto", "circular", "linear"], Arg(short="-t", group="Inputs", help="FASTA topology.")
        ] = "auto",
        per_file: Annotated[
            bool, Arg(group="Inputs", help="Group all contigs in each FASTA into one plasmid.")
        ] = False,
        gene_finder: Annotated[GeneFinder, Arg(group="Gene Prediction")] = _CliShared.DEFAULT_GENE_FINDER,
    ) -> dict[str, Any]:
        r"""Compile orthologous-family synteny transitions and write [`PanPriors`][plong.prior.PanPriors] to `output`."""
        t0 = time.perf_counter()
        pipe = PlongPipeline(
            extractor=Extractor(gene_finder=gene_finder, circular=_CliShared.TOPOLOGY_MAP[topology], per_file=per_file)
        )
        pb = PriorBuilder(
            min_similarity=min_similarity,
            max_hops=max_hops,
            hop_decay=hop_decay,
            inv_discount=inv_discount,
            community_resolution=community_resolution,
        )
        with _CliShared.live_status(
            self.cli, "prior · compiling pan-gene transitions...", output=output, inputs=inputs
        ) as on_prog:
            priors = pipe.run_files(inputs, target="priors", prior_builder=pb, on_progress=on_prog)
            done = f"Compiled {priors.num_families:,} families ({priors.num_transitions:,} transitions) -> {output}"
            size_bytes = _CliShared.save_archive(priors, output, on_prog, done)
        s = {
            "n_source_plasmids": priors.num_source_plasmids,
            "n_families": priors.num_families,
            "n_transitions": priors.num_transitions,
            "n_communities": priors.num_communities,
            "max_hops": priors.max_hops,
            "output": str(output),
            "size_bytes": size_bytes,
        }
        return _CliShared.finish_archive(
            self.cli,
            "plong prior",
            t0,
            s,
            [
                (
                    "Families",
                    f"{s['n_families']:,} ({s['n_transitions']:,} transitions, {s['n_communities']:,} communities)",
                ),
                ("Cohort", f"{s['n_source_plasmids']:,} source plasmids (max_hops={s['max_hops']})"),
            ],
        )


@final
class Assemble(Command):
    r"""Pan-gene-graph-guided plasmid assembly into an `Assemblies` `.bacz` archive."""

    def __call__(
        self,
        database: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="`PanPriors` or `PanPlasmids` `.bacz`, or `-`.")
        ],
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="Reads (R1 [R2]), `.gfa`, `.bacz`, or `-`."),
        ] = (),
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="`Assemblies` `.bacz` or `-`.")
        ] = Path("-"),
        long: Annotated[
            Path | None, Arg(group="Inputs", block_tty="stdin", help="Optional long reads or `.gfa` graph.")
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"], Arg(group="Inputs", help="Interleaved PE detection.")
        ] = "auto",
        sample: Annotated[str | None, Arg(short="-s", group="Inputs", help="Explicit sample identifier.")] = None,
        mode: Annotated[
            Literal["auto", "short", "long"], Arg(group="Assembly", help="Assembly regime (`auto`/`short`/`long`).")
        ] = "auto",
        hybrid_mode: Annotated[
            Literal["auto", "bridge", "long_first"],
            Arg(group="Assembly", help="Hybrid strategy (`bridge` or `long_first`)."),
        ] = "auto",
        max_plasmid_bp: Annotated[int, Arg(group="Assembly", help="Maximum retained plasmid size in bp.")] = 350_000,
        polisher_rounds: Annotated[int, Arg(group="Assembly", help="Short-read polishing rounds (0 disables).")] = 2,
        no_rescue: Annotated[
            bool, Arg(group="Assembly", help="Skip unmapped short-read rescue in long-first mode.")
        ] = False,
        assembler: Annotated[Assembler, Arg(group="Short-Read cDBG Assembly")] = _CliShared.DEFAULT_ASSEMBLER,
        mdbg: Annotated[SeederAssembler, Arg(prefix="mdbg", group="Long-Read mDBG Assembly")] = _CliShared.DEFAULT_MDBG,
    ) -> dict[str, Any]:
        r"""Assemble plasmids into a plain `baclib.seq.assembly.Assemblies` `.bacz` archive."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_read_inputs(self, inputs, long)
        pa = PlasmidAssembler(
            assembler=assembler,
            mdbg=mdbg,
            mode=mode,
            hybrid_mode=hybrid_mode,
            max_plasmid_bp=max_plasmid_bp,
            polisher_rounds=polisher_rounds,
            rescue_unmapped_short=not no_rescue,
        )
        with _CliShared.live_status(
            self.cli, "assemble · assembling plasmids...", output=output, inputs=(database, eff_inputs, long)
        ) as on_prog:
            metrics = PlongPipeline.assemble_files(
                database,
                eff_inputs,
                output,
                assembler=pa,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_progress=on_prog,
            )
            if on_prog is not None:
                on_prog(
                    f"Assembled {metrics['n_plasmids']:,} plasmids ({metrics['n_unitigs']:,} unitigs, "
                    f"{metrics['total_bp']:,} bp) -> {output}"
                )
        m = metrics
        return _CliShared.finish_archive(
            self.cli,
            "plong assemble",
            t0,
            m,
            [
                ("Plasmids", f"{m['n_plasmids']:,} ({m['n_unitigs']:,} unitigs, {m['total_bp']:,} bp)"),
                ("Graph", f"{m['n_edges']:,} links, {m['n_walks']:,} walks"),
            ],
        )


@final
class Extract(Command):
    r"""Extract plasmid ORF gene-order graphs and coding DNA from FASTA, `Seqs`, or `Assemblies` into `Genomes` `.bacz`."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="FASTA files/dirs, or `-` for stdin (`.gz`/`.bz2`/`.xz`/`.zst`).",
            ),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="`Genomes` `.bacz` output or `-`.")
        ] = Path("-"),
        topology: Annotated[
            Literal["auto", "circular", "linear"],
            Arg(short="-t", group="Topology & Grouping", help="Contig topology policy (auto sniffs FASTA headers)."),
        ] = "auto",
        per_file: Annotated[
            bool, Arg(group="Topology & Grouping", help="Group all contigs in each FASTA file into one plasmid.")
        ] = False,
        gene_finder: Annotated[GeneFinder, Arg(group="Gene Prediction")] = _CliShared.DEFAULT_GENE_FINDER,
        batch_size: Annotated[
            int, Arg(group="Streaming", help="Stream FASTA chunks to `.bacz` (0 runs in-memory; requires `--meta`).")
        ] = 0,
    ) -> dict[str, Any]:
        r"""Predict ORFs and write the resulting gene-order graph (`Genomes`) archive to `output`."""
        if batch_size < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}.")
        t_start = time.perf_counter()
        pipe = PlongPipeline(
            extractor=Extractor(gene_finder=gene_finder, circular=_CliShared.TOPOLOGY_MAP[topology], per_file=per_file)
        )
        with _CliShared.live_status(
            self.cli, "extract · ingesting plasmid FASTA inputs...", output=output, inputs=inputs
        ) as on_prog:
            if batch_size > 0:
                if on_prog is not None:
                    on_prog(f"extract · streaming chunks (batch_size={batch_size:,}) -> {output}...")
                s = {**pipe.stream_extract_files(inputs, output, batch_size=batch_size), "output": str(output)}
            else:
                plasmids = pipe.run_files(inputs, target="genomes")
                done = f"Extracted {len(plasmids):,} plasmids ({plasmids.total_nodes:,} ORFs) -> {output}"
                size_bytes = _CliShared.save_archive(plasmids, output, on_prog, done)
                n_p = len(plasmids)
                s = {
                    "n_plasmids": n_p,
                    "n_orfs": plasmids.total_nodes,
                    "n_edges": plasmids.total_edges,
                    "n_circular": int(np.count_nonzero(plasmids.circular)) if n_p > 0 else 0,
                    "n_zero_orf": int(np.count_nonzero(plasmids.node_lengths == 0)) if n_p > 0 else 0,
                    "total_bp": int(np.sum(plasmids.lengths_bp)) if n_p > 0 else 0,
                    "output": str(output),
                    "size_bytes": size_bytes,
                }
            if batch_size > 0 and on_prog is not None:
                on_prog(f"Extracted {s['n_plasmids']:,} plasmids ({s['n_orfs']:,} ORFs) -> {output}")

        return _CliShared.finish_archive(
            self.cli,
            "plong extract",
            t_start,
            s,
            [
                ("Plasmids", f"{s['n_plasmids']:,} ({s['n_circular']:,} circular, {s['n_zero_orf']:,} 0-ORF)"),
                ("ORFs", f"{s['n_orfs']:,} ({s['n_edges']:,} synteny edges)"),
                ("Total bp", f"{s['total_bp']:,} bp"),
            ],
        )


@final
class Compact(Command):
    r"""Compact `Genomes`, `Seqs`, `Assemblies`, or FASTA inputs into a `PanPlasmids` pan-plasmid database."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="`Genomes` `.bacz`, FASTA file(s)/dirs, or `-` for stdin."),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="`PanPlasmids` `.bacz` or `-`.")
        ] = Path("-"),
        base: Annotated[
            Path | None,
            Arg(short="-b", group="Incremental Compaction", block_tty="stdin", help="`PanPlasmids` `.bacz` to extend."),
        ] = None,
        on_duplicate: Annotated[
            Literal["error", "skip", "keep"], Arg(group="Incremental Compaction", help="Duplicate plasmid-name policy.")
        ] = "error",
        min_aa_identity: Annotated[
            float, Arg(group="Homology & Compression", help="Min AA identity for homology edges.")
        ] = 0.35,
        min_aa_coverage: Annotated[
            float, Arg(group="Homology & Compression", help="Min bidirectional AA coverage.")
        ] = 0.70,
        max_homologs: Annotated[
            int, Arg(group="Homology & Compression", help="Max homologous neighbors per protein.")
        ] = 64,
        keyframe_similarity: Annotated[
            float, Arg(group="Homology & Compression", help="Min similarity for `CodonDeltas` keyframes.")
        ] = 0.80,
        topology: Annotated[
            Literal["auto", "circular", "linear"],
            Arg(short="-t", group="Topology & Grouping", help="FASTA contig topology."),
        ] = "auto",
        per_file: Annotated[bool, Arg(group="Topology & Grouping", help="Group all contigs per FASTA file.")] = False,
        gene_finder: Annotated[GeneFinder, Arg(group="Gene Prediction")] = _CliShared.DEFAULT_GENE_FINDER,
    ) -> dict[str, Any]:
        r"""Build or extend a [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database archive."""
        t_start = time.perf_counter()
        pipe = PlongPipeline(
            extractor=Extractor(gene_finder=gene_finder, circular=_CliShared.TOPOLOGY_MAP[topology], per_file=per_file),
            compactor=Compactor(
                min_aa_identity=min_aa_identity,
                min_aa_coverage=min_aa_coverage,
                max_homologs=max_homologs,
                keyframe_similarity=keyframe_similarity,
                on_duplicate=on_duplicate,
            ),
        )
        with _CliShared.live_status(
            self.cli, "compact · loading plasmid archives...", output=output, inputs=(inputs, base)
        ) as on_prog:
            pan = pipe.run_files(inputs, target="pan", base=base, on_progress=on_prog)
            done = f"Compacted {len(pan):,} plasmids ({pan.num_proteins:,} proteins, {pan.num_alleles:,} alleles) -> {output}"
            size_bytes = _CliShared.save_archive(pan, output, on_prog, done)
        summary = {
            "n_plasmids": len(pan),
            "n_orfs": pan.total_nodes,
            "n_edges": pan.total_edges,
            "n_alleles": pan.num_alleles,
            "n_keyframes": len(pan.alleles.keyframes),
            "n_proteins": pan.num_proteins,
            "homology_nnz": pan.homology.nnz,
            "output": str(output),
            "size_bytes": size_bytes,
        }
        return _CliShared.finish_archive(
            self.cli,
            "plong compact",
            t_start,
            summary,
            [
                ("Plasmids", f"{summary['n_plasmids']:,} ({summary['n_orfs']:,} ORFs, {summary['n_edges']:,} edges)"),
                ("Alleles", f"{summary['n_alleles']:,} unique ({summary['n_keyframes']:,} keyframes)"),
                ("Proteins", f"{summary['n_proteins']:,} unique (H nnz={summary['homology_nnz']:,})"),
            ],
        )


@final
class Compare(Command):
    r"""Compare plasmids in a `PanPlasmids` database via gene-order alignment and codon divergence."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="`PanPlasmids`/`Genomes` `.bacz`, FASTA inputs, or `-` for stdin.",
            ),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="`PlasmidComparisons` `.bacz` or `-`.")
        ] = Path("-"),
        queries: Annotated[
            list[str] | None, Arg(short="-q", group="Query Selection", help="Optional query plasmid names.")
        ] = None,
        min_prefilter_sim: Annotated[
            float, Arg(group="Prefilter & Alignment", help="Min max-containment overlap.")
        ] = 0.10,
        max_candidates: Annotated[
            int, Arg(group="Prefilter & Alignment", help="Max prefilter neighbors (0=cap off).")
        ] = 256,
        min_similarity: Annotated[
            float, Arg(group="Prefilter & Alignment", help="Min max(bb, cont, cargo) to retain.")
        ] = 0.0,
        min_gain: Annotated[float, Arg(group="Prefilter & Alignment", help="Min `SparseFAQ` marginal gain.")] = 0.25,
        kappa: Annotated[
            float | None, Arg(group="Codon Divergence", help="Kimura ts/tv ratio (`None`=estimate).")
        ] = 2.0,
        no_jukes_cantor: Annotated[
            bool, Arg(group="Codon Divergence", help="Disable Jukes-Cantor correction.")
        ] = False,
        no_alignments: Annotated[
            bool, Arg(group="Outputs", help="Omit ragged `(query_nodes, target_nodes)` arrays.")
        ] = False,
    ) -> dict[str, Any]:
        r"""Run pairwise plasmid comparison and write [`PlasmidComparisons`][plong.compare.PlasmidComparisons] to `output`."""
        t_start = time.perf_counter()
        comparator = Comparator(
            min_prefilter_sim=min_prefilter_sim,
            max_candidates=max_candidates,
            min_gain=min_gain,
            min_similarity=min_similarity,
            kappa=kappa,
            jukes_cantor=not no_jukes_cantor,
            store_alignments=not no_alignments,
        )
        with _CliShared.live_status(
            self.cli, "compare · aligning plasmid synteny graphs...", output=output, inputs=inputs
        ) as on_prog:
            comparisons = PlongPipeline(comparator=comparator).run_files(inputs, target="comparisons", queries=queries)
            done = f"Compared {comparisons.num_plasmids:,} plasmids ({len(comparisons):,} pairs) -> {output}"
            size_bytes = _CliShared.save_archive(comparisons, output, on_prog, done)
        n_pairs = len(comparisons)
        dec, div = comparisons.decomps, comparisons.divergences
        s = {
            "n_plasmids": comparisons.num_plasmids,
            "n_pairs": n_pairs,
            "n_matched_orthologs": int(np.sum(comparisons.matched_genes)) if n_pairs > 0 else 0,
            "mean_backbone_sim": round(float(np.mean(dec.backbone_sims)) if n_pairs > 0 else 0.0, 4),
            "n_inversion_pairs": int(np.count_nonzero(dec.inversions > 0)) if n_pairs > 0 else 0,
            "n_identical_pairs": int(
                np.count_nonzero((comparisons.matched_genes > 0) & (div.nt_diffs == 0) & (div.indel_bp == 0))
            )
            if n_pairs > 0
            else 0,
            "stored_alignments": len(comparisons.query_nodes),
            "output": str(output),
            "size_bytes": size_bytes,
        }
        return _CliShared.finish_archive(
            self.cli,
            "plong compare",
            t_start,
            s,
            [
                ("Plasmids", f"{s['n_plasmids']:,} ({s['n_pairs']:,} compared pairs)"),
                ("Matches", f"{s['n_matched_orthologs']:,} orthologs (mean backbone={s['mean_backbone_sim']:.3f})"),
                ("Signals", f"{s['n_identical_pairs']:,} identical-allele, {s['n_inversion_pairs']:,} inversion pairs"),
            ],
        )


@final
class Cluster(Command):
    r"""Cluster plasmids into three nested tiers (community, subtype, outbreak clone) via CPM Leiden."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="`PlasmidComparisons`/`PanPlasmids`/`Genomes` `.bacz`, FASTA inputs, or `-`.",
            ),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path, Arg(short="-o", group="Outputs", block_tty="stdout", help="`PlasmidClusters` `.bacz` or `-`.")
        ] = Path("-"),
        min_backbone_sim: Annotated[float, Arg(group="Communities", help="Min `backbone_sim` for Tier-1.")] = 0.30,
        community_resolution: Annotated[float, Arg(group="Communities", help="CPM resolution for Tier-1.")] = 0.30,
        fragment_containment: Annotated[float, Arg(group="Communities", help="Min containment for fragments.")] = 0.70,
        min_subtype_sim: Annotated[float, Arg(group="Subtypes", help="Min synteny-weighted similarity.")] = 0.80,
        subtype_resolution: Annotated[float, Arg(group="Subtypes", help="CPM resolution for Tier-2 subtypes.")] = 0.55,
        max_subtype_inversions: Annotated[int, Arg(group="Subtypes", help="Max inversions per subtype.")] = 1,
        max_subtype_indels: Annotated[int | None, Arg(group="Subtypes", help="Optional max gene-block indels.")] = None,
        max_outbreak_snps: Annotated[int, Arg(group="Outbreaks", help="Max coding SNPs per outbreak clone.")] = 15,
        max_outbreak_ds: Annotated[float | None, Arg(group="Outbreaks", help="Optional max `ds` per clone.")] = None,
        outbreak_resolution: Annotated[float, Arg(group="Outbreaks", help="CPM resolution for Tier-3 clones.")] = 0.50,
        seed: Annotated[int, Arg(group="Communities", help="Random seed for reproducible Leiden clustering.")] = 42,
    ) -> dict[str, Any]:
        r"""Run three-tier plasmid clustering and write [`PlasmidClusters`][plong.cluster.PlasmidClusters] to `output`."""
        t_start = time.perf_counter()
        clusterer = Clusterer(
            min_backbone_sim=min_backbone_sim,
            community_resolution=community_resolution,
            fragment_containment=fragment_containment,
            min_subtype_sim=min_subtype_sim,
            subtype_resolution=subtype_resolution,
            max_subtype_inversions=max_subtype_inversions,
            max_subtype_indels=max_subtype_indels,
            max_outbreak_snps=max_outbreak_snps,
            max_outbreak_ds=max_outbreak_ds,
            outbreak_resolution=outbreak_resolution,
            seed=seed,
        )
        with _CliShared.live_status(
            self.cli, "cluster · partitioning plasmid tiers...", output=output, inputs=inputs
        ) as on_prog:
            clusters = PlongPipeline(clusterer=clusterer).run_files(inputs, target="clusters")
            done = f"Clustered {clusters.num_plasmids:,} plasmids into {len(clusters):,} communities -> {output}"
            size_bytes = _CliShared.save_archive(clusters, output, on_prog, done)
        flags, n_pl, n_comm = clusters.assignments.flags, clusters.num_plasmids, len(clusters)
        s = {
            "n_plasmids": n_pl,
            "n_communities": n_comm,
            "n_subtypes": clusters.num_subtypes,
            "n_outbreaks": clusters.num_outbreaks,
            "n_singletons": int(np.count_nonzero(clusters.lengths == 1)) if n_comm else 0,
            "n_fragments": int(np.count_nonzero(flags & np.uint8(PlasmidClusterFlags.FRAGMENT))) if n_pl else 0,
            "n_cointegrates": int(np.count_nonzero(flags & np.uint8(PlasmidClusterFlags.COINTEGRATE))) if n_pl else 0,
            "n_hubs": int(np.count_nonzero(flags & np.uint8(PlasmidClusterFlags.HUB))) if n_pl else 0,
            "largest_community": int(clusters.lengths.max()) if n_comm else 0,
            "output": str(output),
            "size_bytes": size_bytes,
        }
        tiers = f"{s['n_communities']:,} communities -> {s['n_subtypes']:,} subtypes -> {s['n_outbreaks']:,} outbreaks"
        roles = f"{s['n_singletons']:,} singletons, {s['n_fragments']:,} fragments, {s['n_cointegrates']:,} cointegrates, {s['n_hubs']:,} hubs"
        return _CliShared.finish_archive(
            self.cli,
            "plong cluster",
            t_start,
            s,
            [
                ("Plasmids", f"{s['n_plasmids']:,} (largest community={s['largest_community']:,})"),
                ("Tiers", tiers),
                ("Roles", roles),
            ],
        )


@final
class Search(Command):
    r"""Search query sequences or `Assemblies` against a `PanPlasmids` database and write `SearchHits` `.bacz`."""

    def __call__(
        self,
        database: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="`PanPlasmids` `.bacz` database path, or `-` for stdin.")
        ],
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Query FASTA, `Assemblies`, or `Genomes` `.bacz` inputs, or `-`.",
            ),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path,
            Arg(short="-o", group="Outputs", block_tty="stdout", help="`SearchHits` `.bacz` path, or `-` for stdout."),
        ] = Path("-"),
        dump_queries: Annotated[
            Path | None,
            Arg(
                group="Outputs",
                block_tty="stdout",
                help="Dump plasmid-matched queries (or all via `--dump-all-queries`) to `Genomes` `.bacz`.",
            ),
        ] = None,
        dump_all_queries: Annotated[
            bool, Arg(group="Outputs", help="Include unmatched queries when `--dump-queries` is set.")
        ] = False,
        append_db: Annotated[
            Path | None,
            Arg(group="Database Update", block_tty="stdout", help="Output updated `PanPlasmids` `.bacz` with matches."),
        ] = None,
        in_place: Annotated[
            bool,
            Arg(group="Database Update", help="Atomically update the input `PanPlasmids` `.bacz` database in place."),
        ] = False,
        on_duplicate: Annotated[
            Literal["error", "skip", "keep"],
            Arg(group="Database Update", help="Duplicate query-name policy when appending matched queries."),
        ] = "skip",
        min_plasmid_coverage: Annotated[
            float, Arg(group="Plasmid Classification", help="Min query-gene coverage.")
        ] = 0.50,
        min_plasmid_sim: Annotated[
            float, Arg(group="Plasmid Classification", help="Min similarity/containment.")
        ] = 0.30,
        min_prefilter_sim: Annotated[float, Arg(group="Prefilter & Alignment", help="Min prefilter overlap.")] = 0.05,
        max_candidates: Annotated[
            int, Arg(group="Prefilter & Alignment", help="Max candidate targets (0=cap off).")
        ] = 128,
        min_similarity: Annotated[
            float, Arg(group="Prefilter & Alignment", help="Min similarity to retain a hit.")
        ] = 0.0,
        min_matched_genes: Annotated[int, Arg(group="Prefilter & Alignment", help="Min aligned genes per hit.")] = 1,
        min_gain: Annotated[float, Arg(group="Prefilter & Alignment", help="Min `SparseFAQ` marginal gain.")] = 0.25,
        topology: Annotated[
            Literal["auto", "circular", "linear"], Arg(short="-t", group="Query Extraction", help="FASTA topology.")
        ] = "auto",
        per_file: Annotated[bool, Arg(group="Query Extraction", help="Group all contigs per query FASTA.")] = False,
        gene_finder: Annotated[GeneFinder, Arg(group="Gene Prediction")] = _CliShared.DEFAULT_GENE_FINDER,
        batch_size: Annotated[int, Arg(group="Streaming", help="Stream query chunks of this size (0=full-batch).")] = 0,
    ) -> dict[str, Any]:
        r"""Search `inputs` against `database` and write [`SearchHits`][plong.search.SearchHits] to `output`."""
        t_start = time.perf_counter()
        extractor = Extractor(gene_finder=gene_finder, circular=_CliShared.TOPOLOGY_MAP[topology], per_file=per_file)
        searcher = Searcher(
            min_plasmid_coverage=min_plasmid_coverage,
            min_plasmid_sim=min_plasmid_sim,
            min_prefilter_sim=min_prefilter_sim,
            max_candidates=max_candidates,
            min_similarity=min_similarity,
            min_matched_genes=min_matched_genes,
            min_gain=min_gain,
        )
        with _CliShared.live_status(
            self.cli,
            "search · loading database & queries...",
            output=(output, dump_queries, append_db),
            inputs=(database, inputs),
        ) as on_prog:
            metrics = PlongPipeline(extractor=extractor).search_files(
                database,
                inputs,
                output,
                searcher=searcher,
                dump_queries=dump_queries,
                dump_all_queries=dump_all_queries,
                append_db=append_db,
                in_place=in_place,
                on_duplicate=on_duplicate,
                batch_size=batch_size,
                on_progress=on_prog,
            )
            if on_prog is not None:
                on_prog(
                    f"Searched {metrics['n_queries']:,} queries ({metrics['n_plasmid_matches']:,} plasmid matches, "
                    f"{metrics['n_hits']:,} hits) -> {output}"
                )
        m = metrics
        rows: list[tuple[str, str]] = [
            (
                "Queries",
                f"{m['n_queries']:,} ({m['n_plasmid_matches']:,} plasmid matches, {m['n_mobile_only']:,} mobile-only)",
            ),
            ("Hits", f"{m['n_hits']:,} against {m['n_targets']:,} database plasmids"),
        ]
        if m["dump_queries"] is not None:
            rows.append(("Dumped", str(m["dump_queries"])))
        if m["updated_database"] is not None:
            rows.append(("Database", f"{m['updated_database']} (+{m['n_appended']:,} appended)"))
        return _CliShared.finish_archive(self.cli, "plong search", t_start, {**m, "output": str(output)}, rows)


@final
class Viz(Command):
    r"""Inspect any plong `.bacz` or `.gfa` graph as Parquet tables or an interactive Cosmograph WebGL viewer."""

    @staticmethod
    def _load_visualizer_cls() -> Any:
        try:
            return importlib.import_module("plong.viz").Visualizer
        except ModuleNotFoundError as exc:
            msg = (
                "`plong viz` requires optional `plong[viz]` dependencies (`cosmograph`, `pyarrow`). "
                "Install with: uv pip install 'plong[viz]'"
            )
            raise RuntimeError(msg) from exc

    type Mode = Literal[
        "auto",
        "assembly",
        "pan",
        "collapsed",
        "constellation",
        "plasmids",
        "backbone",
        "cargo",
        "outbreak",
        "communities",
        "subtypes",
        "outbreaks",
        "hits",
    ]

    def __call__(
        self,
        input: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="Input `.bacz` or `.gfa` archive, or `-` for stdin.")
        ] = Path("-"),
        *,
        mode: Annotated[
            Viz.Mode,
            Arg(short="-m", group="Graph View", help="Graph view mode (`auto` chooses views for the archive kind)."),
        ] = "auto",
        min_similarity: Annotated[float | None, Arg(group="Graph View", help="Optional similarity cutoff.")] = None,
        include_homology: Annotated[bool, Arg(group="Graph View", help="Include homology edges.")] = True,
        max_ring_orfs: Annotated[int, Arg(group="Graph View", help="Max ORFs before skipping plasmid rings.")] = 50_000,
        output: Annotated[Path | None, Arg(short="-o", group="Outputs", help="Standalone `.html` path.")] = None,
        parquet_dir: Annotated[Path | None, Arg(group="Outputs", help="Directory for Parquet tables.")] = None,
        no_open: Annotated[bool, Arg(group="Browser & Server", help="Skip opening a browser.")] = False,
        port: Annotated[int, Arg(group="Browser & Server", help="Localhost TCP port (0 picks unused).")] = 0,
        keep_alive: Annotated[bool, Arg(group="Browser & Server", help="Keep server running until Ctrl+C.")] = False,
    ) -> dict[str, Any]:
        r"""Detect the `.bacz` / `.gfa` container kind and build or serve an interactive Cosmograph WebGL viewer."""
        t_start = time.perf_counter()
        Archive.reset_stdin_wait()
        viz = self._load_visualizer_cls()(
            mode=mode, min_similarity=min_similarity, include_homology=include_homology, max_ring_orfs=max_ring_orfs
        )
        insp = viz.inspect(input)

        parquet_files: list[str] = []
        if parquet_dir is not None:
            stem = "stdin" if Archive.is_stdin(input) else input.stem
            p_path, l_path = viz.write_parquet(insp, parquet_dir, prefix=stem)
            parquet_files = [str(p_path), str(l_path)]

        if no_open:
            if output is not None:
                viz.to_html(insp, output=output)
            spec = insp.views[insp.default_view]
            info: dict[str, Any] = {
                "detected_kind": insp.kind,
                "batch_type": insp.batch_type,
                "default_view": insp.default_view,
                "views": list(insp.views.keys()),
                "n_points": spec.points.num_rows,
                "n_links": spec.links.num_rows,
                "url": None,
            }
        else:
            cli = self.cli
            on_listen = (
                (lambda u: cli.msg(lambda: f"  {Colors.cyan(f'{"serving":<18}')} {u}")) if cli is not None else None
            )
            info = viz.serve(
                insp, output=output, port=port, open_browser=True, keep_alive=keep_alive, on_listen=on_listen
            )

        summary: dict[str, Any] = {
            "input": str(input),
            "detected_kind": info["detected_kind"],
            "batch_type": info["batch_type"],
            "default_view": info["default_view"],
            "views": info["views"],
            "n_points": info["n_points"],
            "n_links": info["n_links"],
            "html_output": str(output) if output is not None else None,
            "parquet_files": parquet_files,
            "url": info["url"],
            "elapsed_s": Archive.active_elapsed_s(t_start),
        }
        rows: list[tuple[str, str]] = [
            ("Input", str(summary["input"])),
            ("Detected", f"{summary['detected_kind']} ({summary['batch_type']})"),
            ("Views", f"{', '.join(summary['views'])} (default={summary['default_view']})"),
            ("Graph", f"{summary['n_points']:,} nodes, {summary['n_links']:,} links"),
            *([] if summary["html_output"] is None else [("HTML", str(summary["html_output"]))]),
            *([] if not parquet_files else [("Parquet", ", ".join(parquet_files))]),
            *([] if info["url"] is None else [("URL", str(info["url"]))]),
            ("Elapsed", f"{summary['elapsed_s']:.3f} s"),
        ]
        _CliShared.emit_box(self.cli, "plong viz", rows)
        return summary


@final
class Tsv(Command):
    r"""Export any plong `.bacz` archive to a tab-separated (TSV) file or stdout (`-`)."""

    def __call__(
        self,
        input: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="Input `.bacz` archive, or `-` for stdin.")
        ] = Path("-"),
        *,
        output: Annotated[
            Path,
            Arg(short="-o", group="Outputs", help="Output TSV path, or `-` for stdout (`.gz`/`.bz2`/`.xz`/`.zst`)."),
        ] = Path("-"),
        table: Annotated[
            str | None,
            Arg(
                short="-t",
                group="Table Selection",
                help="Table view (`plasmids`, `unitigs`, `links`, `orfs`, `proteins`, `families`, `transitions`, `assignments`, `communities`, `edges`).",
            ),
        ] = None,
        columns: Annotated[
            list[str] | None,
            Arg(short="-c", group="Formatting", help="Subset or reorder columns (repeatable or comma-separated)."),
        ] = None,
        no_header: Annotated[bool, Arg(group="Formatting", help="Omit the header line.")] = False,
        precision: Annotated[int, Arg(group="Formatting", help="Decimal places for float columns (0-15).")] = 6,
        na: Annotated[str, Arg(group="Formatting", help="Placeholder for missing or NaN values.")] = "NA",
    ) -> dict[str, Any]:
        r"""Detect the `.bacz` batch type and stream rows to a TSV file or stdout."""
        if Archive.is_stdout(output):
            return PlongTsv.export(
                input, "-", table=table, columns=columns, header=not no_header, na_rep=na, float_precision=precision
            )
        with _CliShared.live_status(self.cli, "tsv · exporting...", output=output, inputs=input) as on_prog:
            s = PlongTsv.export(
                input, output, table=table, columns=columns, header=not no_header, na_rep=na, float_precision=precision
            )
            if on_prog is not None:
                on_prog(f"Exported {s['batch_type']}.{s['table']} ({s['bytes_written']:,} B) -> {output}")
        _CliShared.emit_box(
            self.cli,
            "plong tsv",
            [
                ("Input", str(s["input"])),
                ("Table", f"{s['batch_type']}.{s['table']} ({len(s['columns'])} cols)"),
                ("Output", f"{s['output']} ({s['bytes_written']:,} B)"),
                ("Elapsed", f"{s['elapsed_s']:.3f} s"),
            ],
        )
        return s


@final
class Info(Command):
    r"""Display plong package metadata and version information."""

    def __call__(self) -> dict[str, Any]:
        r"""Display and return resolved distribution metadata."""
        return PackageMeta.emit("plong", summary="Python library and CLI tool for plasmid classification.")


@final
class App:
    r"""Static CLI entrypoint namespace for plong."""

    CLI: ClassVar[Cli] = Cli(
        prog="plong",
        description="API-first Python library and CLI tool for plasmid assembly, classification, and clustering.",
        commands=[Fetch, Prior, Assemble, Extract, Compact, Compare, Cluster, Search, Tsv, Viz, Info],
        enable_agent_flags=True,
        examples=(
            "```bash\n"
            "# Build a pan-plasmid database and compile a PanPriors synteny prior from PLSDB 2025\n"
            "plong fetch -s 573 | plong compact -o pan_573.bacz\n"
            "plong prior pan_573.bacz -o prior_573.bacz\n\n"
            "# Assemble plasmids guided by PanPriors and search against the pan-plasmid database\n"
            "plong assemble prior_573.bacz reads_R1.fq.gz reads_R2.fq.gz --long ont.fq.gz \\\n"
            "  | tee assemblies.bacz | plong search pan_573.bacz | plong tsv\n\n"
            "# Cluster plasmids directly from FASTA into a TSV table or open an interactive graph\n"
            "plong cluster plasmids.fna | plong tsv > clusters.tsv\n"
            "```"
        ),
        sections={
            "notes": (
                "Every command reads from stdin and writes `.bacz` (or TSV for `plong tsv`) to stdout by default "
                "when piped, while refusing to print binary `.bacz` output to an interactive terminal if `-o` is "
                "omitted. Downstream commands automatically run upstream steps when given raw FASTA, `Seqs`, or `Assemblies`."
            ),
            "tips": (
                "Pass `--json` for structured output, `--dry-run` to validate arguments before running, "
                "or `--schema` / `--help-md` / `--skill` for machine-readable CLI specifications."
            ),
        },
    )

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        r"""Prevent instantiation of static CLI namespace."""
        raise TypeError(f"{cls.__name__} is a static CLI namespace and cannot be instantiated.")

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        r"""Execute the plong CLI entrypoint (uses `sys.argv[1:]` when `argv` is `None`)."""
        cls.CLI.run(argv)


if __name__ == "__main__":
    App.main()
