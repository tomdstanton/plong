r"""Command-line interface for plong powered by [pyclio](https://github.com/tomdstanton/clio).

Exposes ten subcommands on [`App.CLI`][plong.cli.App]:

- [`Fetch`][plong.cli.Fetch] (`plong fetch`): fetch filtered [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 plasmid sequences as `Seqs` `.bacz` or [FASTA](https://en.wikipedia.org/wiki/FASTA_format).
- [`Assemble`][plong.cli.Assemble] (`plong assemble`): Stage-0 plasmid assembly from reads or [GFA](https://gfa-spec.github.io/GFA-spec/) into `Assemblies` `.bacz`.
- [`Extract`][plong.cli.Extract] (`plong extract`): predict open reading frames (ORFs) and save Stage-1 `Genomes` `.bacz`.
- [`Compact`][plong.cli.Compact] (`plong compact`): deduplicate alleles and proteins and build Stage-2 `PanPlasmids` `.bacz`.
- [`Compare`][plong.cli.Compare] (`plong compare`): align plasmid gene orders and compute Stage-3 `PlasmidComparisons` `.bacz`.
- [`Cluster`][plong.cli.Cluster] (`plong cluster`): partition plasmids into Stage-4 `PlasmidClusters` `.bacz`.
- [`Search`][plong.cli.Search] (`plong search`): match query contigs against a Stage-2 `PanPlasmids` database.
- [`Tsv`][plong.cli.Tsv] (`plong tsv`): stream any `.bacz` archive to a TSV file or stdout (`-`).
- [`Viz`][plong.cli.Viz] (`plong viz`): inspect any `.bacz` archive as [Apache Arrow](https://arrow.apache.org/) / [Parquet](https://parquet.apache.org/) or an interactive [WebGL](https://en.wikipedia.org/wiki/WebGL) HTML viewer.
- [`Info`][plong.cli.Info] (`plong info`): report package metadata and version details.
"""

import importlib
import sys
import time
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
from clio.agent import AgentResult
from clio.arg import Arg
from clio.cli import Cli, PackageMeta
from clio.color import Colors
from clio.command import Command

from plong.assemble import PlasmidAssembler
from plong.cluster import Clusterer, PlasmidClusterFlags
from plong.compact import Compactor
from plong.compare import Comparator
from plong.extract import Extractor
from plong.io import Archive, StageEvent
from plong.pipeline import PlongPipeline
from plong.search import Searcher
from plong.tsv import PlongTsv


@final
class _CliShared:
    r"""Shared CLI defaults and stage-telemetry formatting helpers."""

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
    def emit_stage(cli: Cli | None, stage: StageEvent) -> None:
        if cli is not None:
            metrics_str = ", ".join(f"{k}={v}" for k, v in stage.metrics.items())
            cli.msg(f"  {Colors.cyan(stage.stage):<18} {stage.elapsed_s * 1000:7.1f} ms  ({metrics_str})")

    @staticmethod
    def emit_box(cli: Cli | None, title: str, lines: Sequence[str], *, enabled: bool) -> None:
        if enabled and cli is not None:
            cli.msg(Colors.box("\n".join(lines), title=title))

    @classmethod
    @contextmanager
    def live_status(
        cls,
        cli: Cli | None,
        initial: str,
        *,
        is_verbose: bool,
        is_stdout: bool = False,
    ) -> Generator[tuple[Callable[[str], None] | None, Callable[[StageEvent], None] | None]]:
        use_spinner = (
            cli is not None
            and not is_stdout
            and not cli.agent_mode
            and AgentResult._ACTIVE_MESSAGE_SINK.get() is None
            and hasattr(sys.stderr, "isatty")
            and sys.stderr.isatty()
        )
        if not use_spinner:
            yield None, (lambda ev: cls.emit_stage(cli, ev)) if is_verbose else None
            return
        assert cli is not None
        with cli.spinner(initial) as sp:

            def _on_stage(ev: StageEvent) -> None:
                if is_verbose:
                    sys.stderr.write("\r\033[2K")
                    sys.stderr.flush()
                    cls.emit_stage(cli, ev)
                sp.update(f"{ev.stage} · complete")

            yield sp.update, _on_stage


@final
class Fetch(Command):
    r"""Fetch filtered plasmid sequences from PLSDB 2025 as a `.bacz` `Seqs` stream or FASTA."""

    def __call__(
        self,
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Output `.bacz` or FASTA path, or `-` for stdout.",
            ),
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
        is_verbose = self.cli is not None and self.cli.verbose
        with _CliShared.live_status(
            self.cli, "fetch · querying PLSDB 2025...", is_verbose=is_verbose, is_stdout=Archive.is_stdout(output)
        ) as (on_prog, on_stg):
            summary = PlongPipeline.fetch_plsdb(
                output,
                min_length=min_length,
                max_length=max_length,
                topology=topology,
                species=species,
                exclude=exclude,
                chunk_size=chunk_size,
                limit=limit,
                on_stage=on_stg,
                on_progress=on_prog,
            )
        _CliShared.emit_box(
            self.cli,
            "plong fetch",
            [
                f"PLSDB    : {summary['n_matched_accessions']:,} matched, {summary['n_excluded']:,} excluded",
                f"Emitted  : {summary['n_kept']:,} plasmids ({summary['n_circular']:,} circular, {summary['total_bp']:,} bp)",
                f"Output   : {summary['output']} ({summary['format']}, {summary['size_bytes']:,} bytes)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Assemble(Command):
    r"""Stage 0: Assemble plasmids from short/long/hybrid reads or a `.gfa` graph into an `Assemblies` `.bacz`."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="Short/long reads (R1 [R2]), `.gfa`, `.bacz`, or `-`."),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Stage-0 `Assemblies` `.bacz` output path, or `-` for stdout.",
            ),
        ] = Path("-"),
        db: Annotated[
            Path | None, Arg(short="-d", group="Database", help="Optional Stage-2 `PanPlasmids` `.bacz` database.")
        ] = None,
        long: Annotated[
            Path | None,
            Arg(group="Inputs", block_tty="stdin", help="Optional long-read FASTQ, FASTA, `.bacz`, or `.gfa` graph."),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Single-file interleaved paired-end detection."),
        ] = "auto",
        sample: Annotated[str | None, Arg(short="-s", group="Inputs", help="Explicit sample identifier.")] = None,
        mode: Annotated[
            Literal["auto", "short", "long"],
            Arg(group="Assembly", help="Assembly regime (`auto` infers short, long, or hybrid from inputs)."),
        ] = "auto",
        hybrid_mode: Annotated[
            Literal["auto", "bridge", "long_first"],
            Arg(group="Assembly", help="Hybrid strategy (`bridge` for R9.4 reads, `long_first` for Q20+ reads)."),
        ] = "auto",
        bait: Annotated[
            bool, Arg(group="Assembly", help="Pre-filter reads with a Stage-2 `BloomFilter` (requires `-d`).")
        ] = False,
        db_only: Annotated[
            bool, Arg(group="Assembly", help="Retain only Stage-2-matched plasmids (drop novel circular replicons).")
        ] = False,
        max_plasmid_bp: Annotated[int, Arg(group="Assembly", help="Maximum retained plasmid size in bp.")] = 350_000,
        reference_guided: Annotated[
            bool, Arg(group="Assembly", help="Resolve walks with `PostmanWalker` guided by Stage-2 (`-d`).")
        ] = False,
        polisher_rounds: Annotated[
            int, Arg(group="Assembly", help="Short-read polishing rounds in hybrid and `.gfa` modes (0 disables).")
        ] = 2,
        no_rescue: Annotated[
            bool, Arg(group="Assembly", help="Skip unmapped short-read rescue of small plasmids in long-first mode.")
        ] = False,
        fasta: Annotated[Path | None, Arg(group="Outputs", help="Optional spelled plasmid FASTA output path.")] = None,
        gfa: Annotated[Path | None, Arg(group="Outputs", help="Optional plasmid GFA graph output path.")] = None,
        assembler: Annotated[Assembler, Arg(group="Short-Read cDBG Assembly")] = _CliShared.DEFAULT_ASSEMBLER,
        mdbg: Annotated[SeederAssembler, Arg(prefix="mdbg", group="Long-Read mDBG Assembly")] = _CliShared.DEFAULT_MDBG,
    ) -> dict[str, Any]:
        r"""Assemble plasmids into a plain `baclib.seq.assembly.Assemblies` `.bacz` archive."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_read_inputs(self, inputs, long)
        is_verbose = self.cli is not None and self.cli.verbose
        pa = PlasmidAssembler(
            assembler=assembler,
            mdbg=mdbg,
            mode=mode,
            hybrid_mode=hybrid_mode,
            bait=bait,
            db_only=db_only,
            max_plasmid_bp=max_plasmid_bp,
            reference_guided=reference_guided,
            polisher_rounds=polisher_rounds,
            rescue_unmapped_short=not no_rescue,
        )
        with _CliShared.live_status(
            self.cli, "assemble · assembling plasmids...", is_verbose=is_verbose, is_stdout=Archive.is_stdout(output)
        ) as (on_prog, on_stg):
            metrics = PlongPipeline.assemble_files(
                eff_inputs,
                output,
                assembler=pa,
                long_reads=long,
                db=db,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                fasta=fasta,
                gfa=gfa,
                on_stage=on_stg,
                on_progress=on_prog,
            )
        summary = {**metrics, "elapsed_s": round(time.perf_counter() - t0, 6)}
        _CliShared.emit_box(
            self.cli,
            "plong assemble",
            [
                f"Plasmids : {summary['n_plasmids']:,} ({summary['n_unitigs']:,} unitigs, {summary['total_bp']:,} bp)",
                f"Graph    : {summary['n_edges']:,} links, {summary['n_walks']:,} walks",
                f"Archive  : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Extract(Command):
    r"""Extract plasmid ORF gene-order graphs and coding DNA from FASTA, `Seqs`, or `Assemblies` into Stage-1 `.bacz`."""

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
            Path,
            Arg(
                short="-o", group="Outputs", block_tty="stdout", help="Stage-1 `.bacz` output path, or `-` for stdout."
            ),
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
        r"""Run Stage-1 extraction and write the resulting `Genomes` archive to `output`."""
        if batch_size < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}.")
        t_start = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose

        extractor = Extractor(
            gene_finder=gene_finder,
            circular=_CliShared.TOPOLOGY_MAP[topology],
            per_file=per_file,
        )
        pipe = PlongPipeline(extractor=extractor)
        with _CliShared.live_status(
            self.cli,
            "extract · ingesting plasmid FASTA inputs...",
            is_verbose=is_verbose,
            is_stdout=Archive.is_stdout(output),
        ) as (on_prog, on_stg):
            if batch_size > 0:
                if on_prog is not None:
                    on_prog(f"extract · streaming chunks (batch_size={batch_size:,}) -> {output}...")
                counts = pipe.stream_extract_files(inputs, output, batch_size=batch_size)
                summary = {**counts, "output": str(output), "elapsed_s": round(time.perf_counter() - t_start, 6)}
            else:
                plasmids = pipe.run_files(inputs, target_stage="genomes", on_stage=on_stg)
                if on_prog is not None:
                    on_prog(f"saving · writing {output}...")
                size_bytes = Archive.save_atomic(plasmids, output)
                n_p = len(plasmids)
                summary = {
                    "n_plasmids": n_p,
                    "n_orfs": plasmids.total_nodes,
                    "n_edges": plasmids.total_edges,
                    "n_circular": int(np.count_nonzero(plasmids.circular)) if n_p > 0 else 0,
                    "n_zero_orf": int(np.count_nonzero(plasmids.node_lengths == 0)) if n_p > 0 else 0,
                    "total_bp": int(np.sum(plasmids.lengths_bp)) if n_p > 0 else 0,
                    "output": str(output),
                    "size_bytes": size_bytes,
                    "elapsed_s": round(time.perf_counter() - t_start, 6),
                }
            if on_prog is not None:
                on_prog(f"Extracted {summary['n_plasmids']:,} plasmids ({summary['n_orfs']:,} ORFs) -> {output}")

        _CliShared.emit_box(
            self.cli,
            "plong extract",
            [
                f"Plasmids : {summary['n_plasmids']:,} ({summary['n_circular']:,} circular, {summary['n_zero_orf']:,} 0-ORF)",
                f"ORFs     : {summary['n_orfs']:,} ({summary['n_edges']:,} synteny edges)",
                f"Total bp : {summary['total_bp']:,} bp",
                f"Archive  : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Compact(Command):
    r"""Compact Stage-1 `.bacz`, `Seqs`, `Assemblies`, or FASTA inputs into a Stage-2 `PanPlasmids` `.bacz` database."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="Stage-1 `.bacz`, FASTA file(s)/dirs, or `-` for stdin."),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o", group="Outputs", block_tty="stdout", help="Stage-2 `.bacz` output path, or `-` for stdout."
            ),
        ] = Path("-"),
        base: Annotated[
            Path | None,
            Arg(
                short="-b",
                group="Incremental Compaction",
                block_tty="stdin",
                help="Existing Stage-2 `.bacz` archive to extend (or `-` for stdin).",
            ),
        ] = None,
        on_duplicate: Annotated[
            Literal["error", "skip", "keep"],
            Arg(group="Incremental Compaction", help="Duplicate plasmid-name policy against `--base` and inputs."),
        ] = "error",
        min_aa_identity: Annotated[
            float, Arg(group="Homology & Compression", help="Minimum amino-acid identity for BLOSUM62 homology edges.")
        ] = 0.35,
        min_aa_coverage: Annotated[
            float, Arg(group="Homology & Compression", help="Minimum bidirectional amino-acid span coverage.")
        ] = 0.70,
        max_homologs: Annotated[
            int, Arg(group="Homology & Compression", help="Maximum homologous neighbors retained per protein row.")
        ] = 64,
        keyframe_similarity: Annotated[
            float, Arg(group="Homology & Compression", help="Minimum similarity for `CodonDeltas` keyframe hints.")
        ] = 0.80,
        topology: Annotated[
            Literal["auto", "circular", "linear"],
            Arg(short="-t", group="Topology & Grouping", help="Contig topology policy when extracting FASTA inputs."),
        ] = "auto",
        per_file: Annotated[
            bool, Arg(group="Topology & Grouping", help="Group all contigs in each FASTA file into one plasmid.")
        ] = False,
        gene_finder: Annotated[GeneFinder, Arg(group="Gene Prediction")] = _CliShared.DEFAULT_GENE_FINDER,
    ) -> dict[str, Any]:
        r"""Run Stage-2 compaction and write the resulting [`PanPlasmids`][plong.compact.PanPlasmids] archive."""
        t_start = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose

        extractor = Extractor(
            gene_finder=gene_finder,
            circular=_CliShared.TOPOLOGY_MAP[topology],
            per_file=per_file,
        )
        compactor = Compactor(
            min_aa_identity=min_aa_identity,
            min_aa_coverage=min_aa_coverage,
            max_homologs=max_homologs,
            keyframe_similarity=keyframe_similarity,
            on_duplicate=on_duplicate,
        )
        with _CliShared.live_status(
            self.cli,
            "compact · loading plasmid archives...",
            is_verbose=is_verbose,
            is_stdout=Archive.is_stdout(output),
        ) as (on_prog, on_stg):
            pan = PlongPipeline(extractor=extractor, compactor=compactor).run_files(
                inputs, target_stage="pan", base=base, on_stage=on_stg, on_progress=on_prog
            )
            if on_prog is not None:
                on_prog(f"saving · writing {output}...")
            size_bytes = Archive.save_atomic(pan, output)
            if on_prog is not None:
                on_prog(
                    f"Compacted {len(pan):,} plasmids ({pan.num_proteins:,} proteins, {pan.num_alleles:,} alleles) -> {output}"
                )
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
            "elapsed_s": round(time.perf_counter() - t_start, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "plong compact",
            [
                f"Plasmids : {summary['n_plasmids']:,} ({summary['n_orfs']:,} ORFs, {summary['n_edges']:,} edges)",
                f"Alleles  : {summary['n_alleles']:,} unique ({summary['n_keyframes']:,} keyframes)",
                f"Proteins : {summary['n_proteins']:,} unique (H nnz={summary['homology_nnz']:,})",
                f"Archive  : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Compare(Command):
    r"""Compare plasmids in a Stage-2 `PanPlasmids` database via gene-order alignment and codon divergence."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="Stage-2/1 `.bacz`, FASTA inputs, or `-` for stdin."),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o", group="Outputs", block_tty="stdout", help="Stage-3 `.bacz` output path, or `-` for stdout."
            ),
        ] = Path("-"),
        queries: Annotated[
            list[str] | None,
            Arg(short="-q", group="Query Selection", help="Optional query plasmid accession name(s) to compare."),
        ] = None,
        min_prefilter_sim: Annotated[
            float, Arg(group="Prefilter & Alignment", help="Minimum max-containment overlap for candidate pairs.")
        ] = 0.10,
        max_candidates: Annotated[
            int, Arg(group="Prefilter & Alignment", help="Maximum prefilter neighbors per plasmid (0 disables cap).")
        ] = 256,
        min_similarity: Annotated[
            float, Arg(group="Prefilter & Alignment", help="Minimum max(backbone, containment, cargo) to retain.")
        ] = 0.0,
        min_gain: Annotated[
            float, Arg(group="Prefilter & Alignment", help="Minimum `SparseFAQ` marginal gain threshold.")
        ] = 0.25,
        kappa: Annotated[
            float | None,
            Arg(group="Codon Divergence", help="Kimura transition/transversion ratio (`None` estimates empirically)."),
        ] = 2.0,
        no_jukes_cantor: Annotated[
            bool, Arg(group="Codon Divergence", help="Disable Jukes-Cantor correction on `dn` and `ds`.")
        ] = False,
        no_alignments: Annotated[
            bool, Arg(group="Outputs", help="Omit per-pair ragged 1-to-1 `(query_nodes, target_nodes)` arrays.")
        ] = False,
    ) -> dict[str, Any]:
        r"""Run Stage-3 plasmid comparison and write [`PlasmidComparisons`][plong.compare.PlasmidComparisons] to `output`."""
        t_start = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose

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
            self.cli,
            "compare · aligning plasmid synteny graphs...",
            is_verbose=is_verbose,
            is_stdout=Archive.is_stdout(output),
        ) as (on_prog, on_stg):
            comparisons = PlongPipeline(comparator=comparator).run_files(
                inputs, target_stage="comparisons", queries=queries, on_stage=on_stg
            )
            if on_prog is not None:
                on_prog(f"saving · writing {output}...")
            size_bytes = Archive.save_atomic(comparisons, output)
            if on_prog is not None:
                on_prog(f"Compared {comparisons.num_plasmids:,} plasmids ({len(comparisons):,} pairs) -> {output}")
        n_pairs = len(comparisons)
        dec, div = comparisons.decomps, comparisons.divergences
        summary = {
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
            "elapsed_s": round(time.perf_counter() - t_start, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "plong compare",
            [
                f"Plasmids : {summary['n_plasmids']:,} ({summary['n_pairs']:,} compared pairs)",
                f"Matches  : {summary['n_matched_orthologs']:,} orthologs (mean backbone={summary['mean_backbone_sim']:.3f})",
                f"Signals  : {summary['n_identical_pairs']:,} identical-allele, {summary['n_inversion_pairs']:,} inversion pairs",
                f"Archive  : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Cluster(Command):
    r"""Cluster plasmids into three nested tiers (community, subtype, outbreak clone) via CPM Leiden."""

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="Stage-3/2/1 `.bacz`, FASTA inputs, or `-` for stdin."),
        ] = (Path("-"),),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o", group="Outputs", block_tty="stdout", help="Stage-4 `.bacz` output path, or `-` for stdout."
            ),
        ] = Path("-"),
        min_backbone_sim: Annotated[
            float, Arg(group="Communities", help="Minimum symmetric `backbone_sim` edge for Tier-1 clustering.")
        ] = 0.30,
        community_resolution: Annotated[
            float, Arg(group="Communities", help="CPM density resolution for Tier-1 backbone communities.")
        ] = 0.30,
        fragment_containment: Annotated[
            float, Arg(group="Communities", help="Minimum asymmetric containment for fragments and cointegrates.")
        ] = 0.70,
        min_subtype_sim: Annotated[
            float, Arg(group="Subtypes", help="Minimum synteny-weighted similarity for Tier-2 structural subtypes.")
        ] = 0.80,
        subtype_resolution: Annotated[
            float, Arg(group="Subtypes", help="CPM density resolution for Tier-2 structural subtypes.")
        ] = 0.55,
        max_subtype_inversions: Annotated[
            int, Arg(group="Subtypes", help="Maximum strand inversions allowed within one structural subtype.")
        ] = 1,
        max_subtype_indels: Annotated[
            int | None, Arg(group="Subtypes", help="Optional maximum gene-block indels allowed within one subtype.")
        ] = None,
        max_outbreak_snps: Annotated[
            int, Arg(group="Outbreaks", help="Maximum coding nucleotide differences allowed in one outbreak clone.")
        ] = 15,
        max_outbreak_ds: Annotated[
            float | None, Arg(group="Outbreaks", help="Optional maximum synonymous rate (`ds`) for outbreak clones.")
        ] = None,
        outbreak_resolution: Annotated[
            float, Arg(group="Outbreaks", help="CPM density resolution on SNP-decay weights for Tier-3 clones.")
        ] = 0.50,
        seed: Annotated[int, Arg(group="Communities", help="Random seed for reproducible Leiden clustering.")] = 42,
    ) -> dict[str, Any]:
        r"""Run Stage-4 3-tier plasmid clustering and write [`PlasmidClusters`][plong.cluster.PlasmidClusters] to `output`."""
        t_start = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose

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
            self.cli,
            "cluster · partitioning plasmid tiers...",
            is_verbose=is_verbose,
            is_stdout=Archive.is_stdout(output),
        ) as (on_prog, on_stg):
            clusters = PlongPipeline(clusterer=clusterer).run_files(inputs, target_stage="clusters", on_stage=on_stg)
            if on_prog is not None:
                on_prog(f"saving · writing {output}...")
            size_bytes = Archive.save_atomic(clusters, output)
            if on_prog is not None:
                on_prog(f"Clustered {clusters.num_plasmids:,} plasmids into {len(clusters):,} communities -> {output}")
        flags, n_pl, n_comm = clusters.assignments.flags, clusters.num_plasmids, len(clusters)
        summary = {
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
            "elapsed_s": round(time.perf_counter() - t_start, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "plong cluster",
            [
                f"Plasmids : {summary['n_plasmids']:,} (largest community={summary['largest_community']:,})",
                f"Tiers    : {summary['n_communities']:,} communities -> {summary['n_subtypes']:,} subtypes -> {summary['n_outbreaks']:,} outbreaks",
                f"Roles    : {summary['n_singletons']:,} singletons, {summary['n_fragments']:,} fragments, {summary['n_cointegrates']:,} cointegrates, {summary['n_hubs']:,} hubs",
                f"Archive  : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Search(Command):
    r"""Search query sequences or `Assemblies` against a Stage-2 `PanPlasmids` database and write `SearchHits` `.bacz`."""

    def __call__(
        self,
        database: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="Stage-2 `.bacz` database path, or `-` for stdin.")
        ],
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="Query FASTA/Stage-1 `.bacz` inputs, or `-` for stdin."),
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
                help="Dump plasmid-matched queries (or all via `--dump-all-queries`) to Stage-1 `.bacz`.",
            ),
        ] = None,
        dump_all_queries: Annotated[
            bool, Arg(group="Outputs", help="Include unmatched queries when `--dump-queries` is set.")
        ] = False,
        append_db: Annotated[
            Path | None,
            Arg(group="Database Update", block_tty="stdout", help="Output updated Stage-2 `.bacz` with matches."),
        ] = None,
        in_place: Annotated[
            bool, Arg(group="Database Update", help="Atomically update the input Stage-2 `.bacz` database in place.")
        ] = False,
        on_duplicate: Annotated[
            Literal["error", "skip", "keep"],
            Arg(group="Database Update", help="Duplicate query-name policy when appending matched queries."),
        ] = "skip",
        min_plasmid_coverage: Annotated[
            float, Arg(group="Plasmid Classification", help="Min fraction of query genes aligned for a plasmid match.")
        ] = 0.50,
        min_plasmid_sim: Annotated[
            float, Arg(group="Plasmid Classification", help="Min similarity/containment required for a plasmid match.")
        ] = 0.30,
        min_prefilter_sim: Annotated[
            float,
            Arg(group="Prefilter & Alignment", help="Minimum prefilter max-containment overlap for candidate pairs."),
        ] = 0.05,
        max_candidates: Annotated[
            int,
            Arg(group="Prefilter & Alignment", help="Maximum candidate database targets per query (0 disables cap)."),
        ] = 128,
        min_similarity: Annotated[
            float,
            Arg(group="Prefilter & Alignment", help="Minimum post-alignment similarity/coverage to retain a hit."),
        ] = 0.0,
        min_matched_genes: Annotated[
            int,
            Arg(group="Prefilter & Alignment", help="Minimum aligned homologous genes required to retain a hit."),
        ] = 1,
        min_gain: Annotated[
            float,
            Arg(group="Prefilter & Alignment", help="Minimum `SparseFAQ` marginal gain threshold."),
        ] = 0.25,
        topology: Annotated[
            Literal["auto", "circular", "linear"],
            Arg(short="-t", group="Query Extraction", help="Contig topology policy when extracting FASTA queries."),
        ] = "auto",
        per_file: Annotated[
            bool,
            Arg(group="Query Extraction", help="Group all contigs in each query FASTA file into one record."),
        ] = False,
        gene_finder: Annotated[GeneFinder, Arg(group="Gene Prediction")] = _CliShared.DEFAULT_GENE_FINDER,
        batch_size: Annotated[
            int, Arg(group="Streaming", help="Stream query chunks of this size to `.bacz` (0 runs full-batch).")
        ] = 0,
    ) -> dict[str, Any]:
        r"""Search `inputs` against `database` and write [`SearchHits`][plong.search.SearchHits] to `output`."""
        t_start = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose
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
            is_verbose=is_verbose,
            is_stdout=Archive.is_stdout(output),
        ) as (on_prog, on_stg):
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
                on_stage=on_stg,
                on_progress=on_prog,
            )
            summary = {**metrics, "output": str(output), "elapsed_s": round(time.perf_counter() - t_start, 6)}
            if on_prog is not None:
                on_prog(
                    f"Searched {summary['n_queries']:,} queries ({summary['n_plasmid_matches']:,} plasmid matches, "
                    f"{summary['n_hits']:,} hits) -> {output}"
                )
        lines = [
            f"Queries  : {summary['n_queries']:,} ({summary['n_plasmid_matches']:,} plasmid matches, "
            f"{summary['n_mobile_only']:,} mobile-only)",
            f"Hits     : {summary['n_hits']:,} against {summary['n_targets']:,} database plasmids",
            f"Archive  : {summary['output']} ({summary['size_bytes']:,} bytes)",
        ]
        if summary["dump_queries"] is not None:
            lines.append(f"Dumped   : {summary['dump_queries']}")
        if summary["updated_database"] is not None:
            lines.append(f"Database : {summary['updated_database']} (+{summary['n_appended']:,} appended)")
        lines.append(f"Elapsed  : {summary['elapsed_s']:.3f} s")
        _CliShared.emit_box(self.cli, "plong search", lines, enabled=is_verbose)
        return summary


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

    def __call__(
        self,
        input: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="Input `.bacz` archive (any stage, or `-` for stdin).")
        ] = Path("-"),
        *,
        mode: Annotated[
            Literal[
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
            ],
            Arg(short="-m", group="Graph View", help="Graph view mode (`auto` builds stage-appropriate views)."),
        ] = "auto",
        min_similarity: Annotated[
            float | None, Arg(group="Graph View", help="Optional similarity cutoff overriding view defaults.")
        ] = None,
        include_homology: Annotated[
            bool, Arg(group="Graph View", help="Include homology edges alongside synteny edges.")
        ] = True,
        max_ring_orfs: Annotated[
            int, Arg(group="Graph View", help="Maximum ORFs before `--mode auto` skips uncollapsed plasmid rings.")
        ] = 50_000,
        output: Annotated[
            Path | None, Arg(short="-o", group="Outputs", help="Optional destination path for standalone `.html`.")
        ] = None,
        parquet_dir: Annotated[
            Path | None,
            Arg(group="Outputs", help="Optional directory for `<stem>_points.parquet` and `<stem>_links.parquet`."),
        ] = None,
        no_open: Annotated[
            bool, Arg(group="Browser & Server", help="Write `--output` / `--parquet-dir` without opening a browser.")
        ] = False,
        port: Annotated[int, Arg(group="Browser & Server", help="Localhost TCP port (0 picks an unused port).")] = 0,
        keep_alive: Annotated[
            bool, Arg(group="Browser & Server", help="Keep the localhost server running until Ctrl+C.")
        ] = False,
    ) -> dict[str, Any]:
        r"""Detect the `.bacz` / `.gfa` stage and build or serve an interactive Cosmograph WebGL viewer."""
        t_start = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose
        viz_cls = self._load_visualizer_cls()
        viz = viz_cls(
            mode=mode,
            min_similarity=min_similarity,
            include_homology=include_homology,
            max_ring_orfs=max_ring_orfs,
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
                "detected_stage": insp.stage,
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
                (lambda u: cli.msg(f"  {Colors.cyan('serving'):<18} {u}")) if (is_verbose and cli is not None) else None
            )
            info = viz.serve(
                insp, output=output, port=port, open_browser=True, keep_alive=keep_alive, on_listen=on_listen
            )

        summary: dict[str, Any] = {
            "input": str(input),
            "detected_stage": info["detected_stage"],
            "batch_type": info["batch_type"],
            "default_view": info["default_view"],
            "views": info["views"],
            "n_points": info["n_points"],
            "n_links": info["n_links"],
            "html_output": str(output) if output is not None else None,
            "parquet_files": parquet_files,
            "url": info["url"],
            "elapsed_s": round(time.perf_counter() - t_start, 6),
        }
        lines = [
            f"Input    : {summary['input']}",
            f"Detected : {summary['detected_stage']} ({summary['batch_type']})",
            f"Views    : {', '.join(summary['views'])} (default={summary['default_view']})",
            f"Graph    : {summary['n_points']:,} nodes, {summary['n_links']:,} links",
        ]
        if summary["html_output"] is not None:
            lines.append(f"HTML     : {summary['html_output']}")
        if summary["parquet_files"]:
            lines.append(f"Parquet  : {', '.join(summary['parquet_files'])}")
        if summary["url"] is not None:
            lines.append(f"URL      : {summary['url']}")
        lines.append(f"Elapsed  : {summary['elapsed_s']:.3f} s")
        _CliShared.emit_box(self.cli, "plong viz", lines, enabled=is_verbose)
        return summary


@final
class Tsv(Command):
    r"""Export any plong `.bacz` archive to a tab-separated (TSV) file or stdout (`-`)."""

    def __call__(
        self,
        input: Annotated[
            Path, Arg(positional=True, block_tty="stdin", help="Input `.bacz` archive (any stage, or `-` for stdin).")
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
                help="Table view (`plasmids`, `unitigs`, `links`, `orfs`, `proteins`, `assignments`, `communities`, `edges`).",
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
        is_stdout = Archive.is_stdout(output)
        is_verbose = self.cli is not None and self.cli.verbose and not is_stdout
        if is_stdout:
            return PlongTsv.export(
                input, "-", table=table, columns=columns, header=not no_header, na_rep=na, float_precision=precision
            )
        with _CliShared.live_status(self.cli, "tsv · exporting...", is_verbose=is_verbose):
            summary = PlongTsv.export(
                input, output, table=table, columns=columns, header=not no_header, na_rep=na, float_precision=precision
            )
        _CliShared.emit_box(
            self.cli,
            "plong tsv",
            [
                f"Input    : {summary['input']}",
                f"Table    : {summary['batch_type']}.{summary['table']} ({len(summary['columns'])} cols)",
                f"Output   : {summary['output']} ({summary['bytes_written']:,} B)",
                f"Elapsed  : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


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
        commands=[Fetch, Assemble, Extract, Compact, Compare, Cluster, Search, Tsv, Viz, Info],
        enable_agent_flags=True,
        examples=(
            "```bash\n"
            "# Build and incrementally update a Stage-2 plasmid database directly from PLSDB 2025\n"
            "plong fetch -s 573 | plong compact -o pan_573.bacz\n"
            "plong fetch -s 573 --exclude pan_573.bacz | plong compact -b pan_573.bacz -o pan_573.bacz\n\n"
            "# Assemble plasmids from hybrid or single-technology reads and match against the database\n"
            "plong assemble -d pan_573.bacz reads_R1.fq.gz reads_R2.fq.gz --long ont.fq.gz \\\n"
            "  | tee sample_asm.bacz | plong search pan_573.bacz | plong tsv\n\n"
            "# Cluster plasmids directly from FASTA into a TSV table or open an interactive graph\n"
            "plong cluster plasmids.fna | plong tsv > clusters.tsv\n"
            "plong compact plasmids.fna | plong viz\n"
            "```"
        ),
        sections={
            "notes": (
                "Every stage reads from stdin and writes `.bacz` (or TSV for `plong tsv`) to stdout by default "
                "when piped, while refusing to print binary `.bacz` output to an interactive terminal if `-o` is "
                "omitted. Downstream commands automatically run earlier stages when given raw FASTA, `Seqs`, or `Assemblies`."
            ),
            "tips": (
                "Pass `--json` for structured output, `--dry-run` to validate arguments before running, "
                "or `--schema` / `--help-md` / `--skill` for machine-readable CLI specifications."
            ),
        },
    )

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        r"""Prevent instantiation of static CLI namespace."""
        msg = f"{cls.__name__} is a static CLI namespace and cannot be instantiated."
        raise TypeError(msg)

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        r"""Execute the plong CLI entrypoint.

        Args:
            argv: Optional argument vector override (uses `sys.argv[1:]` when `None`).
        """
        cls.CLI.run(argv)


if __name__ == "__main__":
    App.main()
