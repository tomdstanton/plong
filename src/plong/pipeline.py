r"""End-to-end 4-stage plasmid classification pipeline ([`PlongPipeline`][plong.pipeline.PlongPipeline]).

[`PlongPipeline`][plong.pipeline.PlongPipeline] connects plong's four sequential stages on top of
[`Pipeline`][baclib.pipeline.Pipeline]:

1. [`Extractor`][plong.extract.Extractor]: [`Seqs`][baclib.seq.models.Seqs] $\to$
   [`Genomes`][baclib.seq.genome.Genomes] (gene prediction and gene-order graphs).
2. [`Compactor`][plong.compact.Compactor]: [`Genomes`][baclib.seq.genome.Genomes] $\to$
   [`PanPlasmids`][plong.compact.PanPlasmids] (allele/protein deduplication, protein homology,
   codon delta compression, and neighbor conservation).
3. [`Comparator`][plong.compare.Comparator]: [`PanPlasmids`][plong.compact.PanPlasmids] $\to$
   [`PlasmidComparisons`][plong.compare.PlasmidComparisons] (graph alignment and codon divergence).
4. [`Clusterer`][plong.cluster.Clusterer]: [`PlasmidComparisons`][plong.compare.PlasmidComparisons]
   $\to$ [`PlasmidClusters`][plong.cluster.PlasmidClusters] (communities, structural subtypes, and
   outbreak clones).

Configured pipelines can be called directly on in-memory [`Seqs`][baclib.seq.models.Seqs], sliced
into shorter chains via [`to_pan`][plong.pipeline.PlongPipeline.to_pan] and
[`to_comparisons`][plong.pipeline.PlongPipeline.to_comparisons], saved and reloaded as `.bacz`
files with `.save()` / `.load()`, or driven from [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
and `.bacz` paths via [`run_files`][plong.pipeline.PlongPipeline.run_files],
[`stream_extract_files`][plong.pipeline.PlongPipeline.stream_extract_files],
[`search_files`][plong.pipeline.PlongPipeline.search_files],
[`fetch_plsdb`][plong.pipeline.PlongPipeline.fetch_plsdb], and
[`assemble_files`][plong.pipeline.PlongPipeline.assemble_files].

Examples:
    Run all four stages in memory on a small synthetic plasmid cohort:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.compare import Comparator
    from plong.extract import Extractor
    from plong.pipeline import PlongPipeline

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    seqs = Seqs.from_parts([b"p_01 [topology=circular]", b"p_02 [topology=circular]"], [dna, dna])

    pipe = PlongPipeline(
        extractor=Extractor(gene_finder=GeneFinder(meta=True)),
        comparator=Comparator(min_prefilter_sim=0.0, min_gain=0.0),
    )
    clusters = pipe(seqs)
    assert clusters.num_plasmids == 2
    assert len(clusters) == 1
    ```
"""

import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import field
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, cast, overload
from urllib.error import HTTPError, URLError

import numpy as np
from baclib.client.plsdb import PlsdbClient
from baclib.graph.walks import SafeWalker
from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.base import BioFormat, PeekableReader
from baclib.phylo.ranks import TaxonomicRank
from baclib.pipeline import ChainPipeline, Pipeline
from baclib.seq.assembly import Assemblies, WalkSpeller
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.types import Types

from plong.assemble import PlasmidAssembler
from plong.cluster import Clusterer, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor, Plasmids
from plong.io import Archive, ReadIngestor, StageEvent, _CountingBinaryWriter
from plong.search import Searcher, SearchHits


class PlongPipeline(Pipeline[Seqs, PlasmidClusters]):
    r"""Configured 4-stage pipeline turning plasmid DNA sequences into nested plasmid clusters.

    Calling `PlongPipeline()(seqs)` runs `extractor -> compactor -> comparator -> clusterer` in
    sequence. Because it subclasses [`Pipeline`][baclib.pipeline.Pipeline], every parameter can be
    serialized to and restored from a `.bacz` file with `.save(path)` and `PlongPipeline.load(path)`.

    Attributes:
        extractor: Stage-1 [`Extractor`][plong.extract.Extractor] converting
            [`Seqs`][baclib.seq.models.Seqs] into [`Genomes`][baclib.seq.genome.Genomes].
        compactor: Stage-2 [`Compactor`][plong.compact.Compactor] building [`PanPlasmids`][plong.compact.PanPlasmids].
        comparator: Stage-3 [`Comparator`][plong.compare.Comparator] producing
            [`PlasmidComparisons`][plong.compare.PlasmidComparisons].
        clusterer: Stage-4 [`Clusterer`][plong.cluster.Clusterer] producing
            [`PlasmidClusters`][plong.cluster.PlasmidClusters].
    """

    streamable: ClassVar[bool] = False
    _PLSDB_RETRYABLE: ClassVar[tuple[type[BaseException], ...]] = (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        RuntimeError,
    )

    extractor: Extractor = field(default_factory=Extractor)
    compactor: Compactor = field(default_factory=Compactor)
    comparator: Comparator = field(default_factory=Comparator)
    clusterer: Clusterer = field(default_factory=Clusterer)

    def to_pan(self) -> ChainPipeline[Seqs, PanPlasmids]:
        r"""Build a 2-stage pipeline (`extractor | compactor`) returning [`PanPlasmids`][plong.compact.PanPlasmids]."""
        return self.extractor | self.compactor

    def to_comparisons(self) -> ChainPipeline[Seqs, PlasmidComparisons]:
        r"""Build a 3-stage pipeline (`extractor | compactor | comparator`) returning [`PlasmidComparisons`][plong.compare.PlasmidComparisons]."""
        return self.extractor | self.compactor | self.comparator

    def _extract_fasta_paths(
        self,
        paths: Sequence[Path],
        *,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Plasmids:
        if self.extractor.per_file:
            seqs, f_offs, stems = Archive.read_fasta_grouped(paths)
            return self.extractor(seqs, file_offsets=f_offs, record_names=stems, on_stage=on_stage)
        seqs = Archive.read_fasta(paths)
        return self.extractor(seqs, on_stage=on_stage)

    def _extract_fasta_stream(
        self,
        stream: PeekableReader,
        *,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Plasmids:
        with stream:
            seqs = Archive.read_fasta_stream(stream, label="stdin")
        if self.extractor.per_file:
            f_offs = np.array([0, len(seqs)], dtype=np.uint32)
            stems = np.array([b"stdin"], dtype="|S5")
            return self.extractor(seqs, file_offsets=f_offs, record_names=stems, on_stage=on_stage)
        return self.extractor(seqs, on_stage=on_stage)

    def _coerce_stage1_obj(
        self,
        obj: Any,
        label: str,
        *,
        allow_genomes: bool,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> Plasmids:
        if isinstance(obj, Genomes):
            if not allow_genomes:
                raise ValueError(f"Expected sequence or assembly input at {label}, got Stage-1 Genomes.")
            return obj
        if isinstance(obj, Assemblies):
            return self.extractor.from_assemblies(obj, on_stage=on_stage)
        if isinstance(obj, Seqs):
            return self.extractor(obj, on_stage=on_stage)
        raise TypeError(f"Expected Seqs, Assemblies, or Genomes `.bacz` at {label}, got {type(obj).__name__}.")

    def _load_genomes(
        self,
        inputs: Sequence[Path],
        *,
        allow_bacz: bool,
        on_stage: Callable[[StageEvent], None] | None = None,
        stdin_item: PeekableReader | None = None,
    ) -> Plasmids:
        batches: list[Plasmids] = []
        fasta_paths: list[Path] = []
        for p in inputs:
            if Archive.is_stdin(p):
                stream = Archive.open_stdin() if stdin_item is None else stdin_item
                stdin_item = None
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths, on_stage=on_stage))
                    fasta_paths.clear()
                peek = stream.peek(2048)
                if BaczReader.sniff(peek):
                    obj = Archive.load(stream)
                    batches.append(self._coerce_stage1_obj(obj, "stdin", allow_genomes=allow_bacz, on_stage=on_stage))
                elif BioIO.sniff_bytes(peek) is BioFormat.GFA:
                    with stream:
                        asm = BioIO.read_assemblies(stream, fmt=BioFormat.GFA)
                    batches.append(self.extractor.from_assemblies(asm, on_stage=on_stage))
                else:
                    batches.append(self._extract_fasta_stream(stream, on_stage=on_stage))
                continue
            if not p.exists():
                raise FileNotFoundError(f"Input path does not exist: {p}")
            if p.is_file() and Archive.is_bacz(p):
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths, on_stage=on_stage))
                    fasta_paths.clear()
                obj = Archive.load(p)
                batches.append(self._coerce_stage1_obj(obj, str(p), allow_genomes=allow_bacz, on_stage=on_stage))
            elif p.is_file() and Archive.is_gfa_path(p):
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths, on_stage=on_stage))
                    fasta_paths.clear()
                asm = BioIO.read_assemblies(p, fmt=BioFormat.GFA)
                batches.append(self.extractor.from_assemblies(asm, on_stage=on_stage))
            else:
                fasta_paths.append(p)
        if fasta_paths:
            batches.append(self._extract_fasta_paths(fasta_paths, on_stage=on_stage))
        if not batches:
            return Genomes.empty()
        return batches[0] if len(batches) == 1 else Genomes.concat(batches)

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target_stage: Literal["genomes"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> Plasmids: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target_stage: Literal["pan"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PanPlasmids: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target_stage: Literal["comparisons"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PlasmidComparisons: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target_stage: Literal["clusters"] = "clusters",
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PlasmidClusters: ...

    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target_stage: Literal["genomes", "pan", "comparisons", "clusters"] = "clusters",
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> Plasmids | PanPlasmids | PlasmidComparisons | PlasmidClusters:
        r"""Run from FASTA files, GFA graphs, or any earlier `.bacz` archive through `target_stage`.

        Automatically detects whether a single input `.bacz` archive already holds Stage-1
        [`Genomes`][baclib.seq.genome.Genomes], Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids],
        or Stage-3 [`PlasmidComparisons`][plong.compare.PlasmidComparisons] and executes only the
        remaining stages needed to reach `target_stage`.

        Args:
            inputs: FASTA files, GFA graphs, directories, `-` (stdin), or earlier-stage `.bacz` paths.
            target_stage: Stage to stop at.
            base: Optional existing Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] instance or
                `.bacz` path to extend incrementally during Stage-2 compaction.
            queries: Optional subset of plasmid indices or names restricting Stage-3 comparisons.
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records.
            on_progress: Optional callback receiving human-readable progress messages.

        Returns:
            Result batch for `target_stage`.

        Raises:
            ValueError: If `inputs` is empty.
            FileNotFoundError: If an input or `base` path does not exist.
            TypeError: If an input `.bacz` archive is already downstream of `target_stage` or holds
                an unsupported container type.
        """
        raw_items: list[Path] = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
        if not raw_items:
            raise ValueError("No input paths provided.")
        Archive.validate_single_stdin(raw_items, base)

        if target_stage == "genomes":
            return self._load_genomes(raw_items, allow_bacz=True, on_stage=on_stage)

        base_pan: PanPlasmids | None = None
        if base is not None:
            if isinstance(base, PanPlasmids):
                base_pan = base
            else:
                loaded_base = Archive.load(base)
                if not isinstance(loaded_base, PanPlasmids):
                    raise TypeError(f"Expected Stage-2 PanPlasmids at {base}, got {type(loaded_base).__name__}.")
                base_pan = loaded_base

        single_obj: Any = None
        single_label = str(raw_items[0])
        stdin_item: PeekableReader | None = None
        if len(raw_items) == 1 and Archive.is_stdin(raw_items[0]):
            stream = Archive.open_stdin()
            if BaczReader.sniff(stream.peek(8)):
                single_obj = Archive.load(stream)
                single_label = "stdin"
            else:
                stdin_item = stream
        elif len(raw_items) == 1 and Archive.is_bacz(raw_items[0]):
            single_obj = Archive.load(raw_items[0])

        if single_obj is not None:
            if isinstance(single_obj, PlasmidComparisons):
                if target_stage != "clusters":
                    raise TypeError(
                        f"Archive {single_label} contains Stage-3 PlasmidComparisons; cannot produce {target_stage!r}."
                    )
                return self.clusterer(single_obj, on_stage=on_stage)
            if isinstance(single_obj, PanPlasmids):
                if target_stage == "pan":
                    if base_pan is not None:
                        raise TypeError("Cannot pass a Stage-2 PanPlasmids input together with --base.")
                    return single_obj
                cmp_res = self.comparator(single_obj, queries=queries, on_stage=on_stage)
                if target_stage == "comparisons":
                    return cmp_res
                return self.clusterer(cmp_res, on_stage=on_stage)
            if isinstance(single_obj, Genomes):
                genomes = single_obj
            elif isinstance(single_obj, Assemblies):
                genomes = self.extractor.from_assemblies(single_obj, on_stage=on_stage)
            elif isinstance(single_obj, Seqs):
                genomes = self.extractor(single_obj, on_stage=on_stage)
            else:
                raise TypeError(
                    f"Unsupported .bacz archive {single_label} containing {type(single_obj).__name__}; "
                    "expected Seqs, Assemblies, Genomes, PanPlasmids, or PlasmidComparisons."
                )
        else:
            genomes = self._load_genomes(raw_items, allow_bacz=True, on_stage=on_stage, stdin_item=stdin_item)

        pan = self.compactor(genomes, base_pan, on_stage=on_stage, on_progress=on_progress)
        if target_stage == "pan":
            return pan
        cmp_res = self.comparator(pan, queries=queries, on_stage=on_stage)
        if target_stage == "comparisons":
            return cmp_res
        return self.clusterer(cmp_res, on_stage=on_stage)

    def stream_extract_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        output: str | Path,
        *,
        batch_size: int = 4096,
    ) -> dict[str, int]:
        r"""Stream FASTA chunks through `self.extractor` into an atomic Stage-1 `.bacz` archive.

        Requires `self.extractor.gene_finder.meta=True` and `self.extractor.per_file=False` so each
        chunk can be processed independently in constant memory.

        Args:
            inputs: FASTA files, directories, or `-` (stdin).
            output: Destination Stage-1 `.bacz` path.
            batch_size: Maximum FASTA records per streamed chunk.

        Returns:
            Summary dictionary with `n_plasmids`, `n_orfs`, `n_edges`, `n_circular`, `n_zero_orf`,
            `total_bp`, and `size_bytes`.

        Raises:
            ValueError: If `batch_size < 1`, `per_file=True`, or `gene_finder.meta=False`.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if self.extractor.per_file:
            raise ValueError("Chunk streaming (--batch-size > 0) cannot be combined with --per-file.")
        if not self.extractor.is_streamable:
            raise ValueError("Chunk streaming (--batch-size > 0) requires --meta.")
        Archive.validate_single_stdin(inputs)
        n_p = n_orfs = n_edges = n_circ = n_zero = total_bp = 0

        def _acc(chunk: Plasmids) -> None:
            nonlocal n_p, n_orfs, n_edges, n_circ, n_zero, total_bp
            n_c = len(chunk)
            n_p += n_c
            n_orfs += chunk.total_nodes
            n_edges += chunk.total_edges
            if n_c > 0:
                n_circ += int(np.count_nonzero(chunk.circular))
                n_zero += int(np.count_nonzero(chunk.node_lengths == 0))
                total_bp += int(np.sum(chunk.lengths_bp))

        def _iter_seq_chunks() -> Iterator[Seqs[Any]]:
            for path in Archive.resolve_paths(inputs):
                if Archive.is_stdin(path):
                    stream = Archive.open_stdin()
                    if BaczReader.sniff(stream.peek(8)):
                        with BaczReader(stream) as rdr:
                            if not issubclass(rdr.batch_type, Seqs):
                                raise TypeError(f"Expected Seqs `.bacz` on stdin, got {rdr.batch_type.__name__}.")
                            for chunk in rdr.iter_batches(batch_size=batch_size):
                                yield cast(Seqs[Any], chunk)
                    else:
                        yield from Archive.iter_fasta_chunks(Path("-"), batch_size=batch_size, stdin_stream=stream)
                elif path.is_file() and Archive.is_bacz(path):
                    with Archive.open_bacz_reader(path) as rdr:
                        if not issubclass(rdr.batch_type, Seqs):
                            raise TypeError(f"Expected Seqs `.bacz` at {path}, got {rdr.batch_type.__name__}.")
                        for chunk in rdr.iter_batches(batch_size=batch_size):
                            yield cast(Seqs[Any], chunk)
                else:
                    yield from Archive.iter_fasta_chunks(path, batch_size=batch_size)

        size_bytes = Archive.stream_to_atomic(
            self.extractor,
            _iter_seq_chunks(),
            output,
            batch_size=batch_size,
            on_chunk=_acc,
        )
        return {
            "n_plasmids": n_p,
            "n_orfs": n_orfs,
            "n_edges": n_edges,
            "n_circular": n_circ,
            "n_zero_orf": n_zero,
            "total_bp": total_bp,
            "size_bytes": size_bytes,
        }

    def search_files(
        self,
        database: str | Path,
        inputs: str | Path | Sequence[str | Path],
        output: str | Path,
        *,
        searcher: Searcher,
        dump_queries: str | Path | None = None,
        dump_all_queries: bool = False,
        append_db: str | Path | None = None,
        in_place: bool = False,
        on_duplicate: Literal["error", "skip", "keep"] = "skip",
        batch_size: int = 0,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Search query FASTA or Stage-1 `.bacz` files against a Stage-2 `.bacz` database.

        Writes [`SearchHits`][plong.search.SearchHits] atomically to `output`, and optionally dumps
        matched query sequences to a Stage-1 `.bacz` file or appends matched novel plasmids into a
        Stage-2 database. When `batch_size > 0`, streams chunks directly to `output` in bounded RAM.

        Args:
            database: Path to a Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] `.bacz` database.
            inputs: Query FASTA files, directories, `-` (stdin), or `.bacz` archives.
            output: Destination [`SearchHits`][plong.search.SearchHits] `.bacz` path.
            searcher: Configured [`Searcher`][plong.search.Searcher] instance.
            dump_queries: Optional Stage-1 `.bacz` path to write plasmid-matched queries.
            dump_all_queries: When `True` and `dump_queries` is set, write all queries including
                unmatched contigs.
            append_db: Optional path to write an updated Stage-2 `.bacz` database containing newly
                matched plasmids.
            in_place: When `True`, atomically replace `database` with the updated Stage-2 archive.
            on_duplicate: Duplicate plasmid-name policy when appending matched queries.
            batch_size: Stream chunks of this size when positive (0 runs full-batch in memory).
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records.
            on_progress: Optional callback receiving progress strings.

        Returns:
            Summary dictionary with query/hit counts (`n_queries`, `n_targets`, `n_queries_with_hits`,
            `n_plasmid_matches`, `n_mobile_only`, `n_in_db_hits`, `n_appended`, `n_hits`) and
            optional secondary output paths (`dump_queries`, `updated_database`).

        Raises:
            ValueError: If `batch_size < 0`, incompatible streaming flags are combined, or both
                `in_place` and a distinct `append_db` are specified.
            TypeError: If `database` does not contain a Stage-2 `PanPlasmids` archive.
            FileNotFoundError: If `database` or any input path does not exist.
        """
        if batch_size < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}.")
        raw_inputs = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
        Archive.validate_single_stdin(database, raw_inputs)
        db_path = Path(database)
        db_is_stdin = Archive.is_stdin(db_path)
        if in_place and db_is_stdin:
            raise ValueError("Cannot use --in-place when reading the database from stdin.")
        if (
            in_place
            and append_db is not None
            and (Archive.is_stdout(append_db) or Path(append_db).resolve() != db_path.resolve())
        ):
            raise ValueError("Specify either --in-place or a distinct --append-db path, not both.")
        target_db = Path(append_db) if append_db is not None else (db_path if in_place else None)
        if sum(1 for d in (output, dump_queries, target_db) if d is not None and Archive.is_stdout(d)) > 1:
            raise ValueError("Cannot write multiple .bacz archives to stdout in one command.")
        db_obj = Archive.load(db_path)
        if not isinstance(db_obj, PanPlasmids):
            raise TypeError(
                f"plong search requires a Stage-2 PanPlasmids .bacz database; {db_path} contains {type(db_obj).__name__}."
            )

        if batch_size > 0:
            if self.extractor.per_file or dump_queries is not None or target_db is not None:
                raise ValueError(
                    "Chunk streaming (--batch-size > 0) cannot be combined with "
                    "--per-file, --dump-queries, --append-db, or --in-place."
                )
            bound = searcher.bind_targets(db_obj)
            stdin_stream: PeekableReader | None = (
                Archive.open_stdin() if any(Archive.is_stdin(p) for p in raw_inputs) else None
            )
            stdin_is_bacz = stdin_stream is not None and BaczReader.sniff(stdin_stream.peek(8))
            all_bacz = bool(raw_inputs) and all(
                stdin_is_bacz if Archive.is_stdin(p) else (p.is_file() and Archive.is_bacz(p)) for p in raw_inputs
            )
            n_queries = 0
            n_hits = 0
            hit_q: set[int] = set()
            pl_q: set[int] = set()
            in_db_q: set[int] = set()

            def _acc_hits(chunk: SearchHits) -> None:
                nonlocal n_hits
                n_hits += len(chunk)
                hit_q.update(chunk.hit_query_indices.tolist())
                pl_q.update(chunk.plasmid_query_indices.tolist())
                in_db_q.update(chunk.in_db_query_indices.tolist())

            if all_bacz:

                def _iter_genomes() -> Iterator[Plasmids]:
                    nonlocal n_queries
                    for p in raw_inputs:
                        src: Path | PeekableReader = (
                            stdin_stream if (Archive.is_stdin(p) and stdin_stream is not None) else p
                        )
                        with Archive.open_bacz_reader(src) as rdr:
                            b_cls = rdr.batch_type
                            if issubclass(b_cls, Genomes):
                                for chunk in rdr.iter_batches(batch_size=None):
                                    n_queries += len(chunk)
                                    yield cast(Plasmids, chunk)
                            elif issubclass(b_cls, Seqs):
                                if not self.extractor.is_streamable:
                                    raise ValueError("Chunk streaming (--batch-size > 0) for Seqs requires --meta.")
                                for chunk in rdr.iter_batches(batch_size=None):
                                    n_queries += len(chunk)
                                    yield self.extractor(cast(Seqs[Any], chunk))
                            elif issubclass(b_cls, Assemblies):
                                for chunk in rdr.iter_batches(batch_size=None):
                                    n_queries += len(chunk)
                                    yield self.extractor.from_assemblies(cast(Assemblies, chunk))
                            else:
                                label = "stdin" if Archive.is_stdin(p) else str(p)
                                raise TypeError(
                                    f"Expected Genomes, Seqs, or Assemblies .bacz at {label}, got {b_cls.__name__}."
                                )

                if on_progress is not None:
                    on_progress(f"search · streaming Stage-1 .bacz queries -> {output}...")
                size_bytes = Archive.stream_to_atomic(
                    bound, _iter_genomes(), output, batch_size=batch_size, on_chunk=_acc_hits
                )
            else:
                if stdin_is_bacz:
                    assert stdin_stream is not None
                    stdin_stream.close()
                    raise ValueError("Chunk streaming (--batch-size > 0) cannot mix .bacz and FASTA inputs.")
                if not self.extractor.is_streamable:
                    raise ValueError("Chunk streaming (--batch-size > 0) for FASTA queries requires --meta.")
                pipe = self.extractor | bound

                def _iter_seqs() -> Iterator[Any]:
                    nonlocal n_queries
                    for chunk in Archive.iter_fasta_chunks(
                        raw_inputs, batch_size=batch_size, stdin_stream=stdin_stream
                    ):
                        n_queries += len(chunk)
                        yield chunk

                if on_progress is not None:
                    on_progress(f"search · streaming FASTA chunks (batch_size={batch_size:,}) -> {output}...")
                size_bytes = Archive.stream_to_atomic(
                    pipe, _iter_seqs(), output, batch_size=batch_size, on_chunk=_acc_hits
                )
            return {
                "n_queries": n_queries,
                "n_targets": len(db_obj),
                "n_queries_with_hits": len(hit_q),
                "n_plasmid_matches": len(pl_q),
                "n_mobile_only": len(hit_q - pl_q),
                "n_in_db_hits": len(in_db_q),
                "n_appended": 0,
                "n_hits": n_hits,
                "size_bytes": size_bytes,
                "dump_queries": None,
                "updated_database": None,
            }

        query_genomes = self.run_files(raw_inputs, target_stage="genomes", on_stage=on_stage)
        hits = searcher(query_genomes, db_obj, on_stage=on_stage, on_progress=on_progress)
        pl_idx = hits.plasmid_query_indices
        if dump_queries is not None:
            to_dump = query_genomes if dump_all_queries else query_genomes[pl_idx]
            if on_progress is not None:
                on_progress(f"dump · writing {len(to_dump):,} query sequences to {dump_queries}...")
            Archive.save_atomic(to_dump, dump_queries)
        n_appended = 0
        if target_db is not None:
            matched = query_genomes[pl_idx]
            compactor = Compactor(
                min_aa_identity=searcher.min_aa_identity,
                min_aa_coverage=searcher.min_aa_coverage,
                max_homologs=searcher.max_homologs,
                keyframe_similarity=searcher.keyframe_similarity,
                prior_purity=searcher.prior_purity,
                on_duplicate=on_duplicate,
            )
            updated_pan = compactor(matched, db_obj, on_stage=on_stage, on_progress=on_progress)
            n_appended = len(updated_pan) - len(db_obj)
            same_db = not db_is_stdin and not Archive.is_stdout(target_db) and target_db.resolve() == db_path.resolve()
            if n_appended > 0 or not same_db:
                Archive.save_atomic(updated_pan, target_db)
        if on_progress is not None:
            on_progress(f"saving · writing {output}...")
        size_bytes = Archive.save_atomic(hits, output)
        return {
            "n_queries": len(query_genomes),
            "n_targets": hits.num_targets,
            "n_queries_with_hits": len(hits.hit_query_indices),
            "n_plasmid_matches": len(pl_idx),
            "n_mobile_only": len(hits.mobile_only_query_indices),
            "n_in_db_hits": len(hits.in_db_query_indices),
            "n_appended": n_appended,
            "n_hits": len(hits),
            "size_bytes": size_bytes,
            "dump_queries": str(dump_queries) if dump_queries is not None else None,
            "updated_database": str(target_db) if target_db is not None else None,
        }

    @classmethod
    def _query_plsdb_accessions(
        cls,
        client: PlsdbClient,
        *,
        topology: Literal["circular", "linear", "all"],
        species: Sequence[str | int],
    ) -> tuple[list[str], dict[bytes, bool]]:
        topos: tuple[bool, ...] = (
            (True,) if topology == "circular" else ((False,) if topology == "linear" else (True, False))
        )
        ordered: list[str] = []
        seen: set[str] = set()
        circ_map: dict[bytes, bool] = {}

        def _record(raw_accs: Types.BytesArray, is_circ: bool) -> None:
            for raw_b in raw_accs.tolist():
                acc_b = bytes(raw_b).strip()
                if not acc_b:
                    continue
                acc_s = acc_b.decode("utf-8", errors="replace")
                if acc_s not in seen:
                    seen.add(acc_s)
                    ordered.append(acc_s)
                circ_map.setdefault(acc_b, is_circ)
                stem = acc_b.partition(b".")[0]
                if stem:
                    circ_map.setdefault(stem, is_circ)

        if not species:
            for is_circ in topos:
                _record(client.filter_accessions(circular=is_circ), is_circ)
            return ordered, circ_map

        for sp in species:
            sp_str = str(sp).strip()
            if not sp_str:
                continue
            taxon_val: int | str = int(sp_str) if sp_str.isdigit() else sp_str
            sp_hits = 0
            for is_circ in topos:
                accs = client.filter_accessions(circular=is_circ, taxon=taxon_val, taxon_rank=TaxonomicRank.SPECIES)
                sp_hits += len(accs)
                _record(accs, is_circ)
            if sp_hits == 0 and isinstance(taxon_val, str) and " " in taxon_val:
                alt = taxon_val.replace(" ", "_")
                for is_circ in topos:
                    _record(
                        client.filter_accessions(circular=is_circ, taxon=alt, taxon_rank=TaxonomicRank.SPECIES), is_circ
                    )
        return ordered, circ_map

    @classmethod
    def _fetch_plsdb_chunk_resilient(
        cls,
        client: PlsdbClient,
        accessions: Sequence[str],
        *,
        min_split: int = 50,
    ) -> Seqs[Any]:
        if not accessions:
            return Seqs.empty()
        last_exc: BaseException | None = None
        for delay_s in (0.0, 2.0, 5.0):
            if delay_s > 0.0:
                time.sleep(delay_s)
            try:
                return client.fetch_seqs(accessions, allow_missing=True)
            except cls._PLSDB_RETRYABLE as exc:
                last_exc = exc
        if len(accessions) > min_split:
            mid = len(accessions) // 2
            left = cls._fetch_plsdb_chunk_resilient(client, accessions[:mid], min_split=min_split)
            right = cls._fetch_plsdb_chunk_resilient(client, accessions[mid:], min_split=min_split)
            parts = [p for p in (left, right) if len(p) > 0]
            return Seqs.concat(parts) if parts else Seqs.empty()
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _tag_topology_headers(seqs: Seqs[Any], circ_map: dict[bytes, bool], default_circ: bool) -> Seqs[Any]:
        if len(seqs) == 0:
            return seqs
        tagged: list[bytes] = []
        for raw_id in seqs.ids.tolist():
            hdr = bytes(raw_id).strip()
            tok = hdr.split(None, 1)[0] if hdr else b""
            stem = tok.partition(b".")[0]
            is_c = circ_map.get(tok, circ_map.get(stem, default_circ))
            lower = hdr.lower()
            if b"topology=" in lower or b"circular=" in lower:
                tagged.append(hdr)
            else:
                tag = b" [topology=circular]" if is_c else b" [topology=linear]"
                tagged.append(hdr + tag)
        max_w = max((len(x) for x in tagged), default=1)
        return Seqs(
            ids=np.array(tagged, dtype=f"|S{max(max_w, 1)}"),
            seqs=seqs.seqs,
            offsets=seqs.offsets,
            lengths=seqs.lengths,
        )

    @classmethod
    def fetch_plsdb(
        cls,
        output: str | Path = "-",
        *,
        min_length: int = 2_000,
        max_length: int = 350_000,
        topology: Literal["circular", "linear", "all"] = "circular",
        species: Sequence[str | int] = (),
        exclude: str | Path | None = None,
        chunk_size: int = 1_000,
        limit: int | None = None,
        client: PlsdbClient | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Query [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) 2025 via [`PlsdbClient`][baclib.client.plsdb.PlsdbClient] and stream filtered plasmid [`Seqs`][baclib.seq.models.Seqs] to `.bacz` or FASTA.

        Args:
            output: Destination `.bacz` path, [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
                path (optionally compressed), or `-` for streaming `Seqs` `.bacz` to stdout.
            min_length: Minimum retained plasmid length in base pairs (inclusive).
            max_length: Maximum retained plasmid length in base pairs (0 disables upper bound).
            topology: Topology filter.
            species: Optional sequence of NCBI TaxIDs or species names (empty selects all species).
            exclude: Optional existing `.bacz` archive whose accessions are skipped before download.
            chunk_size: Number of accessions requested per PLSDB FASTA job.
            limit: Optional cap on the number of accessions fetched after exclusion.
            client: Optional pre-configured [`PlsdbClient`][baclib.client.plsdb.PlsdbClient].
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records.
            on_progress: Optional callback receiving progress strings.

        Returns:
            Summary dictionary with accession/sequence counts, total bp, output path, and size bytes.

        References:
            - Molano, L.-A. G., Hirsch, P., Hannig, M., Müller, R., & Keller, A. (2025). The
              PLSDB 2025 update: enhanced annotations and improved plasmid metadata. *Nucleic
              Acids Research*, 53(D1), D757-D764.
        """
        if min_length < 0:
            raise ValueError(f"min_length must be >= 0, got {min_length}.")
        if max_length < 0 or (max_length > 0 and max_length < min_length):
            raise ValueError(f"max_length must be 0 or >= min_length ({min_length}), got {max_length}.")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}.")

        t0 = time.perf_counter()
        owned = client is None
        plsdb = PlsdbClient(timeout=120.0, max_concurrency=4, polite_delay=0.05, max_retries=5) if owned else client
        assert plsdb is not None
        try:
            if on_progress is not None:
                on_progress("fetch · querying PLSDB accessions...")
            matched_accs, circ_map = cls._query_plsdb_accessions(plsdb, topology=topology, species=species)
            n_matched = len(matched_accs)
            n_excluded = 0
            if exclude is not None and matched_accs:
                ex_set = Archive.read_accession_set(exclude)
                filtered_accs = [
                    a
                    for a in matched_accs
                    if (ab := a.encode("utf-8")) not in ex_set and ab.partition(b".")[0] not in ex_set
                ]
                n_excluded = n_matched - len(filtered_accs)
                matched_accs = filtered_accs
            if limit is not None:
                matched_accs = matched_accs[: int(limit)]
            StageEvent.emit(
                on_stage,
                "filter",
                t0,
                {"n_matched": n_matched, "n_excluded": n_excluded, "n_to_fetch": len(matched_accs)},
            )

            t1 = time.perf_counter()
            n_fetched = n_kept = n_circular = total_bp = 0
            default_circ = topology != "linear"
            write_fasta = not Archive.is_stdout(output) and Archive.is_fasta_path(Path(output))
            chunks = [matched_accs[i : i + chunk_size] for i in range(0, len(matched_accs), chunk_size)]

            def _iter_kept() -> Iterator[Seqs[Any]]:
                nonlocal n_fetched, n_kept, n_circular, total_bp
                for ci, c_accs in enumerate(chunks):
                    if on_progress is not None:
                        on_progress(f"fetch · chunk {ci + 1}/{len(chunks)} ({len(c_accs):,} accessions)...")
                    seqs = cls._fetch_plsdb_chunk_resilient(plsdb, c_accs)
                    n_fetched += len(seqs)
                    if len(seqs) == 0:
                        continue
                    lens = seqs.lengths
                    keep = lens >= int(min_length)
                    if max_length > 0:
                        keep &= lens <= int(max_length)
                    kept = seqs[keep] if not bool(np.all(keep)) else seqs
                    if len(kept) == 0:
                        continue
                    tagged = cls._tag_topology_headers(kept, circ_map, default_circ)
                    n_kept += len(tagged)
                    n_circular += sum(1 for h in tagged.ids.tolist() if b"topology=circular" in bytes(h).lower())
                    total_bp += int(np.sum(tagged.lengths, dtype=np.int64))
                    yield tagged

            if write_fasta:
                out_path = Path(output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with BioIO.open_writer(out_path, fmt="fasta") as writer:
                    for batch in _iter_kept():
                        writer.write(batch)
                size_bytes = out_path.stat().st_size if out_path.is_file() else 0
            elif Archive.is_stdout(output):
                raw_out: Any = getattr(sys.stdout, "buffer", sys.stdout)
                counter = _CountingBinaryWriter(raw_out)
                with BaczWriter(cast(IO[bytes], counter), Seqs, row_group_size=chunk_size) as writer:
                    for batch in _iter_kept():
                        writer.write(batch)
                counter.flush()
                size_bytes = counter.bytes_written
            else:
                out_path = Path(output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with BaczWriter(out_path, Seqs, row_group_size=chunk_size) as writer:
                    for batch in _iter_kept():
                        writer.write(batch)
                size_bytes = writer.bytes_written

            StageEvent.emit(
                on_stage,
                "fetch",
                t1,
                {"n_fetched": n_fetched, "n_kept": n_kept, "total_bp": total_bp, "size_bytes": size_bytes},
            )
            return {
                "n_matched_accessions": n_matched,
                "n_excluded": n_excluded,
                "n_fetched": n_fetched,
                "n_kept": n_kept,
                "n_circular": n_circular,
                "total_bp": total_bp,
                "output": str(output),
                "format": "fasta" if write_fasta else "bacz",
                "size_bytes": size_bytes,
                "elapsed_s": round(time.perf_counter() - t0, 6),
            }
        finally:
            if owned:
                plsdb.close()

    @classmethod
    def assemble_files(
        cls,
        inputs: Any,
        output: str | Path = "-",
        *,
        assembler: PlasmidAssembler | None = None,
        db: PanPlasmids | str | Path | None = None,
        long_reads: str | Path | None = None,
        sample: bytes | str | None = None,
        interleaved: ReadIngestor.InterleavedMode = "auto",
        fasta: str | Path | None = None,
        gfa: str | Path | None = None,
        on_stage: Callable[[StageEvent], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Ingest single-sample reads or a [GFA](https://gfa-spec.github.io/GFA-spec/) graph, assemble plasmids, and save [`Assemblies`][baclib.seq.assembly.Assemblies] `.bacz`."""
        asm_tool = PlasmidAssembler() if assembler is None else assembler
        items = ReadIngestor.normalize_inputs(inputs, long_reads=long_reads)
        Archive.validate_single_stdin(items, long_reads, db)
        eff_sample = ReadIngestor.infer_sample_name(items, fallback=long_reads) if sample is None else sample
        sample_b = PlasmidAssembler._encode_sample(eff_sample)

        db_cache: list[PanPlasmids | None] = []
        bloom_cache: list[tuple[BloomFilter | None, int]] = []

        def _get_db() -> PanPlasmids | None:
            if db_cache:
                return db_cache[0]
            if db is None:
                db_cache.append(None)
                return None
            if isinstance(db, PanPlasmids):
                db_cache.append(db)
                return db
            if on_progress is not None:
                on_progress(f"assemble · loading Stage-2 database {db}...")
            loaded = Archive.load(db)
            if not isinstance(loaded, PanPlasmids):
                raise TypeError(f"Expected Stage-2 PanPlasmids database at {db}, got {type(loaded).__name__}.")
            db_cache.append(loaded)
            return loaded

        def _get_bloom_and_k() -> tuple[BloomFilter | None, int]:
            if bloom_cache:
                return bloom_cache[0]
            if not asm_tool.bait:
                bloom_cache.append((None, int(asm_tool.bait_k)))
                return bloom_cache[0]
            eff_db = _get_db()
            if eff_db is None:
                raise ValueError("`--bait` requires a Stage-2 PanPlasmids database (`-d / --db`).")
            if on_progress is not None:
                on_progress("assemble · building Stage-2 Bloom filter...")
            bf = PlasmidAssembler.build_bait_bloom(
                eff_db,
                k=int(asm_tool.bait_k),
                fpr=float(asm_tool.bloom_fpr),
                min_db_plasmids=int(asm_tool.min_db_plasmids),
            )
            bloom_cache.append((bf, int(asm_tool.bait_k)))
            return bloom_cache[0]

        t_ing = time.perf_counter()
        if on_progress is not None:
            on_progress("assemble · ingesting sample reads/graph...")
        ingestor = ReadIngestor(
            interleaved=interleaved,
            bloom_fpr=float(asm_tool.bloom_fpr),
            min_bloom_hits=int(asm_tool.min_bloom_hits),
            max_short_bp=0 if asm_tool.bait else int(asm_tool.max_short_bp),
            max_long_bp=0 if asm_tool.bait else int(asm_tool.max_long_bp),
        )
        base_graph, reads = ingestor.ingest_sample(items, long_reads=long_reads, get_bloom_and_k=_get_bloom_and_k)
        StageEvent.emit(
            on_stage,
            "ingest",
            t_ing,
            {
                "n_reads": len(reads),
                "n_pairs": reads.n_pairs,
                "n_long": int(np.count_nonzero(reads.is_long_mask)) if len(reads) > 0 else 0,
                "has_graph": int(base_graph is not None),
            },
        )

        eff_db = _get_db()
        if on_progress is not None:
            on_progress("assemble · assembling and extracting plasmids...")
        asm = asm_tool(reads, db=eff_db, base_graph=base_graph, sample=sample_b, on_stage=on_stage)

        if on_progress is not None:
            on_progress(f"saving · writing {output}...")
        size_bytes = Archive.save_atomic(asm, output)
        if fasta is not None:
            f_path = Path(fasta)
            f_path.parent.mkdir(parents=True, exist_ok=True)
            spelled = WalkSpeller(walker=SafeWalker())(asm) if len(asm) > 0 else Seqs.empty()
            BioIO.write(f_path, spelled, fmt="fasta")
        if gfa is not None:
            g_path = Path(gfa)
            g_path.parent.mkdir(parents=True, exist_ok=True)
            BioIO.write(g_path, asm, fmt="gfa")

        total_bp = int(np.sum(asm.contig_lengths, dtype=np.int64)) if asm.total_nodes > 0 else 0
        return {
            "sample": sample_b.decode("utf-8", errors="replace"),
            "n_plasmids": len(asm),
            "n_unitigs": asm.total_nodes,
            "n_edges": asm.total_edges,
            "n_walks": len(asm.paths),
            "total_bp": total_bp,
            "output": str(output),
            "fasta": str(fasta) if fasta is not None else None,
            "gfa": str(gfa) if gfa is not None else None,
            "size_bytes": size_bytes,
        }
