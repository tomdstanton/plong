r"""End-to-end 4-stage plasmid classification pipeline ([`PlongPipeline`][plong.pipeline.PlongPipeline]).

[`PlongPipeline`][plong.pipeline.PlongPipeline] connects `plong`'s four sequential stages using
`baclib.pipeline.Pipeline`:

1. [`Extractor`][plong.extract.Extractor]: `Seqs` $\to$ `Genomes` (gene prediction and gene-order graphs).
2. [`Compactor`][plong.compact.Compactor]: `Genomes` $\to$ [`PanPlasmids`][plong.compact.PanPlasmids]
   (allele/protein deduplication, protein homology, codon delta compression, and neighbor conservation).
3. [`Comparator`][plong.compare.Comparator]: [`PanPlasmids`][plong.compact.PanPlasmids] $\to$
   [`PlasmidComparisons`][plong.compare.PlasmidComparisons] (graph alignment and codon divergence).
4. [`Clusterer`][plong.cluster.Clusterer]: [`PlasmidComparisons`][plong.compare.PlasmidComparisons] $\to$
   [`PlasmidClusters`][plong.cluster.PlasmidClusters] (communities, structural subtypes, and outbreak clones).

Configured pipelines can be called directly on in-memory `Seqs`, sliced into shorter chains via
[`to_pan`][plong.pipeline.PlongPipeline.to_pan] and
[`to_comparisons`][plong.pipeline.PlongPipeline.to_comparisons], saved and reloaded as `.bacz`
files with `.save()` / `.load()`, or driven from FASTA / `.bacz` paths on disk via
[`run_files`][plong.pipeline.PlongPipeline.run_files],
[`stream_extract_files`][plong.pipeline.PlongPipeline.stream_extract_files], and
[`search_files`][plong.pipeline.PlongPipeline.search_files].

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

from collections.abc import Callable, Iterator, Sequence
from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar, Literal, overload

import numpy as np
from baclib.io.base import PeekableReader
from baclib.io.store import BatchStore
from baclib.pipeline import ChainPipeline, Pipeline
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs

from plong.cluster import Clusterer, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor, Plasmids
from plong.io import Archive, StageEvent
from plong.search import Searcher, SearchHits


class PlongPipeline(Pipeline[Seqs, PlasmidClusters]):
    r"""Configured 4-stage pipeline turning plasmid DNA sequences into nested plasmid clusters.

    Calling `PlongPipeline()(seqs)` runs `extractor -> compactor -> comparator -> clusterer` in
    sequence. Because it subclasses `baclib.pipeline.Pipeline`, every parameter can be serialized
    to and restored from a `.bacz` file with `.save(path)` and `PlongPipeline.load(path)`.

    Attributes:
        extractor: Stage-1 [`Extractor`][plong.extract.Extractor] converting `Seqs` into `Genomes`.
        compactor: Stage-2 [`Compactor`][plong.compact.Compactor] building [`PanPlasmids`][plong.compact.PanPlasmids].
        comparator: Stage-3 [`Comparator`][plong.compare.Comparator] producing
            [`PlasmidComparisons`][plong.compare.PlasmidComparisons].
        clusterer: Stage-4 [`Clusterer`][plong.cluster.Clusterer] producing
            [`PlasmidClusters`][plong.cluster.PlasmidClusters].
    """

    streamable: ClassVar[bool] = False

    extractor: Extractor = field(default_factory=Extractor)
    compactor: Compactor = field(default_factory=Compactor)
    comparator: Comparator = field(default_factory=Comparator)
    clusterer: Clusterer = field(default_factory=Clusterer)

    def to_pan(self) -> ChainPipeline[Seqs, PanPlasmids]:
        r"""Build a 2-stage pipeline (`extractor | compactor`) returning [`PanPlasmids`][plong.compact.PanPlasmids].

        Returns:
            `baclib.pipeline.ChainPipeline` mapping nucleotide `Seqs` to Stage-2 `PanPlasmids`.
        """
        return self.extractor | self.compactor

    def to_comparisons(self) -> ChainPipeline[Seqs, PlasmidComparisons]:
        r"""Build a 3-stage pipeline (`extractor | compactor | comparator`) returning comparisons.

        Returns:
            `baclib.pipeline.ChainPipeline` mapping nucleotide `Seqs` to Stage-3
            [`PlasmidComparisons`][plong.compare.PlasmidComparisons].
        """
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

    def _load_genomes(
        self,
        inputs: Sequence[Path],
        *,
        allow_bacz: bool,
        on_stage: Callable[[StageEvent], None] | None = None,
        stdin_item: tuple[bytes, bool] | PeekableReader | None = None,
    ) -> Plasmids:
        batches: list[Plasmids] = []
        fasta_paths: list[Path] = []
        for p in inputs:
            if Archive.is_stdin(p):
                sniffed = Archive.sniff_stdin() if stdin_item is None else stdin_item
                stdin_item = None
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths, on_stage=on_stage))
                    fasta_paths.clear()
                if isinstance(sniffed, tuple):
                    if not allow_bacz:
                        raise ValueError("Expected nucleotide FASTA input on stdin, got a binary .bacz archive.")
                    obj = Archive.load(sniffed[0], compressed=sniffed[1])
                    if not isinstance(obj, Genomes):
                        raise TypeError(f"Expected a Stage-1 Genomes .bacz archive on stdin, got {type(obj).__name__}.")
                    batches.append(obj)
                else:
                    batches.append(self._extract_fasta_stream(sniffed, on_stage=on_stage))
                continue
            if not p.exists():
                raise FileNotFoundError(f"Input path does not exist: {p}")
            if allow_bacz and p.is_file() and Archive.is_bacz(p):
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths, on_stage=on_stage))
                    fasta_paths.clear()
                obj = Archive.load(p)
                if not isinstance(obj, Genomes):
                    raise TypeError(f"Expected a Stage-1 Genomes .bacz archive at {p}, got {type(obj).__name__}.")
                batches.append(obj)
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
        r"""Run from FASTA files or any earlier `.bacz` archive through `target_stage`.

        Automatically detects whether a single input `.bacz` file already holds Stage-1 `Genomes`,
        Stage-2 `PanPlasmids`, or Stage-3 `PlasmidComparisons` and executes only the remaining
        stages needed to reach `target_stage`.

        Args:
            inputs: FASTA file(s), directories, `"-"` (`stdin`), or an earlier-stage `.bacz` path.
            target_stage: Stage to stop at (`"genomes"`, `"pan"`, `"comparisons"`, or `"clusters"`).
            base: Optional existing Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids] instance or
                `.bacz` path to extend incrementally during Stage-2 compaction.
            queries: Optional subset of plasmid indices or names restricting Stage-3 comparisons.
            on_stage: Optional callback receiving [`StageEvent`][plong.io.StageEvent] records.
            on_progress: Optional callback receiving human-readable progress messages.

        Returns:
            Result batch for `target_stage` (`Genomes`, `PanPlasmids`, `PlasmidComparisons`, or
            `PlasmidClusters`).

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
        stdin_item: tuple[bytes, bool] | PeekableReader | None = None
        if len(raw_items) == 1 and Archive.is_stdin(raw_items[0]):
            sniffed = Archive.sniff_stdin()
            if isinstance(sniffed, tuple):
                single_obj = Archive.load(sniffed[0], compressed=sniffed[1])
                single_label = "stdin"
            else:
                stdin_item = sniffed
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
            else:
                raise TypeError(
                    f"Unsupported .bacz archive {single_label} containing {type(single_obj).__name__}; "
                    "expected Genomes, PanPlasmids, or PlasmidComparisons."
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
            inputs: FASTA file(s), directories, or `"-"` (`stdin`).
            output: Destination Stage-1 `.bacz` path.
            batch_size: Maximum FASTA records per streamed chunk (must be `>= 1`).

        Returns:
            Summary dictionary with `n_plasmids`, `n_orfs`, `n_edges`, `n_circular`, `n_zero_orf`,
            and `total_bp`.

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

        size_bytes = Archive.stream_to_atomic(
            self.extractor,
            Archive.iter_fasta_chunks(inputs, batch_size=batch_size),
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
            inputs: Query FASTA file(s), directories, `"-"` (`stdin`), or Stage-1 `.bacz` archive(s).
            output: Destination [`SearchHits`][plong.search.SearchHits] `.bacz` path.
            searcher: Configured [`Searcher`][plong.search.Searcher] instance.
            dump_queries: Optional Stage-1 `.bacz` path to write plasmid-matched queries.
            dump_all_queries: When `True` and `dump_queries` is set, write all queries including
                unmatched contigs.
            append_db: Optional path to write an updated Stage-2 `.bacz` database containing newly
                matched plasmids.
            in_place: When `True`, atomically replace `database` with the updated Stage-2 archive.
            on_duplicate: Duplicate plasmid-name policy (`"error"`, `"skip"`, or `"keep"`) when
                appending matched queries.
            batch_size: Stream chunks of this size when `> 0` (`0` runs full-batch in memory).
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
            stdin_sniffed: tuple[bytes, bool] | PeekableReader | None = (
                Archive.sniff_stdin() if any(Archive.is_stdin(p) for p in raw_inputs) else None
            )
            all_bacz = bool(raw_inputs) and all(
                isinstance(stdin_sniffed, tuple) if Archive.is_stdin(p) else (p.is_file() and Archive.is_bacz(p))
                for p in raw_inputs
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
                        if Archive.is_stdin(p):
                            assert isinstance(stdin_sniffed, tuple)
                            store_ctx = BatchStore.from_bytes(stdin_sniffed[0], Genomes, compressed=stdin_sniffed[1])
                        else:
                            store_ctx = BatchStore.open(p, Genomes)
                        with store_ctx as store:
                            for chunk in store.iter_batches():
                                n_queries += len(chunk)
                                yield chunk

                if on_progress is not None:
                    on_progress(f"search · streaming Stage-1 .bacz queries -> {output}...")
                size_bytes = Archive.stream_to_atomic(
                    bound, _iter_genomes(), output, batch_size=batch_size, on_chunk=_acc_hits
                )
            else:
                if isinstance(stdin_sniffed, tuple):
                    raise ValueError("Chunk streaming (--batch-size > 0) cannot mix .bacz and FASTA inputs.")
                if not self.extractor.is_streamable:
                    raise ValueError("Chunk streaming (--batch-size > 0) for FASTA queries requires --meta.")
                pipe = self.extractor | bound

                def _iter_seqs() -> Iterator[Any]:
                    nonlocal n_queries
                    for chunk in Archive.iter_fasta_chunks(
                        raw_inputs, batch_size=batch_size, stdin_stream=stdin_sniffed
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
