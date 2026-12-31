r"""File, `.bacz` streaming, and PLSDB/NCBI workflow driver ([`PlongWorkflow`][plong.workflow.PlongWorkflow]).

Separates filesystem, stdin/stdout pipe, and remote database I/O from the pure in-memory
[`PlongPipeline`][plong.pipeline.PlongPipeline] `baclib.pipeline.Pipeline` algebra. Drives:

- [`run_files`][plong.workflow.PlongWorkflow.run_files]: FASTA, GFA, or upstream `.bacz` archive
  dispatch through `genomes`, `pan`, `priors`, `comparisons`, or `clusters`.
- [`stream_extract_files`][plong.workflow.PlongWorkflow.stream_extract_files]: constant-memory
  chunk streaming into `Genomes` `.bacz`.
- [`search_files`][plong.workflow.PlongWorkflow.search_files]: database screening (in-memory or
  streamed) with optional query dumping and incremental database appending.
- [`fetch_plsdb`][plong.workflow.PlongWorkflow.fetch_plsdb]: PLSDB 2025 query and sequence
  streaming with automatic NCBI `nuccore` failover.
- [`assemble_files`][plong.workflow.PlongWorkflow.assemble_files]: single-sample read/GFA ingestion
  and pan-gene-guided plasmid assembly into `Assemblies` `.bacz`.
"""

import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import field
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, cast, overload
from urllib.error import HTTPError, URLError

import numpy as np
from baclib.client.ncbi import NcbiNuccoreClient
from baclib.client.plsdb import PlsdbClient
from baclib.client.seqhub import SeqHubClient
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.base import BioFormat, PeekableReader
from baclib.phylo.ranks import TaxonomicRank
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types

from plong._ann import _Annotations
from plong.annotate import Annotator
from plong.assemble import PlasmidAssembler
from plong.cluster import PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import PlasmidComparisons
from plong.extract import Plasmids
from plong.io import Archive, ReadIngestor, StepEvent, _CountingBinaryWriter
from plong.pipeline import PlongPipeline
from plong.prior import PanPriors, PriorBuilder
from plong.search import Searcher, SearchHits


class PlongWorkflow(Struct):
    r"""File, stream, and remote-database workflow driver wrapping [`PlongPipeline`][plong.pipeline.PlongPipeline].

    Attributes:
        pipeline: Configured [`PlongPipeline`][plong.pipeline.PlongPipeline] providing `extractor`,
            `compactor`, `comparator`, and `clusterer` engines.
    """

    _PLSDB_RETRYABLE: ClassVar[tuple[type[BaseException], ...]] = (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        RuntimeError,
    )
    _NCBI_EFETCH_BATCH: ClassVar[int] = 200
    _NCBI_PROGRESS_STEP: ClassVar[int] = 400
    _NCBI_RETRY_STATUSES: ClassVar[tuple[int, ...]] = (429, 500, 502, 503, 504)

    pipeline: PlongPipeline = field(default_factory=PlongPipeline)

    def _extract_fasta_paths(self, paths: Sequence[Path]) -> Plasmids:
        ext = self.pipeline.extractor
        if ext.per_file:
            seqs, f_offs, stems = Archive.read_fasta_grouped(paths)
            return ext(seqs, file_offsets=f_offs, record_names=stems)
        return ext(Archive.read_fasta(paths))

    def _extract_fasta_stream(self, stream: PeekableReader) -> Plasmids:
        ext = self.pipeline.extractor
        with stream:
            seqs = Archive.read_fasta_stream(stream, label="stdin")
        if ext.per_file:
            f_offs = np.array([0, len(seqs)], dtype=np.uint32)
            stems = np.array([b"stdin"], dtype="|S5")
            return ext(seqs, file_offsets=f_offs, record_names=stems)
        return ext(seqs)

    def _coerce_genomes_obj(self, obj: Any, label: str, *, allow_genomes: bool) -> Plasmids:
        if isinstance(obj, Genomes):
            if not allow_genomes:
                raise ValueError(f"Expected sequence or assembly input at {label}, got Genomes.")
            return obj
        if isinstance(obj, (Seqs, Assemblies)):
            return self.pipeline.extractor(obj)
        raise TypeError(f"Expected Seqs, Assemblies, or Genomes `.bacz` at {label}, got {type(obj).__name__}.")

    def _load_genomes(
        self,
        inputs: Sequence[Path],
        *,
        allow_bacz: bool,
        stdin_item: PeekableReader | None = None,
    ) -> Plasmids:
        batches: list[Plasmids] = []
        fasta_paths: list[Path] = []
        for p in inputs:
            if Archive.is_stdin(p):
                stream = Archive.open_stdin() if stdin_item is None else stdin_item
                stdin_item = None
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths))
                    fasta_paths.clear()
                peek = stream.peek(2048)
                if BaczReader.sniff(peek):
                    obj = Archive.load(stream)
                    batches.append(self._coerce_genomes_obj(obj, "stdin", allow_genomes=allow_bacz))
                elif BioIO.sniff_bytes(peek) is BioFormat.GFA:
                    with stream:
                        asm = BioIO.read(stream, Assemblies, fmt=BioFormat.GFA)
                    batches.append(self.pipeline.extractor(asm))
                else:
                    batches.append(self._extract_fasta_stream(stream))
                continue
            if not p.exists():
                raise FileNotFoundError(f"Input path does not exist: {p}")
            if p.is_file() and Archive.is_bacz(p):
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths))
                    fasta_paths.clear()
                obj = Archive.load(p)
                batches.append(self._coerce_genomes_obj(obj, str(p), allow_genomes=allow_bacz))
            elif p.is_file() and Archive.is_gfa_path(p):
                if fasta_paths:
                    batches.append(self._extract_fasta_paths(fasta_paths))
                    fasta_paths.clear()
                asm = BioIO.read(p, Assemblies, fmt=BioFormat.GFA)
                batches.append(self.pipeline.extractor(asm))
            else:
                fasta_paths.append(p)
        if fasta_paths:
            batches.append(self._extract_fasta_paths(fasta_paths))
        if not batches:
            return Genomes.empty()
        return batches[0] if len(batches) == 1 else Genomes.concat(batches)

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target: Literal["genomes"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> Plasmids: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target: Literal["pan"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PanPlasmids: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target: Literal["priors"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        prior_builder: PriorBuilder | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PanPriors: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target: Literal["comparisons"],
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PlasmidComparisons: ...

    @overload
    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target: Literal["clusters"] = "clusters",
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PlasmidClusters: ...

    def run_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        target: Literal["genomes", "pan", "priors", "comparisons", "clusters"] = "clusters",
        base: PanPlasmids | str | Path | None = None,
        queries: Sequence[int | str | bytes] | None = None,
        prior_builder: PriorBuilder | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> Plasmids | PanPlasmids | PanPriors | PlasmidComparisons | PlasmidClusters:
        r"""Run from FASTA files, GFA graphs, or any upstream `.bacz` archive through `target`."""
        raw_items: list[Path] = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
        if not raw_items:
            raise ValueError("No input paths provided.")
        Archive.validate_single_stdin(raw_items, base)

        if target == "genomes":
            return self._load_genomes(raw_items, allow_bacz=True)

        base_pan: PanPlasmids | None = None
        if base is not None:
            if isinstance(base, PanPlasmids):
                base_pan = base
            else:
                loaded_base = Archive.load(base)
                if not isinstance(loaded_base, PanPlasmids):
                    raise TypeError(f"Expected PanPlasmids database at {base}, got {type(loaded_base).__name__}.")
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

        pipe = self.pipeline
        if single_obj is not None:
            if isinstance(single_obj, PanPriors):
                if target != "priors":
                    raise TypeError(f"Archive {single_label} contains PanPriors; cannot produce {target!r}.")
                return single_obj
            if isinstance(single_obj, PlasmidComparisons):
                if target != "clusters":
                    raise TypeError(f"Archive {single_label} contains PlasmidComparisons; cannot produce {target!r}.")
                return pipe.clusterer(single_obj)
            if isinstance(single_obj, PanPlasmids):
                if target == "pan":
                    if base_pan is not None:
                        raise TypeError("Cannot pass a PanPlasmids input together with --base.")
                    return single_obj
                if target == "priors":
                    return (PriorBuilder() if prior_builder is None else prior_builder)(single_obj)
                cmp_res = pipe.comparator(single_obj, queries=queries)
                if target == "comparisons":
                    return cmp_res
                return pipe.clusterer(cmp_res)
            if isinstance(single_obj, Genomes):
                genomes = single_obj
            elif isinstance(single_obj, (Seqs, Assemblies)):
                genomes = pipe.extractor(single_obj)
            else:
                raise TypeError(
                    f"Unsupported .bacz archive {single_label} containing {type(single_obj).__name__}; "
                    "expected Seqs, Assemblies, Genomes, PanPlasmids, PanPriors, or PlasmidComparisons."
                )
        else:
            genomes = self._load_genomes(raw_items, allow_bacz=True, stdin_item=stdin_item)

        pan = pipe.compactor(genomes, base_pan, on_progress=on_progress)
        if target == "pan":
            return pan
        if target == "priors":
            return (PriorBuilder() if prior_builder is None else prior_builder)(pan)
        cmp_res = pipe.comparator(pan, queries=queries)
        if target == "comparisons":
            return cmp_res
        return pipe.clusterer(cmp_res)

    def stream_extract_files(
        self,
        inputs: str | Path | Sequence[str | Path],
        output: str | Path,
        *,
        batch_size: int = 4096,
    ) -> dict[str, int]:
        r"""Stream FASTA, `Seqs`, or `Assemblies` chunks through `pipeline.extractor` into an atomic `Genomes` `.bacz` archive."""
        ext = self.pipeline.extractor
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if ext.per_file:
            raise ValueError("Chunk streaming (--batch-size > 0) cannot be combined with --per-file.")
        if not ext.is_streamable:
            raise ValueError("Chunk streaming (--batch-size > 0) requires --meta.")
        Archive.validate_single_stdin(inputs)
        has_in = Archive.has_stdin(inputs)
        n_p = n_orfs = n_edges = n_circ = n_zero = total_bp = 0

        with StepEvent.progress("extract", unit="plasmids", streaming_stdin=has_in) as bar:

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
                if bar.enabled:
                    bar.update(n_p)

            def _iter_chunks() -> Iterator[Seqs[Any] | Assemblies]:
                for path in Archive.resolve_paths(inputs):
                    if Archive.is_stdin(path):
                        stream = Archive.open_stdin()
                        if BaczReader.sniff(stream.peek(8)):
                            with BaczReader(stream) as rdr:
                                if not issubclass(rdr.batch_type, (Seqs, Assemblies)):
                                    raise TypeError(
                                        f"Expected Seqs or Assemblies `.bacz` on stdin, got {rdr.batch_type.__name__}."
                                    )
                                for chunk in rdr.iter_batches(batch_size=batch_size):
                                    yield cast(Seqs[Any] | Assemblies, chunk)
                        else:
                            yield from Archive.iter_fasta_chunks(Path("-"), batch_size=batch_size, stdin_stream=stream)
                    elif path.is_file() and Archive.is_bacz(path):
                        with Archive.open_bacz_reader(path) as rdr:
                            if not issubclass(rdr.batch_type, (Seqs, Assemblies)):
                                raise TypeError(
                                    f"Expected Seqs or Assemblies `.bacz` at {path}, got {rdr.batch_type.__name__}."
                                )
                            for chunk in rdr.iter_batches(batch_size=batch_size):
                                yield cast(Seqs[Any] | Assemblies, chunk)
                    else:
                        yield from Archive.iter_fasta_chunks(path, batch_size=batch_size)

            size_bytes = Archive.stream_to_atomic(
                ext,
                _iter_chunks(),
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
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Search query FASTA, `Assemblies`, or `Genomes` `.bacz` files against a `PanPlasmids` database."""
        ext = self.pipeline.extractor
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
                f"plong search requires a PanPlasmids .bacz database; {db_path} contains {type(db_obj).__name__}."
            )

        if batch_size > 0:
            if ext.per_file or dump_queries is not None or target_db is not None:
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

            has_in = db_is_stdin or Archive.has_stdin(raw_inputs)
            with StepEvent.progress("search", unit="plasmids", streaming_stdin=has_in) as bar:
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
                                        if bar.enabled:
                                            bar.update(n_queries)
                                        yield cast(Plasmids, chunk)
                                elif issubclass(b_cls, (Seqs, Assemblies)):
                                    if issubclass(b_cls, Seqs) and not ext.is_streamable:
                                        raise ValueError("Chunk streaming (--batch-size > 0) for Seqs requires --meta.")
                                    for chunk in rdr.iter_batches(batch_size=None):
                                        n_queries += len(chunk)
                                        if bar.enabled:
                                            bar.update(n_queries)
                                        yield ext(cast(Seqs[Any] | Assemblies, chunk))
                                else:
                                    label = "stdin" if Archive.is_stdin(p) else str(p)
                                    raise TypeError(
                                        f"Expected Genomes, Seqs, or Assemblies .bacz at {label}, got {b_cls.__name__}."
                                    )

                    if on_progress is not None:
                        on_progress(f"search · streaming Genomes .bacz queries -> {output}...")
                    size_bytes = Archive.stream_to_atomic(
                        bound, _iter_genomes(), output, batch_size=batch_size, on_chunk=_acc_hits
                    )
                else:
                    if stdin_is_bacz:
                        assert stdin_stream is not None
                        stdin_stream.close()
                        raise ValueError("Chunk streaming (--batch-size > 0) cannot mix .bacz and FASTA inputs.")
                    if not ext.is_streamable:
                        raise ValueError("Chunk streaming (--batch-size > 0) for FASTA queries requires --meta.")
                    pipe = ext | bound

                    def _iter_seqs() -> Iterator[Any]:
                        nonlocal n_queries
                        for chunk in Archive.iter_fasta_chunks(
                            raw_inputs, batch_size=batch_size, stdin_stream=stdin_stream
                        ):
                            n_queries += len(chunk)
                            if bar.enabled:
                                bar.update(n_queries)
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

        query_genomes = self.run_files(raw_inputs, target="genomes")
        hits = searcher(query_genomes, db_obj, on_progress=on_progress)
        pl_idx = hits.plasmid_query_indices
        if dump_queries is not None:
            to_dump = query_genomes if dump_all_queries else query_genomes[pl_idx]
            if len(to_dump) > 0 and _Annotations.num_annotated(db_obj.annotations) > 0:
                to_dump = _Annotations.lift_to_genomes(
                    to_dump,
                    db_obj.proteins,
                    db_obj.annotations,
                    build_homology=Compactor.build_homology_matrix,
                    min_aa_identity=float(searcher.min_aa_identity),
                    min_aa_coverage=float(searcher.min_aa_coverage),
                )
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
            updated_pan = compactor(matched, db_obj, on_progress=on_progress)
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
    ) -> tuple[list[bytes], dict[bytes, bool]]:
        topos: tuple[bool, ...] = (
            (True,) if topology == "circular" else ((False,) if topology == "linear" else (True, False))
        )
        ordered: list[bytes] = []
        seen: set[bytes] = set()
        circ_map: dict[bytes, bool] = {}

        def _record(raw_accs: Types.BytesArray, is_circ: bool) -> None:
            for raw_b in raw_accs.tolist():
                acc_b = bytes(raw_b).strip()
                if not acc_b:
                    continue
                if acc_b not in seen:
                    seen.add(acc_b)
                    ordered.append(acc_b)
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
            sp_hits = 0
            if sp_str.isdigit():
                tid = int(sp_str)
                for is_circ in topos:
                    accs = client.filter_accessions(circular=is_circ, taxids=tid, taxon_rank=TaxonomicRank.SPECIES)
                    sp_hits += len(accs)
                    _record(accs, is_circ)
            else:
                for is_circ in topos:
                    accs = client.filter_accessions(
                        circular=is_circ, taxon_names=sp_str, taxon_rank=TaxonomicRank.SPECIES
                    )
                    sp_hits += len(accs)
                    _record(accs, is_circ)
                if sp_hits == 0 and " " in sp_str:
                    alt = sp_str.replace(" ", "_")
                    for is_circ in topos:
                        _record(
                            client.filter_accessions(
                                circular=is_circ, taxon_names=alt, taxon_rank=TaxonomicRank.SPECIES
                            ),
                            is_circ,
                        )
        return ordered, circ_map

    @classmethod
    def _try_plsdb_fetch_seqs(
        cls, client: PlsdbClient, accessions: Types.BytesArray, *, min_split: int = 100
    ) -> tuple[Seqs[Any] | None, bool]:
        if len(accessions) == 0:
            return Seqs.empty(), False
        for attempt in range(2):
            try:
                return client.fetch_seqs(accessions), False
            except cls._PLSDB_RETRYABLE as exc:
                if isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                    if len(accessions) > min_split:
                        mid = len(accessions) // 2
                        left, l_down = cls._try_plsdb_fetch_seqs(client, accessions[:mid], min_split=min_split)
                        right, r_down = cls._try_plsdb_fetch_seqs(client, accessions[mid:], min_split=min_split)
                        if left is not None and right is not None:
                            parts = [p for p in (left, right) if len(p) > 0]
                            return (Seqs.concat(parts) if parts else Seqs.empty()), False
                        return None, (l_down or r_down)
                    return None, False
                if attempt == 0:
                    if client.polite_delay > 0.0:
                        time.sleep(1.0)
                    continue
                return None, True
        return None, True

    @classmethod
    def _fetch_ncbi_chunk_resilient(
        cls, client: NcbiNuccoreClient, accessions: Types.BytesArray, *, min_split: int = 50
    ) -> Seqs[Any]:
        if len(accessions) == 0:
            return Seqs.empty()
        try:
            return client.fetch_seqs(accessions, batch_size=cls._NCBI_EFETCH_BATCH)
        except cls._PLSDB_RETRYABLE:
            if len(accessions) > min_split:
                mid = len(accessions) // 2
                left = cls._fetch_ncbi_chunk_resilient(client, accessions[:mid], min_split=min_split)
                right = cls._fetch_ncbi_chunk_resilient(client, accessions[mid:], min_split=min_split)
                parts = [p for p in (left, right) if len(p) > 0]
                return Seqs.concat(parts) if parts else Seqs.empty()
            raise

    @staticmethod
    def _tag_topology_headers(seqs: Seqs[Any], circ_map: dict[bytes, bool], default_circ: bool) -> Seqs[Any]:
        if len(seqs) == 0:
            return seqs
        tagged: list[bytes] = []
        for raw_id in seqs.ids.tolist():
            hdr = bytes(raw_id).strip()
            tok = hdr.split(None, 1)[0] if hdr else b""
            is_c = default_circ
            for idx, part in enumerate((tok, *(p for p in tok.split(b"|") if p)) if b"|" in tok else (tok,)):
                p_stem = part.partition(b".")[0]
                if part in circ_map or p_stem in circ_map:
                    is_c = circ_map[part] if part in circ_map else circ_map[p_stem]
                    if idx > 0:
                        hdr = part
                    break
            lower = hdr.lower()
            if b"topology=" in lower or b"circular=" in lower:
                tagged.append(hdr)
            else:
                tagged.append(hdr + (b" [topology=circular]" if is_c else b" [topology=linear]"))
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
        ncbi_client: NcbiNuccoreClient | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Query PLSDB 2025 via [`PlsdbClient`][baclib.client.plsdb.PlsdbClient] and stream filtered plasmid [`Seqs`][baclib.seq.models.Seqs] to `.bacz` or FASTA."""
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
        owned_ncbi = False
        ncbi: NcbiNuccoreClient | None = ncbi_client

        def _get_ncbi() -> NcbiNuccoreClient:
            nonlocal ncbi, owned_ncbi
            if ncbi is None:
                ncbi = NcbiNuccoreClient(
                    timeout=180.0, max_concurrency=3, max_retries=5, retry_statuses=cls._NCBI_RETRY_STATUSES
                )
                if ncbi.api_key:
                    ncbi.max_concurrency = 5
                owned_ncbi = True
            return ncbi

        try:
            if on_progress is not None:
                on_progress("fetch · querying PLSDB accessions...")
            matched_accs, circ_map = cls._query_plsdb_accessions(plsdb, topology=topology, species=species)
            n_matched = len(matched_accs)
            n_excluded = 0
            if exclude is not None and matched_accs:
                ex_set = Archive.read_accession_set(exclude)
                filtered_accs = [ab for ab in matched_accs if ab not in ex_set and ab.partition(b".")[0] not in ex_set]
                n_excluded = n_matched - len(filtered_accs)
                matched_accs = filtered_accs
            if limit is not None:
                matched_accs = matched_accs[: int(limit)]
            StepEvent.emit(
                "filter",
                t0,
                {"n_matched": n_matched, "n_excluded": n_excluded, "n_to_fetch": len(matched_accs)},
            )

            t1 = time.perf_counter()
            n_fetched = n_kept = n_circular = total_bp = 0
            plsdb_fasta_down = used_plsdb = used_ncbi = False
            default_circ = topology != "linear"
            write_fasta = not Archive.is_stdout(output) and Archive.is_fasta_path(Path(output))
            matched_arr: Types.BytesArray = np.array(matched_accs, dtype="S") if matched_accs else Types.EMPTY_BYTES
            chunks = [matched_arr[i : i + chunk_size] for i in range(0, len(matched_arr), chunk_size)]

            with StepEvent.progress("download", total=len(matched_accs), unit="accessions") as bar:

                def _filter_and_tag(seqs: Seqs[Any]) -> Seqs[Any] | None:
                    nonlocal n_fetched, n_kept, n_circular, total_bp
                    n_fetched += len(seqs)
                    if len(seqs) == 0:
                        return None
                    lens = seqs.lengths
                    keep = lens >= int(min_length)
                    if max_length > 0:
                        keep &= lens <= int(max_length)
                    kept = seqs[keep] if not bool(np.all(keep)) else seqs
                    if len(kept) == 0:
                        return None
                    tagged = cls._tag_topology_headers(kept, circ_map, default_circ)
                    n_kept += len(tagged)
                    n_circular += sum(1 for h in tagged.ids.tolist() if b"topology=circular" in bytes(h).lower())
                    total_bp += int(np.sum(tagged.lengths, dtype=np.int64))
                    return tagged

                def _iter_kept() -> Iterator[Seqs[Any]]:
                    nonlocal plsdb_fasta_down, used_plsdb, used_ncbi
                    if chunks and bar.enabled:
                        bar.update(0)
                    for ci, c_accs in enumerate(chunks):
                        if not plsdb_fasta_down:
                            if on_progress is not None:
                                on_progress(f"fetch · chunk {ci + 1}/{len(chunks)} ({len(c_accs):,} accessions)...")
                            seqs_opt, down = cls._try_plsdb_fetch_seqs(plsdb, c_accs)
                            if down:
                                plsdb_fasta_down = True
                            if seqs_opt is not None:
                                used_plsdb = True
                                if bar.enabled:
                                    bar.update(advance=len(c_accs))
                                if (tagged := _filter_and_tag(seqs_opt)) is not None:
                                    yield tagged
                                continue
                        used_ncbi = True
                        nc = _get_ncbi()
                        for off in range(0, len(c_accs), cls._NCBI_PROGRESS_STEP):
                            sub_accs = c_accs[off : off + cls._NCBI_PROGRESS_STEP]
                            if on_progress is not None:
                                on_progress(
                                    f"fetch · NCBI nuccore fallback chunk {ci + 1}/{len(chunks)} ({len(sub_accs):,} accessions)..."
                                )
                            sub_seqs = cls._fetch_ncbi_chunk_resilient(nc, sub_accs)
                            if bar.enabled:
                                bar.update(advance=len(sub_accs))
                            if (tagged := _filter_and_tag(sub_seqs)) is not None:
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

            source = "plsdb+ncbi" if (used_plsdb and used_ncbi) else ("ncbi" if used_ncbi else "plsdb")
            metrics = {
                "n_fetched": n_fetched,
                "n_kept": n_kept,
                "total_bp": total_bp,
                "size_bytes": size_bytes,
                "source": source,
            }
            StepEvent.emit("download", t1, metrics)
            return {
                "n_matched_accessions": n_matched,
                "n_excluded": n_excluded,
                **metrics,
                "n_circular": n_circular,
                "output": str(output),
                "format": "fasta" if write_fasta else "bacz",
                "elapsed_s": round(time.perf_counter() - t0, 6),
            }
        finally:
            if owned:
                plsdb.close()
            if owned_ncbi and ncbi is not None:
                ncbi.close()

    @classmethod
    def assemble_files(
        cls,
        database: PanPriors | PanPlasmids | str | Path,
        inputs: Any = (),
        output: str | Path = "-",
        *,
        assembler: PlasmidAssembler | None = None,
        long_reads: str | Path | None = None,
        sample: bytes | str | None = None,
        interleaved: ReadIngestor.InterleavedMode = "auto",
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Ingest single-sample reads or a [GFA](https://gfa-spec.github.io/GFA-spec/) graph, assemble plasmids guided by `database`, and save [`Assemblies`][baclib.seq.assembly.Assemblies] `.bacz`."""
        items = ReadIngestor.normalize_inputs(inputs, long_reads=long_reads)
        Archive.validate_single_stdin(items, long_reads, database)
        eff_sample = ReadIngestor.infer_sample_name(items, fallback=long_reads) if sample is None else sample
        sample_b = PlasmidAssembler._encode_sample(eff_sample)
        asm_tool = (PlasmidAssembler() if assembler is None else assembler).replace(sample=sample_b)

        if isinstance(database, (PanPriors, PanPlasmids)):
            eff_db: PanPriors | PanPlasmids = database
        else:
            if on_progress is not None:
                on_progress(f"assemble · loading database {database}...")
            loaded = Archive.load(database)
            if not isinstance(loaded, (PanPriors, PanPlasmids)):
                raise TypeError(
                    f"Expected PanPriors or PanPlasmids database at {database}, got {type(loaded).__name__}."
                )
            eff_db = loaded

        w_ing = Archive.stdin_wait_s()
        t_ing = time.perf_counter()
        if on_progress is not None:
            on_progress("assemble · ingesting sample reads/graph...")
        ingestor = ReadIngestor(
            interleaved=interleaved,
            max_short_bp=int(asm_tool.max_short_bp),
            max_long_bp=int(asm_tool.max_long_bp),
        )
        base_graph, reads = ingestor.ingest_sample(items, long_reads=long_reads)
        StepEvent.emit(
            "ingest",
            t_ing,
            {
                "n_reads": len(reads),
                "n_pairs": reads.n_pairs,
                "n_long": int(np.count_nonzero(reads.is_long_mask)) if len(reads) > 0 else 0,
                "has_graph": int(base_graph is not None),
            },
            wait0=w_ing,
        )

        if on_progress is not None:
            on_progress("assemble · assembling and resolving plasmids...")
        asm = asm_tool(base_graph, eff_db, reads=reads) if base_graph is not None else asm_tool(reads, eff_db)

        if on_progress is not None:
            on_progress(f"saving · writing {output}...")
        size_bytes = Archive.save_atomic(asm, output)
        total_bp = int(np.sum(asm.contig_lengths, dtype=np.int64)) if asm.total_nodes > 0 else 0
        return {
            "sample": sample_b.decode("utf-8", errors="replace"),
            "n_plasmids": len(asm),
            "n_unitigs": asm.total_nodes,
            "n_edges": asm.total_edges,
            "n_walks": len(asm.paths),
            "total_bp": total_bp,
            "output": str(output),
            "size_bytes": size_bytes,
        }

    @staticmethod
    def annotate_files(
        input_path: str | Path,
        output: str | Path,
        *,
        annotator: Annotator | None = None,
        in_place: bool = False,
        client: SeqHubClient | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        r"""Load a `PanPlasmids` `.bacz` database, annotate protein clusters via SeqHub, and save atomically."""
        t0 = time.perf_counter()
        if in_place and Archive.is_stdin(input_path):
            raise ValueError("Cannot use --in-place when reading from stdin ('-').")
        if Archive.is_stdin(input_path):
            loaded = Archive.load("-")
            eff_out: str | Path = output
        else:
            in_p = Path(input_path)
            if not in_p.exists():
                raise FileNotFoundError(f"Input archive does not exist: {in_p}")
            if not Archive.is_bacz(in_p):
                raise TypeError(
                    f"plong annotate requires a PanPlasmids .bacz database (run `plong compact` first); "
                    f"got non-BACZ file {in_p}."
                )
            loaded = Archive.load(in_p)
            eff_out = in_p if in_place else output
        if not isinstance(loaded, PanPlasmids):
            raise TypeError(
                f"plong annotate requires a PanPlasmids .bacz database (run `plong compact` first); "
                f"got {type(loaded).__name__}."
            )
        eff_ann = Annotator() if annotator is None else annotator
        annotated, stats = eff_ann.annotate_with_stats(loaded, client=client, on_progress=on_progress)
        if on_progress is not None:
            on_progress(f"saving · writing {eff_out}...")
        size_bytes = Archive.save_atomic(annotated, eff_out)
        return {
            "n_plasmids": len(annotated),
            **stats,
            "output": str(eff_out),
            "size_bytes": size_bytes,
            "elapsed_s": Archive.active_elapsed_s(t0),
        }
