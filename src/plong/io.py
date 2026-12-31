r"""Shared timing events, FASTA/FASTQ and `.bacz` file helpers, read ingestion, and gene-edge utilities.

Provides three utilities shared across plong tools:

- [`StepEvent`][plong.io.StepEvent]: a `ContextVar`-scoped record reporting how long a compute step
  took and its key counts (such as number of plasmids, open reading frames, or matched pairs).
- [`Archive`][plong.io.Archive]: file discovery, [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
  reading, atomic `.bacz` saving, and gene-adjacency edge helpers.
- [`ReadIngestor`][plong.io.ReadIngestor]: single-sample [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format)
  and [GFA](https://gfa-spec.github.io/GFA-spec/) read ingestion with short-read trimming.

Adjacent genes on a contig are linked in baclib by a bidirected `GeneEdge` whose two end bits
$s_3, t_3 \in \{0, 1\}$ record whether the edge connects to the $3'$ end (1) or $5'$ end (0) of
the source and target genes. [`Archive.edge_orientations_u8`][plong.io.Archive.edge_orientations_u8]
maps those two bits to one of three relative transcriptional orientations:

$$\text{orientation}(s_3, t_3) = \bigl(1 - (s_3 \oplus t_3)\bigr)(2 - s_3) \in \{0, 1, 2\}$$

where 0 is codirectional (same strand, $\to\to$ or $\leftarrow\leftarrow$), 1 is convergent
(tail-to-tail, $\to\leftarrow$), and 2 is divergent (head-to-head, $\leftarrow\to$).

Examples:
    Record a step timing event and decode gene-edge orientations:

    ```python
    import numpy as np
    from baclib.seq.genome import GeneEdge, IntergenicOrientation
    from plong.io import Archive, StepEvent

    ev = StepEvent(step="ingest", elapsed_s=0.0125, metrics={"n_plasmids": 4})
    assert ev.to_dict() == {"step": "ingest", "elapsed_s": 0.0125, "metrics": {"n_plasmids": 4}}

    e_co = GeneEdge(0, 1, orientation=IntergenicOrientation.CODIRECTIONAL)
    e_conv = GeneEdge(0, 1, orientation=IntergenicOrientation.CONVERGENT)
    e_div = GeneEdge(0, 1, orientation=IntergenicOrientation.DIVERGENT)
    edge_types = np.array([int(e_co) & 0xFFFFFFFF, int(e_conv) & 0xFFFFFFFF, int(e_div) & 0xFFFFFFFF], dtype=np.uint32)
    assert Archive.edge_orientations_u8(edge_types).tolist() == [0, 1, 2]
    ```
"""

import sys
import time
from collections.abc import Buffer, Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, Never, Self, cast, final

import numpy as np
from baclib.graph.models import Edge, Graphs
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.base import BioFormat, PeekableReader
from baclib.io.codec import BaczCodec
from baclib.io.fasta import FastaReader
from baclib.io.store import BatchStore
from baclib.pipeline import Tool
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import GeneEdge
from baclib.seq.models import Seq, Seqs
from baclib.seq.reads.models import ReadChemistry, ReadInfo, Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.struct import Struct
from baclib.types import Types


@final
@dataclass(frozen=True, slots=True)
class _CountingBinaryWriter:
    r"""Byte-counting pass-through wrapper around a writable binary stream."""

    raw: Any
    _count: list[int] = field(default_factory=lambda: [0])

    def write(self, data: Buffer, /) -> int:
        r"""Write `data` to `self.raw` and record the number of bytes emitted."""
        mv = memoryview(data).cast("B")
        n = len(mv)
        if n > 0:
            self.raw.write(mv)
            self._count[0] += n
        return n

    def flush(self) -> None:
        r"""Flush `self.raw` when it exposes a `.flush()` method."""
        if hasattr(self.raw, "flush"):
            self.raw.flush()

    @property
    def bytes_written(self) -> int:
        r"""Total number of bytes written through this wrapper."""
        return self._count[0]


@final
class _NoopProgress:
    r"""Zero-allocation inactive progress handle returned when no CLI `-V` bar factory is bound."""

    __slots__ = ()
    enabled: ClassVar[bool] = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def update(
        self,
        completed: int | None = None,
        *,
        advance: int = 0,
        total: int | None = None,
        description: str | None = None,
    ) -> None:
        del completed, advance, total, description


class StepEvent(Struct):
    r"""`ContextVar`-scoped timing and count record emitted when one compute step finishes.

    Attributes:
        step: Short name of the completed step (for example `"ingest"`, `"genes"`, `"homology"`,
            `"prefilter"`, `"align"`, or `"communities"`).
        elapsed_s: Wall-clock runtime of the step in seconds.
        metrics: Mapping of summary counts and measurements collected during the step.
    """

    _ACTIVE: ClassVar[ContextVar[Callable[[StepEvent], None] | None]] = ContextVar(
        "plong_active_step_listener", default=None
    )
    _PROGRESS: ClassVar[ContextVar[Callable[[str, int | None, str, bool], AbstractContextManager[Any]] | None]] = (
        ContextVar("plong_active_progress_factory", default=None)
    )
    _NOOP: ClassVar[_NoopProgress] = _NoopProgress()

    step: str
    elapsed_s: float
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        r"""Convert this timing record into a plain JSON-serializable dictionary."""
        return {
            "step": self.step,
            "elapsed_s": round(self.elapsed_s, 6),
            "metrics": dict(self.metrics),
        }

    @classmethod
    @contextmanager
    def listen(
        cls,
        callback: Callable[[StepEvent], None] | None,
        *,
        progress: Callable[[str, int | None, str, bool], AbstractContextManager[Any]] | None = None,
    ) -> Generator[None]:
        r"""Bind `callback` and optional `progress` factory as active listeners within this `with` block."""
        tok_cb = cls._ACTIVE.set(callback)
        tok_pr = cls._PROGRESS.set(progress)
        try:
            yield
        finally:
            cls._PROGRESS.reset(tok_pr)
            cls._ACTIVE.reset(tok_cb)

    @classmethod
    def progress(
        cls,
        step: str,
        *,
        total: int | None = None,
        unit: str = "",
        streaming_stdin: bool = False,
    ) -> AbstractContextManager[Any]:
        r"""Open a transient progress scope when an interactive `-V` listener is bound."""
        factory = cls._PROGRESS.get()
        return cls._NOOP if factory is None else factory(step, total, unit, streaming_stdin)

    @classmethod
    def emit(
        cls,
        step: str,
        t0: float,
        metrics: Mapping[str, Any],
        *,
        wait0: float | None = None,
    ) -> None:
        r"""Emit a [`StepEvent`][plong.io.StepEvent] timed from `t0` to the active listener, if any.

        Args:
            step: Short name identifying the completed step.
            t0: Start timestamp returned by `time.perf_counter()`.
            metrics: Summary counts recorded for this step.
            wait0: Optional `Archive.stdin_wait_s()` baseline at `t0` to exclude upstream pipe wait.
        """
        callback = cls._ACTIVE.get()
        if callback is not None:
            elapsed = time.perf_counter() - t0 if wait0 is None else Archive.active_elapsed_s(t0, wait0=wait0)
            callback(cls(step=step, elapsed_s=elapsed, metrics=dict(metrics)))


@final
class _TimedStdinReader(BufferedIOBase):
    r"""Non-closing `stdin` wrapper recording upstream pipe read-wait seconds in `Archive._STDIN_WAIT_S`."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        t0 = time.perf_counter()
        chunk = self._raw.read(-1 if size is None else size)
        Archive._STDIN_WAIT_S.set(Archive._STDIN_WAIT_S.get() + (time.perf_counter() - t0))
        return chunk if isinstance(chunk, bytes) else bytes(chunk)

    def read1(self, size: int = -1) -> bytes:
        return self.read(65_536 if size < 0 else size)


@final
class Archive:
    r"""Static helpers for FASTA reading, atomic `.bacz` I/O, and intra-contig gene edges.

    Attributes:
        FASTA_SUFFIXES: Lowercase filename suffixes recognized as FASTA files when scanning directories.
        COMPRESSION_SUFFIXES: Lowercase compression suffixes stripped when checking FASTA names or stems.
    """

    STDIN_SENTINELS: ClassVar[frozenset[str]] = BioIO.STDIN_SENTINELS
    STDOUT_SENTINELS: ClassVar[frozenset[str]] = BioIO.STDOUT_SENTINELS
    FASTA_SUFFIXES: ClassVar[frozenset[str]] = frozenset({".fna", ".fa", ".fasta", ".fas"})
    COMPRESSION_SUFFIXES: ClassVar[frozenset[str]] = frozenset({".gz", ".bz2", ".xz", ".zst", ".zstd"})
    _STDIN_WAIT_S: ClassVar[ContextVar[float]] = ContextVar("plong_stdin_wait_s", default=0.0)

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Reject instantiation of this static helper class.

        Raises:
            TypeError: Always raised; call class or static methods directly on `Archive`.
        """
        raise TypeError("Archive is a static namespace and cannot be instantiated.")

    @classmethod
    def is_stdin(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches `STDIN_SENTINELS`."""
        return BioIO.is_stdin(value)

    @classmethod
    def is_stdout(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches `STDOUT_SENTINELS`."""
        return BioIO.is_stdout(value)

    @classmethod
    def _count_stream_refs(cls, value: Any, sentinels: frozenset[str]) -> int:
        if (
            value is None
            or isinstance(value, (bytes, bytearray, memoryview))
            or hasattr(value, "read")
            or hasattr(value, "write")
        ):
            return 0
        if isinstance(value, (str, Path)):
            return 1 if str(value) in sentinels else 0
        if isinstance(value, Iterable):
            return sum(cls._count_stream_refs(item, sentinels) for item in value)
        return 0

    @classmethod
    def has_stdin(cls, *sources: Any) -> bool:
        r"""Return `True` if any argument (or nested iterable element) references standard input."""
        return cls._count_stream_refs(sources, cls.STDIN_SENTINELS) > 0

    @classmethod
    def has_stdout(cls, *targets: Any) -> bool:
        r"""Return `True` if any argument (or nested iterable element) references standard output."""
        return cls._count_stream_refs(targets, cls.STDOUT_SENTINELS) > 0

    @classmethod
    def validate_single_stdin(cls, *sources: Any) -> None:
        r"""Ensure at most one input argument references standard input in a single invocation.

        Raises:
            ValueError: If more than one input references stdin.
        """
        if cls._count_stream_refs(sources, cls.STDIN_SENTINELS) > 1:
            raise ValueError("Standard input ('-') can only be read once per command.")

    @classmethod
    def reset_stdin_wait(cls) -> None:
        r"""Reset accumulated `stdin` upstream pipe wait time for the current command."""
        cls._STDIN_WAIT_S.set(0.0)

    @classmethod
    def stdin_wait_s(cls) -> float:
        r"""Return cumulative upstream `stdin` read-wait seconds recorded in the current context."""
        return cls._STDIN_WAIT_S.get()

    @classmethod
    def active_elapsed_s(cls, t0: float, *, wait0: float = 0.0) -> float:
        r"""Return elapsed seconds since `t0` excluding time blocked reading upstream `stdin`."""
        waited = max(0.0, cls._STDIN_WAIT_S.get() - wait0)
        return round(max(0.0, time.perf_counter() - t0 - waited), 6)

    @classmethod
    def open_stdin(cls) -> PeekableReader:
        r"""Open `sys.stdin.buffer` as a non-closing magic-decompressed `PeekableReader` tracking wait time."""
        raw_in: Any = getattr(sys.stdin, "buffer", sys.stdin)
        return BioIO.open_stream(PeekableReader(_TimedStdinReader(raw_in), close_raw=False))

    @classmethod
    def open_stream(cls, source: Any) -> PeekableReader:
        r"""Open `source` as a magic-decompressed `PeekableReader`, timing `stdin` and preserving caller streams."""
        if cls.is_stdin(source):
            return cls.open_stdin()
        if not isinstance(source, (str, Path, bytes, bytearray, memoryview, PeekableReader)):
            return BioIO.open_stream(PeekableReader(source, close_raw=False))
        return BioIO.open_stream(source)

    @classmethod
    def open_bacz_reader(
        cls, source: str | Path | Buffer | IO[bytes] | BufferedIOBase | RawIOBase | PeekableReader
    ) -> BaczReader:
        r"""Open a forward-streaming `.bacz` v2 [`BaczReader`][baclib.io.bacz.BaczReader] from path, stdin, stream, or buffer."""
        if isinstance(source, PeekableReader):
            if not BaczReader.sniff(source.peek(8)):
                source.close()
                raise ValueError("Expected a binary .bacz archive stream, got non-BACZ content.")
            return BaczReader(source)
        if cls.is_stdin(source):
            return cls.open_bacz_reader(cls.open_stdin())
        if isinstance(source, (bytes, bytearray, memoryview)):
            rdr = BaczReader.from_bytes(source)
            head = rdr._handle.peek(8) if isinstance(rdr._handle, PeekableReader) else bytes(memoryview(source)[:8])
            if not BaczReader.sniff(head):
                rdr.close()
                raise ValueError("Expected a binary .bacz archive, got non-BACZ content.")
            return rdr
        if isinstance(source, (str, Path)):
            in_path = Path(source)
            if not in_path.is_file():
                raise FileNotFoundError(f"Database archive does not exist: {in_path}")
            return BaczReader.from_file(in_path)
        stream = cls.open_stream(source)
        if not BaczReader.sniff(stream.peek(8)):
            stream.close()
            raise ValueError("Expected a binary .bacz archive stream, got non-BACZ content.")
        return BaczReader(stream)

    @classmethod
    def is_fasta_path(cls, path: Path) -> bool:
        r"""Check whether `path` ends with a FASTA suffix (optionally followed by a compression suffix).

        Args:
            path: Candidate file path to inspect.

        Returns:
            `True` if the filename carries a recognized FASTA suffix (such as `.fna` or `.fasta.gz`).
        """
        suffixes = [s.lower() for s in path.suffixes]
        if not suffixes:
            return False
        if suffixes[-1] in cls.COMPRESSION_SUFFIXES:
            return len(suffixes) >= 2 and suffixes[-2] in cls.FASTA_SUFFIXES
        return suffixes[-1] in cls.FASTA_SUFFIXES

    @classmethod
    def is_gfa_path(cls, path: Path) -> bool:
        r"""Check whether `path` ends with a `.gfa` suffix (optionally followed by a compression suffix)."""
        suffixes = [s.lower() for s in path.suffixes]
        if not suffixes:
            return False
        if suffixes[-1] in cls.COMPRESSION_SUFFIXES:
            return len(suffixes) >= 2 and suffixes[-2] == ".gfa"
        return suffixes[-1] == ".gfa"

    @classmethod
    def read_accession_set(cls, path: str | Path) -> set[bytes]:
        r"""Read all record identifiers (and version-stripped stems) from an existing `.bacz` archive in $O(1)$ RAM.

        Projects only the primary key column (`names`, `ids`, or `seqs.ids`) via
        [`BatchStore`][baclib.io.store.BatchStore] without inflating sequences, genes, or homology matrices.

        Args:
            path: Path to an existing `.bacz` archive.

        Returns:
            Set of UTF-8 byte tokens containing both full accession IDs and unversioned stems.
        """
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Exclude archive does not exist: {in_path}")
        with BatchStore.open(in_path) as store:
            if len(store) == 0:
                return set()
            b_cls = store.batch_type
            rec_fields: tuple[str, ...] = getattr(b_cls, "_record_fields", ())
            if "names" in b_cls._field_dtypes or "names" in rec_fields:
                raw_col = store.read_column("names")
            elif "ids" in b_cls._field_dtypes:
                raw_col = store.read_column("ids")
            elif "seqs" in b_cls._nested_fields:
                raw_col = store.read_column("seqs.ids")
            else:
                raise TypeError(f"Archive {in_path} ({b_cls.__name__}) has no accession column (`names` or `ids`).")
        seen: set[bytes] = set()
        for raw_b in raw_col.tolist():
            parts = bytes(raw_b).strip().split(None, 1)
            if not parts:
                continue
            tok = parts[0]
            seen.add(tok)
            stem = tok.partition(b".")[0]
            if stem:
                seen.add(stem)
        return seen

    @classmethod
    def strip_stem(cls, path: Path) -> bytes:
        r"""Return the filename stem without trailing compression or FASTA suffixes as UTF-8 bytes.

        Args:
            path: Input FASTA file path (for example `Path("AB307-0294.fna.gz")`).

        Returns:
            UTF-8 encoded stem bytes (for example `b"AB307-0294"`).
        """
        name = path.name
        lower = name.lower()
        for comp in cls.COMPRESSION_SUFFIXES:
            if lower.endswith(comp) and len(name) > len(comp):
                name = name[: -len(comp)]
                lower = name.lower()
                break
        for fa in cls.FASTA_SUFFIXES:
            if lower.endswith(fa) and len(name) > len(fa):
                name = name[: -len(fa)]
                break
        return name.encode("utf-8")

    @classmethod
    def resolve_paths(cls, inputs: str | Path | Sequence[str | Path]) -> list[Path]:
        r"""Expand file paths, `-` (stdin), and directories into an ordered list of input paths.

        Directories are scanned non-recursively in sorted filename order for files matching
        [`is_fasta_path`][plong.io.Archive.is_fasta_path].

        Args:
            inputs: Single path, `-` for stdin, or sequence of file and directory paths.

        Returns:
            Flat ordered list of resolved `Path` objects.

        Raises:
            ValueError: If `inputs` is empty or a directory contains no FASTA files.
            FileNotFoundError: If any filesystem path does not exist on disk.
        """
        raw_items: Sequence[str | Path] = [inputs] if isinstance(inputs, (str, Path)) else inputs
        if not raw_items:
            raise ValueError("No input FASTA paths provided.")
        resolved: list[Path] = []
        for item in raw_items:
            if cls.is_stdin(item):
                resolved.append(Path("-"))
                continue
            p = Path(item)
            if not p.exists():
                raise FileNotFoundError(f"Input path does not exist: {p}")
            if p.is_dir():
                matches = sorted(child for child in p.iterdir() if child.is_file() and cls.is_fasta_path(child))
                if not matches:
                    raise ValueError(f"Directory contains no FASTA files: {p}")
                resolved.extend(matches)
            else:
                resolved.append(p)
        return resolved

    @classmethod
    def read_fasta_stream(cls, stream: PeekableReader, label: str = "stdin") -> Seqs[Seq[Any]]:
        r"""Read a nucleotide FASTA [`Seqs`][baclib.seq.models.Seqs] batch from an already-opened decompressed `PeekableReader`.

        Args:
            stream: Decompressed `PeekableReader` positioned at byte 0 of FASTA content.
            label: Source label reported in validation error messages.

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch of nucleotide records.

        Raises:
            ValueError: If the non-empty stream does not begin with valid FASTA content.
        """
        peek = stream.peek(2048).lstrip(b" \t\r\n")
        if peek and not FastaReader.sniff(peek):
            raise ValueError(f"Expected nucleotide FASTA input, got non-FASTA content in {label}.")
        return FastaReader(stream, truncate_id=False, uppercase=True).load()

    @classmethod
    def read_fasta_path(cls, path: Path) -> Seqs[Seq[Any]]:
        r"""Read one plain or compressed FASTA file (or `-` for stdin) into a [`Seqs`][baclib.seq.models.Seqs] batch.

        Full FASTA header lines are preserved (`truncate_id=False`) so downstream topology detection
        can inspect tags such as `circular=true` or `[topology=circular]`, and bases are uppercased.

        Args:
            path: Path to a FASTA file (compression detected automatically) or `Path("-")`.

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch of nucleotide records.

        Raises:
            ValueError: If the non-empty stream does not begin with valid FASTA content.
        """
        with cls.open_stream(path) as stream:
            return cls.read_fasta_stream(stream, label="stdin" if cls.is_stdin(path) else str(path))

    @classmethod
    def read_fasta(cls, inputs: str | Path | Sequence[str | Path]) -> Seqs[Any]:
        r"""Read one or more FASTA files, directories, or stdin (`-`) into a single [`Seqs`][baclib.seq.models.Seqs] batch.

        Args:
            inputs: Single FASTA path, directory, `-` (stdin), or sequence of paths.

        Returns:
            Concatenated [`Seqs`][baclib.seq.models.Seqs] batch (or `Seqs.empty()` when all inputs are empty).

        Raises:
            ValueError: If `inputs` is empty, a directory has no FASTA files, or content is not FASTA.
            FileNotFoundError: If an input path does not exist.
        """
        paths = cls.resolve_paths(inputs)
        batches = [b for p in paths if len(b := cls.read_fasta_path(p)) > 0]
        if not batches:
            return Seqs.empty()
        return batches[0] if len(batches) == 1 else Seqs.concat(batches)

    @classmethod
    def read_fasta_grouped(
        cls,
        inputs: str | Path | Sequence[str | Path],
    ) -> tuple[Seqs[Any], Types.UInt32Array, Types.BytesArray]:
        r"""Read FASTA files while keeping track of which contigs belong to each file.

        Used by `--per-file` mode so every contig inside a draft plasmid file is grouped into one
        multi-contig plasmid record named after the file stem.

        Args:
            inputs: Single FASTA path, directory, `-` (stdin), or sequence of paths.

        Returns:
            Tuple `(seqs, file_offsets, file_stems)` giving contig index boundaries and stem bytes
            (`b"stdin"` for `-`) for each resolved file.

        Raises:
            ValueError: If `inputs` is empty, a directory has no FASTA files, or content is not FASTA.
            FileNotFoundError: If an input path does not exist.
        """
        paths = cls.resolve_paths(inputs)
        batches: list[Seqs[Any]] = []
        stems: list[bytes] = []
        counts: list[int] = []
        for path in paths:
            batch = cls.read_fasta_path(path)
            stems.append(b"stdin" if cls.is_stdin(path) else cls.strip_stem(path))
            counts.append(len(batch))
            if len(batch) > 0:
                batches.append(batch)
        all_seqs: Seqs[Any] = (
            Seqs.empty() if not batches else (batches[0] if len(batches) == 1 else Seqs.concat(batches))
        )
        f_offs = np.zeros(len(paths) + 1, dtype=np.uint32)
        np.cumsum(np.asarray(counts, dtype=np.uint32), out=f_offs[1:])
        max_w = max((len(s) for s in stems), default=1)
        stems_arr = np.array(stems, dtype=f"|S{max(max_w, 1)}")
        return all_seqs, f_offs, stems_arr

    @classmethod
    def iter_fasta_chunks(
        cls,
        inputs: str | Path | Sequence[str | Path],
        *,
        batch_size: int = 4096,
        stdin_stream: PeekableReader | None = None,
    ) -> Iterator[Seqs[Any]]:
        r"""Yield fixed-size [`Seqs`][baclib.seq.models.Seqs] chunks from one or more FASTA inputs in bounded memory.

        Args:
            inputs: Single FASTA path, directory, `-` (stdin), or sequence of paths.
            batch_size: Maximum number of FASTA records per yielded chunk.
            stdin_stream: Optional pre-sniffed `PeekableReader` for stdin so lookahead bytes are
                never lost or re-read.

        Yields:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] chunks with full headers preserved.

        Raises:
            ValueError: If `batch_size < 1`, `inputs` is empty, or a stream is not valid FASTA.
            FileNotFoundError: If an input path does not exist.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        for path in cls.resolve_paths(inputs):
            target_stream = stdin_stream if (cls.is_stdin(path) and stdin_stream is not None) else cls.open_stream(path)
            label = "stdin" if cls.is_stdin(path) else str(path)
            with target_stream as stream:
                peek = stream.peek(2048).lstrip(b" \t\r\n")
                if peek and not FastaReader.sniff(peek):
                    raise ValueError(f"Expected nucleotide FASTA input, got non-FASTA content in {label}.")
                yield from FastaReader(stream, truncate_id=False, uppercase=True).iter_batches(batch_size=batch_size)

    @classmethod
    def is_bacz(cls, path: Path) -> bool:
        r"""Check whether `path` is a `.bacz` archive by suffix or leading `BACZ` magic bytes.

        Args:
            path: File path to inspect.

        Returns:
            `True` if `path` exists as a regular file and ends with `.bacz` or starts with the
            8-byte `BACZ` archive header after transparent decompression.
        """
        if cls.is_stdin(path) or not path.is_file():
            return False
        if path.suffix.lower() == ".bacz":
            return True
        with BioIO.open_stream(path) as stream:
            return BaczReader.sniff(stream.peek(8))

    @classmethod
    def load(cls, path: str | Path | Buffer | IO[bytes] | BufferedIOBase | RawIOBase | PeekableReader) -> Any:
        r"""Load any baclib or plong `.bacz` archive from disk, stdin, stream, or buffer.

        Streams `.bacz` v2 Row Groups from stdin, open binary streams, or `PeekableReader` via
        [`BaczReader`][baclib.io.bacz.BaczReader], uses [`BatchStore`][baclib.io.store.BatchStore]
        for disk and buffer archives, and falls back to `Struct` decoding when the archive stores a
        single non-batch `Struct`.

        Args:
            path: Filesystem path, `-` (stdin), open binary stream, decompressed `PeekableReader`,
                or byte buffer.

        Returns:
            Deserialized batch or `Struct`.

        Raises:
            FileNotFoundError: If a path does not exist on disk.
            ValueError: If stdin or stream does not contain a valid `.bacz` archive.
        """
        if isinstance(path, PeekableReader):
            with path:
                head = path.peek(9)
                if not BaczReader.sniff(head):
                    raise ValueError("Expected a binary .bacz archive stream, got non-BACZ content.")
                if len(head) >= 9 and head[8] == BaczCodec.TAG_STRUCT_BODY:
                    return BaczCodec.decode_bytes(path.read(), Struct, compressed=False)
                with BaczReader(path) as rdr:
                    return rdr.load()
        if cls.is_stdin(path):
            return cls.load(cls.open_stdin())
        if isinstance(path, (bytes, bytearray, memoryview)):
            try:
                with BatchStore.from_bytes(path) as store:
                    return store.to_batch()
            except TypeError:
                return BaczCodec.decode_bytes(path, Struct)
        if not isinstance(path, (str, Path)):
            return cls.load(cls.open_stream(path))
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Database archive does not exist: {in_path}")
        try:
            with BatchStore.open(in_path) as store:
                return store.to_batch()
        except TypeError:
            return Struct.load(in_path)

    @classmethod
    def save_atomic(
        cls,
        batch: Any,
        path: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
    ) -> int:
        r"""Write `batch` atomically to a `.bacz` file or directly to stdout / a binary stream.

        For filesystem paths, delegates to `batch.save(out)` (baclib's crash-safe sibling `.tmp` +
        `os.replace` writer). For `-` (stdout) or open writable binary streams, writes compressed
        `.bacz` v2 bytes and flushes without closing `sys.stdout.buffer`.

        Args:
            batch: Any baclib or plong container implementing `.save(path)` and `.to_bytes()`.
            path: Destination `.bacz` file path, `-` for stdout, or writable binary stream.

        Returns:
            Exact number of compressed `.bacz` bytes written.
        """
        if cls.is_stdout(path) or hasattr(path, "write"):
            stream: Any = getattr(sys.stdout, "buffer", sys.stdout) if cls.is_stdout(path) else path
            payload = batch.to_bytes(compress=True, frame_size=BaczWriter.PIPE_FRAME_SIZE)
            stream.write(payload)
            if hasattr(stream, "flush"):
                stream.flush()
            return len(payload)
        out = Path(cast(str | Path, path))
        batch.save(out)
        return out.stat().st_size

    @classmethod
    def stream_to_atomic(
        cls,
        tool: Tool[Any, Any],
        source: Any,
        path: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        batch_size: int = 4096,
        on_chunk: Callable[[Any], None] | None = None,
    ) -> int:
        r"""Stream `source` through `tool.stream(...)` into an atomic `.bacz` v2 file or stdout pipe.

        Args:
            tool: Streamable [`Tool`][baclib.pipeline.Tool] or `ChainPipeline`.
            source: Iterable of input batches consumed by `tool.stream`.
            path: Destination `.bacz` file path, `-` for stdout, or writable binary stream.
            batch_size: Row-group batch size forwarded to [`BaczWriter`][baclib.io.bacz.BaczWriter] and `tool.stream`.
            on_chunk: Optional callback invoked with each output `Batch` chunk as it is written.

        Returns:
            Exact number of compressed `.bacz` bytes written.

        Raises:
            TypeError: If `tool` is not streamable.
        """
        if not tool.is_streamable:
            raise TypeError(
                f"{type(tool).__name__} is not streamable across independent chunks; call it on a full Batch."
            )
        out_cls = cast(type[Any], tool.output_type)
        if cls.is_stdout(path) or hasattr(path, "write"):
            raw_stream: Any = getattr(sys.stdout, "buffer", sys.stdout) if cls.is_stdout(path) else path
            counter = _CountingBinaryWriter(raw_stream)
            with BaczWriter(cast(IO[bytes], counter), out_cls, row_group_size=batch_size) as writer:
                for out_chunk in tool.stream(source, batch_size=batch_size):
                    writer.write(out_chunk)
                    if on_chunk is not None:
                        on_chunk(out_chunk)
            counter.flush()
            return counter.bytes_written
        out = Path(cast(str | Path, path))
        with BaczWriter(out, out_cls, row_group_size=batch_size) as writer:
            for out_chunk in tool.stream(source, batch_size=batch_size):
                writer.write(out_chunk)
                if on_chunk is not None:
                    on_chunk(out_chunk)
        return writer.bytes_written

    @staticmethod
    def intra_contig_edges(
        graphs: Graphs[Any],
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt32Array]:
        r"""Extract active intra-contig gene-adjacency edges with local 0-based vertex indices.

        Filters out cross-contig links and keeps each undirected edge once (`u_loc <= v_loc`),
        shifting vertex indices by `graphs.node_offsets[0]` so sliced batches stay self-consistent.

        Args:
            graphs: [`Graphs`][baclib.graph.models.Graphs] batch (such as `Genomes` or `PanPlasmids`).

        Returns:
            Tuple `(u_loc, v_loc, edge_types)` of equal-length arrays.
        """
        if graphs.total_nodes == 0 or graphs.total_nnz == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_U32
        n_s, n_e = int(graphs.node_offsets[0]), int(graphs.node_offsets[-1])
        total_v = n_e - n_s
        e_s, e_e = int(graphs.edge_indptr[n_s]), int(graphs.edge_indptr[n_e])
        if e_e <= e_s:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_U32
        u_loc = np.repeat(np.arange(total_v, dtype=np.int32), np.diff(graphs.edge_indptr[n_s : n_e + 1]))
        v_loc = graphs.edge_targets[e_s:e_e].astype(np.int32) - n_s
        et = graphs.edge_types[e_s:e_e]
        keep = (
            (v_loc >= 0)
            & (v_loc < total_v)
            & (GeneEdge.IS_CROSS_CONTIG.extract_array(et) == np.uint32(0))
            & ((Edge.DIRECTED.extract_array(et) != np.uint32(0)) | (u_loc <= v_loc))
        )
        return u_loc[keep], v_loc[keep], et[keep]

    @staticmethod
    def edge_orientations_u8(et: Types.UInt32Array) -> Types.UInt8Array:
        r"""Convert packed `GeneEdge` endpoint pole bits into compact orientation codes.

        Computes $(1 - (s_3 \oplus t_3))(2 - s_3)$ over `SRC_3P` ($s_3$) and `TGT_3P` ($t_3$) so
        0 = codirectional, 1 = convergent, and 2 = divergent.

        Args:
            et: Packed lower 32-bit `GeneEdge` payloads.

        Returns:
            Orientation codes in {0, 1, 2} aligned with `et`.
        """
        if len(et) == 0:
            return Types.EMPTY_U8
        s3 = GeneEdge.SRC_3P.extract_array(et)
        t3 = GeneEdge.TGT_3P.extract_array(et)
        return ((np.uint32(1) - (s3 ^ t3)) * (np.uint32(2) - s3)).astype(np.uint8)


class ReadIngestor(Struct):
    r"""Single-sample read and assembly-graph ingestion for plasmid assembly.

    Supports single-end and auto-interleaved paired-end [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format),
    dual-file paired R1/R2 FASTQ, standalone or hybrid `--long` reads, pre-built
    [GFA](https://gfa-spec.github.io/GFA-spec/) and [`Assemblies`][baclib.seq.assembly.Assemblies]
    `.bacz` graphs, and single-peek non-seekable stdin streams. Stamps `ReadInfo.IS_LONG` across
    forced `--long` inputs and unpaired chunks containing reads $\ge 1{,}000\text{ bp}$, and
    applies short-read `ReadTrimmer` strictly to non-long reads.
    """

    type InterleavedMode = bool | Literal["auto"]

    READ_SUFFIXES: ClassVar[tuple[str, ...]] = (".fastq", ".fq", ".fasta", ".fna", ".fa", ".fas", ".gfa", ".bacz")
    MATE_TAGS: ClassVar[tuple[str, ...]] = ("_R1_001", "_R1", "_1", ".R1", ".1")
    AUTO_LONG_MIN_BP: ClassVar[int] = 1_000

    trimmer: ReadTrimmer | None = ReadTrimmer(min_length=31)
    batch_size: int = 65_536
    interleaved: ReadIngestor.InterleavedMode = "auto"
    max_short_bp: int = 0
    max_long_bp: int = 0

    @classmethod
    def normalize_inputs(cls, inputs: Any, *, long_reads: Any = None) -> list[Any]:
        r"""Validate and normalize positional `inputs` (0 when `--long` alone, 1 single/graph, or 2 paired)."""
        Archive.validate_single_stdin(inputs, long_reads)
        if isinstance(inputs, (str, Path, bytes, bytearray, memoryview)) or not isinstance(inputs, Sequence):
            return [inputs]
        items = list(inputs)
        if not items:
            return [] if long_reads is not None else [Path("-")]
        if len(items) > 2:
            raise ValueError(
                f"Expected 1 read/graph input or 2 paired FASTQ files (`R1 R2`), got {len(items)}. "
                "Use `--long` to combine long reads or a `.gfa` graph with paired short reads."
            )
        return items

    @classmethod
    def infer_sample_name(cls, source: Any, *, fallback: Any = None) -> bytes:
        r"""Derive a clean UTF-8 sample identifier from `source` (or `fallback` when empty)."""
        eff: Any = source
        if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
            eff = source[0] if len(source) > 0 else fallback
        elif source is None:
            eff = fallback
        if not isinstance(eff, (str, Path)) or Archive.is_stdin(eff):
            return b"stdin"
        stem, _ = BioIO.strip_compression(Path(eff).name)
        lower = stem.lower()
        for ext in cls.READ_SUFFIXES:
            if lower.endswith(ext):
                stem = stem[: -len(ext)]
                break
        for mate_tag in cls.MATE_TAGS:
            if stem.endswith(mate_tag) and len(stem) > len(mate_tag):
                stem = stem[: -len(mate_tag)]
                break
        return (stem or "sample").encode("utf-8")

    @classmethod
    def stamp_long_reads(cls, reads: Reads, *, force: bool = False) -> Reads:
        r"""Stamp `ReadInfo.IS_LONG` and infer `UNKNOWN` `ReadInfo.CHEMISTRY` across `reads`."""
        if len(reads) == 0:
            return reads
        infos = reads.infos
        should_long = force or (
            not bool(reads.is_long_mask.any())
            and reads.n_pairs == 0
            and bool(np.any(reads.lengths >= cls.AUTO_LONG_MIN_BP))
        )
        changed = False
        if should_long and not bool(reads.is_long_mask.all()):
            infos = infos | np.uint32(ReadInfo.IS_LONG.pack(1))
            changed = True
        unk_mask = ReadInfo.CHEMISTRY.extract_array(infos) == np.uint32(ReadChemistry.UNKNOWN)
        if bool(np.any(unk_mask)):
            is_long_arr = ReadInfo.IS_LONG.extract_array(infos) != np.uint32(0)
            unk_long = unk_mask & is_long_arr
            long_chem = ReadChemistry.ONT
            if bool(np.any(unk_long)):
                sub = reads[unk_long][:2_000]
                if len(sub.quals) > 0 and not bool(np.all(sub.quals == sub.quals[0])):
                    med_err = float(np.median(sub.expected_errors() / np.maximum(sub.lengths.astype(np.float32), 1.0)))
                    long_chem = (
                        ReadChemistry.PACBIO_HIFI
                        if med_err <= 0.002
                        else (ReadChemistry.ONT_DUPLEX if med_err <= 0.006 else ReadChemistry.ONT)
                    )
            clear_c = np.uint32(ReadInfo.CHEMISTRY.mask) ^ np.uint32(0xFFFFFFFF)
            chem_vals = np.where(is_long_arr, np.uint32(int(long_chem)), np.uint32(int(ReadChemistry.ILLUMINA)))
            stamped = (infos & clear_c) | ReadInfo.CHEMISTRY.pack_array(chem_vals)
            infos = (
                stamped if bool(np.all(unk_mask)) else np.where(unk_mask, stamped, infos).astype(np.uint32, copy=False)
            )
            changed = True
        return reads.replace(infos=infos) if changed else reads

    def trim_reads(self, reads: Reads) -> Reads:
        r"""Apply short-read `ReadTrimmer` strictly to non-long reads (`~reads.is_long_mask`)."""
        if self.trimmer is None or len(reads) == 0:
            return reads
        long_mask = reads.is_long_mask
        if bool(long_mask.all()):
            return reads
        if not bool(long_mask.any()):
            return self.trimmer(reads)
        short_clean = self.trimmer(reads[~long_mask])
        long_kept = reads[long_mask]
        return long_kept if len(short_clean) == 0 else Reads.concat([short_clean, long_kept])

    def _prepare_chunk(self, chunk: Reads, *, force_long: bool, trim: bool) -> Reads:
        stamped = self.stamp_long_reads(chunk, force=force_long)
        return self.trim_reads(stamped) if trim else stamped

    @staticmethod
    def _append_capped(chunks: list[Reads], clean: Reads, kept_bp: int, max_bp: int) -> tuple[int, bool]:
        if len(clean) == 0:
            return kept_bp, False
        chunk_bp = int(np.sum(clean.lengths, dtype=np.int64))
        if max_bp <= 0 or kept_bp + chunk_bp <= max_bp:
            chunks.append(clean)
            new_bp = kept_bp + chunk_bp
            return new_bp, (max_bp > 0 and new_bp >= max_bp)
        rem = max(max_bp - kept_bp, 1)
        csum = np.cumsum(clean.lengths, dtype=np.int64)
        cut = min(len(clean), int(np.searchsorted(csum, rem, side="left")) + 1)
        if clean.n_pairs > 0 and cut % 2 == 1 and cut < len(clean):
            cut += 1
        chunks.append(clean[:cut])
        return max_bp, True

    def read_from_stream(
        self,
        stream: PeekableReader,
        *,
        source: Any,
        is_long: bool | None = None,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> Reads:
        r"""Read `Reads` from a decompressed `PeekableReader` with bp capping."""
        chunks: list[Reads] = []
        kept_bp = 0
        peek = stream.peek(8192)
        fallback = (
            BioFormat.from_path(source) if isinstance(source, (str, Path)) and not Archive.is_stdin(source) else None
        )
        fmt = BioIO.sniff_bytes(peek, fallback=fallback)
        force_long = bool(is_long)
        eff_bs = min(self.batch_size, 16_384) if force_long else self.batch_size
        if fmt is BioFormat.FASTQ:
            eff_inter = self.interleaved if interleaved is None else interleaved
            for chunk in BioIO.iter_batches(
                stream, Reads, fmt=BioFormat.FASTQ, batch_size=eff_bs, interleaved=eff_inter, is_long=is_long
            ):
                clean = self._prepare_chunk(chunk, force_long=force_long, trim=trim)
                cap_bp = (
                    self.max_long_bp
                    if (force_long or (len(clean) > 0 and bool(clean.is_long_mask.all())))
                    else self.max_short_bp
                )
                kept_bp, done = self._append_capped(chunks, clean, kept_bp, cap_bp)
                if done:
                    break
        elif fmt is BioFormat.BACZ:
            with BaczReader(stream) as rdr:
                loaded = rdr.load()
                if isinstance(loaded, Reads):
                    batch = loaded
                elif isinstance(loaded, Seqs):
                    batch = Reads.from_seqs(loaded, is_long=is_long)
                else:
                    raise TypeError(f"Expected Reads or Seqs `.bacz` input, got {type(loaded).__name__}.")
                clean = self._prepare_chunk(batch, force_long=force_long, trim=trim)
                if len(clean) > 0:
                    chunks.append(clean)
        else:
            for chunk in BioIO.iter_batches(stream, Reads, fmt=fmt, batch_size=eff_bs, is_long=is_long):
                clean = self._prepare_chunk(chunk, force_long=force_long, trim=trim)
                cap_bp = (
                    self.max_long_bp
                    if (force_long or (len(clean) > 0 and bool(clean.is_long_mask.all())))
                    else self.max_short_bp
                )
                kept_bp, done = self._append_capped(chunks, clean, kept_bp, cap_bp)
                if done:
                    break
        if not chunks:
            return Reads.empty()
        return chunks[0] if len(chunks) == 1 else Reads.concat(chunks)

    def ingest_single_or_graph(
        self,
        source: Any,
        *,
        force_long: bool = False,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> tuple[Assemblies | None, Reads | None]:
        r"""Peek once on `source` (safe for non-seekable stdin): return `(assemblies, None)` or `(None, reads)`."""
        stream = Archive.open_stream(source)
        with stream:
            peek = stream.peek(8192)
            fallback = (
                BioFormat.from_path(source)
                if isinstance(source, (str, Path)) and not Archive.is_stdin(source)
                else None
            )
            if BaczReader.sniff(peek):
                with BaczReader(stream) as rdr:
                    loaded = rdr.load()
                if isinstance(loaded, Assemblies):
                    return loaded, None
                if isinstance(loaded, Reads):
                    return None, self._prepare_chunk(loaded, force_long=force_long, trim=trim)
                if isinstance(loaded, Seqs):
                    batch = Reads.from_seqs(loaded, is_long=True if force_long else None)
                    return None, self._prepare_chunk(batch, force_long=force_long, trim=trim)
                raise TypeError(f"Expected Assemblies, Reads, or Seqs `.bacz` input, got {type(loaded).__name__}.")
            if BioIO.sniff_bytes(peek, fallback=fallback) is BioFormat.GFA:
                return BioIO.read(stream, Assemblies, fmt=BioFormat.GFA), None
            reads = self.read_from_stream(
                stream,
                source=source,
                is_long=True if force_long else None,
                interleaved=interleaved,
                trim=trim,
            )
            return None, reads

    def ingest_sample(
        self,
        items: list[Any],
        *,
        long_reads: Any = None,
    ) -> tuple[Assemblies | None, Reads]:
        r"""Ingest 0/1/2 positional inputs plus optional `--long` into `(optional_base_graph, unified_reads)`."""
        base_graph: Assemblies | None = None
        parts: list[Reads] = []
        if len(items) == 2:
            s1 = Archive.open_stdin() if Archive.is_stdin(items[0]) else items[0]
            s2 = Archive.open_stdin() if Archive.is_stdin(items[1]) else items[1]
            kept_bp = 0
            for chunk in BioIO.iter_batches(s1, Reads, r2=s2, batch_size=self.batch_size):
                clean = self._prepare_chunk(chunk, force_long=False, trim=True)
                kept_bp, done = self._append_capped(parts, clean, kept_bp, self.max_short_bp)
                if done:
                    break
        elif len(items) == 1:
            g_one, r_one = self.ingest_single_or_graph(items[0], force_long=False, trim=True)
            if g_one is not None:
                base_graph = g_one
            elif r_one is not None and len(r_one) > 0:
                parts.append(r_one)

        if long_reads is not None:
            g_long, r_long = self.ingest_single_or_graph(long_reads, force_long=True, interleaved=False, trim=False)
            if g_long is not None:
                if base_graph is not None:
                    raise ValueError("Cannot supply two separate assembly graphs via positional input and `--long`.")
                base_graph = g_long
            elif r_long is not None and len(r_long) > 0:
                parts.append(r_long)

        reads = Reads.empty() if not parts else (parts[0] if len(parts) == 1 else Reads.concat(parts))
        return base_graph, reads
