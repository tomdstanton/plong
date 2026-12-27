r"""Shared timing events, FASTA/FASTQ and `.bacz` file helpers, read ingestion, and gene-edge utilities.

Provides three utilities shared across all stages of plong:

- [`StageEvent`][plong.io.StageEvent]: a small record reporting how long a pipeline step took
  and its key counts (such as number of plasmids, open reading frames, or matched pairs).
- [`Archive`][plong.io.Archive]: file discovery, [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
  reading, atomic `.bacz` saving, and gene-adjacency edge helpers.
- [`ReadIngestor`][plong.io.ReadIngestor]: single-sample [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format)
  and [GFA](https://gfa-spec.github.io/GFA-spec/) read ingestion with optional
  [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving and short-read trimming.

Adjacent genes on a contig are linked in baclib by a bidirected `GeneEdge` whose two end bits
$s_3, t_3 \in \{0, 1\}$ record whether the edge connects to the $3'$ end (1) or $5'$ end (0) of
the source and target genes. [`Archive.edge_orientations_u8`][plong.io.Archive.edge_orientations_u8]
maps those two bits to one of three relative transcriptional orientations:

$$\text{orientation}(s_3, t_3) = \bigl(1 - (s_3 \oplus t_3)\bigr)(2 - s_3) \in \{0, 1, 2\}$$

where 0 is codirectional (same strand, $\to\to$ or $\leftarrow\leftarrow$), 1 is convergent
(tail-to-tail, $\to\leftarrow$), and 2 is divergent (head-to-head, $\leftarrow\to$).

Examples:
    Record a stage timing event and decode gene-edge orientations:

    ```python
    import numpy as np
    from baclib.seq.genome import GeneEdge, IntergenicOrientation
    from plong.io import Archive, StageEvent

    ev = StageEvent(stage="ingest", elapsed_s=0.0125, metrics={"n_plasmids": 4})
    assert ev.to_dict() == {"stage": "ingest", "elapsed_s": 0.0125, "metrics": {"n_plasmids": 4}}

    e_co = GeneEdge(0, 1, orientation=IntergenicOrientation.CODIRECTIONAL)
    e_conv = GeneEdge(0, 1, orientation=IntergenicOrientation.CONVERGENT)
    e_div = GeneEdge(0, 1, orientation=IntergenicOrientation.DIVERGENT)
    edge_types = np.array([int(e_co) & 0xFFFFFFFF, int(e_conv) & 0xFFFFFFFF, int(e_div) & 0xFFFFFFFF], dtype=np.uint32)
    assert Archive.edge_orientations_u8(edge_types).tolist() == [0, 1, 2]
    ```
"""

import sys
import time
from collections.abc import Buffer, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, Never, cast, final

import numpy as np
from baclib.graph.models import Edge, Graphs
from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.base import BioFormat, PeekableReader, _BaseIO
from baclib.io.codec import BaczCodec
from baclib.io.fasta import FastaReader
from baclib.io.store import BatchStore
from baclib.pipeline import Tool
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import GeneEdge
from baclib.seq.hashing import NtHash2
from baclib.seq.models import Seq, Seqs
from baclib.seq.reads import ReadInfo, Reads, ReadTrimmer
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


class StageEvent(Struct):
    r"""Timing and count record emitted when one pipeline step finishes.

    Attributes:
        stage: Short name of the completed step (for example `"ingest"`, `"genes"`, `"homology"`,
            `"prefilter"`, `"align"`, or `"communities"`).
        elapsed_s: Wall-clock runtime of the step in seconds.
        metrics: Mapping of summary counts and measurements collected during the step.
    """

    stage: str
    elapsed_s: float
    metrics: dict[str, int | float | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        r"""Convert this timing record into a plain JSON-serializable dictionary.

        Returns:
            Dictionary with keys `"stage"`, `"elapsed_s"` (rounded to 6 decimal places), and
            `"metrics"`.
        """
        return {
            "stage": self.stage,
            "elapsed_s": round(self.elapsed_s, 6),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def emit(
        cls,
        callback: Callable[[StageEvent], None] | None,
        stage: str,
        t0: float,
        metrics: dict[str, int | float | str],
    ) -> None:
        r"""Create a [`StageEvent`][plong.io.StageEvent] timed from `t0` and pass it to `callback`.

        Args:
            callback: Optional receiver function; does nothing when `None`.
            stage: Short name identifying the completed step.
            t0: Start timestamp returned by `time.perf_counter()`.
            metrics: Summary counts recorded for this step.
        """
        if callback is not None:
            callback(cls(stage=stage, elapsed_s=time.perf_counter() - t0, metrics=metrics))


@final
class Archive:
    r"""Static helpers for FASTA reading, atomic `.bacz` I/O, and intra-contig gene edges.

    Attributes:
        FASTA_SUFFIXES: Lowercase filename suffixes recognized as FASTA files when scanning directories.
        COMPRESSION_SUFFIXES: Lowercase compression suffixes stripped when checking FASTA names or stems.
    """

    STDIN_SENTINELS: ClassVar[frozenset[str]] = frozenset({"-", "stdin", "/dev/stdin"})
    STDOUT_SENTINELS: ClassVar[frozenset[str]] = frozenset({"-", "stdout", "/dev/stdout"})
    FASTA_SUFFIXES: ClassVar[frozenset[str]] = frozenset({".fna", ".fa", ".fasta", ".fas"})
    COMPRESSION_SUFFIXES: ClassVar[frozenset[str]] = frozenset({".gz", ".bz2", ".xz", ".zst", ".zstd"})

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Reject instantiation of this static helper class.

        Raises:
            TypeError: Always raised; call class or static methods directly on `Archive`.
        """
        raise TypeError("Archive is a static namespace and cannot be instantiated.")

    @classmethod
    def is_stdin(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches `STDIN_SENTINELS`."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDIN_SENTINELS

    @classmethod
    def is_stdout(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches `STDOUT_SENTINELS`."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDOUT_SENTINELS

    @classmethod
    def _count_stdin_refs(cls, value: Any) -> int:
        if value is None or isinstance(value, (bytes, bytearray, memoryview)):
            return 0
        if isinstance(value, (str, Path)):
            return 1 if cls.is_stdin(value) else 0
        if isinstance(value, Iterable):
            return sum(cls._count_stdin_refs(item) for item in value)
        return 0

    @classmethod
    def validate_single_stdin(cls, *sources: Any) -> None:
        r"""Ensure at most one input argument references standard input in a single invocation.

        Raises:
            ValueError: If more than one input references stdin.
        """
        if sum(cls._count_stdin_refs(src) for src in sources) > 1:
            raise ValueError("Standard input ('-') can only be read once per command.")

    @classmethod
    def open_stdin(cls) -> PeekableReader:
        r"""Open `sys.stdin.buffer` as a non-closing magic-decompressed `PeekableReader`.

        Peels compressed stream layers transparently without consuming lookahead bytes or closing
        process stdin when the returned reader is closed.

        Returns:
            Decompressed `PeekableReader` positioned at byte 0 of the input stream.
        """
        raw_in: Any = getattr(sys.stdin, "buffer", sys.stdin)
        return BioIO.open_stream(PeekableReader(raw_in, close_raw=False))

    @classmethod
    def open_bacz_reader(cls, source: str | Path | Buffer | PeekableReader) -> BaczReader:
        r"""Open a forward-streaming `.bacz` v2 [`BaczReader`][baclib.io.bacz.BaczReader].

        Supports filesystem paths, `-` (stdin), pre-opened decompressed `PeekableReader` streams,
        and in-memory PEP 688 byte buffers in $O(\text{row\_group\_size})$ RAM.

        Args:
            source: Filesystem path, `-` (stdin), decompressed `PeekableReader`, or byte buffer.

        Returns:
            Open [`BaczReader`][baclib.io.bacz.BaczReader] positioned at the `.bacz` v2 inline header.

        Raises:
            FileNotFoundError: If a path does not exist on disk.
            ValueError: If `source` does not begin with valid `.bacz` v2 header magic.
        """
        if isinstance(source, PeekableReader):
            if not BaczReader.sniff(source.peek(8)):
                source.close()
                raise ValueError("Expected a binary .bacz archive on stdin, got non-BACZ content.")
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
        in_path = Path(cast(str | Path, source))
        if not in_path.is_file():
            raise FileNotFoundError(f"Database archive does not exist: {in_path}")
        return BaczReader.from_file(in_path)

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
        src: str | Path = "-" if cls.is_stdin(path) else path
        with BioIO.open_stream(src) as stream:
            return cls.read_fasta_stream(stream, label=str(path))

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
            if cls.is_stdin(path) and stdin_stream is not None:
                with stdin_stream as stream:
                    peek = stream.peek(2048).lstrip(b" \t\r\n")
                    if peek and not FastaReader.sniff(peek):
                        raise ValueError("Expected nucleotide FASTA input, got non-FASTA content in stdin.")
                    yield from FastaReader(stream, truncate_id=False, uppercase=True).iter_batches(
                        batch_size=batch_size
                    )
                continue
            src: str | Path = "-" if cls.is_stdin(path) else path
            with BioIO.open_stream(src) as stream:
                peek = stream.peek(2048).lstrip(b" \t\r\n")
                if peek and not FastaReader.sniff(peek):
                    raise ValueError(f"Expected nucleotide FASTA input, got non-FASTA content in {path}.")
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
    def load(cls, path: str | Path | Buffer | PeekableReader) -> Any:
        r"""Load any baclib or plong `.bacz` archive from disk, stdin, stream, or buffer.

        Streams `.bacz` v2 Row Groups from stdin or `PeekableReader` via
        [`BaczReader`][baclib.io.bacz.BaczReader], uses [`BatchStore`][baclib.io.store.BatchStore]
        for disk and buffer archives, and falls back to `Struct` decoding when the archive stores a
        single non-batch `Struct`.

        Args:
            path: Filesystem path, `-` (stdin), decompressed `PeekableReader`, or byte buffer.

        Returns:
            Deserialized batch or `Struct`.

        Raises:
            FileNotFoundError: If a path does not exist on disk.
            ValueError: If stdin does not contain a valid `.bacz` archive.
        """
        if isinstance(path, PeekableReader):
            with path:
                head = path.peek(9)
                if not BaczReader.sniff(head):
                    raise ValueError("Expected a binary .bacz archive on stdin, got non-BACZ content.")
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
        in_path = Path(cast(str | Path, path))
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
            payload = batch.to_bytes(compress=True)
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
        out_cls = cast(type[Any], tool.out_type)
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


@final
@dataclass(frozen=True, slots=True)
class ReadIngestor:
    r"""Single-sample read and assembly-graph ingestion for Stage-0 assembly.

    Supports single-end and auto-interleaved paired-end [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format),
    dual-file paired R1/R2 FASTQ, standalone or hybrid `--long` reads, pre-built
    [GFA](https://gfa-spec.github.io/GFA-spec/) and [`Assemblies`][baclib.seq.assembly.Assemblies]
    `.bacz` graphs, and single-peek non-seekable stdin streams. Stamps `ReadInfo.IS_LONG` across
    forced `--long` inputs and unpaired chunks containing reads $\ge 1{,}000\text{ bp}$, and
    applies short-read [`ReadTrimmer`][baclib.seq.reads.ReadTrimmer] strictly to non-long reads.
    """

    type InterleavedMode = bool | Literal["auto"]

    READ_SUFFIXES: ClassVar[tuple[str, ...]] = (".fastq", ".fq", ".fasta", ".fna", ".fa", ".fas", ".gfa", ".bacz")
    MATE_TAGS: ClassVar[tuple[str, ...]] = ("_R1_001", "_R1", "_1", ".R1", ".1")
    AUTO_LONG_MIN_BP: ClassVar[int] = 1_000

    trimmer: ReadTrimmer | None = ReadTrimmer(min_length=31)
    batch_size: int = 65_536
    interleaved: ReadIngestor.InterleavedMode = "auto"
    bloom_fpr: float = 0.0001
    min_bloom_hits: int = 3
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
        stem, _ = _BaseIO.strip_compression(Path(eff).name)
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
        r"""Stamp `ReadInfo.IS_LONG` across forced `--long` runs or unpaired chunks with any read $\ge 1{,}000\text{ bp}$."""
        if len(reads) == 0:
            return reads
        long_bit = np.uint32(ReadInfo.IS_LONG.pack(1))
        if force or (reads.n_pairs == 0 and bool(np.any(reads.lengths >= cls.AUTO_LONG_MIN_BP))):
            return reads if bool(reads.is_long_mask.all()) else reads.replace(infos=reads.infos | long_bit)
        return reads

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

    def sieve_from_stream(
        self,
        stream: PeekableReader,
        *,
        source: Any,
        bloom: BloomFilter | None,
        seed_k: int,
        is_long: bool | None = None,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> Reads:
        r"""Read and optionally [`BloomFilter`][baclib.hashing.BloomFilter]-sieve [`Reads`][baclib.seq.reads.Reads] from a decompressed `PeekableReader`."""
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
            fastq_kw: dict[str, Any] = {"interleaved": eff_inter, "is_long": is_long}
            if bloom is not None:
                fastq_kw.update(
                    bloom=bloom,
                    hasher=NtHash2.DNA,
                    k=seed_k,
                    canonical=True,
                    min_hits=self.min_bloom_hits,
                    pair_mode="any",
                )
            for chunk in BioIO.iter_batches(stream, Reads, fmt=BioFormat.FASTQ, batch_size=eff_bs, **fastq_kw):
                clean = self._prepare_chunk(chunk, force_long=force_long, trim=trim)
                cap_bp = (
                    0
                    if bloom is not None
                    else (
                        self.max_long_bp
                        if (force_long or (len(clean) > 0 and bool(clean.is_long_mask.all())))
                        else self.max_short_bp
                    )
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
                    0
                    if bloom is not None
                    else (
                        self.max_long_bp
                        if (force_long or (len(clean) > 0 and bool(clean.is_long_mask.all())))
                        else self.max_short_bp
                    )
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
        get_bloom_and_k: Callable[[], tuple[BloomFilter | None, int]],
        force_long: bool = False,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> tuple[Assemblies | None, Reads | None]:
        r"""Peek once on `source` (safe for non-seekable stdin): return `(assemblies, None)` or `(None, reads)`."""
        stream = Archive.open_stdin() if Archive.is_stdin(source) else BioIO.open_stream(source)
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
                return BioIO.read_assemblies(stream, fmt=BioFormat.GFA), None
            bloom, seed_k = get_bloom_and_k()
            reads = self.sieve_from_stream(
                stream,
                source=source,
                bloom=bloom,
                seed_k=seed_k,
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
        get_bloom_and_k: Callable[[], tuple[BloomFilter | None, int]],
    ) -> tuple[Assemblies | None, Reads]:
        r"""Ingest 0/1/2 positional inputs plus optional `--long` into `(optional_base_graph, unified_reads)`."""
        base_graph: Assemblies | None = None
        parts: list[Reads] = []
        if len(items) == 2:
            bloom, seed_k = get_bloom_and_k()
            pair_kw: dict[str, Any] = {}
            if bloom is not None:
                pair_kw.update(
                    bloom=bloom,
                    hasher=NtHash2.DNA,
                    k=seed_k,
                    canonical=True,
                    min_hits=self.min_bloom_hits,
                    pair_mode="any",
                )
            kept_bp = 0
            cap_bp = 0 if bloom is not None else self.max_short_bp
            for chunk in BioIO.iter_batches(items[0], Reads, r2=items[1], batch_size=self.batch_size, **pair_kw):
                clean = self._prepare_chunk(chunk, force_long=False, trim=True)
                kept_bp, done = self._append_capped(parts, clean, kept_bp, cap_bp)
                if done:
                    break
        elif len(items) == 1:
            g_one, r_one = self.ingest_single_or_graph(
                items[0],
                get_bloom_and_k=get_bloom_and_k,
                force_long=False,
                trim=True,
            )
            if g_one is not None:
                base_graph = g_one
            elif r_one is not None and len(r_one) > 0:
                parts.append(r_one)

        if long_reads is not None:
            g_long, r_long = self.ingest_single_or_graph(
                long_reads,
                get_bloom_and_k=get_bloom_and_k,
                force_long=True,
                interleaved=False,
                trim=False,
            )
            if g_long is not None:
                if base_graph is not None:
                    raise ValueError("Cannot supply two separate assembly graphs via positional input and `--long`.")
                base_graph = g_long
            elif r_long is not None and len(r_long) > 0:
                parts.append(r_long)

        reads = Reads.empty() if not parts else (parts[0] if len(parts) == 1 else Reads.concat(parts))
        return base_graph, reads
