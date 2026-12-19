r"""Shared timing events, FASTA and `.bacz` file helpers, and gene-edge utilities.

This module provides two utilities shared across all stages of `plong`:

- [`StageEvent`][plong.io.StageEvent]: a small record reporting how long a pipeline step took
  and its key counts (such as number of plasmids, open reading frames, or matched pairs).
- [`Archive`][plong.io.Archive]: file-discovery, FASTA reading, atomic `.bacz` saving, and
  gene-adjacency edge helpers shared by the extraction, compaction, comparison, clustering,
  search, and visualization modules.

Adjacent genes on a contig are linked in `baclib` by a bidirected `GeneEdge` whose two end bits
$s_3, t_3 \in \{0, 1\}$ record whether the edge connects to the $3'$ end (`1`) or $5'$ end (`0`)
of the source and target genes. [`Archive.edge_orientations_u8`][plong.io.Archive.edge_orientations_u8]
maps those two bits to one of three relative transcriptional orientations:

$$\text{orientation}(s_3, t_3) = \bigl(1 - (s_3 \oplus t_3)\bigr)(2 - s_3) \in \{0, 1, 2\}$$

where `0` is codirectional (same strand, $\to\to$ or $\leftarrow\leftarrow$), `1` is convergent
(tail-to-tail, $\to\leftarrow$), and `2` is divergent (head-to-head, $\leftarrow\to$).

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

import os
import sys
import tempfile
import time
from collections.abc import Buffer, Callable, Iterable, Iterator, Sequence
from compression import zstd
from dataclasses import dataclass, field
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Never, cast, final

import numpy as np
from baclib.graph.models import Edge, Graphs
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczCodec
from baclib.io.base import PeekableReader
from baclib.io.fasta import FastaReader
from baclib.io.store import BatchStore, BatchWriter
from baclib.pipeline import Tool
from baclib.seq.genome import GeneEdge
from baclib.seq.models import Seq, Seqs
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
        FASTA_SUFFIXES: Lowercase filename suffixes recognized as FASTA files when scanning
            directories (`.fna`, `.fa`, `.fasta`, `.fas`).
        COMPRESSION_SUFFIXES: Lowercase compression suffixes stripped when checking FASTA names
            or computing file stems (`.gz`, `.bz2`, `.xz`, `.zst`, `.zstd`).
    """

    _BACZ_MAGIC: ClassVar[bytes] = BaczCodec.BACZ_MAGIC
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
        r"""Return `True` if `value` is a standard-input sentinel (`"-"`, `"stdin"`, or `"/dev/stdin"`)."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDIN_SENTINELS

    @classmethod
    def is_stdout(cls, value: Any) -> bool:
        r"""Return `True` if `value` is a standard-output sentinel (`"-"`, `"stdout"`, or `"/dev/stdout"`)."""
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
            ValueError: If more than one input references `stdin`.
        """
        if sum(cls._count_stdin_refs(src) for src in sources) > 1:
            raise ValueError("Standard input ('-') can only be read once per command.")

    @classmethod
    def sniff_stdin(cls) -> tuple[bytes, bool] | PeekableReader:
        r"""Inspect `sys.stdin.buffer` without losing lookahead bytes to detect `.bacz` vs. FASTA.

        Returns:
            Either `(raw_bytes, is_zstd_compressed)` when `stdin` carries a `.bacz` archive
            (retaining Seekable-Zstandard framing when compressed so `BatchStore.from_bytes` can
            index frames directly), or an unconsumed decompressed `PeekableReader` ready for
            streaming FASTA parsing.
        """
        raw_in: Any = getattr(sys.stdin, "buffer", sys.stdin)
        raw = PeekableReader(raw_in, close_raw=False)
        head = raw.peek(16)
        if head[:8] == BaczCodec.BACZ_MAGIC:
            return raw.read(), False
        if head[:4] == BaczCodec.ZSTD_MAGIC:
            probe = b""
            for sz in (4096, 32768, 131_136):
                chunk = raw.peek(sz)
                try:
                    probe = zstd.ZstdDecompressor().decompress(chunk, max_length=8)
                except zstd.ZstdError:
                    probe = b""
                if len(probe) >= 8 or len(chunk) < sz:
                    break
            if probe[:8] == BaczCodec.BACZ_MAGIC:
                return raw.read(), True
            return BioIO.open_stream(raw)
        decompressed = BioIO.open_stream(raw)
        if decompressed.peek(8)[:8] == BaczCodec.BACZ_MAGIC:
            return decompressed.read(), False
        return decompressed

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
        r"""Expand file paths, `"-"` (`stdin`), and directories into an ordered list of input paths.

        Directories are scanned non-recursively in sorted filename order for files matching
        [`is_fasta_path`][plong.io.Archive.is_fasta_path].

        Args:
            inputs: Single path, `"-"` for `stdin`, or sequence of file and directory paths.

        Returns:
            Flat ordered list of resolved `Path` objects.

        Raises:
            ValueError: If `inputs` is empty or a directory contains no FASTA files.
            FileNotFoundError: If any non-`"-"` path does not exist on disk.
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
        r"""Read a nucleotide FASTA `Seqs` batch from an already-opened decompressed `PeekableReader`.

        Args:
            stream: Decompressed `PeekableReader` positioned at byte 0 of FASTA content.
            label: Source label reported in validation error messages.

        Returns:
            Contiguous `baclib.seq.models.Seqs` batch of nucleotide records.

        Raises:
            ValueError: If the non-empty stream does not begin with valid FASTA content.
        """
        peek = stream.peek(2048).lstrip(b" \t\r\n")
        if peek and not FastaReader.sniff(peek):
            raise ValueError(f"Expected nucleotide FASTA input, got non-FASTA content in {label}.")
        return FastaReader(stream, truncate_id=False, uppercase=True).load()

    @classmethod
    def read_fasta_path(cls, path: Path) -> Seqs[Seq[Any]]:
        r"""Read one plain or compressed FASTA file (or `"-"` for `stdin`) into a `Seqs` batch.

        Full FASTA header lines are preserved (`truncate_id=False`) so downstream topology detection
        can inspect tags such as `circular=true` or `[topology=circular]`, and bases are uppercased.

        Args:
            path: Path to a FASTA file (`.gz`/`.bz2`/`.xz`/`.zst` detected automatically) or `Path("-")`.

        Returns:
            Contiguous `baclib.seq.models.Seqs` batch of nucleotide records.

        Raises:
            ValueError: If the non-empty stream does not begin with valid FASTA content.
        """
        src: str | Path = "-" if cls.is_stdin(path) else path
        with BioIO.open_stream(src) as stream:
            return cls.read_fasta_stream(stream, label=str(path))

    @classmethod
    def read_fasta(cls, inputs: str | Path | Sequence[str | Path]) -> Seqs[Any]:
        r"""Read one or more FASTA files, directories, or `stdin` (`"-"`) into a single `Seqs` batch.

        Args:
            inputs: Single FASTA path, directory, `"-"` (`stdin`), or sequence of paths.

        Returns:
            Concatenated `baclib.seq.models.Seqs` batch (or `Seqs.empty()` when all inputs are empty).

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
            inputs: Single FASTA path, directory, `"-"` (`stdin`), or sequence of paths.

        Returns:
            Tuple `(seqs, file_offsets, file_stems)` where `file_offsets` has length `F + 1` giving
            the start/end contig index for each of the `F` resolved files and `file_stems` holds each
            file's stem bytes (`b"stdin"` for `"-"`).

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
        r"""Yield fixed-size `Seqs` chunks from one or more FASTA inputs in bounded memory.

        Args:
            inputs: Single FASTA path, directory, `"-"` (`stdin`), or sequence of paths.
            batch_size: Maximum number of FASTA records per yielded `Seqs` chunk (must be `>= 1`).
            stdin_stream: Optional pre-sniffed `PeekableReader` for `stdin` so lookahead bytes are
                never lost or re-read.

        Yields:
            Contiguous `baclib.seq.models.Seqs` chunks with full headers preserved.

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
            return stream.peek(8)[:8] == cls._BACZ_MAGIC

    @classmethod
    def open_store(
        cls,
        source: str | Path | Buffer,
        *,
        compressed: bool | None = None,
    ) -> BatchStore[Any]:
        r"""Open any `.bacz` archive from a disk path, `stdin` sentinel, or in-memory byte buffer.

        Args:
            source: Filesystem path, `"-"` (`stdin`), or PEP 688 byte buffer holding a `.bacz` archive.
            compressed: Optional explicit compression flag when `source` is a `Buffer`.

        Returns:
            Open `baclib.io.store.BatchStore` handle.

        Raises:
            FileNotFoundError: If a path does not exist on disk.
            ValueError: If `stdin` does not contain a valid `.bacz` archive.
            TypeError: If the archive stores a scalar `Struct` snapshot rather than a `Batch`.
        """
        if isinstance(source, (bytes, bytearray, memoryview)):
            return BatchStore.from_bytes(source, compressed=compressed)
        if cls.is_stdin(source):
            sniffed = cls.sniff_stdin()
            if isinstance(sniffed, PeekableReader):
                sniffed.close()
                raise ValueError("Expected a binary .bacz archive on stdin, got non-BACZ content.")
            raw_bytes, is_zst = sniffed
            return BatchStore.from_bytes(raw_bytes, compressed=is_zst)
        in_path = Path(cast(str | Path, source))
        if not in_path.is_file():
            raise FileNotFoundError(f"Database archive does not exist: {in_path}")
        return BatchStore.open(in_path)

    @classmethod
    def load(cls, path: str | Path | Buffer, *, compressed: bool | None = None) -> Any:
        r"""Load any `baclib` or `plong` `.bacz` archive from disk, `stdin`, or an in-memory buffer.

        Opens columnar archives through `baclib.io.store.BatchStore` and falls back to `Struct`
        decoding when the archive stores a single non-batch `Struct`.

        Args:
            path: Filesystem path, `"-"` (`stdin`), or PEP 688 byte buffer holding a `.bacz` archive.
            compressed: Optional explicit compression flag when `path` is a `Buffer`.

        Returns:
            Deserialized batch (`Genomes`, `PanPlasmids`, `PlasmidComparisons`, `PlasmidClusters`,
            `SearchHits`, etc.) or `Struct`.

        Raises:
            FileNotFoundError: If a path does not exist on disk.
            ValueError: If `stdin` does not contain a valid `.bacz` archive.
        """
        if isinstance(path, (bytes, bytearray, memoryview)):
            try:
                with BatchStore.from_bytes(path, compressed=compressed) as store:
                    return store.to_batch()
            except TypeError:
                return BaczCodec.decode_bytes(path, Struct, compressed=compressed)
        if cls.is_stdin(path):
            sniffed = cls.sniff_stdin()
            if isinstance(sniffed, PeekableReader):
                sniffed.close()
                raise ValueError("Expected a binary .bacz archive on stdin, got non-BACZ content.")
            raw_bytes, is_zst = sniffed
            return cls.load(raw_bytes, compressed=is_zst)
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
        r"""Write `batch` atomically to a `.bacz` file or directly to `stdout` / a binary stream.

        For filesystem paths, writes to a sibling temporary file and atomically renames it onto
        `path` so interrupted writes never leave a half-written archive behind. For `"-"` (`stdout`)
        or open writable binary streams, writes compressed `.bacz` bytes and flushes without closing
        `sys.stdout.buffer`.

        Args:
            batch: Any `baclib` or `plong` container implementing `.save(path)` and `.to_bytes()`.
            path: Destination `.bacz` file path, `"-"` for `stdout`, or writable binary stream.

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
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp.bacz")
        os.close(fd)
        tmp_path = Path(tmp_str)
        try:
            batch.save(tmp_path)
            os.replace(tmp_path, out)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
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
        r"""Stream `source` through `tool.stream(...)` into an atomic `.bacz` file or `stdout` pipe.

        Args:
            tool: Streamable `baclib.pipeline.Tool` or `ChainPipeline`.
            source: Iterable of input batches consumed by `tool.stream`.
            path: Destination `.bacz` file path, `"-"` for `stdout`, or writable binary stream.
            batch_size: Row-group batch size forwarded to `BatchWriter` and `tool.stream`.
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
            with BatchWriter(cast(IO[bytes], counter), out_cls, row_group_size=batch_size) as writer:
                for out_chunk in tool.stream(source, batch_size=batch_size):
                    writer.write(out_chunk)
                    if on_chunk is not None:
                        on_chunk(out_chunk)
            counter.flush()
            return counter.bytes_written
        out = Path(cast(str | Path, path))
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp.bacz")
        os.close(fd)
        tmp_path = Path(tmp_str)
        try:
            with BatchWriter(tmp_path, out_cls, row_group_size=batch_size) as writer:
                for out_chunk in tool.stream(source, batch_size=batch_size):
                    writer.write(out_chunk)
                    if on_chunk is not None:
                        on_chunk(out_chunk)
            os.replace(tmp_path, out)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return out.stat().st_size

    @staticmethod
    def intra_contig_edges(
        graphs: Graphs[Any],
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt32Array]:
        r"""Extract active intra-contig gene-adjacency edges with local 0-based vertex indices.

        Filters out cross-contig links and keeps each undirected edge once (`u_loc <= v_loc`),
        shifting vertex indices by `graphs.node_offsets[0]` so sliced batches stay self-consistent.

        Args:
            graphs: `baclib.graph.models.Graphs` batch (such as `Genomes` or `PanPlasmids`).

        Returns:
            Tuple `(u_loc, v_loc, edge_types)` of equal-length 1D arrays (`int32`, `int32`, `uint32`).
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
        r"""Convert packed `GeneEdge` endpoint pole bits into compact `uint8` orientation codes.

        Computes $(1 - (s_3 \oplus t_3))(2 - s_3)$ over `SRC_3P` ($s_3$) and `TGT_3P` ($t_3$) so
        `0` = codirectional, `1` = convergent, and `2` = divergent.

        Args:
            et: 1D `uint32` array of lower 32-bit `GeneEdge` payloads.

        Returns:
            1D `uint8` array of orientation codes in `{0, 1, 2}` aligned with `et`.
        """
        if len(et) == 0:
            return Types.EMPTY_U8
        s3 = GeneEdge.SRC_3P.extract_array(et)
        t3 = GeneEdge.TGT_3P.extract_array(et)
        return ((np.uint32(1) - (s3 ^ t3)) * (np.uint32(2) - s3)).astype(np.uint8)
