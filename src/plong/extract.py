r"""Gene calling and plasmid gene-order graph extraction ([`Extractor`][plong.extract.Extractor]).

Converts raw plasmid DNA sequences ([`Seqs`][baclib.seq.models.Seqs]) into gene-order graphs
([`Genomes`][baclib.seq.genome.Genomes], aliased as `Plasmids`). Each plasmid record stores its
predicted [open reading frames](https://en.wikipedia.org/wiki/Open_reading_frame) (ORFs), genomic
coordinates, coding DNA sequences, and a graph linking neighboring genes along each contig (wrapping
around the origin on circular replicons).

When `gene_finder.meta` is `False`, [`Extractor`][plong.extract.Extractor] avoids training a
separate gene model on every individual plasmid by grouping contigs into 5%
[GC-content](https://en.wikipedia.org/wiki/GC-content) bands:

$$b(s) = \operatorname{clip}\!\bigl(\lfloor 20\,\mathrm{GC}(s) \rfloor,\; 4,\; 15\bigr)$$

spanning 20%–80% GC. Any band whose combined length reaches at least 100,000 bp trains one shared
prokaryotic gene model. To keep training time bounded on large cohorts, bands longer than 400,000 bp
draw a deterministic subset using the [golden ratio](https://en.wikipedia.org/wiki/Golden_ratio)
conjugate stride $\phi^{-1} = \frac{\sqrt{5} - 1}{2} \approx 0.618034$:

$$i_t = \bigl\lfloor (t \cdot \phi^{-1} \bmod 1)\,|B_b| \bigr\rfloor$$

until 400,000 bp have been selected. Contigs in bands below 100,000 bp reuse the nearest trained
model when $|\mathrm{GC}(s) - \mathrm{GC}_{\text{model}}| \le 0.05$, and fall back to metagenomic
gene prediction (`meta=True`) otherwise.

Examples:
    Predict genes and build a circular gene-order graph batch:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.extract import Extractor

    sd = b"AAGGAGGTGATAA"
    spacer = b"GCTAGCTAGCATCGATCGAT" * 6
    orf = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    seqs = Seqs.from_parts([b"p_01 [topology=circular]"], [spacer + sd + orf + spacer])

    genomes = Extractor(gene_finder=GeneFinder(meta=True))(seqs)
    assert len(genomes) == 1
    assert bool(genomes.circular[0]) is True
    assert genomes.total_nodes == 1
    ```
"""

import math
import time
from dataclasses import field
from typing import Any, ClassVar

import numpy as np
from baclib.client.seqhub import ProteinAnnotations
from baclib.pipeline import Tool
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder, Genes, TrainingInfo
from baclib.seq.genome import Genome, Genomes
from baclib.seq.models import Seqs
from baclib.struct import Batch
from baclib.types import Types

from plong._ann import _Annotations
from plong.io import Archive, StepEvent

type Plasmid = Genome
type Plasmids = Genomes


class Extractor(Tool[Seqs | Assemblies, Genomes]):
    r"""Tool that predicts plasmid ORFs and builds per-plasmid gene-order graphs from `Seqs` or `Assemblies`.

    Reads circular vs. linear topology from [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
    headers (or an explicit override), runs [Prodigal](https://github.com/hyattpd/Prodigal)-style
    prokaryotic gene calling via [`GeneFinder`][baclib.seq.gene.GeneFinder] with circular origin
    wrap-around where applicable, and compiles each plasmid into a
    [`Genomes`][baclib.seq.genome.Genomes] record containing gene intervals, coding DNA, and
    neighbor edges.

    Attributes:
        gene_finder: [`GeneFinder`][baclib.seq.gene.GeneFinder] configuration. When `meta=False`,
            trains shared 5%-GC-band models with metagenomic fallback for bands under 100 kbp and
            GC outliers. Pass `GeneFinder(meta=True)` for pure metagenomic mode and constant-RAM
            chunk streaming.
        circular: Contig circularity policy. `None` inspects FASTA header descriptions for circular
            or linear topology tags (treating untagged sequences as linear); `True` or `False`
            forces that topology across single-contig records.
        per_file: When `False`, each sequence record becomes its own plasmid. When `True`, all
            contigs in the input (or each group in `file_offsets`) are combined into one
            multi-contig plasmid record.

    References:
        - Hyatt, D., Chen, G.-L., LoCascio, P. F., Land, M. L., Larimer, F. W., & Hauser, L. J.
          (2010). Prodigal: prokaryotic gene recognition and translation initiation site
          identification. *BMC Bioinformatics*, 11, 119.

    Examples:
        ```python
        from baclib.seq.gene import GeneFinder
        from baclib.seq.models import Seqs
        from plong.extract import Extractor

        sd = b"AAGGAGGTGATAA"
        spacer = b"GCTAGCTAGCATCGATCGAT" * 6
        orf = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
        seqs = Seqs.from_parts([b"p_01", b"p_02"], [spacer + sd + orf + spacer] * 2)

        ext = Extractor(gene_finder=GeneFinder(meta=True), circular=True)
        assert ext.is_streamable is True
        genomes = ext(seqs)
        assert genomes.names.tolist() == [b"p_01", b"p_02"]
        assert genomes.total_nodes == 2
        ```
    """

    _MIN_GC_TRAIN_BP: ClassVar[int] = 100_000
    _MAX_GC_TRAIN_BP: ClassVar[int] = 400_000
    _MAX_GC_TRANSFER_DELTA: ClassVar[float] = 0.05
    _GC_BIN_MIN: ClassVar[int] = 4
    _GC_BIN_MAX: ClassVar[int] = 15
    _GOLDEN_CONJUGATE: ClassVar[float] = 0.6180339887498949
    _CIRCULAR_TOKENS: ClassVar[tuple[bytes, ...]] = (
        b"circular=true",
        b"[topology=circular]",
        b"topology=circular",
    )
    _LINEAR_TOKENS: ClassVar[tuple[bytes, ...]] = (
        b"circular=false",
        b"linear=true",
        b"[topology=linear]",
        b"topology=linear",
    )

    gene_finder: GeneFinder = field(default_factory=GeneFinder)
    circular: bool | None = None
    per_file: bool = False

    @property
    def is_streamable(self) -> bool:
        r"""Whether this extractor can process FASTA chunks independently (`meta=True` and `per_file=False`)."""
        return bool(self.gene_finder.meta) and not bool(self.per_file)

    def _init_stream_state(self) -> Any:
        return [0, 0]

    def _run_chunk_with_offset(self, chunk: Batch[Any], rec_offset: int, state: Any) -> tuple[Plasmids, int]:
        out, cum_out = super()._run_chunk_with_offset(chunk, rec_offset, state)
        ctg_off = int(state[1])
        state[1] = ctg_off + (chunk.total_nodes if isinstance(chunk, Assemblies) else len(chunk))
        if ctg_off != 0 and len(out.contig_indices) > 0:
            out = out.replace(contig_indices=out.contig_indices + np.uint32(ctg_off))
        return out, cum_out

    @classmethod
    def _sniff_header_circular(cls, header_line: bytes) -> bool:
        parts = header_line.split(None, 1)
        if len(parts) < 2:
            return False
        desc = parts[1].lower()
        if any(tok in desc for tok in cls._LINEAR_TOKENS):
            return False
        return any(tok in desc for tok in cls._CIRCULAR_TOKENS)

    @classmethod
    def _parse_headers(
        cls,
        raw_ids: Types.BytesArray,
        circular_override: bool | None,
    ) -> tuple[Types.BytesArray, Types.BoolArray]:
        n = len(raw_ids)
        if n == 0:
            return np.empty(0, dtype="|S1"), np.empty(0, dtype=np.bool_)

        clean_list: list[bytes] = []
        sniffed = np.zeros(n, dtype=np.bool_)
        for i in range(n):
            raw_b = bytes(raw_ids[i]).strip()
            clean_list.append(raw_b.split(None, 1)[0] if raw_b else f"seq_{i + 1}".encode("ascii"))
            if circular_override is None:
                sniffed[i] = cls._sniff_header_circular(raw_b)

        max_w = max((len(x) for x in clean_list), default=1)
        clean_arr = np.array(clean_list, dtype=f"|S{max(max_w, 1)}")
        circ_arr = sniffed if circular_override is None else np.full(n, bool(circular_override), dtype=np.bool_)
        return clean_arr, circ_arr

    def _prepare_records(
        self,
        seqs: Seqs[Any],
        file_offsets: Types.UInt32Array | None,
        record_names: Types.BytesArray | None,
    ) -> tuple[
        Seqs[Any],
        Types.BoolArray,
        Types.BytesArray,
        Types.UInt32Array,
        Types.Int64Array,
        Types.BoolArray,
    ]:
        n_c = len(seqs)
        if file_offsets is not None:
            f_offs = np.asarray(file_offsets, dtype=np.uint32)
            if f_offs.ndim != 1 or len(f_offs) < 1 or int(f_offs[0]) != 0 or int(f_offs[-1]) != n_c:
                raise ValueError(
                    f"file_offsets must be a 1D uint32 offset array spanning [0, {n_c}], got shape {f_offs.shape}."
                )
            n_rec_groups = len(f_offs) - 1
            if record_names is None or len(record_names) != n_rec_groups:
                raise ValueError(f"record_names length must match file_offsets groups ({n_rec_groups}).")
            clean_parts: list[Types.BytesArray] = []
            circ_parts: list[Types.BoolArray] = []
            rec_bps = np.zeros(n_rec_groups, dtype=np.int64)
            rec_circ = np.zeros(n_rec_groups, dtype=np.bool_)
            for gi in range(n_rec_groups):
                s_i, e_i = int(f_offs[gi]), int(f_offs[gi + 1])
                cnt = e_i - s_i
                eff_override = self.circular if cnt <= 1 else (False if self.circular is False else None)
                c_ids, c_circ = self._parse_headers(seqs.ids[s_i:e_i], eff_override)
                if cnt > 0:
                    clean_parts.append(c_ids)
                    circ_parts.append(c_circ)
                    rec_bps[gi] = int(np.sum(seqs.lengths[s_i:e_i], dtype=np.int64))
                    rec_circ[gi] = bool(cnt == 1 and c_circ[0])
            all_ids = np.concatenate(clean_parts) if clean_parts else np.empty(0, dtype="|S1")
            all_circ = np.concatenate(circ_parts) if circ_parts else np.empty(0, dtype=np.bool_)
            cleaned = Seqs(ids=all_ids, seqs=seqs.seqs, offsets=seqs.offsets, lengths=seqs.lengths)
            return cleaned, all_circ, record_names, f_offs, rec_bps, rec_circ

        if self.per_file and n_c > 0:
            eff_override = self.circular if n_c <= 1 else (False if self.circular is False else None)
            clean_ids, contig_circ = self._parse_headers(seqs.ids, eff_override)
            cleaned = Seqs(ids=clean_ids, seqs=seqs.seqs, offsets=seqs.offsets, lengths=seqs.lengths)
            names = record_names if record_names is not None else np.array([b"batch"], dtype="|S5")
            f_offs = np.array([0, n_c], dtype=np.uint32)
            tot_bp = np.array([int(np.sum(cleaned.lengths, dtype=np.int64))], dtype=np.int64)
            rec_circ = np.array([bool(n_c == 1 and contig_circ[0])], dtype=np.bool_)
            return cleaned, contig_circ, names, f_offs, tot_bp, rec_circ

        clean_ids, contig_circ = self._parse_headers(seqs.ids, self.circular)
        cleaned = Seqs(ids=clean_ids, seqs=seqs.seqs, offsets=seqs.offsets, lengths=seqs.lengths)
        return (
            cleaned,
            contig_circ,
            record_names if record_names is not None else clean_ids,
            np.arange(n_c + 1, dtype=np.uint32),
            cleaned.lengths.astype(np.int64),
            contig_circ.copy(),
        )

    @staticmethod
    def _compile_genomes(
        genes: Genes,
        n_contigs: int,
        contig_lengths: Types.Int32Array,
        contig_circular: Types.BoolArray,
        record_names: Types.BytesArray,
        file_contig_offsets: Types.UInt32Array,
        record_lengths_bp: Types.Int64Array,
        record_circular: Types.BoolArray,
    ) -> Plasmids:
        n_plasmids = len(record_names)
        if n_plasmids == 0:
            return Genomes.empty()

        n_genes = len(genes)
        if n_genes == 0:
            e_u32 = Types.EMPTY_U32
            return Genomes(
                node_types=e_u32,
                node_offsets=np.zeros(n_plasmids + 1, dtype=np.uint32),
                edge_indptr=Types.ZERO_INDPTR_U32.copy(),
                edge_targets=e_u32,
                edge_types=e_u32,
                names=record_names,
                lengths_bp=record_lengths_bp,
                circular=record_circular,
            )

        per_contig_counts = np.bincount(genes.contig_indices, minlength=n_contigs).astype(np.int64, copy=False)
        contig_orf_offsets = np.zeros(n_contigs + 1, dtype=np.int64)
        np.cumsum(per_contig_counts, out=contig_orf_offsets[1:])
        genome_orf_offsets = contig_orf_offsets[file_contig_offsets].astype(np.uint32)

        genomes = genes.to_genomes(
            n_contigs=n_contigs,
            contig_lengths=contig_lengths,
            circular=contig_circular,
            genome_offsets=genome_orf_offsets,
            names=record_names,
        )
        if not (
            np.array_equal(genomes.lengths_bp, record_lengths_bp) and np.array_equal(genomes.circular, record_circular)
        ):
            genomes = genomes.replace(lengths_bp=record_lengths_bp, circular=record_circular)
        return genomes

    @classmethod
    def _subsample_band_indices(
        cls,
        b_idx: Types.Int32Array,
        lengths: Types.Int32Array,
        max_bp: int,
    ) -> Types.Int32Array:
        pos_idx = b_idx[lengths[b_idx] > 0]
        if len(pos_idx) <= 1 or int(np.sum(lengths[pos_idx], dtype=np.int64)) <= max_bp:
            return pos_idx
        m = len(pos_idx)
        step = max(1, int(round(m * cls._GOLDEN_CONJUGATE)))
        while math.gcd(step, m) != 1:
            step += 1
        perm = ((np.arange(m, dtype=np.int64) * step) % m).astype(np.int32)
        csum = np.cumsum(lengths[pos_idx[perm]], dtype=np.int64)
        k = min(m, int(np.searchsorted(csum, max_bp, side="left")) + 1)
        return np.sort(pos_idx[perm[:k]])

    def _predict_genes(
        self,
        seqs: Seqs[Any],
        contig_circ: Types.BoolArray,
    ) -> tuple[Genes, int, int]:
        if len(seqs) == 0:
            return Genes.empty(), 0, 0
        if self.gene_finder.meta:
            return self.gene_finder(seqs, circular=contig_circ), 0, len(seqs)

        gc = seqs.gc_contents()
        bins = np.clip((gc * 20.0).astype(np.int32), self._GC_BIN_MIN, self._GC_BIN_MAX)
        min_train_bp = max(self._MIN_GC_TRAIN_BP, self.gene_finder.min_train_length)
        max_train_bp = max(self._MAX_GC_TRAIN_BP, min_train_bp)

        trained: dict[int, TrainingInfo] = {}
        for b in np.unique(bins).tolist():
            b_idx = np.flatnonzero(bins == b).astype(np.int32)
            if int(np.sum(seqs.lengths[b_idx], dtype=np.int64)) < min_train_bp:
                continue
            t_idx = self._subsample_band_indices(b_idx, seqs.lengths, max_train_bp)
            if len(t_idx) == 0:
                continue
            try:
                trained[int(b)] = self.gene_finder.train(seqs[t_idx], circular=contig_circ[t_idx])
            except ValueError:
                continue

        if not trained:
            return self.gene_finder.replace(meta=True, training_info=None)(seqs, circular=contig_circ), 0, len(seqs)

        t_keys = np.array(list(trained.keys()), dtype=np.int32)
        assign: Types.Int32Array = np.full(len(seqs), -1, dtype=np.int32)
        in_trained = np.isin(bins, t_keys)
        assign[in_trained] = bins[in_trained]

        unassigned = np.flatnonzero(assign < 0)
        if len(unassigned) > 0:
            t_gcs = np.array([trained[int(k)].gc for k in t_keys], dtype=np.float32)
            diffs = np.abs(gc[unassigned, None] - t_gcs[None, :])
            nearest_col = np.argmin(diffs, axis=1)
            min_diff = diffs[np.arange(len(unassigned)), nearest_col]
            within = min_diff <= self._MAX_GC_TRANSFER_DELTA
            assign[unassigned[within]] = t_keys[nearest_col[within]]

        active_groups = np.unique(assign).tolist()
        n_meta = int(np.count_nonzero(assign < 0))
        if len(active_groups) == 1:
            g0 = int(active_groups[0])
            if g0 < 0:
                return (
                    self.gene_finder.replace(meta=True, training_info=None)(seqs, circular=contig_circ),
                    len(trained),
                    n_meta,
                )
            return (
                self.gene_finder.replace(meta=False, training_info=trained[g0])(seqs, circular=contig_circ),
                len(trained),
                0,
            )

        parts: list[Genes] = []
        for gi, g in enumerate(active_groups):
            g_int = int(g)
            g_idx = np.flatnonzero(assign == g_int).astype(np.int32)
            prefix = f"cds_g{gi}".encode("ascii")
            if g_int < 0:
                part = self.gene_finder.replace(meta=True, training_info=None, prefix=prefix)(
                    seqs[g_idx], circular=contig_circ[g_idx]
                )
            else:
                part = self.gene_finder.replace(meta=False, training_info=trained[g_int], prefix=prefix)(
                    seqs[g_idx], circular=contig_circ[g_idx]
                )
            if len(part) > 0:
                remapped = part.replace(
                    contig_indices=g_idx.astype(np.uint32)[part.contig_indices],
                ).with_genetic_code(part.genetic_code)
                parts.append(remapped)

        if not parts:
            return Genes.empty(), len(trained), n_meta
        merged = parts[0] if len(parts) == 1 else Genes.concat(parts)
        order = np.argsort(merged.contig_indices, kind="stable").astype(np.int32)
        return merged[order], len(trained), n_meta

    def __call__(
        self,
        inputs: Seqs[Any] | Assemblies,
        /,
        *,
        file_offsets: Types.UInt32Array | None = None,
        record_names: Types.BytesArray | None = None,
    ) -> Plasmids:
        r"""Predict open reading frames and compile `inputs` (`Seqs` or `Assemblies`) into gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes]).

        Args:
            inputs: Input nucleotide [`Seqs`][baclib.seq.models.Seqs] batch or bidirected
                [`Assemblies`][baclib.seq.assembly.Assemblies] graph (use
                [`Archive.read_fasta`][plong.io.Archive.read_fasta] to load FASTA files from disk).
            file_offsets: Optional contig boundary offsets when grouping multiple files under
                `per_file=True` (`Seqs` inputs only).
            record_names: Optional byte-string array overriding output plasmid names (`Seqs` inputs
                only).

        Returns:
            [`Genomes`][baclib.seq.genome.Genomes] (`Plasmids`) batch containing one
            gene-order graph per plasmid (including 0-ORF plasmids).

        Raises:
            TypeError: If `inputs` is neither [`Seqs`][baclib.seq.models.Seqs] nor
                [`Assemblies`][baclib.seq.assembly.Assemblies].
            ValueError: If `file_offsets` or `record_names` are passed with `Assemblies` or do not
                match the contig count.
        """
        if isinstance(inputs, Assemblies):
            if file_offsets is not None or record_names is not None:
                raise ValueError("file_offsets and record_names apply only to Seqs inputs, not Assemblies.")
            return self._extract_assemblies(inputs)
        if not isinstance(inputs, Seqs):
            raise TypeError(
                f"Extractor expects a baclib Seqs or Assemblies batch, got {type(inputs).__name__}; "
                "load FASTA files with Archive.read_fasta(...) first."
            )
        w0 = Archive.stdin_wait_s()
        t0 = time.perf_counter()
        cleaned, contig_circ, rec_names, f_offs, rec_bps, rec_circ = self._prepare_records(
            inputs, file_offsets, record_names
        )
        StepEvent.emit(
            "ingest",
            t0,
            {
                "n_plasmids": len(rec_names),
                "n_contigs": len(cleaned),
                "n_circular_plasmids": int(np.count_nonzero(rec_circ)),
                "total_bp": int(np.sum(rec_bps)) if len(rec_bps) > 0 else 0,
            },
            wait0=w0,
        )

        if len(rec_names) == 0:
            return Genomes.empty()

        t0 = time.perf_counter()
        genes, n_trained, n_meta = self._predict_genes(cleaned, contig_circ)
        StepEvent.emit(
            "genes",
            t0,
            {
                "n_orfs": len(genes),
                "n_partial": int(np.count_nonzero(genes.is_partial)) if len(genes) > 0 else 0,
                "n_trained_models": n_trained,
                "n_meta_contigs": n_meta,
            },
        )

        t0 = time.perf_counter()
        genomes = self._compile_genomes(
            genes=genes,
            n_contigs=len(cleaned),
            contig_lengths=cleaned.lengths,
            contig_circular=contig_circ,
            record_names=rec_names,
            file_contig_offsets=f_offs,
            record_lengths_bp=rec_bps,
            record_circular=rec_circ,
        )
        StepEvent.emit(
            "genomes",
            t0,
            {
                "n_plasmids": len(genomes),
                "n_nodes": genomes.total_nodes,
                "n_edges": genomes.total_edges,
                "n_zero_orf": int(np.count_nonzero(genomes.node_lengths == 0)),
            },
        )
        return genomes

    def _extract_assemblies(
        self,
        assemblies: Assemblies,
        /,
    ) -> Plasmids:
        r"""Predict ORFs across unitigs of `assemblies` and project into [`Genomes`][baclib.seq.genome.Genomes] across overlaps."""
        w0 = Archive.stdin_wait_s()
        t0 = time.perf_counter()
        n_asm = len(assemblies)
        act_contigs = assemblies.active_contigs
        act_circ = assemblies.is_circular_nodes
        rec_circ = np.zeros(n_asm, dtype=np.bool_)
        rec_bps = np.zeros(n_asm, dtype=np.int64)
        base_n = int(assemblies.node_offsets[0]) if len(assemblies.node_offsets) > 0 else 0
        for i in range(n_asm):
            n_s = int(assemblies.node_offsets[i]) - base_n
            n_e = int(assemblies.node_offsets[i + 1]) - base_n
            if n_e > n_s:
                rec_bps[i] = int(np.sum(act_contigs.lengths[n_s:n_e], dtype=np.int64))
                a_i = assemblies[i]
                single_circ_node = (n_e - n_s == 1) and bool(act_circ[n_s])
                single_circ_walk = len(a_i.paths) == 1 and bool(a_i.paths.is_circular[0])
                rec_circ[i] = single_circ_node or single_circ_walk
        StepEvent.emit(
            "ingest",
            t0,
            {
                "n_plasmids": n_asm,
                "n_contigs": len(act_contigs),
                "n_circular_plasmids": int(np.count_nonzero(rec_circ)),
                "total_bp": int(np.sum(rec_bps)) if n_asm > 0 else 0,
            },
            wait0=w0,
        )
        if n_asm == 0:
            return Genomes.empty()

        t0 = time.perf_counter()
        genes, n_trained, n_meta = self._predict_genes(act_contigs, act_circ)
        StepEvent.emit(
            "genes",
            t0,
            {
                "n_orfs": len(genes),
                "n_partial": int(np.count_nonzero(genes.is_partial)) if len(genes) > 0 else 0,
                "n_trained_models": n_trained,
                "n_meta_contigs": n_meta,
            },
        )

        t0 = time.perf_counter()
        genomes = assemblies.to_genomes(genes)
        if not np.array_equal(genomes.circular, rec_circ):
            genomes = genomes.replace(circular=rec_circ)
        ref_prots = getattr(assemblies, "proteins", Seqs.empty())
        ref_anns = getattr(assemblies, "annotations", ProteinAnnotations.empty())
        if isinstance(ref_prots, Seqs) and isinstance(ref_anns, ProteinAnnotations):
            genomes = _Annotations.lift_to_genomes(genomes, ref_prots, ref_anns)
        StepEvent.emit(
            "genomes",
            t0,
            {
                "n_plasmids": len(genomes),
                "n_nodes": genomes.total_nodes,
                "n_edges": genomes.total_edges,
                "n_zero_orf": int(np.count_nonzero(genomes.node_lengths == 0)),
            },
        )
        return genomes
