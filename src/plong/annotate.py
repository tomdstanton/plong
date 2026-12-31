r"""Protein functional annotation for pan-plasmid databases via [SeqHub](https://seqhub.org/) gLM2 embeddings.

[`Annotator`][plong.annotate.Annotator] is a [`Tool`][baclib.pipeline.Tool] transforming
[`PanPlasmids`][plong.compact.PanPlasmids] $\to$ [`PanPlasmids`][plong.compact.PanPlasmids]:

- Collapses homologous proteins on `pan.homology` via Leiden CPM (`min_similarity`, default `0.80`)
  so **only one representative protein per cluster** is submitted to SeqHub
  (`POST https://api.seqhub.org/api/v1/protein-annotations`, up to 128 proteins per request).
- Broadcasts the returned Swiss-Prot accession, functional description, score, sequence identity,
  and query coverage across every protein in each cluster while skipping already-annotated clusters
  when `overwrite=False`.
- Composes natively with `|` in baclib pipelines (`Extractor() | Compactor() | Annotator() | PriorBuilder()`),
  and downstream [`PriorBuilder`][plong.prior.PriorBuilder],
  [`PlasmidAssembler`][plong.assemble.PlasmidAssembler], [`Extractor`][plong.extract.Extractor],
  [`PlongTsv`][plong.tsv.PlongTsv], and [`Visualizer`][plong.viz.Visualizer] carry annotations
  forward automatically at zero network cost.

Requires an active internet connection and a SeqHub personal access token (`SEQHUB_TOKEN` /
`SEQHUB_API_KEY` environment variable, or explicit `api_key=...`).
"""

import time
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
from baclib.client.seqhub import ProteinAnnotations, SeqHubClient
from baclib.pipeline import Tool
from baclib.seq.models import Seqs
from baclib.types import Types

from plong._ann import _Annotations
from plong.compact import PanPlasmids
from plong.io import StepEvent


class Annotator(Tool[PanPlasmids, PanPlasmids]):
    r"""Tool that annotates [`PanPlasmids`][plong.compact.PanPlasmids] protein clusters via SeqHub gLM2 embeddings.

    Requires an active internet connection and a SeqHub personal access token (`SEQHUB_TOKEN` or
    `SEQHUB_API_KEY`, or explicit `api_key`).

    Attributes:
        api_key: Optional explicit SeqHub personal access token (`None` resolves `SEQHUB_TOKEN` /
            `SEQHUB_API_KEY` from the environment).
        base_url: Optional SeqHub API base URL override (defaults to `https://api.seqhub.org/api/v1`).
        min_similarity: BLOSUM62 similarity threshold in `(0, 1]` used to collapse `PanPlasmids`
            proteins into clusters so only one representative per cluster is sent to SeqHub.
        batch_size: Sequences sent per SeqHub `POST /api/v1/protein-annotations` request (`1..128`).
        max_concurrency: Maximum concurrent SeqHub batch requests.
        overwrite: When `False`, skip clusters that already carry annotations.
    """

    streamable: ClassVar[bool] = False
    ANNOTATION_COLS: ClassVar[tuple[str, ...]] = _Annotations.ANNOTATION_COLS

    api_key: str | None = None
    base_url: str | None = None
    min_similarity: float = 0.80
    batch_size: int = SeqHubClient.MAX_BATCH_SIZE
    max_concurrency: int = 4
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < float(self.min_similarity) <= 1.0):
            raise ValueError(f"min_similarity must be in (0.0, 1.0], got {self.min_similarity}.")
        if not (1 <= int(self.batch_size) <= SeqHubClient.MAX_BATCH_SIZE):
            raise ValueError(f"batch_size must be in [1, {SeqHubClient.MAX_BATCH_SIZE}], got {self.batch_size}.")
        if int(self.max_concurrency) < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {self.max_concurrency}.")
        super().__post_init__()

    @staticmethod
    def _valid_seqhub_mask(seqs: Seqs[Any]) -> Types.BoolArray:
        n = len(seqs)
        if n == 0:
            return Types.EMPTY_BOOL
        lut = SeqHubClient._RESIDUE_LUT
        max_len = SeqHubClient.MAX_SEQ_LENGTH
        tape = seqs.seqs
        offs = seqs.offsets.tolist()
        lens = seqs.lengths.tolist()
        valid = np.zeros(n, dtype=np.bool_)
        for i, (o, ln) in enumerate(zip(offs, lens, strict=True)):
            end = o + ln
            while end > o and int(tape[end - 1]) == 42:
                end -= 1
            eff = end - o
            if 0 < eff <= max_len and bool(np.all(lut[tape[o:end]] != 0)):
                valid[i] = True
        return valid

    def _query_seqhub(
        self,
        seqs: Seqs[Any],
        *,
        client: SeqHubClient | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[ProteinAnnotations, int, int]:
        n = len(seqs)
        if n == 0:
            return ProteinAnnotations.empty(), 0, 0
        out = _Annotations.empty_n(n, query_ids=seqs.ids)
        valid_mask = self._valid_seqhub_mask(seqs)
        valid_idx = np.flatnonzero(valid_mask).astype(np.int32)
        n_skipped = n - len(valid_idx)
        if len(valid_idx) == 0:
            return out, 0, n_skipped

        valid_seqs = seqs[valid_idx]
        uniq_seqs, inv, _ = valid_seqs.deduplicate(uppercase=True)
        n_uniq = len(uniq_seqs)
        b_sz = int(self.batch_size)
        step = b_sz * max(1, int(self.max_concurrency))

        own_client = client is None
        eff_client = (
            SeqHubClient(
                api_key=self.api_key,
                base_url=self.base_url,
                max_concurrency=int(self.max_concurrency),
            )
            if own_client
            else client
        )
        assert eff_client is not None
        parts: list[ProteinAnnotations] = []
        done = 0
        try:
            with StepEvent.progress("seqhub", total=n_uniq, unit="proteins") as bar:
                for start in range(0, n_uniq, step):
                    end = min(start + step, n_uniq)
                    if on_progress is not None:
                        on_progress(f"seqhub · annotating {done:,}/{n_uniq:,} representative proteins...")
                    parts.append(eff_client.annotate_proteins(uniq_seqs[start:end], batch_size=b_sz))
                    done = end
                    if bar.enabled:
                        bar.update(done)
        finally:
            if own_client:
                eff_client.close()

        uniq_anns = parts[0] if len(parts) == 1 else ProteinAnnotations.concat(parts)
        valid_anns = uniq_anns[inv.astype(np.int32, copy=False)].replace(query_ids=valid_seqs.ids)
        out = _Annotations.merge_into(out, valid_anns, valid_idx, query_ids=seqs.ids, overwrite=True)
        return out, n_uniq, n_skipped

    def annotate_with_stats(
        self,
        pan: PanPlasmids,
        /,
        *,
        client: SeqHubClient | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[PanPlasmids, dict[str, int]]:
        r"""Annotate protein clusters in `pan` and return `(annotated_pan, metrics_dict)`."""
        if not isinstance(pan, PanPlasmids):
            raise TypeError(f"Annotator expects a PanPlasmids database, got {type(pan).__name__}.")
        t0 = time.perf_counter()
        u_total = pan.num_proteins
        if u_total == 0:
            stats = {
                "n_proteins": 0,
                "n_clusters": 0,
                "n_queried": 0,
                "n_skipped": 0,
                "n_annotated": 0,
            }
            StepEvent.emit("annotate", t0, stats)
            return pan, stats

        rep_per_prot = pan.protein_cluster_reps(float(self.min_similarity))
        uniq_reps, inv_cluster = np.unique(rep_per_prot, return_inverse=True)
        n_clusters = len(uniq_reps)
        rep_prots = pan.proteins[uniq_reps.astype(np.int32)]

        cluster_base = _Annotations.empty_n(n_clusters, query_ids=rep_prots.ids)
        has_existing = (
            not self.overwrite and len(pan.annotations) == u_total and _Annotations.num_annotated(pan.annotations) > 0
        )
        if has_existing:
            collapsed = _Annotations.collapse_for_families(
                pan.annotations, inv_cluster.astype(np.int32), uniq_reps.astype(np.uint32), rep_prots.ids
            )
            if len(collapsed) == n_clusters:
                cluster_base = collapsed

        pend = np.flatnonzero(~_Annotations.is_annotated(cluster_base)).astype(np.int32)
        n_queried = 0
        n_skipped = 0
        if len(pend) > 0:
            fetched, n_queried, n_skipped = self._query_seqhub(rep_prots[pend], client=client, on_progress=on_progress)
            cluster_base = _Annotations.merge_into(cluster_base, fetched, pend, query_ids=rep_prots.ids)

        broadcast = cluster_base[inv_cluster.astype(np.int32, copy=False)].replace(query_ids=pan.proteins.ids)
        if has_existing:
            merged = _Annotations.merge_into(
                pan.annotations.replace(query_ids=pan.proteins.ids),
                broadcast,
                np.arange(u_total, dtype=np.int32),
                query_ids=pan.proteins.ids,
                overwrite=False,
            )
        else:
            merged = broadcast
        n_ann = _Annotations.num_annotated(merged)
        out = pan.replace(annotations=merged if n_ann > 0 else ProteinAnnotations.empty())
        stats = {
            "n_proteins": u_total,
            "n_clusters": n_clusters,
            "n_queried": n_queried,
            "n_skipped": n_skipped,
            "n_annotated": n_ann,
        }
        StepEvent.emit("annotate", t0, stats)
        return out, stats

    def __call__(
        self,
        pan: PanPlasmids,
        /,
        *,
        client: SeqHubClient | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PanPlasmids:
        r"""Annotate homologous protein clusters in `pan` via SeqHub gLM2 embeddings."""
        out, _ = self.annotate_with_stats(pan, client=client, on_progress=on_progress)
        return out
