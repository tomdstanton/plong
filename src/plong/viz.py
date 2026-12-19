r"""Optional interactive visualization and Arrow/Parquet export module (`plong[viz]`).

[`Visualizer`][plong.viz.Visualizer] inspects any `plong` `.bacz` archive or in-memory container
(Stage-1 `Genomes`, Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids], Stage-3
[`PlasmidComparisons`][plong.compare.PlasmidComparisons], Stage-4
[`PlasmidClusters`][plong.cluster.PlasmidClusters], [`SearchHits`][plong.search.SearchHits], or
collapsed `QuotientGraph(s)`), converts it into Apache Arrow tables via
[`GraphTables`][plong.tables.GraphTables], and exports Parquet files, notebook Cosmograph widgets,
or standalone interactive WebGL HTML viewers.

Examples:
    Convert a Stage-1 plasmid batch to Arrow node and edge tables:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.extract import Extractor
    from plong.viz import Visualizer

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    orf = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    genomes = Extractor(gene_finder=GeneFinder(meta=True))(
        Seqs.from_parts([b"p_01 [topology=circular]"], [sp + sd + orf + sp])
    )
    points, links = Visualizer(mode="plasmids").to_arrow(genomes)
    assert points.num_rows == 1 and links.num_rows >= 0
    ```
"""

import base64
import gzip
import html
import http.server
import json
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from baclib.graph.models import QuotientGraph, QuotientGraphs
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types
from cosmograph import cosmo
from cosmograph.widget import Cosmograph

from plong.cluster import PlasmidClusters
from plong.compact import PanPlasmids
from plong.compare import PlasmidComparisons
from plong.io import Archive
from plong.search import SearchHits
from plong.tables import GraphTables, PanLinks, PanPoints, PlasmidLinks, PlasmidPoints

type VizTarget = (
    str
    | Path
    | PanPlasmids
    | Genomes
    | PlasmidComparisons
    | PlasmidClusters
    | SearchHits
    | QuotientGraphs
    | QuotientGraph
    | VizInspection
)


class VizViewSpec(Struct):
    r"""Resolved Apache Arrow graph view ready for Parquet export, Cosmograph widgets, or HTML bundling.

    Attributes:
        key: Stable view identifier (for example `"pan"`, `"collapsed"`, `"constellation"`,
            `"plasmids"`, `"backbone"`, `"cargo"`, `"outbreak"`, `"communities"`, `"subtypes"`,
            `"outbreaks"`, `"hits"`, or `"quotient"`).
        label: Button or tab label displayed in the standalone HTML header bar.
        points: Node table (`pyarrow.Table`) with UTF-8 string `labels`.
        links: Edge table (`pyarrow.Table`) with UTF-8 string `kinds`.
        point_color_by: Default node column mapped to point color.
        point_size_by: Default node column mapped to point size.
        point_label_by: Default node column mapped to hover labels.
        link_color_by: Default edge column mapped to link color.
        link_width_by: Default edge column mapped to link width.
        aa_ids: Per-node index into `VizInspection.aa_seqs` (`0xFFFFFFFF` when absent).
        dna_ids: Per-node index into `VizInspection.dna_seqs` (`0xFFFFFFFF` when absent).
    """

    key: str
    label: str
    points: pa.Table
    links: pa.Table
    point_color_by: str
    point_size_by: str
    point_label_by: str
    link_color_by: str
    link_width_by: str
    aa_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    dna_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)


class VizInspection(Struct):
    r"""Stage-resolved visualization bundle returned by [`Visualizer.inspect`][plong.viz.Visualizer.inspect].

    Attributes:
        stage: Detected stage key (`"stage1"`, `"stage2"`, `"stage3"`, `"stage4"`, `"search"`, or `"quotient"`).
        stage_badge: Short badge label shown in the viewer header bar.
        batch_type: Concrete container class name (for example `"PanPlasmids"`).
        title: Display title (archive filename or class name).
        summary_metrics: Key-value summary counts shown in the header bar and CLI output.
        default_view: Key inside `views` activated initially.
        views: Ordered mapping of available [`VizViewSpec`][plong.viz.VizViewSpec] views.
        notes: Optional diagnostic notices (for example when `mode="auto"` skips very large ring views).
        aa_seqs: Deduplicated protein sequences backing node `Copy AA` buttons.
        dna_seqs: Deduplicated coding DNA sequences backing node `Copy DNA` buttons.
    """

    stage: str
    stage_badge: str
    batch_type: str
    title: str
    summary_metrics: dict[str, int | float | str]
    default_view: str
    views: dict[str, VizViewSpec]
    notes: tuple[str, ...] = ()
    aa_seqs: Seqs[Any] = field(default_factory=Seqs.empty)
    dna_seqs: Seqs[Any] = field(default_factory=Seqs.empty)


class _VizRequestHandler(http.server.BaseHTTPRequestHandler):
    r"""Quiet single-page HTTP handler serving the standalone Cosmograph viewer and readiness beacon."""

    def do_GET(self) -> None:
        srv = self.server
        assert isinstance(srv, _VizHttpServer)
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = srv.html_bytes
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            srv.served_event.set()
            return
        if path == "/__plong_ready":
            srv.ready_event.set()
            self.send_response(204)
            self.end_headers()
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        srv = self.server
        assert isinstance(srv, _VizHttpServer)
        path = urllib.parse.urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 0:
            self.rfile.read(min(length, 4096))
        if path == "/__plong_ready":
            srv.ready_event.set()
            self.send_response(204)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        del format, args


class _VizHttpServer(http.server.ThreadingHTTPServer):
    r"""Localhost threaded HTTP server holding the rendered HTML bytes and lifecycle events."""

    allow_reuse_address: bool = True
    daemon_threads: bool = True

    def __init__(self, server_address: tuple[str, int], html_bytes: bytes) -> None:
        self.html_bytes: bytes = html_bytes
        self.served_event: threading.Event = threading.Event()
        self.ready_event: threading.Event = threading.Event()
        super().__init__(server_address, _VizRequestHandler)


class Visualizer(Struct):
    r"""Stage-aware Arrow, Parquet, Cosmograph widget, and standalone WebGL HTML viewer for `plong`.

    Automatically detects Stage-1 `Genomes`, Stage-2 [`PanPlasmids`][plong.compact.PanPlasmids],
    Stage-3 [`PlasmidComparisons`][plong.compare.PlasmidComparisons], Stage-4
    [`PlasmidClusters`][plong.cluster.PlasmidClusters], [`SearchHits`][plong.search.SearchHits],
    and `QuotientGraph(s)` from `.bacz` paths or in-memory objects.

    Attributes:
        mode: Graph view mode (`"auto"` chooses all switchable views appropriate for the detected stage).
        min_similarity: Optional similarity cutoff overriding view defaults (`0.70` Stage-2 `"collapsed"`,
            `0.25`/`0.15` Stage-3 `"backbone"`/`"cargo"`).
        include_homology: Whether to emit homology edges alongside synteny edges on gene-level views.
        max_ring_orfs: Maximum total ORFs before `mode="auto"` omits uncollapsed `"plasmids"` ring views.
        point_color_by: Optional override for node color column (`None` selects each view's default).
        point_size_by: Optional override for node size column (`None` selects each view's default).
        point_label_by: Node column mapped to hover labels.
        link_color_by: Edge column mapped to link color.
        link_width_by: Edge column mapped to link width.
    """

    _NO_SEQ_ID: ClassVar[int] = 0xFFFFFFFF
    _SYNTENY_COLOR: ClassVar[str] = "#38bdf8"
    _HOMOLOGY_COLOR: ClassVar[str] = "rgba(245, 158, 11, 0.32)"
    _CONSERVATION_PALETTE: ClassVar[list[str]] = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6"]
    _HUD_CSS: ClassVar[str] = """
html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #16181d; color: #e6e8ee; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: flex; flex-direction: column; }
#plong-hud { height: 44px; min-height: 44px; padding: 0 14px; background: #1c1f26; border-bottom: 1px solid rgba(255, 255, 255, 0.09); display: flex; align-items: center; justify-content: space-between; gap: 12px; font-size: 12px; user-select: none; box-sizing: border-box; }
.hud-group { display: flex; align-items: center; gap: 10px; min-width: 0; }
.stage-badge { background: linear-gradient(135deg, #2563eb, #0ea5e9); color: #fff; font-weight: 600; padding: 3px 9px; border-radius: 999px; font-size: 11px; letter-spacing: 0.2px; white-space: nowrap; }
.hud-title { font-weight: 600; color: #f4f6fb; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 220px; }
.hud-metrics { color: #9ba3b4; white-space: nowrap; }
.view-tabs { display: flex; align-items: center; background: #111318; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 7px; padding: 2px; gap: 2px; }
.view-tab { background: transparent; border: none; color: #a5adbe; font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 5px; cursor: pointer; transition: background 0.15s ease, color 0.15s ease; }
.view-tab:hover { color: #fff; }
.view-tab.active { background: #2f3542; color: #fff; }
.hud-toggle { display: inline-flex; align-items: center; gap: 5px; color: #c7cdd9; cursor: pointer; white-space: nowrap; }
.hud-toggle.disabled { opacity: 0.4; cursor: default; }
.swatch { display: inline-block; width: 10px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 3px; }
.swatch-syn { background: #38bdf8; }
.swatch-hom { background: #f59e0b; }
.hud-note { color: #fbbf24; font-size: 11px; white-space: nowrap; }
.plong-seq-actions { display: flex; gap: 6px; padding: 8px 0 4px; }
.plong-copy-btn { flex: 1; background: rgba(56, 189, 248, 0.16); color: #e0f2fe; border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 5px; padding: 5px 7px; font-size: 11px; font-weight: 600; cursor: pointer; transition: background 0.15s ease; }
.plong-copy-btn:hover { background: rgba(56, 189, 248, 0.28); }
.plong-copy-btn.copied { background: rgba(34, 197, 94, 0.28); border-color: rgba(34, 197, 94, 0.55); color: #dcfce7; }
#cosmo-root { position: relative; flex: 1; width: 100%; height: calc(100vh - 44px); min-height: 0; overflow: hidden; }
#cosmo-root.wrapper { position: relative; height: calc(100vh - 44px) !important; width: 100%; overflow: hidden; }
.empty-state { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #9ba3b4; font-size: 14px; }
"""
    _VIEWER_JS: ClassVar[str] = """
const esmUrl = URL.createObjectURL(new Blob([ESM_SOURCE], { type: "text/javascript" }));
const cosmoMod = await import(esmUrl); URL.revokeObjectURL(esmUrl);
const rootEl = document.getElementById("cosmo-root"), tabsEl = document.getElementById("view-tabs");
const homToggle = document.getElementById("hom-toggle"), homWrap = document.getElementById("hom-wrap"), countsEl = document.getElementById("view-counts");
function b64ToBytes(b64) {
  if (!b64) return null;
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function b64ToU32(b64) { const b = b64ToBytes(b64); return b ? new Uint32Array(b.buffer, b.byteOffset, b.byteLength >>> 2) : null; }
async function gunzipLines(b64) {
  if (!b64) return [];
  const txt = await new Response(new Blob([b64ToBytes(b64)]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
  return txt ? txt.split("\\n") : [];
}
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return; }
  const ta = document.createElement("textarea"); ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
}
const [AA_SEQS, DNA_SEQS] = await Promise.all([gunzipLines(PAYLOAD.aa_gz_b64), gunzipLines(PAYLOAD.dna_gz_b64)]);
function createModel(initialState) {
  const state = Object.assign({}, initialState), listeners = new Map();
  return {
    get(key) { return state[key]; },
    set(key, val) { state[key] = val; const s = listeners.get(`change:${key}`); if (s) s.forEach((fn) => fn()); },
    save_changes() {},
    on(ev, fn) { if (!listeners.has(ev)) listeners.set(ev, new Set()); listeners.get(ev).add(fn); },
    off(ev, fn) { const s = listeners.get(ev); if (s) s.delete(fn); },
  };
}
let activeView = PAYLOAD.default_view, showHomology = true, activeCleanup = null, mountToken = 0;
function updateHud() {
  const view = PAYLOAD.views[activeView]; if (!view) return;
  for (const btn of tabsEl.querySelectorAll(".view-tab")) btn.classList.toggle("active", btn.dataset.view === activeView);
  const synLbl = document.getElementById("syn-label"), homLbl = document.getElementById("hom-label");
  if (synLbl && view.primary_label) synLbl.textContent = view.primary_label;
  if (homLbl && view.secondary_label) homLbl.textContent = view.secondary_label;
  homToggle.disabled = !view.has_homology; homWrap.classList.toggle("disabled", !view.has_homology);
  const linkCount = (showHomology && view.has_homology) ? view.n_links : view.n_links_synteny;
  countsEl.textContent = `${view.n_points.toLocaleString()} nodes · ${linkCount.toLocaleString()} links`;
}
async function mountView(viewKey, includeHom) {
  const token = ++mountToken; activeView = viewKey; showHomology = includeHom; updateHud();
  if (activeCleanup) { try { activeCleanup(); } catch (_) {} activeCleanup = null; }
  rootEl.innerHTML = ""; rootEl.classList.remove("wrapper");
  const view = PAYLOAD.views[viewKey];
  if (!view || view.n_points === 0) { rootEl.innerHTML = '<div class="empty-state">No nodes in selected graph view.</div>'; return; }
  const pts = b64ToBytes(view.points_b64), lnks = b64ToBytes((includeHom && view.has_homology) ? view.links_all_b64 : view.links_synteny_b64);
  const aaIds = b64ToU32(view.aa_ids_b64), dnaIds = b64ToU32(view.dna_ids_b64); let clickedIdx = null;
  const model = createModel(Object.assign(
    {
      background_color: "#16181d", space_size: 4096, random_seed: 42, scale_points_on_zoom: true,
      show_dynamic_labels: false, show_top_labels: false, show_hovered_point_label: true,
      fit_view_on_init: true, fit_view_delay: 900, fit_view_padding: 0.08,
      point_size_range: [2.5, 9.0], link_width_scale: 0.35, simulation_repulsion: 1.6,
      simulation_gravity: 0.12, simulation_link_distance: 12.0, simulation_link_spring: 0.5,
      simulation_friction: 0.85, _ipc_points: pts, _ipc_links: lnks,
    },
    view.config,
  ));

  function makeCopyBtn(kind, label, seq) {
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "plong-copy-btn"; btn.dataset.seqCopy = kind; btn.textContent = label;
    btn.addEventListener("click", async () => {
      await copyText(seq);
      btn.textContent = `Copied ${kind.toUpperCase()} ✓`; btn.classList.add("copied");
      setTimeout(() => { btn.textContent = label; btn.classList.remove("copied"); }, 1200);
    });
    return btn;
  }
  function injectSeqButtons() {
    if (clickedIdx == null) return;
    const header = rootEl.querySelector(".point-info-panel .point-info-header");
    if (!header || !header.parentElement || header.parentElement.querySelector(".plong-seq-actions")) return;
    const aa = (aaIds && clickedIdx < aaIds.length) ? (AA_SEQS[aaIds[clickedIdx]] || "") : "";
    const dna = (dnaIds && clickedIdx < dnaIds.length) ? (DNA_SEQS[dnaIds[clickedIdx]] || "") : "";
    if (!aa && !dna) return;
    const bar = document.createElement("div"); bar.className = "plong-seq-actions";
    if (aa) bar.appendChild(makeCopyBtn("aa", `Copy AA (${aa.length})`, aa));
    if (dna) bar.appendChild(makeCopyBtn("dna", `Copy DNA (${dna.length})`, dna));
    header.insertAdjacentElement("afterend", bar);
  }

  model.on("change:clicked_point_index", () => { clickedIdx = model.get("clicked_point_index"); injectSeqButtons(); });
  const observer = new MutationObserver(() => injectSeqButtons());
  observer.observe(rootEl, { childList: true, subtree: true });

  const cleanup = await cosmoMod.default.render({ model, el: rootEl });
  if (token !== mountToken) { observer.disconnect(); try { cleanup?.(); } catch (_) {} return; }
  activeCleanup = () => { observer.disconnect(); cleanup?.(); };
}

for (const key of PAYLOAD.view_order) {
  const btn = document.createElement("button");
  btn.type = "button"; btn.className = "view-tab"; btn.dataset.view = key; btn.textContent = PAYLOAD.views[key].label;
  btn.addEventListener("click", () => { if (key !== activeView) mountView(key, showHomology); });
  tabsEl.appendChild(btn);
}
homToggle.addEventListener("change", () => { mountView(activeView, homToggle.checked); });
try { await mountView(activeView, showHomology); } finally {
  if (window.location.protocol.startsWith("http")) {
    try { navigator.sendBeacon("/__plong_ready", "1"); }
    catch (_) { fetch("/__plong_ready", { method: "POST" }).catch(() => {}); }
  }
}
"""

    mode: Literal[
        "auto",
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
    ] = "auto"
    min_similarity: float | None = None
    include_homology: bool = True
    max_ring_orfs: int = 50_000
    point_color_by: str | None = None
    point_size_by: str | None = None
    point_label_by: str = "labels"
    link_color_by: str = "kinds"
    link_width_by: str = "weights"

    @staticmethod
    def _escape_for_script(text: str) -> str:
        return text.replace("</", "<\\/").replace("<!--", "<\\!--")

    @staticmethod
    def _pack_seqs_gzip_b64(seqs: Seqs[Any]) -> str:
        if len(seqs) == 0:
            return ""
        raw = bytes(seqs.seqs)
        lines = "\n".join(
            raw[o : o + ln].decode("ascii", errors="replace")
            for o, ln in zip(seqs.offsets.tolist(), seqs.lengths.tolist(), strict=True)
        )
        return base64.b64encode(gzip.compress(lines.encode("ascii"), compresslevel=6)).decode("ascii")

    @staticmethod
    def _batches_to_arrow(
        points: PanPoints | PlasmidPoints,
        links: PanLinks | PlasmidLinks,
    ) -> tuple[pa.Table, pa.Table]:
        p_tbl = pa.table(points)
        l_tbl = pa.table(links)

        p_label_idx = p_tbl.schema.get_field_index("labels")
        if p_label_idx >= 0:
            p_tbl = p_tbl.set_column(
                p_label_idx,
                "labels",
                pa.array(points.labels.astype(str), type=pa.string()),
            )
        l_kind_idx = l_tbl.schema.get_field_index("kinds")
        if l_kind_idx >= 0:
            l_tbl = l_tbl.set_column(
                l_kind_idx,
                "kinds",
                pa.array(links.kinds.astype(str), type=pa.string()),
            )
        return p_tbl, l_tbl

    @staticmethod
    def _table_to_ipc_bytes(table: pa.Table) -> bytes:
        norm = table
        for i, fld in enumerate(norm.schema):
            if pa.types.is_int64(fld.type) or pa.types.is_uint64(fld.type):
                norm = norm.set_column(i, fld.name, norm.column(i).cast(pa.int32()))
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, norm.schema) as writer:
            writer.write_table(norm)
        return sink.getvalue().to_pybytes()

    @classmethod
    def load_target(
        cls,
        target: VizTarget,
    ) -> tuple[
        PanPlasmids | Genomes | PlasmidComparisons | PlasmidClusters | SearchHits | QuotientGraphs | QuotientGraph, str
    ]:
        r"""Resolve a `.bacz` path (via [`Archive.load`][plong.io.Archive.load]) or in-memory object.

        Args:
            target: Path to a Stage-1/2/3/4/Quotient `.bacz` archive or an already-loaded batch/graph.

        Returns:
            Tuple `(obj, title)` where `obj` is the resolved `baclib`/`plong` container and `title` is a display name.
        """
        if isinstance(target, (str, Path)):
            is_in = Archive.is_stdin(target)
            obj: Any = Archive.load(target)
            title = "stdin" if is_in else Path(target).name
        else:
            obj = target
            title = type(target).__name__

        if not isinstance(
            obj, (PanPlasmids, Genomes, PlasmidComparisons, PlasmidClusters, SearchHits, QuotientGraphs, QuotientGraph)
        ):
            raise TypeError(
                f"Unsupported object type for visualization: {type(obj).__name__}; "
                "expected Genomes, PanPlasmids, PlasmidComparisons, PlasmidClusters, SearchHits, QuotientGraphs, or QuotientGraph."
            )
        return obj, title

    def _make_view_spec(
        self,
        key: str,
        label: str,
        points: PanPoints | PlasmidPoints,
        links: PanLinks | PlasmidLinks,
        *,
        default_color_by: str,
        default_size_by: str,
        aa_ids: Types.UInt32Array = Types.EMPTY_U32,
        dna_ids: Types.UInt32Array = Types.EMPTY_U32,
    ) -> VizViewSpec:
        p_tbl, l_tbl = self._batches_to_arrow(points, links)
        return VizViewSpec(
            key=key,
            label=label,
            points=p_tbl,
            links=l_tbl,
            point_color_by=self.point_color_by or default_color_by,
            point_size_by=self.point_size_by or default_size_by,
            point_label_by=self.point_label_by,
            link_color_by=self.link_color_by,
            link_width_by=self.link_width_by,
            aa_ids=aa_ids,
            dna_ids=dna_ids,
        )

    def inspect(self, target: VizTarget, *, title: str | None = None) -> VizInspection:
        r"""Detect the stage of `target` and build all applicable Arrow graph views.

        Args:
            target: Path to any `plong` `.bacz` archive or an in-memory `Genomes`, `PanPlasmids`,
                `PlasmidComparisons`, `PlasmidClusters`, `SearchHits`, `QuotientGraph(s)`, or
                [`VizInspection`][plong.viz.VizInspection].
            title: Optional display title override (defaults to filename or container class name).

        Returns:
            [`VizInspection`][plong.viz.VizInspection] containing detected stage metadata and view tables.

        Raises:
            TypeError: If `target` is not a supported archive or batch type.
            ValueError: If `self.mode` is incompatible with the detected stage.
        """
        if isinstance(target, VizInspection):
            return target
        obj, resolved_title = self.load_target(target)
        disp_title = resolved_title if title is None else title
        notes: list[str] = []

        if isinstance(obj, SearchHits):
            if self.mode not in ("auto", "hits"):
                raise ValueError(f"Mode {self.mode!r} is not supported for SearchHits.")
            hit_spec = self._make_view_spec(
                "hits",
                f"Search Hits ({len(obj)})",
                *GraphTables.from_search(obj, min_similarity=self.min_similarity),
                default_color_by="community_ids",
                default_size_by="lengths_bp",
            )
            return VizInspection(
                stage="search",
                stage_badge="Search · SearchHits",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={
                    "n_matched_queries": len(obj.hit_query_indices),
                    "n_plasmid_matches": len(obj.plasmid_query_indices),
                    "n_hits": len(obj),
                },
                default_view="hits",
                views={"hits": hit_spec},
            )

        if self.mode == "hits":
            raise ValueError("Mode 'hits' requires a SearchHits database.")

        if isinstance(obj, PlasmidClusters):
            if self.mode not in ("auto", "communities", "subtypes", "outbreaks"):
                raise ValueError(f"Mode {self.mode!r} is not supported for Stage-4 PlasmidClusters.")
            s4_order: list[Literal["communities", "subtypes", "outbreaks"]] = (
                ["communities", "subtypes", "outbreaks"] if self.mode == "auto" else [self.mode]
            )
            s4_color = {"communities": "community_ids", "subtypes": "subtype_ids", "outbreaks": "outbreak_ids"}
            s4_lbl = {
                "communities": f"Communities ({len(obj)})",
                "subtypes": f"Subtypes ({obj.num_subtypes})",
                "outbreaks": f"Outbreaks ({obj.num_outbreaks})",
            }
            s4_views: dict[str, VizViewSpec] = {
                vk: self._make_view_spec(
                    vk,
                    s4_lbl[vk],
                    *GraphTables.from_clusters(obj, mode=vk),
                    default_color_by=s4_color[vk],
                    default_size_by="lengths_bp",
                )
                for vk in s4_order
            }
            return VizInspection(
                stage="stage4",
                stage_badge="Stage 4 · PlasmidClusters",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={
                    "n_plasmids": obj.num_plasmids,
                    "n_communities": len(obj),
                    "n_subtypes": obj.num_subtypes,
                    "n_outbreaks": obj.num_outbreaks,
                },
                default_view=s4_order[0],
                views=s4_views,
            )

        if self.mode in ("communities", "subtypes", "outbreaks"):
            raise ValueError(f"Mode {self.mode!r} requires a Stage-4 PlasmidClusters database.")

        if isinstance(obj, PlasmidComparisons):
            if self.mode not in ("auto", "backbone", "cargo", "outbreak"):
                raise ValueError(f"Mode {self.mode!r} is not supported for Stage-3 PlasmidComparisons.")
            s3_order: list[Literal["backbone", "cargo", "outbreak"]] = (
                ["backbone", "cargo", "outbreak"] if self.mode == "auto" else [self.mode]
            )
            bb_s = 0.25 if self.min_similarity is None else float(self.min_similarity)
            cg_s = 0.15 if self.min_similarity is None else float(self.min_similarity)
            s3_lbl = {
                "backbone": f"Backbone (≥{bb_s:.2f})",
                "cargo": f"Cargo (≥{cg_s:.2f})",
                "outbreak": "Outbreak (≤15 SNPs)",
            }
            s3_views: dict[str, VizViewSpec] = {
                vk: self._make_view_spec(
                    vk,
                    s3_lbl[vk],
                    *GraphTables.from_comparisons(obj, mode=vk, min_similarity=self.min_similarity),
                    default_color_by="degrees",
                    default_size_by="lengths_bp",
                )
                for vk in s3_order
            }
            return VizInspection(
                stage="stage3",
                stage_badge="Stage 3 · PlasmidComparisons",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={"n_plasmids": obj.num_plasmids, "n_pairs": len(obj)},
                default_view=s3_order[0],
                views=s3_views,
            )

        if self.mode in ("backbone", "cargo", "outbreak"):
            raise ValueError(f"Mode {self.mode!r} requires a Stage-3 PlasmidComparisons database.")

        if isinstance(obj, PanPlasmids):
            eff_sim = 0.70 if self.min_similarity is None else float(self.min_similarity)
            if self.mode == "auto":
                order: list[Literal["pan", "collapsed", "constellation", "plasmids"]] = [
                    "pan",
                    "collapsed",
                    "constellation",
                ]
                if obj.total_nodes <= self.max_ring_orfs:
                    order.append("plasmids")
                else:
                    notes.append(f"Skipped plasmid rings ({obj.total_nodes:,} > {self.max_ring_orfs:,} ORFs)")
                default_view = "pan"
            else:
                order = [self.mode]
                default_view = self.mode

            labels_map = {
                "pan": "Pan-Graph",
                "collapsed": f"Collapsed ({eff_sim:.2f})",
                "constellation": f"Constellation ({eff_sim:.2f})",
                "plasmids": "Plasmid Rings",
            }
            prot_rep = np.zeros(obj.num_proteins, dtype=np.uint32)
            if obj.num_alleles > 0 and obj.num_proteins > 0:
                prot_rep[obj.allele_protein_ids[::-1]] = np.arange(obj.num_alleles - 1, -1, -1, dtype=np.uint32)
            views: dict[str, VizViewSpec] = {}
            for vk in order:
                pts, lnk = GraphTables.from_pan(
                    obj,
                    mode=vk,
                    min_similarity=eff_sim,
                    include_homology=self.include_homology,
                )
                if vk == "plasmids":
                    v_aa, v_dna = obj.active_protein_ids, obj.active_allele_ids
                elif vk == "pan":
                    v_aa, v_dna = np.arange(obj.num_proteins, dtype=np.uint32), prot_rep
                elif vk == "constellation":
                    m_pl = len(obj)
                    rep_aa = pts.protein_ids[m_pl:]
                    rep_dna = (
                        prot_rep[rep_aa]
                        if (len(rep_aa) > 0 and len(prot_rep) > 0)
                        else np.zeros(len(rep_aa), dtype=np.uint32)
                    )
                    pad = np.full(m_pl, np.uint32(self._NO_SEQ_ID), dtype=np.uint32)
                    v_aa = np.concatenate([pad, rep_aa]) if len(pts) > 0 else Types.EMPTY_U32
                    v_dna = np.concatenate([pad, rep_dna]) if len(pts) > 0 else Types.EMPTY_U32
                else:
                    v_aa = pts.protein_ids
                    v_dna = prot_rep[v_aa] if (len(v_aa) > 0 and len(prot_rep) > 0) else Types.EMPTY_U32
                views[vk] = self._make_view_spec(
                    vk,
                    labels_map[vk],
                    pts,
                    lnk,
                    default_color_by="plasmid_ids" if vk == "plasmids" else "conservations",
                    default_size_by="lengths_aa" if vk == "plasmids" else "plasmid_counts",
                    aa_ids=v_aa,
                    dna_ids=v_dna,
                )
            return VizInspection(
                stage="stage2",
                stage_badge="Stage 2 · PanPlasmids",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={
                    "n_plasmids": len(obj),
                    "n_orfs": obj.total_nodes,
                    "n_alleles": obj.num_alleles,
                    "n_proteins": obj.num_proteins,
                    "homology_nnz": obj.homology.nnz,
                },
                default_view=default_view,
                views=views,
                notes=tuple(notes),
                aa_seqs=obj.proteins,
                dna_seqs=obj.alleles.to_seqs(),
            )

        if isinstance(obj, Genomes):
            if self.mode == "collapsed":
                raise ValueError(
                    "Mode 'collapsed' requires a Stage-2 PanPlasmids database; run `plong compact` first "
                    "or use `--mode plasmids` / `--mode pan`."
                )
            if self.mode == "auto":
                if obj.total_nodes <= self.max_ring_orfs:
                    g_order: tuple[str, ...] = ("plasmids", "pan")
                    default_view = "plasmids"
                else:
                    g_order = ("pan",)
                    default_view = "pan"
                    notes.append(f"Skipped plasmid rings ({obj.total_nodes:,} > {self.max_ring_orfs:,} ORFs)")
            else:
                g_order = (self.mode,)
                default_view = self.mode

            tables, uniq_prots, uniq_dna = GraphTables.from_genomes(
                obj, g_order, include_homology=self.include_homology
            )
            g_lbl = {"plasmids": "Plasmid Rings", "pan": "Exact Pan-Graph", "constellation": "Constellation"}
            g_views: dict[str, VizViewSpec] = {
                vk: self._make_view_spec(
                    vk,
                    g_lbl[vk],
                    tables[vk][0],
                    tables[vk][1],
                    default_color_by=(
                        "plasmid_ids"
                        if vk == "plasmids"
                        else ("conservations" if vk == "constellation" else "plasmid_counts")
                    ),
                    default_size_by="lengths_aa" if vk == "plasmids" else "plasmid_counts",
                    aa_ids=tables[vk][2],
                    dna_ids=tables[vk][3],
                )
                for vk in g_order
            }
            return VizInspection(
                stage="stage1",
                stage_badge="Stage 1 · Genomes",
                batch_type=type(obj).__name__,
                title=disp_title,
                summary_metrics={
                    "n_plasmids": len(obj),
                    "n_orfs": obj.total_nodes,
                    "n_circular": int(np.count_nonzero(obj.circular)) if len(obj) > 0 else 0,
                    "total_bp": int(np.sum(obj.lengths_bp)) if len(obj) > 0 else 0,
                },
                default_view=default_view,
                views=g_views,
                notes=tuple(notes),
                aa_seqs=uniq_prots,
                dna_seqs=uniq_dna,
            )

        if self.mode in ("plasmids", "constellation"):
            raise ValueError(f"Mode {self.mode!r} is not supported for a collapsed QuotientGraph.")
        q_spec = self._make_view_spec(
            "quotient",
            "Quotient Graph",
            *GraphTables.from_quotient(obj),
            default_color_by="plasmid_counts",
            default_size_by="plasmid_counts",
        )
        return VizInspection(
            stage="quotient",
            stage_badge="Quotient · QuotientGraph",
            batch_type=type(obj).__name__,
            title=disp_title,
            summary_metrics={"n_groups": q_spec.points.num_rows, "n_links": q_spec.links.num_rows},
            default_view="quotient",
            views={"quotient": q_spec},
        )

    def to_arrow(self, target: VizTarget) -> tuple[pa.Table, pa.Table]:
        r"""Export the primary resolved view of `target` as Apache Arrow `(points, links)` tables.

        Args:
            target: Supported `.bacz` path or in-memory `plong` / `baclib` batch.

        Returns:
            Tuple `(points_table, links_table)` of `pyarrow.Table` objects.
        """
        insp = self.inspect(target)
        spec = insp.views[insp.default_view]
        return spec.points, spec.links

    def write_parquet(
        self,
        target: VizTarget,
        output_dir: str | Path,
        *,
        prefix: str = "pan",
    ) -> tuple[Path, Path]:
        r"""Write `<prefix>_points.parquet` and `<prefix>_links.parquet` for the primary view.

        Args:
            target: Supported `.bacz` path or in-memory `plong` / `baclib` batch.
            output_dir: Destination directory (created if missing).
            prefix: Filename stem prefix (defaults to `"pan"`).

        Returns:
            Tuple `(points_path, links_path)` pointing to the written Parquet files.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        p_tbl, l_tbl = self.to_arrow(target)
        p_path, l_path = out_dir / f"{prefix}_points.parquet", out_dir / f"{prefix}_links.parquet"
        pq.write_table(p_tbl, p_path)
        pq.write_table(l_tbl, l_path)
        return p_path, l_path

    def widget(self, target: VizTarget, **cosmo_kwargs: Any) -> Any:
        r"""Create an interactive Cosmograph notebook widget for the primary view of `target`.

        Args:
            target: Supported `.bacz` path or in-memory `plong` / `baclib` batch.
            **cosmo_kwargs: Optional Cosmograph layout or style keyword overrides.

        Returns:
            Interactive `cosmograph.widget.Cosmograph` widget instance.
        """
        insp = self.inspect(target)
        spec = insp.views[insp.default_view]
        p_df = spec.points.to_pandas()
        l_df = spec.links.to_pandas()
        params: dict[str, Any] = {
            "point_id_by": "ids",
            "point_index_by": "ids",
            "point_color_by": spec.point_color_by,
            "point_size_by": spec.point_size_by,
            "point_label_by": spec.point_label_by,
            "link_source_by": "sources",
            "link_source_index_by": "sources",
            "link_target_by": "targets",
            "link_target_index_by": "targets",
            "link_color_by": spec.link_color_by,
            "link_width_by": spec.link_width_by,
        }
        params.update(cosmo_kwargs)
        return cosmo(points=p_df, links=l_df, **params)

    def _build_html_from_inspection(self, insp: VizInspection, **cosmo_kwargs: Any) -> str:
        views_payload: dict[str, Any] = {}
        for key, spec in insp.views.items():
            pts_b64 = base64.b64encode(self._table_to_ipc_bytes(spec.points)).decode("ascii")
            links_tbl = spec.links
            if links_tbl.num_rows > 0:
                is_hom = np.array(
                    [k in ("homology", "contain", "cargo") for k in links_tbl["kinds"].to_pylist()], dtype=np.bool_
                )
                has_hom = bool(np.any(is_hom))
                color_col = pa.array(
                    [self._HOMOLOGY_COLOR if h else self._SYNTENY_COLOR for h in is_hom.tolist()], type=pa.string()
                )
            else:
                is_hom, has_hom, color_col = Types.EMPTY_BOOL, False, pa.array([], type=pa.string())
            links_colored = links_tbl.append_column("_link_color", color_col)
            lnk_all_b64 = base64.b64encode(self._table_to_ipc_bytes(links_colored)).decode("ascii")
            if has_hom:
                syn_tbl = links_colored.filter(pa.array(~is_hom))
                lnk_syn_b64, n_syn = (
                    base64.b64encode(self._table_to_ipc_bytes(syn_tbl)).decode("ascii"),
                    syn_tbl.num_rows,
                )
            else:
                lnk_syn_b64, n_syn = lnk_all_b64, links_colored.num_rows

            eff_link_color_by = "_link_color" if spec.link_color_by == "kinds" else spec.link_color_by
            cfg: dict[str, Any] = {
                "point_id_by": "ids",
                "point_index_by": "ids",
                "point_color_by": spec.point_color_by,
                "point_size_by": spec.point_size_by,
                "point_label_by": spec.point_label_by,
                "link_source_by": "sources",
                "link_source_index_by": "sources",
                "link_target_by": "targets",
                "link_target_index_by": "targets",
                "link_color_by": eff_link_color_by,
                "link_width_by": spec.link_width_by,
                "disable_link_color_legend": eff_link_color_by == "_link_color",
            }
            if spec.point_color_by == "conservations":
                cfg["point_color_palette"] = list(self._CONSERVATION_PALETTE)
            cfg.update(cosmo_kwargs)
            if key == "constellation":
                p_lbl, s_lbl = "backbone", "cargo"
            elif key == "communities":
                p_lbl, s_lbl = "community", "contain"
            elif key == "subtypes":
                p_lbl, s_lbl = "subtype", "community"
            elif key == "outbreaks":
                p_lbl, s_lbl = "outbreak", "subtype"
            elif key == "backbone":
                p_lbl, s_lbl = "backbone", "contain"
            elif key == "hits":
                p_lbl, s_lbl = "plasmid hit", "mobile hit"
            elif key in ("cargo", "outbreak"):
                p_lbl, s_lbl = ("outbreak" if key == "outbreak" else "backbone"), "cargo"
            else:
                p_lbl, s_lbl = "synteny", "homology"
            views_payload[key] = {
                "label": spec.label,
                "primary_label": p_lbl,
                "secondary_label": s_lbl,
                "n_points": spec.points.num_rows,
                "n_links": spec.links.num_rows,
                "n_links_synteny": n_syn,
                "has_homology": has_hom,
                "points_b64": pts_b64,
                "links_all_b64": lnk_all_b64,
                "links_synteny_b64": lnk_syn_b64,
                "aa_ids_b64": (
                    base64.b64encode(np.ascontiguousarray(spec.aa_ids, dtype="<u4").tobytes()).decode("ascii")
                    if len(spec.aa_ids) > 0
                    else ""
                ),
                "dna_ids_b64": (
                    base64.b64encode(np.ascontiguousarray(spec.dna_ids, dtype="<u4").tobytes()).decode("ascii")
                    if len(spec.dna_ids) > 0
                    else ""
                ),
                "config": cfg,
            }

        payload = {
            "stage": insp.stage,
            "stage_badge": insp.stage_badge,
            "title": insp.title,
            "default_view": insp.default_view,
            "view_order": list(insp.views.keys()),
            "aa_gz_b64": self._pack_seqs_gzip_b64(insp.aa_seqs),
            "dna_gz_b64": self._pack_seqs_gzip_b64(insp.dna_seqs),
            "views": views_payload,
        }
        esm_json = self._escape_for_script(json.dumps(str(Cosmograph._esm)))
        payload_json = self._escape_for_script(json.dumps(payload, separators=(",", ":")))
        cosmo_css = str(Cosmograph._css).replace("</style", "<\\/style")
        metric_text = " · ".join(
            f"{k.replace('n_', '')}: {v:,}" if isinstance(v, int) else f"{k}: {v}"
            for k, v in insp.summary_metrics.items()
        )
        note_html = f'<span class="hud-note">{html.escape(" | ".join(insp.notes))}</span>' if insp.notes else ""
        safe_title, safe_badge, safe_metrics = (
            html.escape(insp.title),
            html.escape(insp.stage_badge),
            html.escape(metric_text),
        )

        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>plong viz — {safe_title}</title>\n"
            f"<style>{cosmo_css}\n{self._HUD_CSS}</style>\n"
            "</head>\n<body>\n"
            '<header id="plong-hud">\n'
            '  <div class="hud-group">\n'
            f'    <span class="stage-badge">{safe_badge}</span>\n'
            f'    <span class="hud-title" title="{safe_title}">{safe_title}</span>\n'
            f'    <span class="hud-metrics">{safe_metrics}</span>\n'
            "  </div>\n"
            '  <div class="hud-group">\n'
            '    <div id="view-tabs" class="view-tabs"></div>\n'
            '    <span class="hud-metrics"><span class="swatch swatch-syn"></span>'
            '<span id="syn-label">synteny</span></span>\n'
            '    <label id="hom-wrap" class="hud-toggle">'
            '<input id="hom-toggle" type="checkbox" checked>'
            '<span class="swatch swatch-hom"></span><span id="hom-label">homology</span></label>\n'
            '    <span id="view-counts" class="hud-metrics"></span>\n'
            f"    {note_html}\n"
            "  </div>\n"
            "</header>\n"
            '<div id="cosmo-root"></div>\n'
            '<script type="module">\n'
            f"const ESM_SOURCE = {esm_json};\n"
            f"const PAYLOAD = {payload_json};\n"
            f"{self._VIEWER_JS}\n"
            "</script>\n</body>\n</html>\n"
        )

    def to_html(
        self,
        target: VizTarget,
        output: str | Path | None = None,
        *,
        title: str | None = None,
        **cosmo_kwargs: Any,
    ) -> str:
        r"""Build a self-contained single-file Cosmograph WebGL HTML viewer for `target`.

        Args:
            target: Supported `.bacz` path or in-memory `plong` / `baclib` batch.
            output: Optional `.html` path to write on disk.
            title: Optional header title override.
            **cosmo_kwargs: Optional Cosmograph configuration overrides.

        Returns:
            Rendered UTF-8 HTML document string.
        """
        insp = self.inspect(target, title=title)
        doc = self._build_html_from_inspection(insp, **cosmo_kwargs)
        if output is not None:
            out_path = Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(doc, encoding="utf-8")
        return doc

    def serve(
        self,
        target: VizTarget,
        *,
        output: str | Path | None = None,
        port: int = 0,
        open_browser: bool = True,
        keep_alive: bool = False,
        startup_timeout_s: float = 15.0,
        title: str | None = None,
        on_listen: Callable[[str], None] | None = None,
        **cosmo_kwargs: Any,
    ) -> dict[str, Any]:
        r"""Serve the interactive Cosmograph HTML viewer over `127.0.0.1` and optionally open a browser.

        Shuts down automatically once the browser renders the graph and posts its `/__plong_ready`
        beacon (unless `keep_alive=True`).

        Args:
            target: Supported `.bacz` path or in-memory `plong` / `baclib` batch.
            output: Optional path to also save the standalone `.html` file on disk.
            port: Localhost TCP port (`0` picks an unused ephemeral port).
            open_browser: Whether to open the served URL in the default browser.
            keep_alive: Keep serving until `Ctrl+C` instead of exiting after initial load.
            startup_timeout_s: Maximum seconds to wait for the browser readiness beacon.
            title: Optional header title override.
            on_listen: Optional callback invoked with `http://127.0.0.1:<port>/` once listening.
            **cosmo_kwargs: Optional Cosmograph configuration overrides.

        Returns:
            Summary dictionary with `url`, `port`, `ready_received`, `detected_stage`, `batch_type`,
            `default_view`, `views`, `n_points`, `n_links`, and `html_output`.
        """
        insp = self.inspect(target, title=title)
        doc = self._build_html_from_inspection(insp, **cosmo_kwargs)
        out_str: str | None = None
        if output is not None:
            out_path = Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(doc, encoding="utf-8")
            out_str = str(out_path)

        server = _VizHttpServer(("127.0.0.1", int(port)), doc.encode("utf-8"))
        actual_port = int(server.server_address[1])
        url = f"http://127.0.0.1:{actual_port}/"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            if on_listen is not None:
                on_listen(url)
            if open_browser:
                webbrowser.open(url)
            if keep_alive:
                try:
                    while True:
                        time.sleep(0.25)
                except KeyboardInterrupt:
                    pass
            else:
                if server.ready_event.wait(timeout=max(float(startup_timeout_s), 0.1)):
                    time.sleep(0.15)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        spec = insp.views[insp.default_view]
        return {
            "url": url,
            "port": actual_port,
            "ready_received": server.ready_event.is_set(),
            "detected_stage": insp.stage,
            "batch_type": insp.batch_type,
            "default_view": insp.default_view,
            "views": list(insp.views.keys()),
            "n_points": spec.points.num_rows,
            "n_links": spec.links.num_rows,
            "html_output": out_str,
        }

    def __call__(self, target: VizTarget, **cosmo_kwargs: Any) -> Any:
        r"""Alias for [`widget`][plong.viz.Visualizer.widget]."""
        return self.widget(target, **cosmo_kwargs)
