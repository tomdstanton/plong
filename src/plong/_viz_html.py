r"""Internal standalone Cosmograph WebGL HTML bundler and ephemeral localhost server for `plong.viz`."""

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
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np
import pyarrow as pa
from baclib.seq.models import Seqs
from baclib.types import Types
from cosmograph.widget import Cosmograph

from plong.tables import TableLinkInfo


class _VizRequestHandler(http.server.BaseHTTPRequestHandler):
    r"""Quiet single-page HTTP handler serving the standalone Cosmograph viewer and readiness beacon."""

    def do_GET(self) -> None:
        srv = self.server
        assert isinstance(srv, _VizHttpServer)
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html", "/favicon.svg", "/favicon.ico"):
            is_fav = path in ("/favicon.svg", "/favicon.ico")
            body = _VizHtml.FAVICON_SVG.encode("utf-8") if is_fav else srv.html_bytes
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml" if is_fav else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if not is_fav:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            if not is_fav:
                srv.served_event.set()
            return
        if path == "/__plong_ready":
            srv.ready_event.set()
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


@final
class _VizHtml:
    r"""Static namespace encapsulating standalone HTML bundling, CSS/JS assets, and localhost serving."""

    SYNTENY_COLOR: ClassVar[str] = "#38bdf8"
    HOMOLOGY_COLOR: ClassVar[str] = "rgba(245, 158, 11, 0.32)"
    CONSERVATION_PALETTE: ClassVar[list[str]] = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6"]
    FAVICON_SVG: ClassVar[str] = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'class="lucide lucide-circles-small preview-icon">'
        "<style>svg{color:#000}@media (prefers-color-scheme:dark){svg{color:#fff}}</style>"
        '<path d="M13.563 18.896a6 6 0 1 1-8.459-8.459"/><circle cx="15" cy="9" r="6"/></svg>'
    )
    FAVICON_DATA_URI: ClassVar[str] = "data:image/svg+xml;base64," + base64.b64encode(
        FAVICON_SVG.encode("utf-8")
    ).decode("ascii")
    HUD_LOGO_SVG: ClassVar[str] = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'class="hud-logo" aria-hidden="true">'
        '<path d="M13.563 18.896a6 6 0 1 1-8.459-8.459"/><circle cx="15" cy="9" r="6"/></svg>'
    )
    VIEW_EDGE_LABELS: ClassVar[dict[str, tuple[str, str]]] = {
        "constellation": ("backbone", "cargo"),
        "communities": ("community", "contain"),
        "subtypes": ("subtype", "community"),
        "outbreaks": ("outbreak", "subtype"),
        "backbone": ("backbone", "contain"),
        "hits": ("plasmid hit", "mobile hit"),
        "cargo": ("backbone", "cargo"),
        "outbreak": ("outbreak", "cargo"),
    }
    HUD_CSS: ClassVar[str] = """
html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #16181d; color: #e6e8ee; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: flex; flex-direction: column; }
#plong-hud { height: 44px; min-height: 44px; padding: 0 14px; background: #1c1f26; border-bottom: 1px solid rgba(255, 255, 255, 0.09); display: flex; align-items: center; justify-content: space-between; gap: 12px; font-size: 12px; user-select: none; box-sizing: border-box; }
.hud-group { display: flex; align-items: center; gap: 10px; min-width: 0; }
.hud-logo { width: 18px; height: 18px; flex-shrink: 0; color: #38bdf8; }
.kind-badge { background: linear-gradient(135deg, #2563eb, #0ea5e9); color: #fff; font-weight: 600; padding: 3px 9px; border-radius: 999px; font-size: 11px; letter-spacing: 0.2px; white-space: nowrap; }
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
.plong-ann-card { background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 6px; padding: 8px 9px; margin: 8px 0 4px; font-size: 11.5px; line-height: 1.4; }
.plong-ann-desc { color: #f4f6fb; font-weight: 600; margin-bottom: 5px; word-break: break-word; }
.plong-ann-meta { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.plong-uniprot-badge { display: inline-flex; align-items: center; gap: 3px; background: rgba(37, 99, 235, 0.28); border: 1px solid rgba(56, 189, 248, 0.45); color: #bae6fd; text-decoration: none; font-weight: 600; font-size: 10.5px; padding: 2px 6px; border-radius: 4px; }
.plong-uniprot-badge:hover { background: rgba(37, 99, 235, 0.45); color: #fff; }
.plong-ann-pill { background: rgba(255, 255, 255, 0.07); color: #cbd5e1; font-size: 10.5px; padding: 2px 6px; border-radius: 4px; }
.plong-seq-actions { display: flex; gap: 6px; padding: 8px 0 4px; }
.plong-copy-btn { flex: 1; background: rgba(56, 189, 248, 0.16); color: #e0f2fe; border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 5px; padding: 5px 7px; font-size: 11px; font-weight: 600; cursor: pointer; transition: background 0.15s ease; }
.plong-copy-btn:hover { background: rgba(56, 189, 248, 0.28); }
.plong-copy-btn.copied { background: rgba(34, 197, 94, 0.28); border-color: rgba(34, 197, 94, 0.55); color: #dcfce7; }
#cosmo-root { position: relative; flex: 1; width: 100%; height: calc(100vh - 44px); min-height: 0; overflow: hidden; }
#cosmo-root.wrapper { position: relative; height: calc(100vh - 44px) !important; width: 100%; overflow: hidden; }
.empty-state { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #9ba3b4; font-size: 14px; }
"""
    VIEWER_JS: ClassVar[str] = """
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
async function gunzipText(b64) {
  if (!b64) return "";
  return await new Response(new Blob([b64ToBytes(b64)]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
}
async function gunzipLines(b64) { const txt = await gunzipText(b64); return txt ? txt.split("\\n") : []; }
async function gunzipJson(b64) { const txt = await gunzipText(b64); return txt ? JSON.parse(txt) : []; }
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return; }
  const ta = document.createElement("textarea"); ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
}
const [AA_SEQS, DNA_SEQS, AA_ANNS] = await Promise.all([
  gunzipLines(PAYLOAD.aa_gz_b64), gunzipLines(PAYLOAD.dna_gz_b64), gunzipJson(PAYLOAD.aa_ann_gz_b64),
]);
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
  function makeAnnCard(ann) {
    const [hitId, desc, score, ident, cov] = ann;
    if (!hitId && !desc) return null;
    const card = document.createElement("div"); card.className = "plong-ann-card";
    const descEl = document.createElement("div"); descEl.className = "plong-ann-desc";
    descEl.textContent = desc || "Annotated protein";
    card.appendChild(descEl);
    const meta = document.createElement("div"); meta.className = "plong-ann-meta";
    if (hitId && /^[A-Za-z0-9_.-]+$/.test(hitId)) {
      const link = document.createElement("a");
      link.className = "plong-uniprot-badge";
      link.setAttribute("href", `https://www.uniprot.org/uniprotkb/${encodeURIComponent(hitId)}`);
      link.setAttribute("target", "_blank");
      link.setAttribute("rel", "noopener noreferrer");
      link.textContent = `UniProt ${hitId} ↗`;
      meta.appendChild(link);
    }
    const addPill = (txt) => { const s = document.createElement("span"); s.className = "plong-ann-pill"; s.textContent = txt; meta.appendChild(s); };
    if (typeof score === "number" && score > 0) addPill(`score ${score.toFixed(2)}`);
    if (typeof ident === "number" && ident > 0) addPill(`${(ident * 100).toFixed(1)}% id`);
    if (typeof cov === "number" && cov > 0) addPill(`${(cov * 100).toFixed(1)}% cov`);
    if (meta.childElementCount > 0) card.appendChild(meta);
    return card;
  }
  function injectNodeExtras() {
    if (clickedIdx == null) return;
    const header = rootEl.querySelector(".point-info-panel .point-info-header");
    if (!header || !header.parentElement) return;
    if (header.parentElement.querySelector(".plong-seq-actions, .plong-ann-card")) return;
    const aaIdx = (aaIds && clickedIdx < aaIds.length) ? aaIds[clickedIdx] : 0xFFFFFFFF;
    const dnaIdx = (dnaIds && clickedIdx < dnaIds.length) ? dnaIds[clickedIdx] : 0xFFFFFFFF;
    const aa = (aaIdx !== 0xFFFFFFFF && aaIdx < AA_SEQS.length) ? (AA_SEQS[aaIdx] || "") : "";
    const dna = (dnaIdx !== 0xFFFFFFFF && dnaIdx < DNA_SEQS.length) ? (DNA_SEQS[dnaIdx] || "") : "";
    const ann = (aaIdx !== 0xFFFFFFFF && aaIdx < AA_ANNS.length) ? AA_ANNS[aaIdx] : null;
    let anchor = header;
    if (ann) {
      const card = makeAnnCard(ann);
      if (card) { anchor.insertAdjacentElement("afterend", card); anchor = card; }
    }
    if (aa || dna) {
      const bar = document.createElement("div"); bar.className = "plong-seq-actions";
      if (aa) bar.appendChild(makeCopyBtn("aa", `Copy AA (${aa.length})`, aa));
      if (dna) bar.appendChild(makeCopyBtn("dna", `Copy DNA (${dna.length})`, dna));
      anchor.insertAdjacentElement("afterend", bar);
    }
  }

  model.on("change:clicked_point_index", () => { clickedIdx = model.get("clicked_point_index"); injectNodeExtras(); });
  const observer = new MutationObserver(() => injectNodeExtras());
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

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("_VizHtml is a static namespace and cannot be instantiated.")

    @staticmethod
    def escape_for_script(text: str) -> str:
        return text.replace("</", "<\\/").replace("<!--", "<\\!--")

    @staticmethod
    def pack_seqs_gzip_b64(seqs: Seqs[Any]) -> str:
        if len(seqs) == 0:
            return ""
        raw = bytes(seqs.seqs)
        lines = "\n".join(
            raw[o : o + ln].decode("ascii", errors="replace")
            for o, ln in zip(seqs.offsets.tolist(), seqs.lengths.tolist(), strict=True)
        )
        return base64.b64encode(gzip.compress(lines.encode("ascii"), compresslevel=6)).decode("ascii")

    @staticmethod
    def pack_u32_b64(arr: Types.UInt32Array) -> str:
        return (
            base64.b64encode(np.ascontiguousarray(arr, dtype="<u4").tobytes()).decode("ascii") if len(arr) > 0 else ""
        )

    @staticmethod
    def pack_annotations_gzip_b64(annotations: Any) -> str:
        if annotations is None or len(annotations) == 0:
            return ""
        has_any = bool(np.any((annotations.accessions != b"") | (annotations.descriptions != b"")))
        if not has_any:
            return ""
        rows = [
            [
                bytes(acc).decode("utf-8", errors="replace"),
                bytes(desc).decode("utf-8", errors="replace"),
                round(float(sc), 4) if np.isfinite(sc) else 0.0,
                round(float(fi), 4) if np.isfinite(fi) else 0.0,
                round(float(cov), 4) if np.isfinite(cov) else 0.0,
            ]
            for acc, desc, sc, fi, cov in zip(
                annotations.accessions.tolist(),
                annotations.descriptions.tolist(),
                annotations.scores.tolist(),
                annotations.fidents.tolist(),
                annotations.query_coverages.tolist(),
                strict=True,
            )
        ]
        raw = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")

    @staticmethod
    def table_to_ipc_bytes(table: pa.Table) -> bytes:
        norm = table
        for i, fld in enumerate(norm.schema):
            if pa.types.is_int64(fld.type) or pa.types.is_uint64(fld.type):
                norm = norm.set_column(i, fld.name, norm.column(i).cast(pa.int32()))
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, norm.schema) as writer:
            writer.write_table(norm)
        return sink.getvalue().to_pybytes()

    @classmethod
    def build_html(cls, insp: Any, **cosmo_kwargs: Any) -> str:
        views_payload: dict[str, Any] = {}
        for key, spec in insp.views.items():
            pts_b64 = base64.b64encode(cls.table_to_ipc_bytes(spec.points)).decode("ascii")
            links_tbl = spec.links
            if links_tbl.num_rows > 0:
                is_hom_u8 = TableLinkInfo.IS_SECONDARY.extract_array(links_tbl["infos"].to_numpy(zero_copy_only=False))
                is_hom = is_hom_u8.view(np.bool_)
                has_hom = bool(np.any(is_hom))
                color_col = pa.DictionaryArray.from_arrays(
                    pa.array(is_hom_u8.view(np.int8)),
                    pa.array([cls.SYNTENY_COLOR, cls.HOMOLOGY_COLOR], type=pa.string()),
                ).dictionary_decode()
            else:
                is_hom, has_hom, color_col = Types.EMPTY_BOOL, False, pa.array([], type=pa.string())
            links_colored = links_tbl.append_column("_link_color", color_col)
            lnk_all_b64 = base64.b64encode(cls.table_to_ipc_bytes(links_colored)).decode("ascii")
            if has_hom:
                syn_tbl = links_colored.filter(pa.array(~is_hom))
                lnk_syn_b64 = base64.b64encode(cls.table_to_ipc_bytes(syn_tbl)).decode("ascii")
                n_syn = syn_tbl.num_rows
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
                cfg["point_color_palette"] = list(cls.CONSERVATION_PALETTE)
            cfg.update(cosmo_kwargs)
            p_lbl, s_lbl = cls.VIEW_EDGE_LABELS.get(key, ("synteny", "homology"))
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
                "aa_ids_b64": cls.pack_u32_b64(spec.aa_ids),
                "dna_ids_b64": cls.pack_u32_b64(spec.dna_ids),
                "config": cfg,
            }

        payload = {
            "kind": insp.kind,
            "badge": insp.badge,
            "title": insp.title,
            "default_view": insp.default_view,
            "view_order": list(insp.views.keys()),
            "aa_gz_b64": cls.pack_seqs_gzip_b64(insp.aa_seqs),
            "dna_gz_b64": cls.pack_seqs_gzip_b64(insp.dna_seqs),
            "aa_ann_gz_b64": cls.pack_annotations_gzip_b64(getattr(insp, "aa_annotations", None)),
            "views": views_payload,
        }
        esm_json = cls.escape_for_script(json.dumps(str(Cosmograph._esm)))
        payload_json = cls.escape_for_script(json.dumps(payload, separators=(",", ":")))
        cosmo_css = str(Cosmograph._css).replace("</style", "<\\/style")
        metric_text = " · ".join(
            f"{k.replace('n_', '')}: {v:,}" if isinstance(v, int) else f"{k}: {v}"
            for k, v in insp.summary_metrics.items()
        )
        note_html = f'<span class="hud-note">{html.escape(" | ".join(insp.notes))}</span>' if insp.notes else ""
        safe_title, safe_badge, safe_metrics = (
            html.escape(insp.title),
            html.escape(insp.badge),
            html.escape(metric_text),
        )

        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>plong viz — {safe_title}</title>\n"
            f'<link rel="icon" type="image/svg+xml" href="{cls.FAVICON_DATA_URI}">\n'
            f"<style>{cosmo_css}\n{cls.HUD_CSS}</style>\n"
            "</head>\n<body>\n"
            '<header id="plong-hud">\n'
            '  <div class="hud-group">\n'
            f"    {cls.HUD_LOGO_SVG}\n"
            f'    <span class="kind-badge">{safe_badge}</span>\n'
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
            f"{cls.VIEWER_JS}\n"
            "</script>\n</body>\n</html>\n"
        )

    @classmethod
    def serve_html(
        cls,
        insp: Any,
        doc: str,
        *,
        output: str | Path | None = None,
        port: int = 0,
        open_browser: bool = True,
        keep_alive: bool = False,
        startup_timeout_s: float = 15.0,
        on_listen: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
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
            "detected_kind": insp.kind,
            "batch_type": insp.batch_type,
            "default_view": insp.default_view,
            "views": list(insp.views.keys()),
            "n_points": spec.points.num_rows,
            "n_links": spec.links.num_rows,
            "html_output": out_str,
        }
