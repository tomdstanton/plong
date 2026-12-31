r"""End-to-end headless Chromium + WebGL browser tests for `plong.viz` using Playwright."""

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from baclib.client.seqhub import ProteinAnnotations
from baclib.interval import Intervals
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs
from playwright.sync_api import Browser, Page, sync_playwright
from playwright.sync_api import Error as PlaywrightError

from plong.compact import Compactor, PanPlasmids
from plong.viz import Visualizer


class BrowserVizFixture:
    r"""Minimal deterministic `PanPlasmids` fixture for Playwright browser integration tests."""

    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT TGT GAT GAA TTT GGT CAT ATT AAA CTG ATG AAT CCT CAA CGT TCT ACT GTT TGG TAT".split()
    )

    @classmethod
    def _cds(cls, seed: int, n_codons: int = 120) -> bytes:
        rng = np.random.default_rng(seed)
        return (
            b"ATG"
            + b"".join(cls._CODONS[int(i)] for i in rng.integers(0, len(cls._CODONS), size=n_codons - 2))
            + b"TAA"
        )

    @classmethod
    def _mutate(cls, seq: bytes, n_mut: int = 32) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        idx_map = {c: i for i, c in enumerate(cls._CODONS)}
        for p in range(10, 10 + n_mut):
            codons[p] = cls._CODONS[(idx_map.get(codons[p], 0) + 4) % len(cls._CODONS)]
        return b"".join(codons)

    @classmethod
    def make_pan(cls) -> PanPlasmids:
        g_a = cls._cds(601)
        g_a_hom = cls._mutate(g_a, n_mut=32)
        g_b = cls._cds(602)
        g_c = cls._cds(603)
        g_d = cls._cds(604)

        seqs = [g_a, g_b, g_c, g_a_hom, g_b, g_d]
        ids = [b"p1_0", b"p1_1", b"p1_2", b"p2_0", b"p2_1", b"p2_2"]
        starts = np.array([100, 600, 1100, 100, 600, 1100], dtype=np.int32)
        ends = starts + np.array([len(s) for s in seqs], dtype=np.int32)
        strands = np.array([1, 1, -1, 1, 1, 1], dtype=np.int8)
        orfs = Orfs(
            intervals=Intervals(starts, ends, strands),
            seqs=Seqs.from_parts(ids, seqs),
            contig_indices=np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32),
            is_partial=np.zeros(6, dtype=np.bool_),
        )
        genomes = orfs.to_genomes(
            n_contigs=2,
            contig_lengths=np.array([1800, 1800], dtype=np.int32),
            circular=np.array([True, True], dtype=np.bool_),
            genome_offsets=np.array([0, 3, 6], dtype=np.uint32),
            names=np.array([b"pl_alpha", b"pl_beta"], dtype="|S8"),
        )
        return Compactor()(genomes)

    @classmethod
    def make_uniform_orf_pan(cls) -> tuple[PanPlasmids, str, str]:
        dna_lo = cls._cds(700, n_codons=60)
        dna_mid = cls._cds(701, n_codons=90)
        dna_hi = cls._cds(702, n_codons=120)
        seqs = [dna_lo, dna_mid, dna_hi]
        starts = np.array([100, 100, 100], dtype=np.int32)
        ends = starts + np.array([len(s) for s in seqs], dtype=np.int32)
        orfs = Orfs(
            intervals=Intervals(starts, ends, np.ones(3, dtype=np.int8)),
            seqs=Seqs.from_parts([b"u0", b"u1", b"u2"], seqs),
            contig_indices=np.array([0, 1, 2], dtype=np.uint32),
            is_partial=np.zeros(3, dtype=np.bool_),
        )
        genomes = orfs.to_genomes(
            n_contigs=3,
            contig_lengths=np.array([1200, 1200, 1200], dtype=np.int32),
            circular=np.array([True, True, True], dtype=np.bool_),
            genome_offsets=np.array([0, 1, 2, 3], dtype=np.uint32),
            names=np.array([b"pl_u0", b"pl_u1", b"pl_u2"], dtype="|S8"),
        )
        pan = Compactor()(genomes)
        mid_prot = int(pan.active_protein_ids[1])
        ann_items: list[dict[str, Any]] = [
            (
                {
                    "id": "P14565",
                    "description": "DNA relaxase TraI",
                    "score": 0.94,
                    "percentIdentity": 88.5,
                    "queryCoverage": 96.0,
                }
                if i == mid_prot
                else {"id": "", "description": "", "score": float("nan")}
            )
            for i in range(pan.num_proteins)
        ]
        pan = pan.replace(annotations=ProteinAnnotations.from_dicts(ann_items, query_ids=pan.proteins.ids))
        aa_str = bytes(pan.proteins[mid_prot].seq).decode("ascii")
        dna_str = dna_mid.decode("ascii")
        return pan, aa_str, dna_str


class TestPlongVizPlaywright:
    @pytest.fixture
    def browser(self) -> Iterator[Browser]:
        with sync_playwright() as pw:
            try:
                br = pw.chromium.launch(
                    headless=True,
                    args=["--enable-webgl", "--ignore-gpu-blocklist"],
                )
            except PlaywrightError as exc:
                if "Executable doesn't exist" in str(exc):
                    pytest.skip("Playwright Chromium binary is not installed; run `playwright install chromium`.")
                raise
            try:
                yield br
            finally:
                br.close()

    @staticmethod
    def _wait_graph_ready(page: Page, timeout_ms: int = 30_000) -> None:
        page.locator("#cosmo-root canvas").first.wait_for(state="visible", timeout=timeout_ms)
        page.wait_for_function(
            """() => {
                const el = document.querySelector('#cosmo-root .loading-overlay');
                if (!el) return true;
                const st = getComputedStyle(el);
                return st.display === 'none' || Number(st.opacity) === 0;
            }""",
            timeout=timeout_ms,
        )
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")

    def test_ephemeral_server_webgl_mount_and_post_shutdown_switching(self, browser: Browser) -> None:
        pan = BrowserVizFixture.make_pan()
        viz = Visualizer(min_similarity=0.50)

        page = browser.new_page(viewport={"width": 1280, "height": 800})
        try:
            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            url_holder: list[str] = []
            listening = threading.Event()

            def _on_listen(u: str) -> None:
                url_holder.append(u)
                listening.set()

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    viz.serve,
                    pan,
                    open_browser=False,
                    startup_timeout_s=30.0,
                    on_listen=_on_listen,
                )
                assert listening.wait(timeout=10.0)
                page.goto(url_holder[0], wait_until="domcontentloaded")
                srv: dict[str, Any] = fut.result(timeout=35.0)

            assert srv["ready_received"] is True
            assert srv["detected_kind"] == "pan"
            assert page.locator(".kind-badge").text_content() == "Pan-Plasmid DB · PanPlasmids"
            assert page.locator("#view-tabs .view-tab").count() == 4

            self._wait_graph_ready(page)
            canvas = page.locator("#cosmo-root canvas").first
            box = canvas.bounding_box()
            assert box is not None
            assert box["width"] > 400
            assert box["height"] > 300

            # HTTP server is now shut down — verify live in-browser controls still work
            counts_before = page.locator("#view-counts").text_content() or ""
            page.locator("#hom-toggle").click()
            self._wait_graph_ready(page)
            counts_no_hom = page.locator("#view-counts").text_content() or ""
            assert counts_no_hom != counts_before

            page.locator('#view-tabs .view-tab[data-view="collapsed"]').click()
            self._wait_graph_ready(page)
            assert page.locator("#view-tabs .view-tab.active").get_attribute("data-view") == "collapsed"

            page.locator('#view-tabs .view-tab[data-view="constellation"]').click()
            self._wait_graph_ready(page)
            assert page.locator("#view-tabs .view-tab.active").get_attribute("data-view") == "constellation"
            assert page.locator("#syn-label").text_content() == "backbone"
            assert page.locator("#hom-label").text_content() == "cargo"

            page.locator('#view-tabs .view-tab[data-view="plasmids"]').click()
            self._wait_graph_ready(page)
            assert page.locator("#view-tabs .view-tab.active").get_attribute("data-view") == "plasmids"
            assert "6 nodes" in (page.locator("#view-counts").text_content() or "")
            assert page.locator("#cosmo-root canvas").first.is_visible()
            assert page_errors == []
        finally:
            page.close()

    def test_node_click_copies_aa_and_dna_to_clipboard(self, browser: Browser) -> None:
        pan, expected_aa, expected_dna = BrowserVizFixture.make_uniform_orf_pan()
        viz = Visualizer(
            mode="plasmids",
            include_homology=False,
            point_color_by="protein_ids",
            point_size_by="copy_counts",
        )

        ctx = browser.new_context(
            viewport={"width": 1280, "height": 800},
            permissions=["clipboard-read", "clipboard-write"],
        )
        try:
            page = ctx.new_page()
            page_errors: list[str] = []
            rendered: list[bool] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("console", lambda m: rendered.append(True) if "Rendered graph with" in m.text else None)

            url_holder: list[str] = []
            listening = threading.Event()

            def _on_listen(u: str) -> None:
                url_holder.append(u)
                listening.set()

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    viz.serve,
                    pan,
                    open_browser=False,
                    startup_timeout_s=30.0,
                    on_listen=_on_listen,
                    point_x_by="plasmid_ids",
                    point_y_by="lengths_aa",
                    simulation_decay=1.0,
                    simulation_repulsion=0.0,
                    simulation_gravity=0.0,
                    simulation_center=0.0,
                    simulation_link_spring=0.0,
                    simulation_friction=0.0,
                    scale_points_on_zoom=False,
                    point_size_range=[80.0, 80.0],
                    pixel_ratio=1,
                    fit_view_delay=300,
                    fit_view_padding=0.20,
                    fit_view_duration=0,
                )
                assert listening.wait(timeout=10.0)
                page.goto(url_holder[0], wait_until="domcontentloaded")
                srv: dict[str, Any] = fut.result(timeout=35.0)

            assert srv["ready_received"] is True
            self._wait_graph_ready(page)
            for _ in range(150):
                if rendered:
                    break
                page.wait_for_timeout(100)
            page.wait_for_timeout(500)
            box = page.locator("#cosmo-root canvas").first.bounding_box()
            assert box is not None
            cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            aa_btn = page.locator('.point-info-panel [data-seq-copy="aa"]')
            dna_btn = page.locator('.point-info-panel [data-seq-copy="dna"]')

            page.mouse.move(cx - 8, cy)
            for step in range(80):
                page.mouse.move(cx + (step % 2), cy)
                page.wait_for_timeout(100)
                if page.evaluate("() => document.querySelector('#cosmo-root canvas')?.style.cursor === 'pointer'"):
                    break
            page.mouse.click(cx, cy)
            aa_btn.wait_for(state="visible", timeout=10_000)
            dna_btn.wait_for(state="visible", timeout=10_000)
            ann_card = page.locator(".point-info-panel .plong-ann-card")
            ann_card.wait_for(state="visible", timeout=10_000)
            assert "DNA relaxase TraI" in (ann_card.text_content() or "")
            assert (
                page.locator(".point-info-panel a.plong-uniprot-badge").get_attribute("href")
                == "https://www.uniprot.org/uniprotkb/P14565"
            )

            aa_btn.click()
            assert page.evaluate("() => navigator.clipboard.readText()") == expected_aa

            dna_btn.click()
            assert page.evaluate("() => navigator.clipboard.readText()") == expected_dna
            assert page_errors == []
        finally:
            ctx.close()
