"""Regression tests for committed benchmark JSON/CSV assets and xy docs chart builders."""

import importlib
import importlib.util
import json
from pathlib import Path

import pytest

from plong.cli import App

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks"


@pytest.mark.skipif(
    importlib.util.find_spec("xy") is None,
    reason="xy is installed only in the docs dependency group",
)
class TestDocsBenchmarks:
    """Verify committed benchmark artifacts and interactive xy chart rendering."""

    def test_committed_benchmark_assets_exist(self) -> None:
        expected = (
            "pytest_benchmark.json",
            "summary.json",
            "stage_summary.csv",
            "addenbrookes_accuracy.csv",
            "addenbrookes_core_genes.csv",
            "psd_pairs.csv",
        )
        for name in expected:
            path = ASSETS_DIR / name
            assert path.is_file(), f"Missing benchmark asset: {path}"
            assert path.stat().st_size > 0, f"Empty benchmark asset: {path}"

        bench = json.loads((ASSETS_DIR / "pytest_benchmark.json").read_text(encoding="utf-8"))
        entries = bench.get("benchmarks", [])
        stages = [e for e in entries if e.get("group") == "stages"]
        scaling = [e for e in entries if e.get("group") == "scaling"]
        assert len(stages) == 10
        assert len(scaling) == 4

    def test_chart_builders_render_cards_and_metadata(self) -> None:
        charts = importlib.import_module("benchmarks.charts").BenchmarkCharts

        stage_html = charts.stage_runtime_html(include_bundle=True)
        scaling_html = charts.scaling_html()
        sj_html = charts.split_join_html()
        quality_html = charts.quality_html()

        assert 'data-plong-xy-runtime="1"' in stage_html
        assert 'id="plong-chart-stages"' in stage_html
        assert 'id="plong-chart-scaling"' in scaling_html
        assert 'id="plong-chart-split-join"' in sj_html
        assert 'id="plong-chart-quality"' in quality_html
        for card in (stage_html, scaling_html, sj_html, quality_html):
            assert "data-xy-spec=" in card
            assert "data-xy-blob=" in card
            assert 'class="plong-xy-chart"' in card

        env_md = charts.environment_admonition_md()
        rf_md = charts.within_community_rf_md()
        rd_md = charts.russian_doll_summary_md()
        assert '!!! info "Run Environment"' in env_md
        assert "Robinson-Foulds" in rf_md
        assert "russian_doll" in rd_md


class TestDocsCliUsage:
    """Verify live-generated CLI Usage Markdown reference and Zensical tab wiring."""

    def test_cli_markdown_reference_and_docs_tab(self) -> None:
        md = App.CLI.to_markdown()
        for sub in (
            "fetch",
            "prior",
            "assemble",
            "extract",
            "compact",
            "compare",
            "cluster",
            "search",
            "tsv",
            "viz",
            "info",
        ):
            assert f"## `plong {sub}`" in md
        assert "PosixPath" not in md
        assert "WindowsPath" not in md
        assert "| Argument | Type / Choices | Default | Description |" in md
        assert "*required*" in md
        assert "`'-'`" in md
        assert '!!! note "Notes"' in md
        assert '!!! tip "Tips"' in md
        assert "**Examples**" in md

        cli_md = REPO_ROOT / "docs" / "cli.md"
        assert cli_md.is_file()
        cli_md_text = cli_md.read_text(encoding="utf-8")
        assert "App.CLI.to_markdown()" in cli_md_text
        assert 'idprefix=""' in cli_md_text
        zensical_cfg = (REPO_ROOT / "zensical.toml").read_text(encoding="utf-8")
        assert '{ "CLI Usage" = "cli.md" }' in zensical_cfg
