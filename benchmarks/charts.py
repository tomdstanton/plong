"""Build interactive xy charts and metadata snippets from docs/assets/benchmarks/."""

import base64
import html
import importlib.resources
import json
import re
from pathlib import Path
from typing import Any, ClassVar, final

import xy


@final
class BenchmarkCharts:
    """Interactive xy chart and summary builders consumed by docs/benchmarks.md."""

    ASSETS_DIR: ClassVar[Path] = Path(__file__).resolve().parent.parent / "docs" / "assets" / "benchmarks"
    _STAGE_ORDER: ClassVar[tuple[tuple[str, str], ...]] = (
        ("extract", "Extract"),
        ("compact", "Compact"),
        ("compare", "Compare"),
        ("cluster", "Cluster"),
        ("end_to_end", "End-to-End"),
    )
    _SCRIPT_CLOSE_RE: ClassVar[re.Pattern[str]] = re.compile(r"</script", re.IGNORECASE)

    @classmethod
    def _load_json(cls, filename: str, assets_dir: Path | None = None) -> dict[str, Any]:
        root = cls.ASSETS_DIR if assets_dir is None else assets_dir
        return json.loads((root / filename).read_text(encoding="utf-8"))

    @staticmethod
    def _live_theme() -> Any:
        return xy.theme(
            background="var(--plong-chart-bg, #ffffff)",
            plot_background="var(--plong-chart-plot, #f8fafc)",
            grid_color="var(--plong-chart-grid, #e2e8f0)",
            axis_color="var(--plong-chart-axis, #cbd5e1)",
            text_color="var(--plong-chart-text, #334155)",
        )

    @classmethod
    def runtime_script_html(cls) -> str:
        """Return an inline script that loads the xy standalone bundle once per window."""
        bundle_js = importlib.resources.files("xy").joinpath("static/standalone.js").read_text(encoding="utf-8")
        safe_js = cls._SCRIPT_CLOSE_RE.sub(r"<\\/script", bundle_js)
        return (
            '<script data-plong-xy-runtime="1">'
            f"if(!window.xy){{{safe_js};window.xy=xy;}}"
            "if(window.__plongSyncXyCharts){window.__plongSyncXyCharts();}"
            "</script>"
        )

    @classmethod
    def _render_card(cls, chart: Any, chart_id: str, *, include_bundle: bool = False) -> str:
        spec, blob = chart.figure().build_payload()
        escaped_spec = html.escape(json.dumps(spec, separators=(",", ":")), quote=True)
        b64_blob = base64.b64encode(blob).decode("ascii")
        card = (
            '<div class="plong-xy-card">'
            f'<div id="{chart_id}" class="plong-xy-chart" '
            f'data-xy-spec="{escaped_spec}" data-xy-blob="{b64_blob}"></div>'
            "</div>"
        )
        return f"{card}\n{cls.runtime_script_html()}" if include_bundle else card

    @classmethod
    def environment_admonition_md(cls, assets_dir: Path | None = None) -> str:
        """Render the run-environment info box from committed benchmark metadata."""
        summary = cls._load_json("summary.json", assets_dir)
        bench = cls._load_json("pytest_benchmark.json", assets_dir)
        machine = bench.get("machine_info", {})
        cpu_brand = str(machine.get("cpu", {}).get("brand_raw", "")).strip()
        lines = [
            '!!! info "Run Environment"',
            f"    - **Python:** {summary['python_version']}",
            f"    - **Platform:** {summary['platform']}",
        ]
        if cpu_brand:
            lines.append(f"    - **CPU:** {cpu_brand}")
        lines.append(
            "    - **Command:** `just bench` ([pytest-benchmark](https://pytest-benchmark.readthedocs.io/) "
            "+ `benchmarks/bench_pling.py`)"
        )
        return "\n".join(lines)

    @classmethod
    def within_community_rf_md(cls, assets_dir: Path | None = None) -> str:
        """Render the within-community structural vs ANI tree RF summary paragraph."""
        rf = cls._load_json("summary.json", assets_dir)["within_community_rf"]
        return (
            f"Inside plong's multi-member addenbrookes communities ($n = {rf['n_communities']}$ "
            "communities of size 4–50), [UPGMA](https://en.wikipedia.org/wiki/UPGMA) trees built from Stage-3 "
            "structural distance ($1 - S_{\\text{struct}}$) vs. [Average Nucleotide Identity](https://en.wikipedia.org/wiki/Average_nucleotide_identity) "
            "distance ($1 - \\text{ANI}$) have a mean normalized unrooted "
            f"[Robinson-Foulds](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) distance of {rf['mean_rf']:.3f} "
            f"(median {rf['median_rf']:.3f}, range {rf['min_rf']:.3f}–{rf['max_rf']:.3f})."
        )

    @classmethod
    def russian_doll_summary_md(cls, assets_dir: Path | None = None) -> str:
        """Render the russian_doll and PSD_D summary paragraph from committed summary.json."""
        rd = cls._load_json("summary.json", assets_dir)["russian_doll"]
        return (
            f"plong clustered the russian_doll set ({rd['n_plasmids']} plasmids) in "
            f"{rd['elapsed_s']:.2f} s into {rd['n_communities']} communities "
            f"(largest {rd['largest_community']}), {rd['n_subtypes']} subtypes "
            f"(largest {rd['largest_subtype']}), and {rd['n_outbreaks']} outbreak groups. "
            f"The 18 plasmids in `figure_4.txt` span {rd['fig4_communities']} communities "
            f"({rd['fig4_subtypes']} subtypes), the 13 plasmids in `figure_5.txt` span "
            f"{rd['fig5_communities']} communities ({rd['fig5_subtypes']} subtypes), and the "
            f"6-plasmid PSD_D set splits into {rd['psd_d_communities']} communities "
            f"({rd['psd_d_subtypes']} subtypes)."
        )

    @classmethod
    def stage_runtime_html(cls, *, include_bundle: bool = True, assets_dir: Path | None = None) -> str:
        """Render the grouped per-stage runtime chart (median ms) across both datasets."""
        bench = cls._load_json("pytest_benchmark.json", assets_dir)
        by_key: dict[tuple[str, str], float] = {}
        for entry in bench.get("benchmarks", ()):
            if entry.get("group") != "stages":
                continue
            extra = entry.get("extra_info", {})
            ds = str(extra.get("dataset", ""))
            st = str(extra.get("stage", ""))
            if ds and st:
                by_key[(ds, st)] = float(entry["stats"]["median"]) * 1000.0

        labels = [label for _, label in cls._STAGE_ORDER]
        rd_ms = [round(by_key.get(("russian_doll", key), 0.0), 2) for key, _ in cls._STAGE_ORDER]
        adden_ms = [round(by_key.get(("addenbrookes", key), 0.0), 2) for key, _ in cls._STAGE_ORDER]
        max_ms = max((*rd_ms, *adden_ms, 1.0))

        chart = xy.column_chart(
            xy.column(
                labels,
                [rd_ms, adden_ms],
                mode="grouped",
                series=["russian_doll (62 plasmids)", "addenbrookes (193 plasmids)"],
                colors=["#06b6d4", "#2563eb"],
                width=0.68,
                corner_radius=4.0,
                opacity=0.9,
            ),
            xy.x_axis(label="Pipeline Stage", grid=False),
            xy.y_axis(label="Median Runtime (ms, lower is better)", domain=(0.0, max_ms * 1.15)),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Per-Stage Pipeline Runtime (Median ms)",
            width="100%",
            height=380,
            navigation=False,
        )
        return cls._render_card(chart, "plong-chart-stages", include_bundle=include_bundle)

    @classmethod
    def scaling_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render the cohort-size scaling curve with IQR error bars on addenbrookes subsets."""
        bench = cls._load_json("pytest_benchmark.json", assets_dir)
        items = [entry for entry in bench.get("benchmarks", ()) if entry.get("group") == "scaling"]
        seen_sizes = {int(e.get("extra_info", {}).get("n_plasmids", 0)) for e in items}
        for entry in bench.get("benchmarks", ()):
            extra = entry.get("extra_info", {})
            if (
                entry.get("group") == "stages"
                and extra.get("dataset") == "addenbrookes"
                and extra.get("stage") == "end_to_end"
                and int(extra.get("n_plasmids", 0)) not in seen_sizes
            ):
                items.append(entry)
                seen_sizes.add(int(extra.get("n_plasmids", 0)))
        items.sort(key=lambda e: int(e.get("extra_info", {}).get("n_plasmids", 0)))

        ns = [int(e["extra_info"]["n_plasmids"]) for e in items]
        medians_s = [round(float(e["stats"]["median"]), 4) for e in items]
        half_iqrs_s = [round(0.5 * float(e["stats"].get("iqr", 0.0)), 4) for e in items]
        y_max = max((m + err for m, err in zip(medians_s, half_iqrs_s, strict=True)), default=1.0)

        chart = xy.line_chart(
            xy.errorbar(
                ns,
                medians_s,
                yerr=half_iqrs_s,
                name="IQR (±0.5 IQR)",
                color="#06b6d4",
                width=1.5,
                cap_size=5.0,
            ),
            xy.line(
                ns,
                medians_s,
                name="End-to-end median (s)",
                color="#06b6d4",
                width=2.5,
            ),
            xy.scatter(
                ns,
                medians_s,
                name="Measured cohort",
                color="#2563eb",
                size=7.0,
                opacity=1.0,
            ),
            xy.x_axis(label="Plasmids in Cohort (N)", tick_values=[float(n) for n in ns]),
            xy.y_axis(label="End-to-End Runtime (s, lower is better)", domain=(0.0, y_max * 1.15)),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="End-to-End Runtime Scaling on Addenbrookes Subsets",
            width="100%",
            height=360,
            navigation=False,
        )
        return cls._render_card(chart, "plong-chart-scaling", include_bundle=include_bundle)

    @classmethod
    def split_join_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render the horizontal stacked Split-Join error breakdown across tools."""
        rows = [row for row in cls._load_json("summary.json", assets_dir)["addenbrookes"] if row["method"] != "truth"]
        # Descending order puts the lowest-error method at the top of the horizontal bar chart.
        rows.sort(key=lambda r: (int(r["split_join"]), int(r["join_error"])), reverse=True)

        methods = [str(r["method"]) for r in rows]
        splits = [int(r["split_error"]) for r in rows]
        false_merges = [int(r["join_error"]) for r in rows]
        max_sj = max((int(r["split_join"]) for r in rows), default=1)

        chart = xy.bar_chart(
            xy.bar(
                methods,
                [splits, false_merges],
                orientation="horizontal",
                mode="stacked",
                series=["Splits", "False merges"],
                colors=["#06b6d4", "#f43f5e"],
                width=0.68,
                corner_radius=3.0,
                opacity=0.9,
            ),
            xy.x_axis(
                label="van Dongen Split-Join Distance (Splits + False merges, lower is better)",
                domain=(0.0, float(max_sj) * 1.12),
            ),
            xy.y_axis(grid=False),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Addenbrookes Split-Join Error Breakdown (193 Plasmids)",
            width="100%",
            height=380,
            navigation=False,
        )
        return cls._render_card(chart, "plong-chart-split-join", include_bundle=include_bundle)

    @classmethod
    def quality_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render the grouped clustering agreement and core-gene share chart across tools."""
        rows = [row for row in cls._load_json("summary.json", assets_dir)["addenbrookes"] if row["method"] != "truth"]
        rows.sort(key=lambda r: (int(r["split_join"]), int(r["join_error"])))

        methods = [str(r["method"]) for r in rows]
        bcubed_f1_pct = [round(float(r["bcubed_f1"]) * 100.0, 2) for r in rows]
        ari_pct = [round(float(r["ari"]) * 100.0, 2) for r in rows]
        core_pct = [round(float(r["median_core_pct"]), 2) for r in rows]

        chart = xy.column_chart(
            xy.column(
                methods,
                [bcubed_f1_pct, ari_pct, core_pct],
                mode="grouped",
                series=["BCubed F1 (%)", "ARI (%)", "Median Core Genes (%)"],
                colors=["#06b6d4", "#2563eb", "#8b5cf6"],
                width=0.74,
                corner_radius=3.0,
                opacity=0.9,
            ),
            xy.x_axis(tick_label_angle=-25.0, tick_label_anchor="end", grid=False),
            xy.y_axis(label="Score (%, higher is better)", domain=(0.0, 105.0)),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Clustering Agreement and Core Gene Share on Addenbrookes",
            width="100%",
            height=410,
            navigation=False,
        )
        return cls._render_card(chart, "plong-chart-quality", include_bundle=include_bundle)
