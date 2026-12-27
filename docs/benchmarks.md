---
title: Benchmarks
description: "Runtime, scaling, and clustering accuracy benchmarks for plong against pling, MOB-suite, and mge-cluster."
author: Tom Stanton
icon: lucide/chart-bar
---

# Benchmarks

This page compares plong against the datasets and published tool outputs from the [pling](https://github.com/iqbal-lab-org/pling) study (`tests/benchmarks/pling`): the addenbrookes cohort (193 plasmids with curated reference clusters), the PSD_A–PSD_D example comparisons, and the russian_doll nested transposon set (62 plasmids). All timings come from [pytest-benchmark](https://pytest-benchmark.readthedocs.io/) (`benchmarks/test_benchmarks.py`), and every interactive [xy](https://github.com/reflex-dev/xy) plot and table below is built from the committed JSON and CSV files in `docs/assets/benchmarks/`.

```python exec="on" session="benchmarks"
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
from benchmarks.charts import BenchmarkCharts

print(BenchmarkCharts.environment_admonition_md())
```

## Runtime and Cohort Scaling

Each pipeline step (`extract`, `compact`, `compare`, and `cluster`) is timed in isolation with upstream outputs prepared once per run, alongside end-to-end timing from [FASTA](https://en.wikipedia.org/wiki/FASTA_format) files to final clusters. Hover over any bar or point to inspect exact values; click legend entries to show or hide series.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.step_runtime_html(include_bundle=True))
```

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.scaling_html())
```

{{ read_csv('step_summary.csv', colalign=('left', 'right', 'right', 'right', 'right', 'right', 'right', 'right', 'right')) }}

## Addenbrookes Clustering Accuracy (193 Plasmids)

The reference clustering (`truth_clusters.txt`) has 131 clusters (26 multi-member clusters and 105 singletons). The primary metric in the pling study is van Dongen split-join distance (Splits + False merges; lower is better, 0 is an exact match). BCubed F1 weights every plasmid equally, keeping the score balanced when over half the dataset consists of singletons, whereas the [Adjusted Rand Index](https://en.wikipedia.org/wiki/Rand_index#Adjusted_Rand_index) (ARI) weights plasmid pairs quadratically by cluster size.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.split_join_html())
```

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.quality_html())
```

{{ read_csv('addenbrookes_accuracy.csv', colalign=('left', 'right', 'right', 'right', 'right', 'right', 'right', 'right', 'right', 'right')) }}

## Core Genes per Cluster and Host Tree Transfers

Core gene share (%) follows pling Supplementary Figure 1: for each cluster with at least two plasmids, we find gene families present in every member of that cluster (from the [`PanPlasmids`][plong.compact.PanPlasmids] pan-plasmid database) and divide their combined length by each plasmid's length. For host transfer counts, we project each tool's plasmid clusters onto the `ecoli_cpe.tree` and `kleb_cpe.tree` [Newick](https://en.wikipedia.org/wiki/Newick_format) host trees (`baclib.io.newick` and `PhyloTrees.patristic_distances`) rather than running [Robinson-Foulds](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) directly against host trees, since horizontal transfer moves identical plasmids across distant lineages.

{{ read_csv('addenbrookes_core_genes.csv', colalign=('left', 'right', 'right', 'right', 'right', 'right')) }}

```python exec="on" session="benchmarks"
print(BenchmarkCharts.within_community_rf_md())
```

## Example Pairs (PSD_A to PSD_C)

PSD_A compares two closely related ~44 kb plasmids differing by a 1.4 kb indel (49/49 shared genes; same community and subtype). PSD_B compares two rearranged ~2.1 Mb megaplasmids (4 inversions; same community, separate subtypes). PSD_C compares an 8.5 kb plasmid nested inside a 115.7 kb plasmid (`containment = 0.844`, `min_containment = 0.066`; flagged asymmetric and kept in separate subtypes), while PSD_D checks 6 plasmids sharing the 14.2 kb pKPC_CAV1320 element.

{{ read_csv('psd_pairs.csv', colalign=('left', 'left', 'right', 'right', 'right', 'right', 'center', 'center', 'center')) }}

## Nested Transposons (russian_doll, 62 Plasmids)

```python exec="on" session="benchmarks"
print(BenchmarkCharts.russian_doll_summary_md())
```

## Reproducing Locally

```bash
# Run pytest-benchmark and refresh docs/assets/benchmarks/ JSON and CSV files
just bench

# Preview the docs site locally with live reload
just docs-serve

# Print structured JSON from the pling comparison script
just bench-pling --json

# Optional downloaded checks (cached under tests/data/benchmarks/pling/)
just bench-pling --fetch-figshare --runtime-300
```
