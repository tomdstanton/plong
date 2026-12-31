---
title: Architecture
description: "How plong's columnar domain containers, plasmid assembly, gene-order matching, Leiden clustering, and .bacz streaming fit together."
author: Tom Stanton
icon: lucide/layers
---

# How plong Works Under the Hood

plong is built directly on [baclib](https://tomdstanton.github.io/baclib/architecture/)'s immutable [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) containers and compiled [Rust](https://www.rust-lang.org/) kernels. Every tool takes a flat columnar [NumPy](https://numpy.org/) `Batch` in and returns a flat `Batch` out, so whole plasmid cohorts move between steps and across `.bacz` UNIX pipes without Python per-gene object overhead.

## Pipeline Overview

```mermaid
flowchart LR
    PLSDB["PLSDB 2025 / NCBI nuccore"] --> FETCH["plong fetch (Seqs)"]
    READS["Short / Long / Hybrid Reads or GFA"] --> ASM["PlasmidAssembler (Assemblies)"]
    FETCH --> EXT["Extractor (Genomes)"]
    ASM --> EXT
    FASTA["FASTA Files / stdin (e.g. efetch)"] --> EXT
    EXT --> CMP["Compactor (PanPlasmids)"]
    CMP --> ANN["Annotator (SeqHub)"]
    ANN --> PRI["PriorBuilder (PanPriors)"]
    PRI --> ASM
    CMP --> PAIR["Comparator (PlasmidComparisons)"]
    PAIR --> CLU["Clusterer (PlasmidClusters)"]
    CMP --> SRCH["Searcher (SearchHits)"]
    EXT --> SRCH
    ASM --> TSV["PlongTsv / Visualizer"]
    PRI --> TSV
    CLU --> TSV
    SRCH --> TSV
```

Every workflow engine subclasses baclib's `Tool` or `Pipeline`, so tools can be configured once, bound via `.bind_targets(...)` (`BoundTool`), snapped together with `|` (`PlasmidAssembler().bind_targets(pan) | Extractor(gene_finder=GeneFinder(meta=True)) | Searcher().bind_targets(pan)`), serialized to `.bacz` with `.save()`, or driven from files and stdin/stdout via [`PlongWorkflow`][plong.workflow.PlongWorkflow].

## Domain Containers and Zero-Copy Cursors

Each workflow produces a concrete columnar container backed by read-only contiguous NumPy buffers, paired with lightweight `View` cursors for row-level inspection:

- **Fetched plasmid sequences (`Seqs` from `plong fetch` / [`PlongWorkflow.fetch_plsdb`][plong.workflow.PlongWorkflow.fetch_plsdb]):** topology-tagged nucleotide batches streamed from PLSDB 2025 (with automatic NCBI `nuccore` failover) as Row-Group `.bacz` archives or FASTA, ready to pipe directly into `Extractor` / `Compactor` alongside local FASTA files or external FASTA streams such as NCBI Entrez `efetch`.
- **Assembly graphs ([`PlasmidAssemblies`][plong.assemble.PlasmidAssemblies] / `Assemblies` from [`PlasmidAssembler`][plong.assemble.PlasmidAssembler]):** bidirected contig assembly graphs resolved using a precomputed [`PanPriors`][plong.prior.PanPriors] pan-gene synteny prior and `plong-core` Rust kernels (`pl_assemble_*`), storing unitig sequences, depths, [k-mer](https://en.wikipedia.org/wiki/K-mer) counts, [GFA](https://gfa-spec.github.io/GFA-spec/) overlap [CIGARs](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) (including `0M` syntenic dropout scaffolds), resolved walk paths, sample color sets, optional lifted-over `ProteinAnnotations`, and per-plasmid names (`{sample}_p1`, `{sample}_p2`, ...).
- **Pan-gene synteny prior ([`PanPriors`][plong.prior.PanPriors] from [`PriorBuilder`][plong.prior.PriorBuilder]):** compact `.bacz`-serializable orthologous-family table storing representative proteins, optional `ProteinAnnotations` lifted automatically from `PanPlasmids`, embedded keyframe-compressed coding alleles (`CodonDeltas`), directional $5'/3'$ Shannon entropies and empirical-Bayes specificities, top-4 pan-community co-membership weights, and ragged 32-bit [`PriorEdge`][plong.prior.PriorEdge] multi-hop ($h=1 \dots 6$) collinear/inverted transition log-odds compiled in parallel Rust (`pl_prior_build_transitions`).
- **Gene-order graphs (`Genomes` from [`Extractor`][plong.extract.Extractor]):** per-plasmid [open reading frame](https://en.wikipedia.org/wiki/Open_reading_frame) intervals, coding DNA tapes, optional `Features` annotations, circularity flags, and bidirected gene-adjacency graphs in [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) (CSR) layout.
- **Pan-plasmid database ([`PanPlasmids`][plong.compact.PanPlasmids] from [`Compactor`][plong.compact.Compactor]):** replaces per-plasmid DNA copies with indices into three shared cohort catalogs—keyframe-compressed `CodonDeltas` alleles, deduplicated protein sequences, and a sparse CSR [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) protein homology matrix $H$—alongside per-protein neighbor-consistency conservation weights $c_u \in [0, 1]$ and optional `ProteinAnnotations` populated by [`Annotator`][plong.annotate.Annotator] (querying one representative per homology cluster via `SeqHubClient`, requiring internet access and `SEQHUB_TOKEN`).
- **Pairwise comparisons ([`PlasmidComparisons`][plong.compare.PlasmidComparisons] from [`Comparator`][plong.compare.Comparator]):** sparse pairwise comparison rows pairing nested [`Decomps`][plong.compare.Decomps] (backbone similarity, directional containment, cargo similarity, synteny, inversions, and indel blocks) and [`Divergences`][plong.compare.Divergences] (aligned codons, nucleotide differences, indel bases, dN, dS, and coding [ANI](https://en.wikipedia.org/wiki/Average_nucleotide_identity)), plus optional 1-to-1 matched gene index arrays.
- **Plasmid clusters ([`PlasmidClusters`][plong.cluster.PlasmidClusters] from [`Clusterer`][plong.cluster.Clusterer]):** three-tier nested cluster hierarchy (communities, structural subtypes, outbreak clones) with per-plasmid [`PlasmidClusterFlags`][plong.cluster.PlasmidClusterFlags] marking fragments, cointegrates, and mobile hubs.
- **Search hits ([`SearchHits`][plong.search.SearchHits] from [`Searcher`][plong.search.Searcher]):** query-vs-database alignments against a `PanPlasmids` pan-plasmid database without rebuilding the reference catalog.

## Key Algorithmic Choices

### `plong-core` Rust kernels & pan-gene-guided assembly

Compute-intensive pan-prior compilation and assembly-graph resolution run inside `plong-core` (`rust/src/`, compiled into `_plong_core` via `hatch_build.py` and exposed exclusively through `@final class Native*` namespaces in `src/plong/_native/` with `PlBuf` zero-copy ownership transfer and a `PLONG_THREADS`-aware Rayon pool). [`PriorBuilder`][plong.prior.PriorBuilder] collapses homologous proteins on `PanPlasmids.homology`, embeds subsetted `CodonDeltas` alleles, and precomputes directional pole entropies, specificities, and multi-hop transitions; [`PlasmidAssembler`][plong.assemble.PlasmidAssembler] selects minimizer de Bruijn (`mdbg`) or Rust overlap-layout-consensus (`olc`, `pl_assemble_olc_layout`) with columnar `ConsensusCaller` read + indels-only allele polishing for long reads, maps unitig ORFs to `PanPriors`, extracts cDBG repeat corridors and cross-contig PE/long-read pole links, solves capacitated $2V$ physical contig-end matching with tie-margin gating, contracts confident corridors and tip micro-assemblies in parallel Rust, and groups unclosed syntenic dropouts via `0M` scaffold edges.

### Neighbor-consistency backbone weighting

Rather than filtering mobile elements against an external transposon database, [`Compactor`][plong.compact.Compactor] evaluates how consistently each protein $u$ borders homologous neighbors on its 5' and 3' ends across the cohort via sparse matrix algebra ($f_{u,e}^\top H f_{u,e}$), smoothed with a neutral prior and divided by per-plasmid copy multiplicity. Single-copy backbone genes (rep, par, tra) score near 1.0, whereas jumping transposases (IS26, Tn3) drop toward 0.0. During plasmid assembly, [`PlasmidAssembler`][plong.assemble.PlasmidAssembler] uses these weights (restricted to proteins corroborated across at least two database plasmids when the reference database has 20 or more records) to detach chromosomal arms across shared repeat bridges without removing the repeat from the plasmid graph.

### Rotation- and strand-invariant gene-order alignment

Adjacent genes on a contig are linked by a bidirected `GeneEdge` whose end bits encode three relative transcriptional orientations: codirectional ($\to\to$ or $\leftarrow\leftarrow$), convergent ($\to\leftarrow$), and divergent ($\leftarrow\to$). Because those three orientation channels are invariant to circular origin rotation and whole-molecule reverse complementation, [`Comparator`][plong.compare.Comparator] splits each plasmid's adjacency graph into three sparse CSR channels and aligns homologous genes 1-to-1 using baclib's sparse [Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm) [quadratic assignment](https://en.wikipedia.org/wiki/Quadratic_assignment_problem) solver (`SparseFAQ`).

### Density-guaranteed three-tier clustering

[`Clusterer`][plong.cluster.Clusterer] partitions the pairwise backbone similarity graph using [Constant Potts Model](https://en.wikipedia.org/wiki/Potts_model) [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) clustering, avoiding the resolution limit of modularity and the weak-link chaining of [label propagation](https://en.wikipedia.org/wiki/Label_propagation_algorithm). Asymmetric containment pairs are oriented from smaller to larger backbone mass to isolate fragments, cointegrates, and multi-community hubs before subdividing each community into synteny-preserving subtypes and SNP-bounded outbreak clones.

## Streaming `.bacz` Pipes, TSV Export, and Visualization

All domain containers serialize to baclib's [`.bacz` v2](https://tomdstanton.github.io/baclib/architecture/#the-bacz-v2-wire-format) container format, which combines forward-streamable Row Groups with an end-of-file index and [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) compression:

- **Constant-memory UNIX pipes:** [`Archive`][plong.io.Archive] peeks magic bytes from non-seekable stdin streams to distinguish `.bacz`, FASTA, [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), and `.gfa` (plain or `.gz`/`.bz2`/`.xz`/`.zst`), while [pyclio](https://github.com/tomdstanton/clio)'s TTY guards prevent accidental binary output to an interactive terminal.
- **Fast metadata projection:** `plong fetch --exclude existing.bacz` opens existing archives via `BatchStore.open` and reads only the primary key column in $O(1)$ without decompressing sequences or graphs.
- **Parallel tabular export and Arrow/WebGL views:** [`PlongTsv`][plong.tsv.PlongTsv] streams any archive to TSV via baclib's Rust `TabularWriter`, while [`GraphTables`][plong.tables.GraphTables] and [`Visualizer`][plong.viz.Visualizer] project every graph archive into [Apache Arrow](https://arrow.apache.org/) / [Parquet](https://parquet.apache.org/) tables and self-contained [Cosmograph](https://cosmograph.app/) [WebGL](https://en.wikipedia.org/wiki/WebGL) viewers.

For contributor setup, module encapsulation rules, and automated structural checks (`just arch`), see [Contributing](contributing.md).
