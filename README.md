<div align="center">
  <img alt='plong' src='docs/assets/logo.svg' height="150">
  <p><b>PLasmid Order and Neighbourhood Graphs</b></p>
  <p>
    <a href="https://github.com/tomdstanton/plong/actions/workflows/ci.yml"><img
    src="https://img.shields.io/github/actions/workflow/status/tomdstanton/plong/ci.yml?label=CI" alt="CI"></a>
    <a href="https://pypi.org/project/plong/"><img src="https://img.shields.io/pypi/v/plong" alt="PyPI"></a>
    <a href="https://pypi.org/project/plong/"><img src="https://img.shields.io/pypi/pyversions/plong" alt="Python 3.14+"></a>
    <a href="https://tomdstanton.github.io/plong/"><img src="https://img.shields.io/badge/docs-online-blue" alt="Docs"></a>
    <a href="https://github.com/tomdstanton/plong/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
  </p>
</div>

---

> [!CAUTION]
> `plong` is currently under alpha-phase construction ,  while everything is tested before commit,
> the Python API and CLI flags may experience breaking changes before `1.0`.

`plong` is a **gene-first** Python library and command-line tool for comparing, clustering, and searching plasmids.
It is built on a simple biological premise: **genes, not arbitrary DNA windows or k-mers, are the primary units of plasmid evolution.**

Although designed for circular plasmids, nothing in `plong` depends on plasmid-specific marker databases; the same gene-order approach generalizes cleanly to phages, integrative elements, and whole bacterial chromosomes.

*(And yes, `plong` is a terrible name, it only exists because it sounds funny next to `pling`.)*

---

## Why plasmids are hard to compare

For bacterial chromosomes, whole-genome nucleotide similarity (ANI or `Mash` k-mer distance) usually tracks ancestry well because most of the molecule evolves vertically along a single tree. Plasmids break that assumption because almost every plasmid runs **two different evolutionary clocks on the same circle**:

1. **A conserved operational backbone** (`rep` replication, `par` partitioning, and `tra`/`mob` transfer genes) that keeps the plasmid alive and transmissible across long timescales. Over time, related backbones pick up silent third-codon-position nucleotide mutations and occasional inversions while their encoded proteins and local gene order stay recognizable.
2. **Fast-moving mobile cargo** (insertion sequences such as `IS26`, transposons such as `Tn3` and `Tn4401`, integrons, and resistance cassettes) that jumps horizontally between completely unrelated backbones, and onto chromosomes, often in multiple copies.

Because of this split personality, standard sequence comparison methods fail in predictable ways:

- **Silent DNA drift erases real relationships:** two homologous backbones whose proteins are still 75–90% identical can drop below 80% nucleotide identity through silent codon changes, breaking whole-DNA alignments and k-mer sketches.
- **Recent cargo creates false relationships:** a 10 kb transposon that jumped between two unrelated plasmids last month is ~100% identical at the DNA level, tricking whole-sequence tools into lumping those plasmids into the same cluster.
- **Circles, fragments, and fusions confuse rigid pipelines:** FASTA files linearize circular plasmids at arbitrary coordinates (splitting origin-spanning genes and breaking adjacency), short-read assemblies produce partial plasmid contigs, and insertion sequences mediate multi-plasmid fusions (**cointegrates**) as well as tiny nested "russian doll" mobile circles that bridge unrelated lineages.

---

## How `plong` works

`plong` splits plasmid analysis into four stages, **`extract` -> `compact` -> `compare` -> `cluster`**, plus fast contig screening (**`search`**), tab-separated export (**`tsv`**), and interactive browser visualization (**`viz`**). Each stage reads and writes compact, indexed single-file `.bacz` archives powered by [`baclib`](https://github.com/tomdstanton/baclib), and downstream commands automatically run any earlier stages if you hand them raw FASTA files.

### 1. `extract`,  Call genes around the circle

`plong` predicts protein-coding open reading frames (ORFs) directly from FASTA files, training the gene caller on GC-matched representative sequence and scanning all records in parallel. For circular sequences, gene calling and gene-to-gene adjacency wrap seamlessly across the end of the FASTA record back to base 1, so an arbitrary linearization point never splits a boundary gene or breaks a conserved neighborhood.

### 2. `compact`,  Link proteins smoothly, keep exact codon changes, and separate backbone from cargo

Rather than reducing plasmids to raw DNA blocks or throwing sequences into rigid all-or-nothing orthogroup clusters, `plong compact` builds a shared pan-plasmid database in three steps:

- **Smooth protein homology instead of hard cutoffs:** identical coding DNA sequences and identical translated proteins are stored once across the cohort. Homologous proteins are then linked across a continuous amino-acid similarity map (down to 35% amino-acid identity over 70% alignment length by default). Borderline homologs, say 69% vs. 71% identity, are never artificially severed by a single hard clustering cutoff, and silent third-base DNA mutations never hide a conserved protein backbone.
- **Lossless codon-level precision:** keeping protein links does not mean throwing away nucleotide resolution. Similar DNA alleles of a gene are compressed as codon-by-codon differences against shared reference alleles, preserving every synonymous and non-synonymous base change for downstream SNP and `dN`/`dS` calculations.
- **Automatic backbone vs. cargo weighting (no external IS database):** instead of masking mobile elements against an incomplete curated library, `plong` measures **neighbor consistency** directly from your dataset. For each protein, it asks: *across the plasmids that carry this gene, how often does it sit between the same left and right gene neighbors, and how many copies appear per plasmid?*
  - Core backbone genes (`rep`, `par`, `tra`) tend to sit next to the same neighbors in a single copy per plasmid, earning a conservation score near **1.0**.
  - Promiscuous mobile elements (`IS26` transposases, recombinases, jumping resistance cassettes) show up next to different neighbors across plasmids and often in multiple copies, automatically dropping toward **0.0**.

### 3. `compare`,  Match circular gene orders and count coding SNPs

`plong compare` rapidly screens candidate pairs that share homologous genes, then matches the two plasmids' gene-order circles across both DNA strands, handling circular rotations, inversions, and inserted cassettes without needing a shared starting coordinate or an external integer-programming solver.

Because every gene already carries a backbone vs. cargo weight, each pair receives **separate biological readouts** rather than one blended distance:

- **Backbone similarity:** symmetric overlap of conserved operational genes (the primary signal for shared plasmid ancestry).
- **One-way containment:** the fraction of the smaller sequence's backbone contained inside the larger one (catching incomplete assembly fragments and multi-plasmid cointegrates).
- **Cargo similarity:** shared mobile cassettes, reported separately so horizontal cargo sharing can be tracked without distorting backbone clustering.
- **Structural rearrangements:** counts of strand inversions and inserted/deleted gene blocks along the aligned gene circle.
- **Coding nucleotide divergence:** exact coding SNPs, non-synonymous rate (`dN`), synonymous rate (`dS`), and coding ANI across aligned genes.

### 4. `cluster`, Three nested resolutions and explicit structural roles

Different biological questions need different resolutions, so `plong cluster` groups plasmids into **three nested tiers** in a single pass using density-guaranteed Leiden clustering (every cluster maintains a minimum average internal similarity regardless of how large the cohort grows):

1. **Communities:** broad plasmid families sharing the same operational backbone (default `>= 30%` symmetric backbone similarity).
2. **Structural subtypes:** plasmids within a community that also keep the same gene order (default `>= 80%` gene-order similarity and at most `1` strand inversion), matching what careful manual curation calls the same plasmid architecture.
3. **Outbreak clones:** plasmids within a subtype separated by at most `15` coding nucleotide differences (tunable via `--max-outbreak-snps` and `--max-outbreak-ds`) for fine-scale recent transmission tracking.

Instead of letting awkward records bridge unrelated groups, `plong` detects and labels them explicitly:

- **Fragments:** incomplete contigs that are strongly contained inside a single fuller plasmid are attached to that parent lineage without pulling full-length plasmids together.
- **Cointegrates:** large fused molecules containing two or more distinct plasmid backbones at once are flagged rather than merging their parent lineages.
- **Hubs:** small promiscuous mobile circles contained inside two or more otherwise unrelated communities are flagged and prevented from chaining those communities together.

### 5. `search`, `tsv`, and `viz` ,  Everyday workflows

- **`plong search`** maps draft assembly contigs or new isolates against an existing Stage-2 `.bacz` database without rebuilding the database. By checking how much of a query contig aligns to plasmid genes, and distinguishing backbone matches from isolated mobile cargo, it separates genuine plasmid contigs from chromosomal contigs that merely carry a resistance transposon, and can optionally append matched plasmids directly into the database.
- **`plong tsv`** streams any `.bacz` stage (`plasmids`, `orfs`, `proteins`, pairwise alignments, cluster `assignments`/`communities`, or `search` hits) straight to a TSV file (plain or `.gz`/`.zst`) or `stdout`.
- **`plong viz`** launches an interactive browser graph viewer for any `.bacz` archive, including pan-gene graphs, plasmid rings, bipartite plasmid-by-gene constellations (highlighting backbone vs. cargo links), and community/subtype/outbreak networks.

---

## How `plong` compares to `pling`, `MOB-suite`, and `mge-cluster`

### vs. `pling`

`pling` introduced a key insight for plasmid clustering: rather than trusting whole-sequence k-mer distances, it screens pairs by nucleotide containment, breaks shared regions into numbered synteny blocks, solves an Integer Linear Program (`dingII`) to count Double-Cut-and-Join-Indel (DCJ-Indel) rearrangements, and splits communities into subcommunities via label propagation while filtering high-degree "hub" plasmids.

`plong` builds on the same rearrangement-aware philosophy and improves on it in four practical ways:

1. **Protein homology over nucleotide synteny blocks:** `pling` defines its blocks from whole-DNA alignments, which fragment as silent third-codon-position mutations accumulate across older related backbones. `plong` compares translated proteins smoothly across evolutionary distance while keeping exact codon differences on hand for fine-scale SNP comparisons.
2. **Automatic backbone vs. mobile-cargo weighting:** in `pling`, a shared transposon counts just like any other shared block unless a plasmid trips a hard hub-degree cutoff. `plong` down-weights hyper-mobile genes (`IS26`, `Tn3`, `Tn4401`) automatically from their neighbor switching across the cohort, and reports cargo sharing separately instead of discarding it.
3. **Zero false merges and an outbreak-clone tier:** `pling`'s label-propagation subcommunities can merge structurally distinct plasmids across weak links (`7` false merges on the curated `addenbrookes` benchmark), and `pling` stops at structural subcommunities. `plong` uses density-guaranteed Leiden clustering (`0` false merges on `addenbrookes`) and adds a third **outbreak clone** tier bounded by exact coding SNPs and `dS`.
4. **Speed and zero workflow/solver overhead:** `pling` requires Snakemake plus an external Integer Linear Programming solver (`GLPK` or commercial `Gurobi`). `plong` runs directly in compiled Rust/NumPy arrays via `baclib`, processing 193 plasmids end-to-end from raw FASTA to 3-tier clusters in **~2.5 seconds** on a laptop from a single Python install.

### vs. `MOB-suite`

`MOB-suite` classifies plasmids using `Mash` nucleotide k-mer distances against curated reference databases of replicons, relaxases, and reference plasmids. It is fast and rarely splits near-identical plasmids, but it depends on what is already in its reference database, loses sensitivity under silent nucleotide drift, and ignores gene-order rearrangements, frequently merging distinct plasmid architectures that share replicon markers or mobile sequence (`23` false merges at the secondary cluster level on `addenbrookes`). `plong` clusters cohorts completely reference-free, while still supporting fast database lookups via `plong search`.

### vs. `mge-cluster`

`mge-cluster` counts exact DNA unitigs (short sequence words), projects plasmids into 2D with t-SNE, and clusters density blobs with HDBSCAN. Because unitigs carry no awareness of reading frames, silent codon synonyms, or gene order, shared transposons pull unrelated backbones into the same 2D blob (`84` false merges and only `18.0%` median shared core genes inside multi-plasmid clusters on `addenbrookes`).

### Benchmark snapshot (`addenbrookes` cohort)

Evaluated on the curated `addenbrookes` benchmark from the `pling` study (`193` plasmids spanning `131` curated ground-truth clusters). **Split-Join edits** count the total single-plasmid moves needed to turn a tool's clusters into the curated reference partition, broken into overly cautious **splits** vs. **false merges** of unrelated plasmids:

| Method | Clusters (truth = 131) | Split-Join Edits (Splits / False Merges; lower is better) | BCubed Precision (higher is better) | BCubed F1 (higher is better) | ARI (higher is better) | Median Core Genes (higher is better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`plong` (subtype)** | 138 | **8** (8 / **0**) | **1.000** | **0.975** | **0.934** | **76.0%** |
| `pling` (subcommunity) | 130 | 12 (5 / 7) | 0.959 | 0.964 | 0.917 | 72.0% |
| `MOB-suite` (secondary) | 111 | 23 (0 / 23) | 0.861 | 0.925 | 0.861 | 62.5% |
| `mge-cluster` | 57 | 86 (2 / 84) | 0.526 | 0.687 | 0.390 | 18.0% |

> [!NOTE]
> **Why `130` looks closer to `131` than `138`:** raw cluster counts hide opposing errors because over-splits push the total *up* while false merges pull it *down*. On `addenbrookes`, `pling`'s `5` splits and `7` false merges cancel out in the headline count (`130`, `12` total edits), whereas `plong` makes `0` false merges—so all `8` cautious splits appear directly in the count (`138`, `8` total edits), while those split variants remain grouped together inside the same Tier-1 community.

On an Apple Silicon laptop, `plong` completes the full `addenbrookes` pipeline (`extract` -> `compact` -> `compare` -> `cluster`) in **2.51 seconds** (~315 MB peak RAM), and runs the `62`-plasmid nested/cointegrate `russian_doll` benchmark in **0.73 seconds** while flagging mobile hub `pKPC_CAV1320` cleanly without chaining unrelated communities.

Full benchmark details, structural rearrangement tests (`PSD_A`–`PSD_D`), and interactive plots are available on the [Benchmarks page](https://tomdstanton.github.io/plong/benchmarks/).

---

## Assumptions and caveats

- **Circular assumption and linear plasmids:** `plong` is built primarily around circular replicons. By default (`--topology auto`), FASTA headers are checked for circular/linear annotations and untagged contigs are treated conservatively as linear; you can override this with `-t circular` (when you know all records are complete circles) or `-t linear`. True linear plasmids (for example, replicons with terminal inverted repeats or hairpin ends) and heavily fragmented short-read assemblies with only 1–2 genes per contig need care, run them with `-t linear`, group multi-contig plasmid bins with `--per-file`, or screen draft contigs against a complete database using `plong search`.
- **Zero-ORF sequences:** because `plong` is gene-first, very small cryptic sequences with no predicted open reading frames carry no gene-order signal and remain isolated singletons.
- **Beyond plasmids:** because no stage relies on plasmid-specific marker genes, `plong` works on other replicons too, including bacteriophages, integrative elements, and bacterial chromosomes.

---

## Installation

`plong` requires **Python 3.14+**.

```bash
# Core Python library
uv pip install plong

# With the command-line interface (recommended)
uv pip install 'plong[cli]'

# With CLI and interactive Cosmograph WebGL viewer (`plong viz`)
uv pip install 'plong[all]'
```

---

## Quickstart

### Command-line interface

Every stage reads from `stdin` and writes to `stdout` by default when piped (while refusing to print binary `.bacz` output to an interactive terminal if you forget `-o`), so you can run straight from FASTA to a TSV table or browser graph without temporary files:

```bash
# Cluster plasmids directly into a TSV table or inspect the pan-graph in your browser
plong cluster plasmids.fna | plong tsv > clusters.tsv
plong compact plasmids.fna | plong viz

# Stream sequences straight from NCBI `efetch` through every stage while saving checkpoints with `tee`
efetch -format fasta \
  | plong extract -t circular | tee stage1.bacz \
  | plong compact             | tee pan.bacz \
  | plong compare \
  | plong cluster \
  | plong tsv -c plasmid,community_id,subtype_id,outbreak_id
```

Or run step by step with explicit `-o` output files so you can keep, inspect, and incrementally extend your Stage-2 database:

```bash
# 1. Predict circular-aware ORFs and gene-order graphs
plong extract plasmids.fna -t circular -o stage1.bacz

# 2. Deduplicate alleles/proteins, compute homology & backbone conservation
plong compact stage1.bacz -o pan.bacz

# 3. Align circular gene orders and compute coding SNPs / dN / dS
plong compare pan.bacz -o comparisons.bacz

# 4. Partition into communities -> structural subtypes -> outbreak clones
plong cluster comparisons.bacz -o clusters.bacz

# Screen draft assembly contigs against the Stage-2 database
plong search pan.bacz draft_assembly.fna -o hits.bacz
plong tsv hits.bacz

# Open an interactive browser graph of any .bacz stage (requires `plong[viz]`)
plong viz pan.bacz
```

### Python API

Every CLI command is a thin wrapper around the same Python classes in [`plong`](https://tomdstanton.github.io/plong/reference/):

```python
from plong.pipeline import PlongPipeline

# Run all four stages from FASTA (or any earlier .bacz file)
pipe = PlongPipeline()
clusters = pipe.run_files("plasmids.fna")

print(
    f"{clusters.num_plasmids} plasmids -> "
    f"{len(clusters)} communities, "
    f"{clusters.num_subtypes} subtypes, "
    f"{clusters.num_outbreaks} outbreak clones"
)

# Per-plasmid assignments as contiguous NumPy arrays
assignments = clusters.assignments
```

For full module documentation, equations, and API examples, see the [online documentation](https://tomdstanton.github.io/plong/).
