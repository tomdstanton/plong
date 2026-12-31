<div align="center">
  <img alt="plong" src="docs/assets/logo.svg" width="267" height="150">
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
> plong is currently under alpha-phase construction. While everything is tested before commit,
> the Python API and CLI flags may experience breaking changes before 1.0.

plong is a gene-first Python library and command-line tool for fetching, assembling, comparing, clustering, and searching plasmids. Instead of treating plasmids as flat DNA strings or [k-mer](https://en.wikipedia.org/wiki/K-mer) bags, plong represents each replicon as a circular or linear gene-order graph built on [baclib](https://github.com/tomdstanton/baclib)'s columnar [NumPy](https://numpy.org/) and [Rust](https://www.rust-lang.org/) engines.

Nothing in plong depends on plasmid-specific marker databases, so the same gene-order workflow also applies to phages, integrative elements, and whole chromosomes.

*(And yes, plong is a terrible name; it only exists because it sounds funny next to [pling](https://github.com/iqbal-lab-org/pling).)*

## Quickstart

Requires **Python 3.14+**. Install plong with [uv](https://docs.astral.sh/uv/) or pip:

```bash
# Core Python library
uv add plong

# With the command-line interface (recommended)
uv pip install 'plong[cli]'

# With CLI and interactive Cosmograph WebGL viewer (plong viz)
uv pip install 'plong[all]'
```

### Command-line workflows

Every command reads from stdin and writes compact binary [`.bacz`](https://tomdstanton.github.io/baclib/reference/baclib/io/bacz/) streams to stdout when piped (refusing to dump binary output to an interactive terminal if `-o` is omitted). Downstream commands automatically run upstream steps when given raw [FASTA](https://en.wikipedia.org/wiki/FASTA_format), `Seqs`, or `Assemblies` inputs.

```bash
# Fetch filtered plasmids from PLSDB (with automatic NCBI nuccore failover) into a pan-plasmid DB and synteny prior
plong fetch -s 573 | plong compact -o pan_573.bacz
plong fetch -s 573 --exclude pan_573.bacz | plong compact -b pan_573.bacz -o pan_573.bacz
# Optional: annotate 1 representative per homology cluster via SeqHub gLM2 (requires internet & SEQHUB_TOKEN)
plong annotate pan_573.bacz -i
plong prior pan_573.bacz -o prior_573.bacz

# Assemble plasmids guided by PanPriors and screen against the pan-plasmid database
plong assemble prior_573.bacz sample_R1.fq.gz sample_R2.fq.gz --long ont.fq.gz \
  | tee assemblies.bacz \
  | plong search pan_573.bacz \
  | plong tsv

# Cluster a FASTA cohort straight into TSV or open an interactive browser graph
plong cluster plasmids.fna | plong tsv > clusters.tsv
plong compact plasmids.fna | plong viz

# Stream plasmids from plong fetch through the clustering pipeline while saving checkpoints
plong fetch -s 573 \
  | plong extract | tee genomes.bacz \
  | plong compact | tee pan.bacz \
  | plong compare \
  | plong cluster \
  | plong tsv -c plasmid,community_id,subtype_id,outbreak_id

# Arbitrary external FASTA streams (e.g. NCBI Entrez efetch) pipe through the exact same commands
efetch -format fasta \
  | plong extract -t circular | tee genomes.bacz \
  | plong compact             | tee pan.bacz \
  | plong compare \
  | plong cluster \
  | plong tsv -c plasmid,community_id,subtype_id,outbreak_id
```

To inspect or keep intermediate files on disk, pass explicit `-o` paths at each step:

```bash
plong fetch -s 573 -o plasmids.bacz
plong extract plasmids.bacz -o genomes.bacz   # or: plong extract plasmids.fna -t circular -o genomes.bacz
plong compact genomes.bacz -o pan.bacz
plong prior pan.bacz -o priors.bacz
plong compare pan.bacz -o comparisons.bacz
plong cluster comparisons.bacz -o clusters.bacz
plong search pan.bacz draft_assembly.fna -o hits.bacz
plong tsv hits.bacz
plong viz pan.bacz
```

### Python API

Every CLI subcommand wraps the same immutable [baclib](https://tomdstanton.github.io/baclib/) pipeline classes in [plong](https://tomdstanton.github.io/plong/reference/):

```python
from plong.workflow import PlongWorkflow

# Fetch filtered PLSDB / NCBI nuccore plasmids to disk (equivalent to `plong fetch`)
PlongWorkflow.fetch_plsdb("plasmids.bacz", species=("573",))

# Run the clustering pipeline from FASTA or any upstream .bacz archive
clusters = PlongWorkflow().run_files("plasmids.bacz")

print(
    f"{clusters.num_plasmids} plasmids -> "
    f"{len(clusters)} communities, "
    f"{clusters.num_subtypes} subtypes, "
    f"{clusters.num_outbreaks} outbreak clones"
)

# Per-plasmid assignments as contiguous NumPy columns
assignments = clusters.assignments
```

## Why Plasmids Are Hard to Compare

For bacterial chromosomes, whole-genome [Average Nucleotide Identity](https://en.wikipedia.org/wiki/Average_nucleotide_identity) (ANI) or [Mash](https://github.com/marbl/Mash) k-mer distance tracks ancestry well because most of the molecule evolves vertically along a single tree. Plasmids break that assumption because almost every plasmid combines two different evolutionary tempos on the same circle:

- **A conserved operational backbone** (rep replication, par partitioning, and tra/mob transfer genes) that maintains plasmid survival and transfer over long timescales. Related backbones accumulate silent third-codon-position mutations and occasional inversions while their translated proteins and local gene order stay recognizable.
- **Fast-moving mobile cargo** (insertion sequences such as IS26, transposons such as Tn3 and Tn4401, integrons, and resistance cassettes) that jumps horizontally between unrelated backbones and onto chromosomes, often in multiple copies.

Standard whole-sequence tools stumble on this structure in predictable ways:

- **Silent DNA drift hides real relationships:** homologous backbones whose proteins remain 75–90% identical can drop below 80% nucleotide identity through synonymous substitutions, breaking whole-DNA alignments and k-mer sketches.
- **Recent cargo creates false merges:** a 10 kb transposon that moved between two unrelated plasmids recently is ~100% identical at the nucleotide level, pulling unrelated backbones into the same cluster.
- **Circles, fragments, and fusions break rigid coordinates:** FASTA files cut circular plasmids at arbitrary origins (splitting boundary genes and breaking gene adjacency), short-read assemblies yield partial contigs, and insertion sequences mediate multi-plasmid fusions (**cointegrates**) as well as tiny nested mobile circles that bridge unrelated lineages.

## How plong Works

plong is built as composable `.bacz` tools anchored around a shared **pan-plasmid database** (`PanPlasmids`), spanning database & prior construction (`fetch`, `extract`, `compact`, `prior`), pan-guided assembly & screening (`assemble`, `search`), pairwise comparison & three-tier clustering (`compare`, `cluster`, composed in `PlongPipeline`), and export & visualization (`tsv`, `viz`). Every tool reads and writes self-describing `.bacz` archives.

### Database & pan-gene synteny priors (`fetch`, `extract`, `compact`, `prior`)

- **Reference retrieval (`plong fetch`):** queries [PLSDB](https://ccb-microbe.cs.uni-saarland.de/plsdb2025/) directly via baclib's `PlsdbClient` (automatically failing over sequence downloads to NCBI `nuccore` via `NcbiNuccoreClient` when PLSDB's asynchronous FASTA job endpoint is unavailable), filtering by length (2–350 kbp by default; raise `--max-length` or pass `--max-length 0` for >350 kbp megaplasmid families), topology (circular by default), and optional NCBI TaxID or species filters. It stamps exact topology tags onto sequence headers, supports incremental updates via `--exclude existing.bacz`, and streams `Seqs` `.bacz` chunks directly into `plong compact` or compressed FASTA.
- **Circular-aware gene-order graphs (`plong extract`):** calls [open reading frames](https://en.wikipedia.org/wiki/Open_reading_frame) (ORFs) using baclib's [Prodigal](https://github.com/hyattpd/Prodigal)-based gene caller, training shared models across 5% GC-content bands and scanning records in parallel into `Genomes` (`genomes.bacz`). On circular replicons, both ORF prediction and gene-to-gene adjacency wrap seamlessly across the sequence boundary so arbitrary FASTA cut points never split boundary genes. Assembly graphs (`Assemblies` and `.gfa`) project ORFs directly across unitig overlap [CIGARs](https://en.wikipedia.org/wiki/Sequence_alignment#Representations).
- **Pan-plasmid database (`plong compact`):** rather than locking genes into rigid all-or-nothing orthogroups, `plong compact` compiles gene-order graphs into a shared `PanPlasmids` database (`pan.bacz`) with:
  - **Continuous protein homology:** identical coding DNA sequences and identical proteins are stored once across the cohort. Homologous proteins are connected in a sparse [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) similarity matrix (down to 35% amino-acid identity over 70% alignment span by default), so borderline homologs are never severed by a hard clustering boundary and synonymous DNA drift never obscures related backbones.
  - **Lossless codon-level compression:** similar DNA alleles of a gene are stored as codon-by-codon deltas against shared keyframes, preserving every synonymous and non-synonymous nucleotide change for SNP and [dN/dS](https://en.wikipedia.org/wiki/Ka/Ks_ratio) calculations.
  - **Automatic backbone vs. cargo weighting:** without any external insertion-sequence database, plong scores each protein's **neighbor consistency** across the cohort—how often it sits between homologous left and right neighbors and how many copies appear per plasmid. Single-copy operational backbone genes (rep, par, tra) score near 1.0, while multi-copy mobile elements (IS26, recombinases, jumping resistance cassettes) drop toward 0.0.
- **Pan-gene synteny priors (`plong prior`):** compiles a `PanPlasmids` database into a compact `PanPriors` archive (`priors.bacz`) scaled to full PLSDB cohorts (50,000+ plasmids). Orthologous proteins are collapsed via Leiden CPM (`min_similarity = 0.80`), compressed coding alleles (`CodonDeltas`) are embedded directly for indel-only consensus polishing, any `PanPlasmids` functional annotations lift over automatically at zero network cost, and a parallel Rust kernel (`pl_prior_build_transitions`) walks $h = 1 \dots 6$ hops across every replicon to precompute directional $5'/3'$ pole Shannon entropies, empirical-Bayes pole specificities, collinear and inverted log-odds scores, physical gap distributions, and pan-community co-membership weights.
- **Protein functional annotation (`plong annotate`):** queries [SeqHub](https://seqhub.org/)'s gLM2 protein language model API via baclib's `SeqHubClient` (`Tool[PanPlasmids, PanPlasmids]`, requiring internet access and `SEQHUB_TOKEN` / `SEQHUB_API_KEY`) in 128-protein batches. Homologous proteins in `PanPlasmids` are clustered first (`--min-similarity 0.80`) so only **one representative protein per cluster** is sent to SeqHub and annotations are broadcast across all cluster members while skipping already-annotated clusters. Once `PanPlasmids` is annotated, `plong prior`, `plong assemble`, `plong extract`, `plong tsv`, and `plong viz` carry annotations forward automatically offline, surfacing functional descriptions, clickable Swiss-Prot links, scores, and `% identity` across gene views and TSV tables.

### Pan-guided plasmid assembly & contig screening (`assemble`, `search`)

`plong assemble <database.bacz> [inputs...]` recovers plasmids from paired or interleaved short reads, long reads, hybrid short + long reads, or pre-built [GFA](https://gfa-spec.github.io/GFA-spec/) graphs into assembly graph archives (`Assemblies`, `assemblies.bacz`), accepting either `PanPriors` or `PanPlasmids` directly and auto-scaling its maximum retained plasmid size from the reference database (`--max-plasmid-bp` overrides explicitly):

- **Long-read graph engines & columnar consensus:** dispatches long reads explicitly (`--long-mode auto|mdbg|olc`) from empirical read-to-read sequence error—minimizer de Bruijn (`mdbg`) for accurate long reads and Rust overlap-layout-consensus (`olc`, `pl_assemble_olc_layout`) for noisy long reads, followed by competitive read recruitment and columnar `ConsensusCaller` read + indels-only coding-allele polishing (preserving read-driven SNPs).
- **Joint Rust physical-end solver:** fuses multi-hop `PanPriors` synteny across terminal ORFs, pan-community affinity, cDBG repeat-corridor paths (`pl_assemble_corridor_paths`), paired-end and split long-read pole links (`pl_assemble_read_pole_links`), and coverage/GC continuity into capacitated matching (`pl_assemble_solve_stitching`) with chimera-safe tie-margin gating.
- **Exact DNA contraction & `0M` dropout scaffolding:** contracts confident cDBG repeat corridors, long-read spans, and local dovetail / $k=19$ tip micro-assemblies in parallel Rust (`pl_assemble_contract_walks`), detaches chromosomal arms across shared IS26/Tn3 bridges, partitions co-resident plasmids by pan-community affinity, and links unclosed syntenic dropouts inside the same plasmid `Assembly` via `0M` `ContigEdge` scaffolds and `Walks`.

`plong search` screens query contigs or assembly graphs (`Assemblies`) against an existing `PanPlasmids` database without rebuilding it (`SearchHits`, `hits.bacz`), separating genuine plasmid matches from chromosomal contigs carrying a single transposon and optionally appending matched plasmids to the database.

### Pairwise comparison & three-tier clustering (`compare`, `cluster`, `PlongPipeline`)

`plong compare` screens candidate pairs sharing homologous genes inside a `PanPlasmids` database, then aligns each pair's circular gene-order graphs across both strands using a sparse [Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm) [quadratic assignment](https://en.wikipedia.org/wiki/Quadratic_assignment_problem) solver into `PlasmidComparisons` (`comparisons.bacz`). Because the three bidirected gene-orientation channels (codirectional, convergent, divergent) are invariant to circular rotation and reverse complementation, plasmids align without a shared origin or external integer-programming solver. Each pair receives separate biological metrics:

- **Backbone similarity:** symmetric overlap of conserved operational genes.
- **One-way containment:** fraction of the smaller plasmid's backbone contained in the larger one, exposing partial fragments and cointegrates.
- **Cargo similarity:** collinear mobile-cassette overlap reported separately from backbone ancestry.
- **Structural rearrangements:** counts of strand inversions and inserted or deleted gene blocks.
- **Coding divergence:** exact coding SNPs, non-synonymous rate (dN), synonymous rate (dS), and coding ANI across aligned alleles.

`plong cluster` partitions pairwise comparisons into three nested tiers (`PlasmidClusters`, `clusters.bacz`) using [Constant Potts Model](https://en.wikipedia.org/wiki/Potts_model) [Leiden](https://en.wikipedia.org/wiki/Leiden_algorithm) clustering, which guarantees a minimum average internal similarity regardless of cohort size:

- **Communities:** broad plasmid families sharing the same operational backbone (default >= 30% symmetric backbone similarity).
- **Structural subtypes:** plasmids within a community preserving gene order (default >= 80% synteny-weighted similarity and at most 1 strand inversion).
- **Outbreak clones:** plasmids within a subtype separated by at most 15 coding nucleotide differences (tunable with `--max-outbreak-snps` and `--max-outbreak-ds`).

Problematic structures are labelled explicitly instead of chaining unrelated groups together:

- **Fragments:** incomplete contigs strongly contained inside one fuller plasmid attach to that parent lineage without pulling complete plasmids together.
- **Cointegrates:** fused molecules containing two or more distinct plasmid backbones are flagged instead of merging their parent lineages.
- **Hubs:** small mobile circles contained inside two or more unrelated communities are flagged and prevented from bridging them.

### Tabular export & interactive WebGL visualization (`tsv`, `viz`)

- `plong tsv` streams any `.bacz` archive (`Assemblies`, `Genomes`, `PanPlasmids`, `PanPriors`, `PlasmidComparisons`, `PlasmidClusters`, or `SearchHits`) directly to TSV (plain or `.gz`/`.bz2`/`.xz`/`.zst`) or stdout.
- `plong viz` exports [Apache Arrow](https://arrow.apache.org/) / [Parquet](https://parquet.apache.org/) tables or launches an interactive [Cosmograph](https://cosmograph.app/) [WebGL](https://en.wikipedia.org/wiki/WebGL) viewer for any supported `.bacz` archive or `.gfa` graph, with pan-gene networks, unitig overlap graphs, plasmid rings, bipartite backbone-vs-cargo constellations, and click-to-copy AA/DNA sequences.

## Comparison with pling, MOB-suite, and mge-cluster

### vs. [pling](https://github.com/iqbal-lab-org/pling)

pling pioneered rearrangement-aware plasmid clustering by breaking nucleotide alignments into synteny blocks, solving an [integer linear program](https://en.wikipedia.org/wiki/Integer_programming) (dingII) for [Double-Cut-and-Join](https://en.wikipedia.org/wiki/Double_cut_and_join_model) (DCJ-Indel) distance, and splitting communities via [label propagation](https://en.wikipedia.org/wiki/Label_propagation_algorithm) with hub filtering. plong extends this approach in four practical ways:

- **Protein homology over DNA synteny blocks:** nucleotide blocks fracture as synonymous substitutions accumulate across older backbones; plong aligns translated proteins across evolutionary distance while keeping lossless codon deltas for SNP resolution.
- **Automatic backbone vs. cargo weighting:** plong down-weights promiscuous transposons (IS26, Tn3, Tn4401) continuously from cohort-wide neighbor switching and reports cargo sharing separately rather than treating every shared block identically.
- **Zero false merges and an outbreak tier:** Constant Potts Model Leiden clustering avoids label-propagation chaining (0 false merges vs. 7 for pling on addenbrookes) and adds an outbreak-clone tier bounded by coding SNPs and dS.
- **Single-install speed:** pling orchestrates [Snakemake](https://snakemake.github.io/) and an external ILP solver ([GLPK](https://www.gnu.org/software/glpk/) or [Gurobi](https://www.gurobi.com/)). plong runs natively in Rust/NumPy via baclib, clustering 193 plasmids from raw FASTA in ~2.5 seconds on a laptop.

### vs. [MOB-suite](https://github.com/phac-nml/mob-suite)

MOB-suite classifies plasmids using Mash nucleotide k-mer distances against curated replicon, relaxase, and plasmid reference databases. It is fast and rarely over-splits near-identical plasmids, but it depends on database coverage, loses sensitivity under synonymous drift, and ignores gene-order rearrangements (23 false merges at the secondary cluster level on addenbrookes). plong clusters cohorts completely reference-free while supporting database lookups via `plong search`.

### vs. [mge-cluster](https://gitlab.com/sirarredondo/mge-cluster)

mge-cluster counts exact DNA unitigs, embeds plasmids in 2D with [t-SNE](https://en.wikipedia.org/wiki/T-distributed_stochastic_neighbor_embedding), and clusters density blobs with [HDBSCAN](https://en.wikipedia.org/wiki/HDBSCAN). Without reading-frame, codon, or gene-order awareness, shared transposons pull unrelated backbones together (84 false merges and 18.0% median shared core genes on addenbrookes).

### Benchmark snapshot (addenbrookes cohort)

Evaluated on the curated addenbrookes benchmark from the pling study (193 plasmids spanning 131 curated ground-truth clusters). Split-Join edits count the total single-plasmid moves needed to turn a tool's partition into the reference partition, broken into cautious **splits** vs. **false merges** of unrelated plasmids:

| Method | Clusters (truth = 131) | Split-Join Edits (Splits / False Merges; lower is better) | BCubed Precision (higher is better) | BCubed F1 (higher is better) | [ARI](https://en.wikipedia.org/wiki/Rand_index#Adjusted_Rand_index) (higher is better) | Median Core Genes (higher is better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **plong (subtype)** | 138 | **8** (8 / **0**) | **1.000** | **0.975** | **0.934** | **76.0%** |
| pling (subcommunity) | 130 | 12 (5 / 7) | 0.959 | 0.964 | 0.917 | 72.0% |
| MOB-suite (secondary) | 111 | 23 (0 / 23) | 0.861 | 0.925 | 0.861 | 62.5% |
| mge-cluster | 57 | 86 (2 / 84) | 0.526 | 0.687 | 0.390 | 18.0% |

> [!NOTE]
> **Why 130 looks closer to 131 than 138:** raw cluster counts cancel out opposing errors because splits push the count up while false merges pull it down. On addenbrookes, pling's 5 splits and 7 false merges cancel to 130 (12 total edits), whereas plong makes 0 false merges so all 8 cautious splits appear in the total (138, 8 total edits) while remaining grouped inside the same Tier-1 community.

On Apple Silicon, plong runs the full addenbrookes pipeline (`extract` -> `compact` -> `compare` -> `cluster`) in **2.51 seconds** (~315 MB peak RAM) and completes the 62-plasmid russian_doll nested transposon set in **0.73 seconds** while flagging hub pKPC_CAV1320 without chaining unrelated communities. See the [Benchmarks page](https://tomdstanton.github.io/plong/benchmarks/) for interactive plots and rearrangement tests (PSD_A–PSD_D).

## Assumptions and Caveats

- **Circular vs. linear sequences:** by default (`--topology auto`), FASTA headers are checked for circular/linear tags and untagged records are treated conservatively as linear; override with `-t circular` or `-t linear`. For linear plasmids or fragmented draft bins, use `-t linear`, group multi-contig bins with `--per-file`, or screen contigs against a complete `PanPlasmids` database with `plong search`.
- **Zero-ORF sequences:** small cryptic sequences with no predicted open reading frames carry no gene-order signal and remain isolated singletons.
- **Beyond plasmids:** because no clustering step depends on plasmid-specific marker libraries, plong works equally well on phages, integrative elements, and whole bacterial chromosomes.

## Where to Go Next

- **[Architecture](https://tomdstanton.github.io/plong/architecture/):** how plong's domain containers, gene-order matching, codon deltas, and `.bacz` streaming fit together under the hood.
- **[Benchmarks](https://tomdstanton.github.io/plong/benchmarks/):** interactive runtime, scaling, and clustering accuracy benchmarks against pling, MOB-suite, and mge-cluster.
- **[CLI Usage](https://tomdstanton.github.io/plong/cli/):** complete command-line flag reference and pipe examples powered by [pyclio](https://github.com/tomdstanton/clio).
- **[Python API Reference](https://tomdstanton.github.io/plong/reference/):** auto-generated module documentation, equations, and examples.
- **[Contributing](https://tomdstanton.github.io/plong/contributing/)** and **[Release Notes](https://tomdstanton.github.io/plong/releases/):** local development setup, architectural checks, and changelog.
