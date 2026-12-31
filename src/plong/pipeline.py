r"""Declarative end-to-end plasmid clustering pipeline ([`PlongPipeline`][plong.pipeline.PlongPipeline]).

[`PlongPipeline`][plong.pipeline.PlongPipeline] connects plong's core in-memory
[`Tool`][baclib.pipeline.Tool] engines on top of [`Pipeline`][baclib.pipeline.Pipeline]:

1. [`Extractor`][plong.extract.Extractor]: `Seqs | Assemblies` $\to$
   [`Genomes`][baclib.seq.genome.Genomes] (gene prediction and gene-order graphs).
2. [`Compactor`][plong.compact.Compactor]: [`Genomes`][baclib.seq.genome.Genomes] $\to$
   [`PanPlasmids`][plong.compact.PanPlasmids] (allele/protein deduplication, protein homology,
   codon delta compression, and neighbor conservation).
3. [`Comparator`][plong.compare.Comparator]: [`PanPlasmids`][plong.compact.PanPlasmids] $\to$
   [`PlasmidComparisons`][plong.compare.PlasmidComparisons] (graph alignment and codon divergence).
4. [`Clusterer`][plong.cluster.Clusterer]: [`PlasmidComparisons`][plong.compare.PlasmidComparisons]
   $\to$ [`PlasmidClusters`][plong.cluster.PlasmidClusters] (communities, structural subtypes, and
   outbreak clones).

Configured pipelines can be called directly on in-memory [`Seqs`][baclib.seq.models.Seqs] or
[`Assemblies`][baclib.seq.assembly.Assemblies], sliced into shorter chains via
[`to_pan`][plong.pipeline.PlongPipeline.to_pan], [`to_prior`][plong.pipeline.PlongPipeline.to_prior],
and [`to_comparisons`][plong.pipeline.PlongPipeline.to_comparisons], or saved and reloaded as
`.bacz` files with `.save()` / `.load()`. For file, `.bacz`, stdin/stdout streaming, and
PLSDB/NCBI workflow drivers, see [`PlongWorkflow`][plong.workflow.PlongWorkflow].

Examples:
    Run the clustering pipeline in memory on a small synthetic plasmid cohort:

    ```python
    from baclib.seq.gene import GeneFinder
    from baclib.seq.models import Seqs
    from plong.compare import Comparator
    from plong.extract import Extractor
    from plong.pipeline import PlongPipeline

    sd = b"AAGGAGGTGATAA"
    sp = b"GCTAGCTAGCATCGATCGAT" * 6
    g1 = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
    g2 = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
    dna = sp + sd + g1 + sp + sd + g2 + sp
    seqs = Seqs.from_parts([b"p_01 [topology=circular]", b"p_02 [topology=circular]"], [dna, dna])

    pipe = PlongPipeline(
        extractor=Extractor(gene_finder=GeneFinder(meta=True)),
        comparator=Comparator(min_prefilter_sim=0.0, min_gain=0.0),
    )
    clusters = pipe(seqs)
    assert clusters.num_plasmids == 2
    assert len(clusters) == 1
    ```
"""

from dataclasses import field
from typing import ClassVar

from baclib.pipeline import ChainPipeline, Pipeline
from baclib.seq.assembly import Assemblies
from baclib.seq.models import Seqs

from plong.cluster import Clusterer, PlasmidClusters
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor
from plong.prior import PanPriors, PriorBuilder


class PlongPipeline(Pipeline[Seqs | Assemblies, PlasmidClusters]):
    r"""Declarative plasmid clustering pipeline turning sequences or assembly graphs into nested clusters.

    Calling `PlongPipeline()(inputs)` runs `extractor -> compactor -> comparator -> clusterer` in
    sequence on [`Seqs`][baclib.seq.models.Seqs] or [`Assemblies`][baclib.seq.assembly.Assemblies].
    Because it subclasses [`Pipeline`][baclib.pipeline.Pipeline], every parameter can be serialized
    to and restored from a `.bacz` file with `.save(path)` and `PlongPipeline.load(path)`.

    Attributes:
        extractor: [`Extractor`][plong.extract.Extractor] converting `Seqs | Assemblies` into
            gene-order graphs ([`Genomes`][baclib.seq.genome.Genomes]).
        compactor: [`Compactor`][plong.compact.Compactor] building the pan-plasmid database
            ([`PanPlasmids`][plong.compact.PanPlasmids]).
        comparator: [`Comparator`][plong.compare.Comparator] producing pairwise comparisons
            ([`PlasmidComparisons`][plong.compare.PlasmidComparisons]).
        clusterer: [`Clusterer`][plong.cluster.Clusterer] producing three-tier plasmid clusters
            ([`PlasmidClusters`][plong.cluster.PlasmidClusters]).
    """

    streamable: ClassVar[bool] = False

    extractor: Extractor = field(default_factory=Extractor)
    compactor: Compactor = field(default_factory=Compactor)
    comparator: Comparator = field(default_factory=Comparator)
    clusterer: Clusterer = field(default_factory=Clusterer)

    def to_pan(self) -> ChainPipeline[Seqs | Assemblies, PanPlasmids]:
        r"""Build a chain (`extractor | compactor`) returning a [`PanPlasmids`][plong.compact.PanPlasmids] database."""
        return self.extractor | self.compactor

    def to_prior(self, prior_builder: PriorBuilder | None = None) -> ChainPipeline[Seqs | Assemblies, PanPriors]:
        r"""Build a chain (`extractor | compactor | prior_builder`) returning [`PanPriors`][plong.prior.PanPriors]."""
        return self.extractor | self.compactor | (PriorBuilder() if prior_builder is None else prior_builder)

    def to_comparisons(self) -> ChainPipeline[Seqs | Assemblies, PlasmidComparisons]:
        r"""Build a chain (`extractor | compactor | comparator`) returning [`PlasmidComparisons`][plong.compare.PlasmidComparisons]."""
        return self.extractor | self.compactor | self.comparator
