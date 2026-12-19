"""Official pytest-benchmark suite for per-stage runtime and cohort-size scaling."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from baclib.seq.genome import Genomes

from benchmarks.bench_pling import PlingDatasets
from plong.cluster import Clusterer
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator, PlasmidComparisons
from plong.extract import Extractor
from plong.io import Archive
from plong.pipeline import PlongPipeline

pytestmark = pytest.mark.skipif(
    not (PlingDatasets.PLING_DIR / "fastas" / "addenbrookes.txt").is_file(),
    reason="pling benchmark submodule not checked out",
)


@dataclass(frozen=True, slots=True)
class PreparedCohort:
    """Precomputed upstream stage outputs so each stage benchmark isolates its own runtime."""

    name: str
    fastas: tuple[Path, ...]
    n_plasmids: int
    stage1: Genomes
    pan: PanPlasmids
    comparisons: PlasmidComparisons


@pytest.fixture(scope="module")
def prepared_cohorts() -> dict[str, PreparedCohort]:
    """Prepare russian_doll (62) and addenbrookes (193) inputs once per benchmark run."""
    manifests = (
        ("russian_doll", "fastas/russian_doll.txt"),
        ("addenbrookes", "fastas/addenbrookes.txt"),
    )
    cohorts: dict[str, PreparedCohort] = {}
    for key, rel_manifest in manifests:
        fastas = PlingDatasets.read_fasta_manifest(rel_manifest)
        stage1 = Extractor()(Archive.read_fasta(fastas))
        pan = Compactor()(stage1)
        comparisons = Comparator()(pan)
        cohorts[key] = PreparedCohort(
            name=key,
            fastas=fastas,
            n_plasmids=len(fastas),
            stage1=stage1,
            pan=pan,
            comparisons=comparisons,
        )
    return cohorts


@pytest.fixture(scope="module")
def addenbrookes_fastas() -> tuple[Path, ...]:
    """Deterministic sorted addenbrookes FASTA paths for scaling subsets."""
    return tuple(sorted(PlingDatasets.read_fasta_manifest("fastas/addenbrookes.txt")))


@pytest.mark.benchmark(group="stages")
class TestStageBenchmarks:
    """Isolated per-stage and end-to-end runtime benchmarks on russian_doll and addenbrookes."""

    @pytest.mark.parametrize("dataset_key", ["russian_doll", "addenbrookes"])
    def test_extract(self, benchmark: Any, prepared_cohorts: dict[str, PreparedCohort], dataset_key: str) -> None:
        cohort = prepared_cohorts[dataset_key]
        benchmark.extra_info.update({"dataset": dataset_key, "n_plasmids": cohort.n_plasmids, "stage": "extract"})
        ext = Extractor()
        res = benchmark.pedantic(
            lambda p: ext(Archive.read_fasta(p)), args=(cohort.fastas,), rounds=3, warmup_rounds=0, iterations=1
        )
        assert len(res) == cohort.n_plasmids

    @pytest.mark.parametrize("dataset_key", ["russian_doll", "addenbrookes"])
    def test_compact(self, benchmark: Any, prepared_cohorts: dict[str, PreparedCohort], dataset_key: str) -> None:
        cohort = prepared_cohorts[dataset_key]
        benchmark.extra_info.update({"dataset": dataset_key, "n_plasmids": cohort.n_plasmids, "stage": "compact"})
        res = benchmark.pedantic(Compactor(), args=(cohort.stage1,), rounds=3, warmup_rounds=0, iterations=1)
        assert len(res) == cohort.n_plasmids

    @pytest.mark.parametrize("dataset_key", ["russian_doll", "addenbrookes"])
    def test_compare(self, benchmark: Any, prepared_cohorts: dict[str, PreparedCohort], dataset_key: str) -> None:
        cohort = prepared_cohorts[dataset_key]
        benchmark.extra_info.update({"dataset": dataset_key, "n_plasmids": cohort.n_plasmids, "stage": "compare"})
        res = benchmark.pedantic(Comparator(), args=(cohort.pan,), rounds=5, warmup_rounds=1, iterations=1)
        assert res.num_plasmids == cohort.n_plasmids

    @pytest.mark.parametrize("dataset_key", ["russian_doll", "addenbrookes"])
    def test_cluster(self, benchmark: Any, prepared_cohorts: dict[str, PreparedCohort], dataset_key: str) -> None:
        cohort = prepared_cohorts[dataset_key]
        benchmark.extra_info.update({"dataset": dataset_key, "n_plasmids": cohort.n_plasmids, "stage": "cluster"})
        res = benchmark.pedantic(Clusterer(), args=(cohort.comparisons,), rounds=15, warmup_rounds=2, iterations=1)
        assert res.num_plasmids == cohort.n_plasmids

    @pytest.mark.parametrize("dataset_key", ["russian_doll", "addenbrookes"])
    def test_end_to_end(self, benchmark: Any, prepared_cohorts: dict[str, PreparedCohort], dataset_key: str) -> None:
        cohort = prepared_cohorts[dataset_key]
        benchmark.extra_info.update({"dataset": dataset_key, "n_plasmids": cohort.n_plasmids, "stage": "end_to_end"})
        pipe = PlongPipeline()
        res = benchmark.pedantic(
            lambda p: pipe(Archive.read_fasta(p)), args=(cohort.fastas,), rounds=3, warmup_rounds=0, iterations=1
        )
        assert res.num_plasmids == cohort.n_plasmids


@pytest.mark.benchmark(group="scaling")
class TestScalingBenchmarks:
    """End-to-end scaling benchmarks across nested addenbrookes cohort sizes."""

    @pytest.mark.parametrize("n_plasmids", [25, 50, 100, 150])
    def test_scaling_end_to_end(self, benchmark: Any, addenbrookes_fastas: tuple[Path, ...], n_plasmids: int) -> None:
        subset = addenbrookes_fastas[:n_plasmids]
        benchmark.extra_info.update({"dataset": "addenbrookes", "n_plasmids": n_plasmids, "stage": "end_to_end"})
        pipe = PlongPipeline()
        res = benchmark.pedantic(
            lambda p: pipe(Archive.read_fasta(p)), args=(subset,), rounds=3, warmup_rounds=0, iterations=1
        )
        assert res.num_plasmids == n_plasmids
