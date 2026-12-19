"""Regression tests on the local pling benchmark submodule datasets."""

import csv
from pathlib import Path

import numpy as np
import pytest
from baclib.math.clustering import Clusters

from plong.cluster import PlasmidClusterFlags
from plong.compare import Comparator, PlasmidComparisonFlags
from plong.io import Archive
from plong.pipeline import PlongPipeline

PLING_DIR = Path(__file__).resolve().parent / "benchmarks" / "pling"
pytestmark = pytest.mark.skipif(
    not (PLING_DIR / "fastas" / "addenbrookes.txt").is_file(),
    reason="pling benchmark submodule not checked out",
)


def _resolve_manifest(rel_manifest: str) -> tuple[Path, ...]:
    lines = [ln.strip() for ln in (PLING_DIR / rel_manifest).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[Path] = []
    for ln in lines:
        direct = PLING_DIR / ln
        if direct.is_file():
            out.append(direct)
        else:
            out.append(PLING_DIR / "fastas" / "russian_doll" / Path(ln).name)
    return tuple(out)


def _encode(names: list[str], mapping: dict[str, str], *, singletons: tuple[str, ...] = ()) -> np.ndarray:
    arr = np.full(len(names), -1, dtype=np.int32)
    codes: dict[str, int] = {}
    for idx, nm in enumerate(names):
        val = mapping.get(nm)
        if val is None or val == "" or val in singletons:
            continue
        code = codes.get(val)
        if code is None:
            code = len(codes)
            codes[val] = code
        arr[idx] = code
    return arr


def _load_addenbrookes_labels() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cdir = PLING_DIR / "clusters" / "addenbrookes"
    pling_sub: dict[str, str] = {}
    with (cdir / "pling.tsv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            pling_sub[row["plasmid"].strip()] = row["type"].strip()

    names = sorted(pling_sub.keys())
    truth_map: dict[str, str] = {}
    with (cdir / "truth_clusters.txt").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            truth_map[row["plasmid"].strip()] = row["sample"].strip()

    mob_sec: dict[str, str] = {}
    with (cdir / "MOB-suite.txt").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            mob_sec[row["sample_id"].strip()] = row["secondary_cluster_id"].strip()

    mge_map: dict[str, str] = {}
    with (cdir / "mge_cluster.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            mge_map[row["Sample_Name"].strip()] = str(row["Standard_Cluster"]).strip()

    return (
        names,
        _encode(names, truth_map),
        _encode(names, pling_sub),
        _encode(names, mob_sec),
        _encode(names, mge_map, singletons=("-1", "-")),
    )


class TestPlingBenchmarks:
    """Offline checks against the addenbrookes, PSD, and russian_doll datasets."""

    def test_partition_comparison_matches_pling_reference(self) -> None:
        _, truth, pling_sub, mob_sec, mge = _load_addenbrookes_labels()

        cmps = Clusters.compare_labels(
            truth,
            np.stack([truth, pling_sub, mob_sec, mge], axis=0),
            unassigned_as_singletons=True,
        )
        assert len(cmps) == 4

        exact, c_pling, c_mob, c_mge = cmps[0], cmps[1], cmps[2], cmps[3]
        assert exact.split_join == 0
        assert exact.split_error == 0
        assert exact.join_error == 0
        assert exact.ari == pytest.approx(1.0)
        assert exact.bcubed_f1 == pytest.approx(1.0)

        assert c_pling.n_items == 193
        assert c_pling.split_join == 12
        assert c_pling.split_error == 5
        assert c_pling.join_error == 7

        assert c_mob.split_join == 23
        assert c_mob.split_error == 0
        assert c_mob.join_error == 23

        assert c_mge.split_join == 86
        assert c_mge.split_error == 2
        assert c_mge.join_error == 84

    def test_psd_examples(self) -> None:
        pipe = PlongPipeline()
        # PSD_A: closely related ~44 kb plasmids differing by a 1.4 kb indel (49/49 shared genes)
        psd_a_cmp = pipe.to_comparisons()(Archive.read_fasta(_resolve_manifest("fastas/PSD_A.txt")))
        psd_a = pipe.clusterer(psd_a_cmp)
        assert len(psd_a_cmp) == 1
        assert float(psd_a_cmp.decomps.backbone_sims[0]) >= 0.90
        assert int(psd_a.assignments.community_ids[0]) == int(psd_a.assignments.community_ids[1])
        assert int(psd_a.assignments.subtype_ids[0]) == int(psd_a.assignments.subtype_ids[1])

        # PSD_B: two rearranged ~2.1 Mb Ralstonia megaplasmids
        psd_b_cmp = pipe.to_comparisons()(Archive.read_fasta(_resolve_manifest("fastas/PSD_B.txt")))
        psd_b = pipe.clusterer(psd_b_cmp)
        assert len(psd_b_cmp) == 1
        assert float(psd_b_cmp.decomps.backbone_sims[0]) >= 0.50
        assert int(psd_b_cmp.decomps.inversions[0]) >= 1
        assert int(psd_b.assignments.community_ids[0]) == int(psd_b.assignments.community_ids[1])
        assert int(psd_b.assignments.subtype_ids[0]) != int(psd_b.assignments.subtype_ids[1])

        # PSD_C: 8.5 kb plasmid nested inside a 115.7 kb plasmid
        psd_c_seqs = Archive.read_fasta(_resolve_manifest("fastas/PSD_C.txt"))
        psd_c_pan = pipe.to_pan()(psd_c_seqs)
        psd_c_raw = Comparator(min_prefilter_sim=0.0, min_similarity=0.0, min_matched_genes=1)(psd_c_pan)
        psd_c = (pipe.comparator | pipe.clusterer)(psd_c_pan)
        assert len(psd_c_raw) == 1
        assert float(psd_c_raw.decomps.containments[0]) >= 0.70
        assert float(psd_c_raw.decomps.min_containments[0]) <= 0.20
        assert bool(int(psd_c_raw.flags[0]) & int(PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT))
        assert int(psd_c.assignments.subtype_ids[0]) != int(psd_c.assignments.subtype_ids[1])

        # PSD_D: 6 plasmids sharing the 14.2 kb pKPC_CAV1320 mobile element stay in separate subtypes
        psd_d = pipe(Archive.read_fasta(_resolve_manifest("fastas/PSD_D.txt")))
        assert psd_d.num_subtypes == 6

    def test_addenbrookes_and_russian_doll_baselines(self) -> None:
        pipe = PlongPipeline()
        names, truth, _, _, _ = _load_addenbrookes_labels()
        adden_res = pipe(Archive.read_fasta(_resolve_manifest("fastas/addenbrookes.txt")))
        pl_names = [nm.decode("utf-8", errors="replace").split()[0] for nm in adden_res.plasmids.names.tolist()]
        idx = {nm: i for i, nm in enumerate(pl_names)}
        order = np.array([idx[nm] for nm in names], dtype=np.int32)

        tier_cmps = Clusters.compare_labels(
            truth,
            np.stack(
                [adden_res.assignments.subtype_ids[order], adden_res.assignments.community_ids[order]],
                axis=0,
            ),
            unassigned_as_singletons=True,
        )
        sub_cmp, comm_cmp = tier_cmps[0], tier_cmps[1]
        assert sub_cmp.split_join <= 10
        assert sub_cmp.join_error == 0
        assert sub_cmp.bcubed_f1 >= 0.97
        assert sub_cmp.ari >= 0.92
        assert comm_cmp.split_error == 0
        assert comm_cmp.ari >= 0.30

        rd_res = pipe(Archive.read_fasta(_resolve_manifest("fastas/russian_doll.txt")))
        fig4_names = {p.stem for p in _resolve_manifest("clusters/cluster_lists/russian_doll_alignments/figure_4.txt")}
        rd_names = [nm.decode("utf-8", errors="replace").split()[0] for nm in rd_res.plasmids.names.tolist()]
        rd_idx = {nm: i for i, nm in enumerate(rd_names)}
        assert PlasmidClusterFlags.HUB in rd_res.assignments[rd_idx["pKPC_CAV1320"]].flags
        assert PlasmidClusterFlags.COINTEGRATE in rd_res.assignments[rd_idx["pKPC_CAV1741"]].flags
        fig4_subtypes = {int(rd_res.assignments.subtype_ids[i]) for i, nm in enumerate(rd_names) if nm in fig4_names}
        assert len(fig4_subtypes) >= 5
