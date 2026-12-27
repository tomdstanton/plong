r"""Unit and empirical integration tests for 3-tier plasmid clustering (`plong.cluster`)."""

from pathlib import Path

import numpy as np
import pytest
from baclib.interval import Intervals
from baclib.io.store import BatchStore
from baclib.math.clustering import Clusters
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs

from plong.cluster import (
    Clusterer,
    CommunityFlags,
    PlasmidAssignments,
    PlasmidCluster,
    PlasmidClusterFlags,
    PlasmidClusters,
)
from plong.compact import Compactor
from plong.compare import Comparator
from plong.io import Archive, StepEvent
from plong.tables import GraphTables

DATA_INCN_BACZ = Path(__file__).resolve().parent / "data" / "incn_smart.bacz"


class SyntheticClusterBuilder:
    r"""Deterministic synthetic multi-lineage plasmid builder for clustering tests."""

    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT TGT GAT GAA TTT GGT CAT ATT AAA CTG ATG AAT CCT CAA CGT TCT ACT GTT TGG TAT".split()
    )
    _SYN_MAP: dict[bytes, bytes] = dict(
        zip(
            b"GCT GAT GAA TTT GGT CAT ATT AAA CTG AAT CCT CAA CGT TCT ACT GTT TAT".split(),
            b"GCC GAC GAG TTC GGC CAC ATC AAG CTC AAC CCC CAG CGC TCC ACC GTC TAC".split(),
            strict=True,
        )
    )

    @classmethod
    def cds(cls, seed: int, n_codons: int = 120) -> bytes:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(cls._CODONS), size=n_codons - 2)
        return b"ATG" + b"".join(cls._CODONS[int(i)] for i in idx) + b"TAA"

    @classmethod
    def mutate_syn(cls, seq: bytes, positions: tuple[int, ...]) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        for p in positions:
            codons[p] = cls._SYN_MAP.get(codons[p], codons[p])
        return b"".join(codons)

    @classmethod
    def build_genomes(cls, specs: list[tuple[bytes, bool, list[tuple[bytes, bytes, int]]]]) -> Genomes:
        starts: list[int] = []
        ends: list[int] = []
        strands: list[int] = []
        c_idx: list[int] = []
        seq_ids: list[bytes] = []
        seq_vals: list[bytes] = []
        c_lens: list[int] = []
        c_circ: list[bool] = []
        g_offs: list[int] = [0]
        names: list[bytes] = []

        for pi, (name, is_circ, orfs) in enumerate(specs):
            names.append(name)
            c_circ.append(is_circ)
            cur = 100
            for oi, (oid, dna, strand) in enumerate(orfs):
                starts.append(cur)
                ends.append(cur + len(dna))
                strands.append(strand)
                c_idx.append(pi)
                seq_ids.append(f"{name.decode()}_{oi}_{oid.decode()}".encode("ascii"))
                seq_vals.append(dna)
                cur += len(dna) + 60
            c_lens.append(max(cur + 100, 300))
            g_offs.append(len(starts))

        n = len(starts)
        orfs_batch = Orfs(
            intervals=Intervals(
                np.array(starts, dtype=np.int32),
                np.array(ends, dtype=np.int32),
                np.array(strands, dtype=np.int8),
            ),
            seqs=Seqs.from_parts(seq_ids, seq_vals),
            contig_indices=np.array(c_idx, dtype=np.uint32),
            is_partial=np.zeros(n, dtype=np.bool_),
        )
        return orfs_batch.to_genomes(
            n_contigs=len(specs),
            contig_lengths=np.array(c_lens, dtype=np.int32),
            circular=np.array(c_circ, dtype=np.bool_),
            genome_offsets=np.array(g_offs, dtype=np.uint32),
            names=np.array(names, dtype=f"|S{max(len(x) for x in names)}"),
        )


class TestCluster:
    def test_three_tier_hierarchy_fragments_cointegrates_and_circular_medoid(self) -> None:
        bb_a = [(f"a{i}".encode(), SyntheticClusterBuilder.cds(100 + i), 1) for i in range(8)]
        bb_b = [(f"b{i}".encode(), SyntheticClusterBuilder.cds(200 + i), 1) for i in range(8)]
        cargo = [(f"c{i}".encode(), SyntheticClusterBuilder.cds(300 + i), 1) for i in range(3)]
        is_hub = (b"is26", SyntheticClusterBuilder.cds(399), 1)

        # A_clone: 3 synonymous SNPs -> same Community, same Subtype, same Outbreak Clone as A_ref.
        a_clone = [(bb_a[0][0], SyntheticClusterBuilder.mutate_syn(bb_a[0][1], (5, 15, 25)), 1)] + bb_a[1:]
        # A_clock: 25 synonymous SNPs across a0..a2 -> same Community & Subtype, distinct Outbreak Clone.
        a_clock = [
            (bb_a[i][0], SyntheticClusterBuilder.mutate_syn(bb_a[i][1], tuple(range(4, 100, 10))), 1) for i in range(3)
        ] + bb_a[3:]
        # A_rearr: 2 disjoint inversions + 2-gene deletion -> same Community, distinct Structural Subtype.
        a_rearr = (
            bb_a[:1]
            + [(n, d, -s) for n, d, s in reversed(bb_a[1:3])]
            + bb_a[3:4]
            + [(n, d, -s) for n, d, s in reversed(bb_a[4:6])]
        )
        # A_frag: 3-gene linear partial contig of A -> attaches to A Community as FRAGMENT, own Subtype.
        a_frag = bb_a[:3]

        # Put linear copy A_lin BEFORE circular A_ref to verify circular medoid preference.
        specs = [
            (b"A_lin", False, bb_a),
            (b"A_ref", True, bb_a + [is_hub] + cargo + [is_hub]),
            (b"A_clone", True, a_clone),
            (b"A_clock", True, a_clock),
            (b"A_rearr", True, a_rearr),
            (b"A_frag", False, a_frag),
            (b"B_ref", True, bb_b + [is_hub] + cargo + [is_hub]),
            (b"B_sib", True, bb_b),
            (b"AB_coint", True, bb_a + [is_hub] + bb_b + [is_hub]),
        ]
        pan = Compactor()(SyntheticClusterBuilder.build_genomes(specs))
        cmp_batch = Comparator(min_prefilter_sim=0.05)(pan)

        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            clusters = Clusterer(max_outbreak_snps=15)(cmp_batch)
        assert [s.step for s in steps] == ["communities", "subtypes", "outbreaks"]
        assert isinstance(clusters, Clusters)
        assert isinstance(clusters, PlasmidClusters)
        assert isinstance(clusters[0], PlasmidCluster)
        assert isinstance(clusters.assignments, PlasmidAssignments)
        assert clusters.num_plasmids == len(specs)

        idx = {name.decode(): i for i, name in enumerate(clusters.plasmids.names.tolist())}
        asgn = clusters.assignments
        c_id = asgn.community_ids
        s_id = asgn.subtype_ids
        o_id = asgn.outbreak_ids

        # 1. Backbone communities separate A lineage, B lineage, and AB_coint (no cointegrate chaining).
        assert c_id[idx["A_ref"]] == c_id[idx["A_lin"]] == c_id[idx["A_clone"]] == c_id[idx["A_clock"]]
        assert c_id[idx["A_ref"]] == c_id[idx["A_rearr"]] == c_id[idx["A_frag"]]
        assert c_id[idx["B_ref"]] == c_id[idx["B_sib"]]
        assert c_id[idx["A_ref"]] != c_id[idx["B_ref"]]
        assert c_id[idx["AB_coint"]] not in {c_id[idx["A_ref"]], c_id[idx["B_ref"]]}

        # 2. Fragment attachment & cointegrate flags.
        frag_row = asgn[idx["A_frag"]]
        assert PlasmidClusterFlags.FRAGMENT in frag_row.flags
        assert c_id[frag_row.parent_index] == c_id[idx["A_ref"]]
        assert CommunityFlags.HAS_FRAGMENTS in clusters[int(c_id[idx["A_ref"]])].flags

        coint_row = asgn[idx["AB_coint"]]
        assert PlasmidClusterFlags.COINTEGRATE in coint_row.flags
        assert CommunityFlags.COINTEGRATE in clusters[int(c_id[idx["AB_coint"]])].flags

        # 3. Structural subtypes separate rearranged & fragment variants inside Community A.
        assert s_id[idx["A_ref"]] == s_id[idx["A_clone"]] == s_id[idx["A_clock"]]
        assert s_id[idx["A_rearr"]] != s_id[idx["A_ref"]]
        assert s_id[idx["A_frag"]] != s_id[idx["A_ref"]]

        # 4. Outbreak clones separate 25-SNP A_clock from 0/3-SNP A_ref + A_clone inside the same Subtype.
        assert o_id[idx["A_ref"]] == o_id[idx["A_clone"]]
        assert o_id[idx["A_clock"]] != o_id[idx["A_ref"]]

        # 5. Circular medoid preference: A_lin (idx 0, linear) must NOT beat circular A plasmids.
        comm_a = clusters[int(c_id[idx["A_ref"]])]
        assert bool(clusters.plasmids.circular[comm_a.representative]) is True
        assert PlasmidClusterFlags.FRAGMENT not in asgn[comm_a.representative].flags
        assert PlasmidClusterFlags.COMMUNITY_REP in asgn[comm_a.representative].flags

        # 6. Strict nesting invariants and exact Clusters projections.
        np.testing.assert_array_equal(clusters.cluster_ids, c_id)
        np.testing.assert_array_equal(clusters.subtypes.cluster_ids, s_id)
        np.testing.assert_array_equal(clusters.outbreaks.cluster_ids, o_id)
        assert len(clusters.subtypes) == clusters.num_subtypes
        assert len(clusters.outbreaks) == clusters.num_outbreaks
        assert int(clusters.n_subtypes.sum()) == clusters.num_subtypes
        assert int(clusters.n_outbreaks.sum()) == clusters.num_outbreaks

    def test_persistence_arrow_chaining_and_singleton_cohorts(self, tmp_path: Path) -> None:
        g_a = [(f"x{i}".encode(), SyntheticClusterBuilder.cds(500 + i), 1) for i in range(4)]
        g_b = [(f"y{i}".encode(), SyntheticClusterBuilder.cds(600 + i), 1) for i in range(4)]
        genomes = SyntheticClusterBuilder.build_genomes(
            [(b"p_a1", True, g_a), (b"p_a2", True, g_a), (b"p_solo", False, g_b)]
        )
        # Pipeline chaining from Genomes via `|`.
        clusters = (Compactor() | Comparator() | Clusterer())(genomes)
        assert len(clusters) == 2
        assert clusters.lengths.tolist() == [2, 1]
        assert PlasmidClusterFlags.SINGLETON in clusters.assignments[2].flags
        assert CommunityFlags.SINGLETON in clusters[1].flags

        # .bacz BatchStore, Archive.load, slicing, and Arrow round-trip.
        out = tmp_path / "clusters.bacz"
        clusters.save(out)
        with BatchStore.open(out) as store:
            loaded = store.to_batch()
        assert isinstance(loaded, PlasmidClusters) and loaded == clusters
        assert Archive.load(out) == clusters
        assert PlasmidClusters.from_arrow(clusters) == clusters

        sub = clusters[:1]
        assert len(sub) == 1 and sub[0].members.tolist() == clusters[0].members.tolist()

        # Empty cohort returns empty PlasmidClusters cleanly.
        empty_cl = (Compactor() | Comparator() | Clusterer())(Genomes.empty())
        assert len(empty_cl) == 0 and empty_cl.num_plasmids == 0

    def test_hub_flagging_peer_cohesion_and_optional_indel_cap(self) -> None:
        bb_a = [(f"a{i}".encode(), SyntheticClusterBuilder.cds(700 + i), 1) for i in range(8)]
        bb_b = [(f"b{i}".encode(), SyntheticClusterBuilder.cds(800 + i), 1) for i in range(8)]
        cargo = [(f"c{i}".encode(), SyntheticClusterBuilder.cds(900 + i), 1) for i in range(3)]
        c_ext = [(f"e{i}".encode(), SyntheticClusterBuilder.cds(950 + i), 1) for i in range(3)]
        is_hub = (b"is26", SyntheticClusterBuilder.cds(999), 1)

        specs = [
            (b"A_mid", True, bb_a[:6]),
            (b"A_twin2", True, bb_a + c_ext[:1]),
            (b"A_twin1", True, bb_a + c_ext),
            (b"A_ref", True, bb_a + [is_hub] + cargo + [is_hub]),
            (b"B_ref", True, bb_b + [is_hub] + cargo + [is_hub]),
            (b"B_sib", True, bb_b),
            (b"C_solo", True, c_ext),
            (b"tn_hub", True, [is_hub] + cargo),
        ]
        pan = Compactor()(SyntheticClusterBuilder.build_genomes(specs))
        cmp_batch = Comparator(min_prefilter_sim=0.05, min_similarity=0.05)(pan)

        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            clusters = Clusterer()(cmp_batch)
        assert int(steps[0].metrics["n_hubs"]) >= 1
        idx = {name.decode(): i for i, name in enumerate(clusters.plasmids.names.tolist())}
        asgn = clusters.assignments
        c_id, s_id = asgn.community_ids, asgn.subtype_ids

        # Promiscuous small hub is flagged HUB, isolated, and does not misflag host backbones as COINTEGRATE.
        assert PlasmidClusterFlags.HUB in asgn[idx["tn_hub"]].flags
        assert CommunityFlags.HUB in clusters[int(c_id[idx["tn_hub"]])].flags
        assert c_id[idx["tn_hub"]] not in {c_id[idx["A_ref"]], c_id[idx["B_ref"]]}
        assert PlasmidClusterFlags.COINTEGRATE not in asgn[idx["A_ref"]].flags
        assert PlasmidClusterFlags.COINTEGRATE not in asgn[idx["B_ref"]].flags

        # Strong symmetric twins stay in the same community despite asymmetric containment to C_solo.
        assert c_id[idx["A_twin1"]] == c_id[idx["A_twin2"]]
        assert PlasmidClusterFlags.COINTEGRATE not in asgn[idx["A_twin1"]].flags

        # Default max_subtype_indels=None keeps A_twin1 and A_twin2 together; explicit cap 0 splits them.
        assert s_id[idx["A_twin1"]] == s_id[idx["A_twin2"]]
        strict = Clusterer(max_subtype_indels=0)(cmp_batch)
        assert strict.assignments.subtype_ids[idx["A_twin1"]] != strict.assignments.subtype_ids[idx["A_twin2"]]
        with pytest.raises(ValueError, match="max_subtype_indels"):
            Clusterer(max_subtype_indels=-1)

    @pytest.mark.skipif(not DATA_INCN_BACZ.is_file(), reason="IncN Genomes benchmark archive not present")
    def test_empirical_incn_subset_cluster_and_tables(self) -> None:
        g_sub = Genomes.load(DATA_INCN_BACZ)[:6]
        clusters = (Compactor() | Comparator() | Clusterer())(g_sub)
        assert clusters.num_plasmids == 6
        assert 1 <= len(clusters) <= clusters.num_subtypes <= clusters.num_outbreaks <= 6
        np.testing.assert_array_equal(clusters.cluster_ids, clusters.assignments.community_ids)
        for mode in ("communities", "subtypes", "outbreaks"):
            pts, lnk = GraphTables.from_clusters(clusters, mode=mode)
            assert len(pts) == 6
            assert pts.community_ids.tolist() == clusters.assignments.community_ids.tolist()
            assert len(lnk) >= 0
