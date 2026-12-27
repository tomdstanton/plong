r"""Unit and empirical tests for pairwise plasmid comparison (`plong.compare`)."""

from pathlib import Path

import numpy as np
import pytest
from baclib.interval import Intervals
from baclib.io.store import BatchStore
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs

from plong.compact import Compactor
from plong.compare import (
    Comparator,
    Decomp,
    Decomps,
    Divergence,
    Divergences,
    PlasmidComparisonFlags,
    PlasmidComparisons,
    PlasmidSummaries,
    PlasmidSummary,
)
from plong.io import Archive, StepEvent
from plong.tables import GraphTables

DATA_INCN_BACZ = Path(__file__).resolve().parent / "data" / "incn_smart.bacz"


class SyntheticCompareBuilder:
    r"""Deterministic synthetic circular/linear plasmid builder for comparison tests."""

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
    def mutate_nonsyn(cls, seq: bytes, positions: tuple[int, ...], shift: int = 5) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        idx_map = {c: i for i, c in enumerate(cls._CODONS)}
        for p in positions:
            codons[p] = cls._CODONS[(idx_map.get(codons[p], 0) + shift) % len(cls._CODONS)]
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


class TestCompare:
    def test_dihedral_invariance_rotation_and_reverse_complement(self) -> None:
        genes = [(f"g{i}".encode(), SyntheticCompareBuilder.cds(100 + i), 1 if i % 2 == 0 else -1) for i in range(6)]
        rotated = genes[2:] + genes[:2]
        revcomp = [(n, d, -s) for n, d, s in reversed(genes)]
        rot_rev = revcomp[3:] + revcomp[:3]

        pan = Compactor()(
            SyntheticCompareBuilder.build_genomes(
                [
                    (b"orig", True, genes),
                    (b"rot", True, rotated),
                    (b"rc", True, revcomp),
                    (b"rot_rc", True, rot_rev),
                ]
            )
        )
        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            cmp_batch = Comparator()(pan)
        assert [s.step for s in steps] == ["prefilter", "align", "decompose", "divergence"]
        assert isinstance(cmp_batch.decomps, Decomps)
        assert isinstance(cmp_batch.divergences, Divergences)
        assert isinstance(cmp_batch.plasmids, PlasmidSummaries)
        assert isinstance(cmp_batch.plasmids[0], PlasmidSummary)
        assert len(cmp_batch) == 6
        for row in cmp_batch:
            assert isinstance(row.decomp, Decomp) and isinstance(row.divergence, Divergence)
            assert row.matched_genes == 6
            assert row.decomp.backbone_sim == pytest.approx(1.0, abs=1e-4)
            assert row.decomp.containment == pytest.approx(1.0, abs=1e-4)
            assert row.decomp.min_containment == pytest.approx(1.0, abs=1e-4)
            assert row.decomp.synteny_sim == pytest.approx(1.0, abs=1e-4)
            assert row.decomp.inversions == 0 and row.decomp.indel_blocks == 0
            assert row.divergence.nt_diffs == 0 and row.divergence.indel_bp == 0
            assert row.divergence.ds == pytest.approx(0.0, abs=1e-6)
            assert row.divergence.ani == pytest.approx(1.0, abs=1e-6)
            assert PlasmidComparisonFlags.IDENTICAL_ALLELES in row.flags
            assert PlasmidComparisonFlags.HAS_INVERSION not in row.flags

    def test_inversion_and_module_deletion_detection(self) -> None:
        genes = [(f"b{i}".encode(), SyntheticCompareBuilder.cds(200 + i), 1) for i in range(8)]
        # Invert genes 3..5 (`(-b5, -b4, -b3)`) in place around the circle.
        inverted = genes[:3] + [(n, d, -s) for n, d, s in reversed(genes[3:6])] + genes[6:]
        # Delete contiguous 3-gene `tra` block (`genes[5:8]`).
        deleted = genes[:5]
        # Same deletion rotated across origin cut (missing genes 7, 0, 1 -> single wraparound indel block).
        rot_del = genes[2:7]

        pan = Compactor()(
            SyntheticCompareBuilder.build_genomes(
                [
                    (b"ref", True, genes),
                    (b"inv", True, inverted),
                    (b"del", True, deleted),
                    (b"rot_del", True, rot_del),
                ]
            )
        )
        cmp_batch = Comparator()(pan)
        by_pair = {(int(r.query_index), int(r.target_index)): r for r in cmp_batch}

        r_inv = by_pair[(0, 1)]
        assert r_inv.matched_genes == 8
        assert r_inv.decomp.inversions == 1 and r_inv.decomp.indel_blocks == 0
        assert r_inv.divergence.nt_diffs == 0
        assert PlasmidComparisonFlags.HAS_INVERSION in r_inv.flags
        assert r_inv.decomp.backbone_sim > 0.80

        r_del = by_pair[(0, 2)]
        assert r_del.matched_genes == 5
        assert r_del.decomp.inversions == 0 and r_del.decomp.indel_blocks == 1
        assert r_del.decomp.synteny_sim == pytest.approx(1.0, abs=1e-4)
        assert r_del.decomp.containment == pytest.approx(1.0, abs=1e-4)
        assert r_del.decomp.containment > r_del.decomp.backbone_sim

        r_rdel = by_pair[(0, 3)]
        assert r_rdel.matched_genes == 5
        assert r_rdel.decomp.inversions == 0 and r_rdel.decomp.indel_blocks == 1
        assert r_rdel.decomp.synteny_sim == pytest.approx(1.0, abs=1e-4)

    def test_backbone_vs_cargo_separation_and_cointegrate_masking(self) -> None:
        bb_a = [(f"a{i}".encode(), SyntheticCompareBuilder.cds(300 + i), 1) for i in range(6)]
        bb_b = [(f"b{i}".encode(), SyntheticCompareBuilder.cds(400 + i), 1) for i in range(6)]
        cargo = [(f"c{i}".encode(), SyntheticCompareBuilder.cds(500 + i), 1) for i in range(3)]
        is_hub = (b"is26", SyntheticCompareBuilder.cds(599), 1)

        # Build cohort: 2 A-lineage plasmids, 2 B-lineage plasmids, 1 A+B cointegrate,
        # plus 2 unrelated backbones sharing only an isolated IS26 jump vs. a 3-gene cargo cassette.
        bb_d = [(f"d{i}".encode(), SyntheticCompareBuilder.cds(600 + i), 1) for i in range(5)]
        bb_e = [(f"e{i}".encode(), SyntheticCompareBuilder.cds(700 + i), 1) for i in range(5)]
        specs = [
            (b"A1", True, bb_a + [is_hub] + cargo + [is_hub]),
            (b"A2", True, bb_a + [is_hub]),
            (b"B1", True, bb_b + [is_hub] + cargo + [is_hub]),
            (b"B2", True, bb_b + [is_hub]),
            (b"AB_coint", True, bb_a + [is_hub] + bb_b + [is_hub]),
            (b"D_iso", True, bb_d + [is_hub]),
            (b"E_iso", True, bb_e + [is_hub]),
        ]
        pan = Compactor()(SyntheticCompareBuilder.build_genomes(specs))
        cmp_batch = Comparator(min_prefilter_sim=0.05)(pan)
        by_pair = {(int(r.query_index), int(r.target_index)): r for r in cmp_batch}

        # A1 (idx 0) vs B1 (idx 2): distinct backbones sharing a syntenic 3-gene cargo cassette + IS26 flanks.
        r_ab_cargo = by_pair[(0, 2)]
        assert r_ab_cargo.decomp.backbone_sim < 0.35
        assert r_ab_cargo.decomp.cargo_sim >= 0.25
        assert PlasmidComparisonFlags.SHARED_CARGO in r_ab_cargo.flags

        # D_iso (idx 5) vs E_iso (idx 6): share only an isolated multi-context IS26 repeat.
        if (5, 6) in by_pair:
            assert by_pair[(5, 6)].decomp.cargo_sim == pytest.approx(0.0, abs=1e-6)
            assert by_pair[(5, 6)].decomp.backbone_sim < 0.10

        # Cointegrate AB_coint (idx 4) vs A2 (idx 1) and B2 (idx 3) triggers ASYMMETRIC_CONTAINMENT.
        r_ac = by_pair[(1, 4)]
        r_bc = by_pair[(3, 4)]
        assert r_ac.decomp.containment >= 0.80 and r_bc.decomp.containment >= 0.80
        assert PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT in r_ac.flags
        assert PlasmidComparisonFlags.ASYMMETRIC_CONTAINMENT in r_bc.flags

        csr_all = cmp_batch.to_csr(metric="containment", min_similarity=0.75, exclude_asymmetric_containment=False)
        labels_all, _ = csr_all.connected_components()
        assert int(labels_all[1]) == int(labels_all[3])

        csr_clean = cmp_batch.to_csr(metric="containment", min_similarity=0.75, exclude_asymmetric_containment=True)
        labels_clean, _ = csr_clean.connected_components()
        assert int(labels_clean[1]) != int(labels_clean[3])

    def test_diverged_homologs_codon_clock_queries_and_persistence(self, tmp_path: Path) -> None:
        g0 = SyntheticCompareBuilder.cds(800, 120)
        g1 = SyntheticCompareBuilder.cds(801, 120)
        g2 = SyntheticCompareBuilder.cds(802, 120)
        g3 = SyntheticCompareBuilder.cds(803, 120)

        # g0_div has ~15% AA divergence + synonymous changes (distinct protein_id, tests label_similarity + protein_id 0).
        g0_div = SyntheticCompareBuilder.mutate_nonsyn(g0, tuple(range(5, 85, 5)))
        g0_div = SyntheticCompareBuilder.mutate_syn(g0_div, (2, 12, 22, 32, 42))
        g1_syn = SyntheticCompareBuilder.mutate_syn(g1, (8, 18, 28))

        pan = Compactor()(
            SyntheticCompareBuilder.build_genomes(
                [
                    (b"p_ref", True, [(b"g0", g0, 1), (b"g1", g1, 1), (b"g2", g2, 1), (b"g3", g3, 1)]),
                    (b"p_syn", True, [(b"g0", g0, 1), (b"g1", g1_syn, 1), (b"g2", g2, 1), (b"g3", g3, 1)]),
                    (b"p_div", True, [(b"g0", g0_div, 1), (b"g1", g1_syn, 1), (b"g2", g2, 1), (b"g3", g3, 1)]),
                ]
            )
        )
        # Ensure protein_id 0 is active and matched (validates ignore_zero_labels=False).
        assert 0 in pan.active_protein_ids.tolist()

        cmp_all = Comparator(kappa=2.0)(pan)
        by_pair = {(int(r.query_index), int(r.target_index)): r for r in cmp_all}

        r_syn = by_pair[(0, 1)]
        assert r_syn.matched_genes == 4 and r_syn.divergence.nt_diffs == 3
        assert r_syn.divergence.syn_diffs > 0.0 and r_syn.divergence.nonsyn_diffs == pytest.approx(0.0, abs=1e-4)
        assert r_syn.divergence.dn == pytest.approx(0.0, abs=1e-5) and r_syn.divergence.ds > 0.0
        assert 0.99 < r_syn.divergence.ani < 1.0

        r_div = by_pair[(0, 2)]
        assert r_div.matched_genes == 4
        assert r_div.divergence.nonsyn_diffs > 0.0 and r_div.divergence.syn_diffs > 0.0
        assert r_div.divergence.dn > 0.0 and r_div.divergence.ds > 0.0
        assert np.isfinite(float(cmp_all.divergences.omega[list(by_pair.keys()).index((0, 2))]))
        assert r_div.divergence.ani < r_syn.divergence.ani

        outbreak = cmp_all.filter_outbreak(max_nt_diffs=5)
        assert len(outbreak) == 1
        assert outbreak.query_names.tolist() == [b"p_ref"]
        assert outbreak.target_names.tolist() == [b"p_syn"]

        # Nested Batch slicing, concat, query-subset mode, & store_alignments=False.
        assert PlasmidComparisons.concat([cmp_all[:1], cmp_all[1:]]) == cmp_all
        cmp_q = Comparator(store_alignments=False)(pan, queries=["p_ref"])
        assert len(cmp_q) == 2 and len(cmp_q.query_nodes) == 0
        assert int(cmp_q[0].matched_genes) == 4 and len(cmp_q[0]) == 0

        # .bacz BatchStore, Archive.load, Arrow, and empty 0-pair shared-metadata round-trip.
        bacz_path = tmp_path / "comparisons.bacz"
        cmp_all.save(bacz_path)
        with BatchStore.open(bacz_path) as store:
            loaded = store.to_batch()
        assert isinstance(loaded, PlasmidComparisons) and loaded == cmp_all
        assert isinstance(Archive.load(bacz_path), PlasmidComparisons)
        assert loaded.plasmids.names.tolist() == [b"p_ref", b"p_syn", b"p_div"]
        np.testing.assert_allclose(loaded.decomps.backbone_sims, cmp_all.decomps.backbone_sims)
        np.testing.assert_array_equal(loaded.query_nodes, cmp_all.query_nodes)

        rt_arrow = PlasmidComparisons.from_arrow(cmp_all)
        assert rt_arrow == cmp_all
        np.testing.assert_allclose(rt_arrow.divergences.ds, cmp_all.divergences.ds, equal_nan=True)

        empty_cmp = cmp_all[np.zeros(len(cmp_all), dtype=np.bool_)]
        assert len(empty_cmp) == 0 and empty_cmp.plasmids == cmp_all.plasmids
        empty_path = tmp_path / "empty_comparisons.bacz"
        empty_cmp.save(empty_path)
        reloaded_empty = Archive.load(empty_path)
        assert isinstance(reloaded_empty, PlasmidComparisons) and len(reloaded_empty) == 0

    @pytest.mark.skipif(not DATA_INCN_BACZ.is_file(), reason="IncN Genomes benchmark archive not present")
    def test_empirical_incn_subset_compare(self) -> None:
        g_sub = Genomes.load(DATA_INCN_BACZ)[:8]
        pan = Compactor()(g_sub)
        cmp_batch = Comparator()(pan)
        assert cmp_batch.num_plasmids == 8
        assert len(cmp_batch) > 0
        assert np.all((cmp_batch.decomps.backbone_sims >= 0.0) & (cmp_batch.decomps.backbone_sims <= 1.0))
        assert np.all((cmp_batch.decomps.containments >= 0.0) & (cmp_batch.decomps.containments <= 1.0))
        assert np.all((cmp_batch.decomps.synteny_sims >= 0.0) & (cmp_batch.decomps.synteny_sims <= 1.0))
        pts, lnk = GraphTables.from_comparisons(cmp_batch, mode="backbone")
        assert len(pts) == 8
        assert len(lnk) > 0
