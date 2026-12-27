r"""Unit and empirical integration tests for pan-plasmid compaction (`plong.compact`)."""

from pathlib import Path

import numpy as np
import pytest
from baclib.graph.models import QuotientGraphs
from baclib.interval import Intervals
from baclib.io.store import BatchStore
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs

from plong.compact import Compactor, PanPlasmid, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive, StepEvent

DATA_INCN_BACZ = Path(__file__).resolve().parent / "data" / "incn_smart.bacz"


class SyntheticPanBuilder:
    r"""Deterministic synthetic plasmid `Genomes` and FASTA builder for compaction tests."""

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
    def make_cds(cls, seed: int, n_codons: int = 120, *, start: bytes = b"ATG", stop: bytes = b"TAA") -> bytes:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(cls._CODONS), size=n_codons - 2)
        return start + b"".join(cls._CODONS[int(i)] for i in idx) + stop

    @classmethod
    def mutate_synonymous(cls, seq: bytes, positions: tuple[int, ...]) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        for p in positions:
            codons[p] = cls._SYN_MAP.get(codons[p], codons[p])
        return b"".join(codons)

    @classmethod
    def mutate_nonsynonymous(cls, seq: bytes, positions: tuple[int, ...], shift: int = 5) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        idx_map = {c: i for i, c in enumerate(cls._CODONS)}
        for p in positions:
            base_i = idx_map.get(codons[p], 0)
            codons[p] = cls._CODONS[(base_i + shift) % len(cls._CODONS)]
        return b"".join(codons)

    @classmethod
    def build_genomes(
        cls,
        plasmids_spec: list[tuple[bytes, bool, list[tuple[bytes, bytes, int, bool]]]],
    ) -> Genomes:
        starts: list[int] = []
        ends: list[int] = []
        strands: list[int] = []
        c_idx: list[int] = []
        partial: list[bool] = []
        seq_ids: list[bytes] = []
        seq_vals: list[bytes] = []
        c_lens: list[int] = []
        c_circ: list[bool] = []
        g_offs: list[int] = [0]
        names: list[bytes] = []

        for pi, (name, is_circ, orfs) in enumerate(plasmids_spec):
            names.append(name)
            c_circ.append(is_circ)
            cursor = 100
            for oi, (oid, dna, strand, is_part) in enumerate(orfs):
                s = cursor
                e = s + len(dna)
                starts.append(s)
                ends.append(e)
                strands.append(strand)
                c_idx.append(pi)
                partial.append(is_part)
                seq_ids.append(f"{name.decode()}_{oi}_{oid.decode()}".encode("ascii"))
                seq_vals.append(dna)
                cursor = e + 60
            c_lens.append(max(cursor + 100, 300))
            g_offs.append(len(starts))

        n_c = len(plasmids_spec)
        if not starts:
            return Genomes(
                node_types=np.empty(0, dtype=np.uint32),
                node_offsets=np.zeros(n_c + 1, dtype=np.uint32),
                edge_indptr=np.zeros(1, dtype=np.uint32),
                edge_targets=np.empty(0, dtype=np.uint32),
                edge_types=np.empty(0, dtype=np.uint32),
                names=np.array(names, dtype=f"|S{max(len(x) for x in names)}"),
                lengths_bp=np.array(c_lens, dtype=np.int64),
                circular=np.array(c_circ, dtype=np.bool_),
            )

        orfs_batch = Orfs(
            intervals=Intervals(
                np.array(starts, dtype=np.int32),
                np.array(ends, dtype=np.int32),
                np.array(strands, dtype=np.int8),
            ),
            seqs=Seqs.from_parts(seq_ids, seq_vals),
            contig_indices=np.array(c_idx, dtype=np.uint32),
            is_partial=np.array(partial, dtype=np.bool_),
        )
        return orfs_batch.to_genomes(
            n_contigs=n_c,
            contig_lengths=np.array(c_lens, dtype=np.int32),
            circular=np.array(c_circ, dtype=np.bool_),
            genome_offsets=np.array(g_offs, dtype=np.uint32),
            names=np.array(names, dtype=f"|S{max(len(x) for x in names)}"),
        )


class TestCompactorCore:
    def test_lossless_dna_aa_roundtrip_and_zero_orf_handling(self) -> None:
        g_atg = SyntheticPanBuilder.make_cds(10, start=b"ATG")
        g_gtg = SyntheticPanBuilder.make_cds(11, start=b"GTG")
        g_ttg = SyntheticPanBuilder.make_cds(12, start=b"TTG")
        g_syn = SyntheticPanBuilder.mutate_synonymous(g_atg, (10, 25, 50, 80))
        g_part = SyntheticPanBuilder.make_cds(13, start=b"GCT", stop=b"GAA") + b"AC"

        genomes = SyntheticPanBuilder.build_genomes(
            [
                (b"p_circ", True, [(b"a", g_atg, 1, False), (b"b", g_gtg, 1, False), (b"c", g_ttg, -1, False)]),
                (b"p_syn", True, [(b"a_syn", g_syn, 1, False), (b"b2", g_gtg, 1, False)]),
                (b"p_lin_part", False, [(b"p", g_part, 1, True), (b"a2", g_atg, 1, False)]),
                (b"p_empty", True, []),
            ]
        )

        steps: list[StepEvent] = []
        progress_msgs: list[str] = []
        with StepEvent.listen(steps.append):
            pan = Compactor()(genomes, on_progress=progress_msgs.append)
        assert [s.step for s in steps] == ["ingest", "deduplicate", "homology", "codons", "conservation"]
        assert len(progress_msgs) >= 4 and any("homology" in m for m in progress_msgs)
        assert len(pan) == 4
        assert pan.total_nodes == genomes.total_nodes
        assert pan.num_alleles == 5
        assert pan.num_proteins == 4
        assert len(pan[3]) == 0
        assert isinstance(pan[0], PanPlasmid)
        assert pan[0].name == b"p_circ"
        assert pan[0].is_circular is True

        expected_dna = [bytes(s.seq) for s in genomes.active_seqs]
        decoded_dna = [bytes(s.seq) for s in pan.decode_active_seqs()]
        assert decoded_dna == expected_dna
        assert [bytes(s.seq) for s in pan.decode_plasmid_seqs(2)] == [g_part, g_atg]
        assert len(pan.decode_plasmid_seqs(3)) == 0

        expected_aa = [bytes(s.seq) for s in genomes.translate()]
        decoded_aa = [bytes(s.seq) for s in pan.active_proteins()]
        assert decoded_aa == expected_aa
        assert [bytes(s.seq) for s in pan.plasmid_proteins(1)] == expected_aa[3:5]

        # All-zero-ORF cohort
        zero_g = SyntheticPanBuilder.build_genomes([(b"z1", True, []), (b"z2", False, [])])
        zero_pan = Compactor()(zero_g)
        assert len(zero_pan) == 2 and zero_pan.total_nodes == 0 and zero_pan.num_alleles == 0

    def test_emergent_mobile_hub_conservation_and_collapse_quotient(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rep_a = SyntheticPanBuilder.make_cds(101, 140)
        rep_a_hom = SyntheticPanBuilder.mutate_nonsynonymous(rep_a, tuple(range(15, 55)), shift=3)
        par_a = SyntheticPanBuilder.make_cds(102, 140)
        par_b = SyntheticPanBuilder.make_cds(103, 140)
        tra_i = SyntheticPanBuilder.make_cds(104, 140)
        is_hub = SyntheticPanBuilder.make_cds(105, 140)
        cargos = [SyntheticPanBuilder.make_cds(200 + i, 140) for i in range(18)]

        spec: list[tuple[bytes, bool, list[tuple[bytes, bytes, int, bool]]]] = []
        for i in range(6):
            rep_seq = rep_a_hom if i == 5 else rep_a
            c0, c1, c2 = cargos[3 * i], cargos[3 * i + 1], cargos[3 * i + 2]
            spec.append(
                (
                    f"pl_{i}".encode("ascii"),
                    True,
                    [
                        (b"repA", rep_seq, 1, False),
                        (b"parA", par_a, 1, False),
                        (b"parB", par_b, 1, False),
                        (b"traI", tra_i, 1, False),
                        (b"c0", c0, 1, False),
                        (b"IS", is_hub, 1, False),
                        (b"c1", c1, 1, False),
                        (b"IS2", is_hub, -1, False),
                        (b"c2", c2, 1, False),
                    ],
                )
            )

        cohort_g = SyntheticPanBuilder.build_genomes(spec)
        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            pan = Compactor()(cohort_g)
        assert int(steps[2].metrics["n_candidates"]) >= 1
        monkeypatch.setattr(Compactor, "_QUERY_TILE_SIZE", 2)
        assert Compactor()(cohort_g) == pan
        p_ids = pan.active_protein_ids
        rep_u = int(p_ids[0])
        par_a_u = int(p_ids[1])
        par_b_u = int(p_ids[2])
        tra_u = int(p_ids[3])
        is_u = int(p_ids[5])
        rep_hom_u = int(pan[5].protein_ids[0])

        assert rep_u != rep_hom_u
        r_s, r_e = int(pan.homology.indptr[rep_u]), int(pan.homology.indptr[rep_u + 1])
        row_cols = pan.homology.indices[r_s:r_e]
        row_vals = pan.homology.values[r_s:r_e]
        hom_hits = row_vals[row_cols == rep_hom_u]
        assert len(hom_hits) == 1
        assert float(hom_hits[0]) >= 0.50
        assert float(pan.protein_conservation[par_a_u]) > 0.85
        assert float(pan.protein_conservation[par_b_u]) > 0.90
        assert float(pan.protein_conservation[rep_u]) > 0.40
        assert float(pan.protein_conservation[tra_u]) > 0.40
        assert float(pan.protein_conservation[rep_hom_u]) > 0.50
        assert float(pan.protein_conservation[is_u]) < 0.15
        assert int(pan.protein_plasmid_counts[is_u]) == 6
        assert int(pan.protein_copy_counts[is_u]) == 12

        q_exact = pan.quotient()
        q_coll = pan.collapse(min_similarity=0.50)
        assert isinstance(q_exact, QuotientGraphs)
        assert isinstance(q_coll, QuotientGraphs)
        assert len(q_exact) == 1 and q_exact.total_nodes == pan.num_proteins
        assert len(q_coll) == 1 and q_coll.total_nodes < q_exact.total_nodes
        assert int(q_coll[0].node_counts.sum()) == pan.total_nodes

    def test_incremental_base_immutability_duplicates_and_fasta_equivalence(self, tmp_path: Path) -> None:
        g1 = SyntheticPanBuilder.make_cds(301, 120)
        g2 = SyntheticPanBuilder.make_cds(302, 120)
        g3 = SyntheticPanBuilder.make_cds(303, 120)
        g1_syn = SyntheticPanBuilder.mutate_synonymous(g1, (12, 30, 60))

        base_g = SyntheticPanBuilder.build_genomes([(b"p1", True, [(b"g1", g1, 1, False), (b"g2", g2, 1, False)])])
        inc_g = SyntheticPanBuilder.build_genomes([(b"p2", True, [(b"g1s", g1_syn, 1, False), (b"g3", g3, 1, False)])])

        comp = Compactor()
        base_pan = comp(base_g)
        base_path = tmp_path / "base.bacz"
        base_pan.save(base_path)

        a_base, u_base, k_base = base_pan.num_alleles, base_pan.num_proteins, len(base_pan.alleles.keyframes)
        ext_pan = comp.bind_targets(PanPlasmids.load(base_path))(inc_g)
        assert len(ext_pan) == 2
        assert ext_pan.num_alleles == a_base + 2
        assert ext_pan.num_proteins == u_base + 1
        assert [bytes(s.seq) for s in ext_pan.alleles.to_seqs()[:a_base]] == [
            bytes(s.seq) for s in base_pan.alleles.to_seqs()
        ]
        assert [bytes(s.seq) for s in ext_pan.proteins[:u_base]] == [bytes(s.seq) for s in base_pan.proteins]
        assert [bytes(s.seq) for s in ext_pan.alleles.keyframes[:k_base]] == [
            bytes(s.seq) for s in base_pan.alleles.keyframes
        ]

        with pytest.raises(ValueError, match="Duplicate plasmid name"):
            comp(base_g, base_pan)

        skipped = Compactor(on_duplicate="skip")(Genomes.concat([base_g, inc_g]), base_pan)
        assert len(skipped) == 2
        assert skipped.names.tolist() == [b"p1", b"p2"]

        kept = Compactor(on_duplicate="keep")(base_g, base_pan)
        assert len(kept) == 2
        assert kept.names.tolist() == [b"p1", b"p1"]

        # Direct FASTA vs Genomes .bacz equivalence via `|` ChainPipeline
        sd = b"AAGGAGGTGATAA"
        sp = b"GCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT" * 2
        orf_a = b"ATG" + (b"GCTGAAATCCTGAAAGCTGTTGACGAAGCTATCAAACTGGAAGCTGTTGACATCCTGAAA" * 8) + b"TAA"
        orf_b = b"ATG" + (b"GTTAACATCCTGGAAGCTGACAAACTGGTTGAAATCCTGAAAGCTGTTGACGAAGCTATC" * 8) + b"TAA"
        fa = tmp_path / "raw.fna"
        fa.write_bytes(b">fa_p1\n" + sp + sd + orf_a + sp + sd + orf_b + sp + b"\n")
        g_path = tmp_path / "genomes.bacz"
        Extractor(circular=True)(Archive.read_fasta(fa)).save(g_path)
        pan_from_bacz = Compactor()(Genomes.load(g_path))
        pan_from_fa = (Extractor(circular=True) | Compactor())(Archive.read_fasta(fa))
        assert pan_from_fa == pan_from_bacz

    def test_bacz_store_slicing_concat_guard_and_arrow_roundtrip(self, tmp_path: Path) -> None:
        g1 = SyntheticPanBuilder.make_cds(401)
        g2 = SyntheticPanBuilder.make_cds(402)
        g3 = SyntheticPanBuilder.make_cds(403)
        genomes = SyntheticPanBuilder.build_genomes(
            [
                (b"NZ_A", True, [(b"g1", g1, 1, False), (b"g2", g2, 1, False)]),
                (b"NZ_B", True, [(b"g2", g2, 1, False), (b"g3", g3, 1, False)]),
                (b"NZ_C", False, [(b"g1", g1, -1, False), (b"g3", g3, 1, False)]),
            ]
        )
        pan = Compactor()(genomes)
        out = tmp_path / "pan.bacz"
        pan.save(out)

        reloaded = PanPlasmids.load(out)
        assert reloaded == pan
        assert PanPlasmids.from_arrow(pan) == pan

        sub = pan[1:3]
        assert len(sub) == 2
        assert sub.names.tolist() == [b"NZ_B", b"NZ_C"]
        assert PanPlasmids.concat([pan[:1], sub]) == pan

        with BatchStore.open(out, PanPlasmids) as store:
            assert len(store) == 3
            assert b"NZ_B" in store
            item = store[b"NZ_B"]
            assert item.name == b"NZ_B"
            assert item.allele_ids.tolist() == pan[1].allele_ids.tolist()
            assert store[2].name == b"NZ_C"

        other = Compactor()(
            SyntheticPanBuilder.build_genomes([(b"NZ_D", True, [(b"gx", SyntheticPanBuilder.make_cds(999), 1, False)])])
        )
        with pytest.raises(ValueError, match="distinct allele dictionaries"):
            PanPlasmids.concat([pan, other])

    @pytest.mark.skipif(not DATA_INCN_BACZ.is_file(), reason="IncN Genomes benchmark archive not present locally.")
    def test_empirical_incn_compression_and_lossless_roundtrip(self, tmp_path: Path) -> None:
        genomes = Genomes.load(DATA_INCN_BACZ)
        pan = Compactor()(genomes)
        assert len(pan) == len(genomes)
        assert pan.total_nodes == genomes.total_nodes
        assert pan.num_alleles < genomes.total_nodes
        assert len(pan.alleles.keyframes) < pan.num_alleles

        dec = pan.decode_active_seqs()
        assert np.array_equal(dec.lengths, genomes.active_seqs.lengths)
        assert np.array_equal(dec.seqs, genomes.active_seqs.seqs)

        out = tmp_path / "incn_pan.bacz"
        pan.save(out)
        assert out.stat().st_size < DATA_INCN_BACZ.stat().st_size
        assert PanPlasmids.load(out) == pan
