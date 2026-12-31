r"""Synthetic unit tests for cohort prevalence weighting, island rejection, and stepping-stone corridors."""

import numpy as np
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry
from baclib.seq.reads.simulate import ReadSimulator

from plong.assemble import PlasmidAssembler
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import StepEvent
from plong.pipeline import PlongPipeline
from plong.prior import PanPriors, PriorBuilder


class _PriorFixtures:
    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT GCC GAA GAG ATC CTG AAA AAG GTT GAC AAC CGT GGT TTC TAC CAG CCA ACT TGG ATG".split()
    )

    @classmethod
    def spacer(cls, rng: np.random.Generator, length: int = 120) -> bytes:
        n_c = (length // 3) + 2
        return b"".join(cls._CODONS[i] for i in rng.integers(0, len(cls._CODONS), size=n_c))[:length]

    @classmethod
    def orf(cls, rng: np.random.Generator, n_codons: int = 230) -> bytes:
        body = b"".join(cls._CODONS[i] for i in rng.integers(0, len(cls._CODONS), size=n_codons))
        return b"AAGGAGGTGATAAATG" + body + b"TAA"


class TestAssemblePriors:
    def test_cohort_prevalence_weighting_and_chr_island_rejection(self) -> None:
        rng = np.random.default_rng(71)
        ov = 31
        is_rep = (_PriorFixtures.spacer(rng, 100) + _PriorFixtures.orf(rng, 240) + _PriorFixtures.spacer(rng, 100))[
            :950
        ]
        p_orfs = [_PriorFixtures.orf(rng, 230) for _ in range(6)]
        p_a = b"".join(_PriorFixtures.spacer(rng, 110) + g for g in p_orfs[:3]) + _PriorFixtures.spacer(rng, 110)
        p_b = b"".join(_PriorFixtures.spacer(rng, 110) + g for g in p_orfs[3:]) + _PriorFixtures.spacer(rng, 110)
        p_true = p_a + is_rep + p_b + is_rep

        chr_orfs = [_PriorFixtures.orf(rng, 230) for _ in range(18)]
        chr_arm_0 = b"".join(_PriorFixtures.spacer(rng, 110) + g for g in chr_orfs[:7]) + _PriorFixtures.spacer(
            rng, 110
        )
        chr_island = b"".join(_PriorFixtures.spacer(rng, 110) + g for g in chr_orfs[7:11]) + _PriorFixtures.spacer(
            rng, 110
        )
        chr_arm_1 = b"".join(_PriorFixtures.spacer(rng, 110) + g for g in chr_orfs[11:]) + _PriorFixtures.spacer(
            rng, 110
        )

        # Build a 400-record database containing 398 true plasmids + 2 misdeposited chromosomal fragments.
        # Under cohort-scaled empirical-Bayes weighting, 2/400 prevalence suppresses chromosomal bb_dens
        # while keeping true plasmid families at high backbone density.
        db_ids = [f"pl_{i:03d} [topology=circular]".encode("ascii") for i in range(398)] + [
            b"misdep_0 [topology=circular]",
            b"misdep_1 [topology=circular]",
        ]
        db_seqs_list = [p_a + p_b if i % 2 == 0 else p_true for i in range(398)] + [
            chr_arm_0 + chr_island + chr_arm_1,
            chr_arm_0 + chr_island + chr_arm_1,
        ]
        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            Seqs.from_parts(db_ids, db_seqs_list)
        )
        assert isinstance(pan, PanPlasmids)
        priors = PriorBuilder()(pan)
        assert isinstance(priors, PanPriors)

        # Construct a shared-repeat assembly graph:
        # 0: chr_arm_0, 1: chr_island, 2: chr_arm_1, 3: p_a, 4: p_b, 5: is_rep (shared 4x repeat hub)
        u_seqs = [
            chr_arm_0 + is_rep[:ov],
            is_rep[-ov:] + chr_island + is_rep[:ov],
            is_rep[-ov:] + chr_arm_1,
            is_rep[-ov:] + p_a + is_rep[:ov],
            is_rep[-ov:] + p_b + is_rep[:ov],
            is_rep,
        ]
        # Edges: 0->5, 5->1, 1->5, 5->2 (chromosome + island) and 3->5, 5->4, 4->5, 5->3 (circular plasmid)
        srcs = np.array([0, 5, 1, 5, 3, 5, 4, 5], dtype=np.int32)
        tgts = np.array([5, 1, 5, 2, 5, 4, 5, 3], dtype=np.int32)
        raw = Assemblies.from_parts(
            Seqs.from_parts([f"u{i}".encode("ascii") for i in range(len(u_seqs))], u_seqs),
            depths=np.array([30.0, 30.0, 30.0, 35.0, 35.0, 130.0], dtype=np.float32),
            sources=srcs,
            targets=tgts,
            src_revs=np.zeros(len(srcs), dtype=np.uint8),
            tgt_revs=np.zeros(len(srcs), dtype=np.uint8),
            cigars=Cigars.from_exact_matches(np.full(len(srcs), ov, dtype=np.int32)),
            expand_twins=True,
        )

        out = PlasmidAssembler(min_plasmid_bp=1_000, max_plasmid_bp=11_000, sample=b"noise_iso")(raw, priors)
        assert len(out) == 1, f"Expected only p_true, got {len(out)} plasmids"
        assert out.total_nodes == 1 and bool(out.is_circular_nodes[0])
        out_bp = int(np.sum(out[0].contig_lengths, dtype=np.int64))
        assert abs(out_bp - len(p_true)) <= 100

    def test_stepping_stone_corridor_bridges_beyond_prior_max_hops(self) -> None:
        rng = np.random.default_rng(83)
        ov = 31
        genes = [_PriorFixtures.orf(rng, 230) for _ in range(12)]
        blocks = [_PriorFixtures.spacer(rng, 100) + g for g in genes]
        p_ref = b"".join(blocks) + _PriorFixtures.spacer(rng, 100)

        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            Seqs.from_parts([b"r0 [topology=circular]", b"r1 [topology=circular]"], [p_ref, p_ref])
        )
        assert isinstance(pan, PanPlasmids)
        # With max_hops=3, direct synteny across the 7-gene intermediate corridor (blocks[2:9]) is zero,
        # so stitching MUST rely on stepping-stone corridor synteny through intermediate gene-bearing unitigs.
        priors = PriorBuilder(max_hops=3)(pan)
        assert isinstance(priors, PanPriors)

        # Split plasmid into 2 anchors (a0 = blocks[9..12] + blocks[0..2], a1 = blocks[8..9])?
        # Keep both anchors >= 2 genes: a0 = blocks[10:12] + blocks[0:2] (4 genes),
        # mid1 = blocks[2:5] (3 genes, 2x repeat), mid2 = blocks[5:8] (3 genes, 2x repeat),
        # a1 = blocks[8:10] (2 genes). Direct jump a0 -> a1 spans 6 genes (> max_hops=3)!
        a0 = b"".join(blocks[10:12]) + _PriorFixtures.spacer(rng, 100) + b"".join(blocks[0:2])
        mid1 = b"".join(blocks[2:5])
        mid2 = b"".join(blocks[5:8])
        a1 = b"".join(blocks[8:10])
        u_seqs = [
            a1[-ov:] + a0 + mid1[:ov],
            mid1 + mid2[:ov],
            mid2 + a1[:ov],
            a1,
        ]
        # Cycle: 0 (a0) -> 1 (mid1, 2x) -> 2 (mid2, 2x) -> 3 (a1) -> 0 (a0)
        srcs = np.array([0, 1, 2, 3], dtype=np.int32)
        tgts = np.array([1, 2, 3, 0], dtype=np.int32)
        raw = Assemblies.from_parts(
            Seqs.from_parts([b"a0", b"m1", b"m2", b"a1"], u_seqs),
            depths=np.array([30.0, 60.0, 60.0, 30.0], dtype=np.float32),
            sources=srcs,
            targets=tgts,
            src_revs=np.zeros(4, dtype=np.uint8),
            tgt_revs=np.zeros(4, dtype=np.uint8),
            cigars=Cigars.from_exact_matches(np.full(4, ov, dtype=np.int32)),
            expand_twins=True,
        )

        out = PlasmidAssembler(min_plasmid_bp=1_000, max_plasmid_bp=20_000, sample=b"step_iso")(raw, priors)
        assert len(out) == 1 and out.total_nodes == 1 and bool(out.is_circular_nodes[0])
        out_bp = int(np.sum(out[0].contig_lengths, dtype=np.int64))
        assert abs(out_bp - len(p_ref)) <= 200

    def test_noisy_long_read_olc_db_indel_polishing_and_explicit_long_mode(self) -> None:
        rng = np.random.default_rng(109)
        p_orfs = [_PriorFixtures.orf(rng, 260) for _ in range(9)]
        p_db = b"".join(_PriorFixtures.spacer(rng, 110) + g for g in p_orfs) + _PriorFixtures.spacer(rng, 110)
        # Introduce 10 deterministic SNPs into the isolate's plasmid relative to the DB to verify SNPs stay read-driven.
        p_iso_buf = bytearray(p_db)
        snp_pos = [300 + i * 750 for i in range(10) if 300 + i * 750 < len(p_iso_buf) - 10]
        alt_map = {ord("A"): ord("G"), ord("G"): ord("A"), ord("C"): ord("T"), ord("T"): ord("C")}
        for pos in snp_pos:
            p_iso_buf[pos] = alt_map.get(p_iso_buf[pos], ord("A"))
        p_iso = bytes(p_iso_buf)

        chr_seq = b"".join(_PriorFixtures.spacer(rng, 110) + _PriorFixtures.orf(rng, 260) for _ in range(24))
        p_cryp = b"".join(_PriorFixtures.spacer(rng, 110) + _PriorFixtures.orf(rng, 250) for _ in range(5))

        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            Seqs.from_parts(
                [b"db0 [topology=circular]", b"db1 [topology=circular]", b"db2 [topology=circular]"],
                [p_db, p_db, p_db],
            )
        )
        assert isinstance(pan, PanPlasmids)
        priors = PriorBuilder()(pan)
        assert isinstance(priors, PanPriors) and priors.num_alleles > 0

        noisy_model = ErrorModel.from_rates(
            chemistry=ReadChemistry.ONT,
            sub_rate=0.045,
            ins_rate=0.025,
            del_rate=0.030,
            qual_5p=3.0,
            qual_mid=3.0,
            qual_3p=3.0,
        )
        tpls = Seqs.from_parts([b"chr", b"p_iso", b"p_cryp"], [chr_seq, p_iso, p_cryp])
        sim = ReadSimulator(
            error_model=noisy_model,
            coverage=1.0,
            read_length=3_200,
            length_std=300.0,
            min_length=1_200,
            seed=111,
        )(tpls, weights=[20.0, 35.0, 25.0], circular=[False, True, True])
        # Overwrite qualities with uniform dummy Q=3 to mirror uncalibrated SRA FASTQ placeholders.
        reads = sim.replace(quals=np.full(len(sim.quals), 3, dtype=np.uint8))

        steps_auto: list[str] = []
        with StepEvent.listen(lambda ev: steps_auto.append(ev.step)):
            out = PlasmidAssembler(min_plasmid_bp=1_000, max_plasmid_bp=15_000, sample=b"noisy")(reads, priors)
        assert "olc" in steps_auto and "mdbg" not in steps_auto and "polish" in steps_auto
        assert len(out) == 1 and bool(out.is_circular_nodes[0]), f"Expected 1 circular plasmid, got {len(out)}"
        out_bp = int(np.sum(out[0].contig_lengths, dtype=np.int64))
        assert abs(out_bp - len(p_iso)) <= int(0.05 * len(p_iso)), f"Unexpected OLC length {out_bp} vs {len(p_iso)}"

        # Verify consensus matches isolate sequence closer than DB (sample SNPs preserved by indels-only DB polishing).
        mat = SubstitutionMatrix.from_match_mismatch(Alphabet.DNA, match=2, mismatch=-4)
        aln = PairwiseAligner(
            matrix=mat, gap_open=4, gap_extend=2, block_size=256, z_drop=400, emit_cigar=True, both_strands=True
        )
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=7, canonical=True)
        ctg_b = out.active_contigs[0].seq.tobytes()
        ctg_idx = MapIndexer(seeder=seeder)(Seqs.from_parts([b"ctg2"], [ctg_b + ctg_b]))
        m_iso = ReadMapper(aligner=aln, max_secondary=0, split_reads=False)(Seqs.from_parts([b"iso"], [p_iso]), ctg_idx)
        m_db = ReadMapper(aligner=aln, max_secondary=0, split_reads=False)(Seqs.from_parts([b"db"], [p_db]), ctg_idx)
        assert len(m_iso) > 0 and len(m_db) > 0
        ed_iso = int(np.sum(m_iso.edit_distances[m_iso.is_primary]))
        ed_db = int(np.sum(m_db.edit_distances[m_db.is_primary]))
        assert ed_iso < ed_db, f"Expected sample SNPs preserved (ed_iso={ed_iso} < ed_db={ed_db})"

        # Explicit long_mode="mdbg" runs mdbg unconditionally with zero silent fallback to olc.
        steps_mdbg: list[str] = []
        with StepEvent.listen(lambda ev: steps_mdbg.append(ev.step)):
            PlasmidAssembler(long_mode="mdbg", min_plasmid_bp=1_000, max_plasmid_bp=15_000, sample=b"forced_mdbg")(
                reads, priors
            )
        assert "mdbg" in steps_mdbg and "olc" not in steps_mdbg

    def test_auto_max_plasmid_bp_scales_to_megaplasmid_cohorts(self) -> None:
        rng = np.random.default_rng(137)
        p_unit = b"".join(_PriorFixtures.spacer(rng, 100) + _PriorFixtures.orf(rng, 250) for _ in range(12))
        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            Seqs.from_parts([b"r0 [topology=circular]", b"r1 [topology=circular]"], [p_unit, p_unit])
        )
        assert isinstance(pan, PanPlasmids)
        priors = PriorBuilder()(pan)
        assert isinstance(priors, PanPriors) and priors.max_source_plasmid_bp == len(p_unit)

        asm_default = PlasmidAssembler(sample=b"mega")
        assert asm_default._effective_max_plasmid_bp(priors) == 350_000
        priors_mega = priors.replace(
            meta=np.array(
                [priors.num_source_plasmids, priors.num_communities, priors.max_hops, 450_000], dtype=np.int64
            )
        )
        assert asm_default._effective_max_plasmid_bp(priors_mega) == 562_500

        p_mega = p_unit * 40
        assert len(p_mega) > 400_000
        raw_mega = Assemblies.from_seqs(Seqs.from_parts([b"u0"], [p_mega]), circular=[True])

        # 1) Auto mode scales to DB max_source_plasmid_bp and keeps the >400 kb circular megaplasmid.
        out_scaled = asm_default(raw_mega, priors_mega)
        assert len(out_scaled) == 1 and bool(out_scaled.is_circular_nodes[0])
        assert int(np.sum(out_scaled[0].contig_lengths, dtype=np.int64)) == len(p_mega)

        # 2) Auto mode also retains closed high-backbone circular cointegrates exceeding 350 kb.
        out_novel = asm_default(raw_mega, priors)
        assert len(out_novel) == 1 and bool(out_novel.is_circular_nodes[0])

        # 3) Explicit max_plasmid_bp remains a strict hard upper bound.
        out_capped = PlasmidAssembler(max_plasmid_bp=350_000, sample=b"capped")(raw_mega, priors_mega)
        assert len(out_capped) == 0
