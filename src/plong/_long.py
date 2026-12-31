r"""Noisy long-read overlap-layout-consensus (OLC) graph builder and columnar read + database-allele polisher."""

from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.pileup import ConsensusCaller, Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assemblies, SafeWalker
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry, Reads
from baclib.types import Types

from plong._native.assemble import NativeAssemble
from plong.prior import PanPriors


@final
class _LongReadAssembler:
    r"""Static namespace for empirical read-error estimation, OLC layout, duplicate purging, and columnar polishing."""

    _SKETCH_BUCKET_SHIFT: ClassVar[int] = 20
    _SKETCH_BUCKET_CAP: ClassVar[int] = 14
    _SKETCH_NOVEL_FRAC: ClassVar[float] = 0.30
    _MAX_OLC_BP: ClassVar[int] = 90_000_000
    _MAX_RECRUIT_BP: ClassVar[int] = 100_000_000
    _DB_MIN_FIDENT: ClassVar[float] = 0.85
    _DB_MIN_QCOV: ClassVar[float] = 0.70

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("_LongReadAssembler is a static namespace and cannot be instantiated.")

    @staticmethod
    def _plain_seqs(reads: Seqs[Any]) -> Seqs[Any]:
        return Seqs(ids=reads.ids, seqs=reads.seqs, offsets=reads.offsets, lengths=reads.lengths)

    @staticmethod
    def read_n50(lengths: Types.Int32Array) -> int:
        if len(lengths) == 0:
            return 0
        s_lens = np.sort(lengths)[::-1]
        tot = int(np.sum(s_lens, dtype=np.int64))
        return int(s_lens[np.searchsorted(np.cumsum(s_lens, dtype=np.int64), tot // 2)]) if tot > 0 else 0

    @classmethod
    def estimate_empirical_error(cls, reads: Reads) -> float:
        r"""Estimate single-read base error rate directly from read-to-read alignments, immune to placeholder Phred scores."""
        if len(reads) == 0:
            return 1.0
        lens = reads.lengths.astype(np.int32, copy=False)
        max_rlen = max(150_000, 12 * cls.read_n50(lens))
        long_m = (lens >= 1_000) & (lens <= max_rlen)
        pool = reads[long_m] if int(np.count_nonzero(long_m)) >= 4 else reads
        n_pool = len(pool)
        if n_pool >= 4:
            p_lens = pool.lengths.astype(np.int32, copy=False)
            order = np.argsort(p_lens)[::-1]
            t_idx: list[int] = []
            t_bp = 0
            max_t = min(48, max(2, n_pool // 3))
            for ri in order.tolist():
                t_idx.append(ri)
                t_bp += int(p_lens[ri])
                if len(t_idx) >= max_t or t_bp >= 2_000_000:
                    break
            t_arr = np.array(t_idx, dtype=np.int32)
            t_mask = np.zeros(n_pool, dtype=np.bool_)
            t_mask[t_arr] = True
            q_cand = np.flatnonzero(~t_mask)
            if len(q_cand) > 192:
                stride = max(1, len(q_cand) // 192)
                q_cand = q_cand[::stride][:192]
            if len(q_cand) > 0:
                t_seqs = cls._plain_seqs(pool[t_arr])
                t_med = int(np.median(p_lens[t_arr]))
                probe_bp = min(1_500, max(500, int(0.40 * t_med)))
                q_ids: list[bytes] = []
                q_parts: list[bytes] = []
                for qi, ri in enumerate(q_cand.tolist()):
                    rl = int(p_lens[ri])
                    w_len = min(rl, probe_bp)
                    s0 = int(pool.offsets[ri]) + (rl - w_len) // 2
                    q_ids.append(f"q{qi}".encode("ascii"))
                    q_parts.append(pool.seqs[s0 : s0 + w_len].tobytes())
                q_seqs = Seqs.from_parts(q_ids, q_parts)
                mat = SubstitutionMatrix.from_match_mismatch(Alphabet.DNA, match=2, mismatch=-2)
                aln = PairwiseAligner(
                    matrix=mat,
                    gap_open=2,
                    gap_extend=1,
                    block_size=128,
                    z_drop=400,
                    emit_cigar=True,
                    both_strands=True,
                )
                idx = MapIndexer(
                    seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=12, w=7, canonical=True),
                    max_occurrences=64,
                )(t_seqs)
                maps = ReadMapper(
                    chainer=Chainer(max_dist_x=5000, max_dist_y=5000, max_band=800, min_cnt=3, min_score=30),
                    aligner=aln,
                    max_secondary=0,
                    split_reads=True,
                )(q_seqs, idx)
                if len(maps) > 0 and maps.has_cigars:
                    q_span = (maps.query_intervals.ends - maps.query_intervals.starts).astype(np.int64, copy=False)
                    q_full = q_seqs.lengths[maps.query_indices.astype(np.intp, copy=False)].astype(np.int64, copy=False)
                    good = maps.is_primary & (q_span >= 400) & (q_span * 5 >= q_full * 4)
                    if int(np.count_nonzero(good)) >= 6 and int(np.sum(q_span[good], dtype=np.int64)) >= 3_000:
                        div = float(np.clip(1.0 - float(np.median(maps.fidents[good])), 0.0, 0.48))
                        return float(1.0 - np.sqrt(max(0.0, 1.0 - div)))

        # Fallback for tiny synthetic batches with < 6 contained read overlaps.
        sub_f = reads[: min(len(reads), 32)]
        if len(sub_f.quals) > 0:
            q_stds = [
                float(np.std(sub_f.quals[int(sub_f.offsets[i]) : int(sub_f.offsets[i]) + int(sub_f.lengths[i])]))
                for i in range(len(sub_f))
                if int(sub_f.lengths[i]) > 1
            ]
            if q_stds and float(np.median(q_stds)) > 1.5:
                return float(np.median(sub_f.expected_errors() / np.maximum(sub_f.lengths.astype(np.float32), 1.0)))
        if len(sub_f.chemistries) > 0 and int(sub_f.chemistries[0]) != int(ReadChemistry.UNKNOWN):
            return float(ErrorModel.for_chemistry(int(sub_f.chemistries[0])).total_error_rate)
        return 0.10

    @classmethod
    def _filter_long_reads(cls, reads: Reads, *, max_bp: int = 0) -> tuple[Reads, int, int]:
        r"""Filter extreme length outliers (stuck-pore artifacts / tiny stubs) and optionally cap to `max_bp` longest reads."""
        lens = reads.lengths.astype(np.int32, copy=False)
        med_len = int(np.median(lens))
        read_n50 = cls.read_n50(lens)
        min_rlen = max(500, min(1_500, int(0.35 * med_len)))
        max_rlen = max(150_000, 12 * read_n50)
        keep_m = (lens >= min_rlen) & (lens <= max_rlen)
        filtered = (
            reads[keep_m] if bool(np.any(keep_m)) else (reads[lens >= 500] if bool(np.any(lens >= 500)) else reads)
        )
        if max_bp > 0 and len(filtered) > 0 and int(np.sum(filtered.lengths, dtype=np.int64)) > max_bp:
            f_lens = filtered.lengths.astype(np.int64, copy=False)
            order = np.argsort(f_lens)[::-1]
            n_keep = min(len(filtered), int(np.searchsorted(np.cumsum(f_lens[order], dtype=np.int64), max_bp)) + 1)
            filtered = filtered[np.sort(order[:n_keep]).astype(np.int32)]
        return filtered, med_len, read_n50

    @classmethod
    def build_olc_graph(cls, reads: Reads) -> Assemblies:
        r"""Build an OLC bidirectional string graph from noisy long reads via Rust `pl_assemble_olc_layout`."""
        if len(reads) == 0:
            return Assemblies.empty()
        reads_c, med_len, read_n50 = cls._filter_long_reads(reads)
        if len(reads_c) < 2:
            return Assemblies.empty()

        sk = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=18, canonical=True)(reads_c)
        c_lens = reads_c.lengths.astype(np.int32, copy=False)
        order = np.argsort(c_lens)[::-1]
        buckets = np.zeros(1 << cls._SKETCH_BUCKET_SHIFT, dtype=np.uint8)
        mask_b = np.uint64((1 << cls._SKETCH_BUCKET_SHIFT) - 1)
        h_all, offs, slens = sk.hashes, sk.offsets, sk.lengths
        sel_idx: list[int] = []
        sel_bp = 0
        for ri in order.tolist():
            sl = int(slens[ri])
            if sl < 4:
                continue
            so = int(offs[ri])
            b_idx = (h_all[so : so + sl] & mask_b).astype(np.intp)
            if float(np.mean(buckets[b_idx] < cls._SKETCH_BUCKET_CAP)) >= cls._SKETCH_NOVEL_FRAC:
                sel_idx.append(ri)
                sel_bp += int(c_lens[ri])
                buckets[b_idx] = np.minimum(255, buckets[b_idx].astype(np.uint16) + 1).astype(np.uint8)
                if sel_bp >= cls._MAX_OLC_BP:
                    break
        sel_arr = (
            np.sort(np.array(sel_idx, dtype=np.int32)) if len(sel_idx) >= 2 else np.arange(len(reads_c), dtype=np.int32)
        )
        sub_seqs = cls._plain_seqs(reads_c[sel_arr])
        anchors = AnchorFinder(
            k=13,
            mode="all",
            upper_triangle=True,
            both_strands=True,
            max_occurrences=64,
            matrix=SubstitutionMatrix.DNA,
        )(sk[sel_arr], queries=sub_seqs)
        if len(anchors) == 0:
            return Assemblies.empty()
        chains = Chainer(
            max_dist_x=5000,
            max_dist_y=5000,
            max_band=600,
            min_cnt=4,
            min_score=45,
            mask_level=0.5,
            primary_only=False,
        )(anchors, queries=sub_seqs)
        if len(chains) == 0:
            return Assemblies.empty()

        (
            u_seqs,
            u_offs,
            u_lens,
            u_depths,
            _,
            e_srcs,
            e_tgts,
            e_srevs,
            e_trevs,
            e_ovs,
        ) = NativeAssemble.olc_layout(
            sub_seqs,
            chains.query_indices.astype(np.uint32, copy=False),
            chains.target_indices.astype(np.uint32, copy=False),
            chains.query_intervals.starts.astype(np.int32, copy=False),
            chains.query_intervals.ends.astype(np.int32, copy=False),
            chains.target_intervals.starts.astype(np.int32, copy=False),
            chains.target_intervals.ends.astype(np.int32, copy=False),
            chains.query_intervals.strands.astype(np.int8, copy=False),
            min_cov_span_bp=max(400, min(1_000, int(0.22 * med_len))),
            min_trimmed_bp=max(500, min(1_200, int(0.26 * med_len))),
            min_ov_bp=max(450, min(1_500, int(0.30 * med_len))),
            max_hang_bp=max(350, min(1_000, int(0.20 * med_len))),
            max_tip_bp=max(10_000, min(60_000, 4 * read_n50)),
            max_bubble_bp=max(12_000, min(75_000, 5 * read_n50)),
        )
        n_u = len(u_lens)
        if n_u == 0:
            return Assemblies.empty()
        u_ids = np.array([f"u{i}".encode("ascii") for i in range(n_u)], dtype="S")
        contigs = Seqs(ids=u_ids, seqs=u_seqs, offsets=u_offs, lengths=u_lens)
        if len(e_srcs) > 0:
            return Assemblies.from_parts(
                contigs,
                depths=u_depths,
                sources=e_srcs,
                targets=e_tgts,
                src_revs=e_srevs,
                tgt_revs=e_trevs,
                cigars=Cigars.from_exact_matches(e_ovs),
                expand_twins=True,
            )
        return Assemblies.from_parts(contigs, depths=u_depths, expand_twins=True)

    @classmethod
    def purge_contained_unitigs(cls, graph: Assemblies, *, min_contained_frac: float = 0.80) -> Assemblies:
        r"""Drop redundant non-bridge unitigs whose tiles map >= `min_contained_frac` onto strictly longer unitigs."""
        n_v = graph.total_nodes
        if len(graph) == 0 or n_v <= 1:
            return graph
        s0, s1 = int(graph.node_offsets[0]), int(graph.node_offsets[-1])
        e0, e1 = int(graph.edge_indptr[s0]), int(graph.edge_indptr[s1])
        non_self_nbs: list[set[int]] = [set() for _ in range(n_v)]
        if e1 > e0:
            ip = graph.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
            tg = (graph.edge_targets[e0:e1] - np.uint32(s0)).astype(np.int32, copy=False)
            for u in range(n_v):
                for ei in range(int(ip[u]), int(ip[u + 1])):
                    v = int(tg[ei])
                    if 0 <= v < n_v and v != u:
                        non_self_nbs[u].add(v)
                        non_self_nbs[v].add(u)
        is_bridge = np.array([len(nbs) >= 2 for nbs in non_self_nbs], dtype=np.bool_)

        act = graph.active_contigs
        u_lens = act.lengths.astype(np.int32, copy=False)
        order = np.argsort(u_lens)[::-1]
        redundant = np.zeros(n_v, dtype=np.bool_)
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=13, canonical=True)

        longer_ids: list[bytes] = []
        longer_seqs: list[bytes] = []
        cached_idx: Any = None
        cached_n = 0
        for u in order.tolist():
            seq_u = act[u].seq.tobytes()
            ul = len(seq_u)
            if ul == 0:
                redundant[u] = True
                continue
            if longer_seqs and not bool(is_bridge[u]):
                if len(longer_seqs) != cached_n:
                    cached_idx = MapIndexer(seeder=seeder, max_occurrences=64)(Seqs.from_parts(longer_ids, longer_seqs))
                    cached_n = len(longer_seqs)
                tile_bp = min(2_000, max(400, ul // 3))
                tiles = (
                    [seq_u[i : i + tile_bp] for i in range(0, max(1, ul - tile_bp + 1), tile_bp)]
                    if ul >= tile_bp
                    else [seq_u]
                )
                t_ids = [f"t{i}".encode("ascii") for i in range(len(tiles))]
                maps = ReadMapper(aligner=None, max_secondary=0, split_reads=False)(
                    Seqs.from_parts(t_ids, tiles), cached_idx
                )
                n_hit = (
                    int(np.count_nonzero(np.bincount(maps.query_indices[maps.is_primary], minlength=len(tiles)) > 0))
                    if len(maps) > 0
                    else 0
                )
                if n_hit / len(tiles) >= min_contained_frac:
                    redundant[u] = True
                    continue
            longer_ids.append(bytes(act.ids[u]))
            longer_seqs.append(seq_u)

        if not bool(np.any(redundant)):
            return graph
        keep = np.flatnonzero(~redundant).astype(np.int32)
        return graph.subgraphs([keep]) if len(keep) > 0 else Assemblies.empty()

    @staticmethod
    def _rotate_circular_seqs(seqs: Seqs[Any], circular: Types.BoolArray) -> Seqs[Any]:
        if len(seqs) == 0 or not bool(np.any(circular)):
            return seqs
        parts: list[bytes] = []
        for i in range(len(seqs)):
            b = seqs[i].seq.tobytes()
            if bool(circular[i]) and len(b) >= 1_000:
                h = len(b) // 2
                parts.append(b[h:] + b[:h])
            else:
                parts.append(b)
        return Seqs.from_parts([bytes(x) for x in seqs.ids.tolist()], parts)

    @classmethod
    def polish_seqs_with_reads(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any],
        circular: Types.BoolArray,
        *,
        rounds: tuple[tuple[int, int], ...] = ((12, 7), (14, 9), (15, 9)),
        rotate_circular: bool = True,
    ) -> Seqs[Any]:
        r"""Run columnar read-pileup substitution + indel consensus via `ConsensusCaller`."""
        if len(targets) == 0 or len(queries) == 0 or not rounds:
            return targets
        q_plain = cls._plain_seqs(queries)
        ont_mat = SubstitutionMatrix.from_match_mismatch(Alphabet.DNA, match=2, mismatch=-2)
        aln = PairwiseAligner(
            matrix=ont_mat,
            gap_open=2,
            gap_extend=1,
            block_size=128,
            z_drop=400,
            emit_cigar=True,
            both_strands=True,
        )
        chainer = Chainer(max_dist_x=5000, max_dist_y=5000, max_band=800, min_cnt=3, min_score=30)
        caller = ConsensusCaller(min_depth=3, min_indel_depth=3, substitutions=True, indels=True)
        cur = targets
        for r_idx, (pk, pw) in enumerate(rounds):
            if rotate_circular and r_idx % 2 == 1:
                cur = cls._rotate_circular_seqs(cur, circular)
            idx = MapIndexer(
                seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=pk, w=pw, canonical=True),
                max_occurrences=32,
            )(cur)
            maps = ReadMapper(chainer=chainer, aligner=aln, max_secondary=0, split_reads=True)(q_plain, idx)
            if len(maps) == 0:
                break
            pile = Pileups.from_alignments(q_plain, cur, maps, min_baseq=0)
            cur = caller(pile, cur)
        return cur

    @classmethod
    def polish_seqs_with_db_alleles(
        cls,
        allele_seqs: Seqs[Any],
        targets: Seqs[Any],
        *,
        min_indel_depth: int = 4,
        k: int = 15,
        w: int = 10,
    ) -> tuple[Seqs[Any], Seqs[Any]]:
        r"""Run indels-only (`substitutions=False`) database coding-allele consensus on high-identity alignments."""
        if len(targets) == 0 or len(allele_seqs) == 0:
            return targets, Seqs.empty()
        db_mat = SubstitutionMatrix.from_match_mismatch(Alphabet.DNA, match=2, mismatch=-4)
        aln = PairwiseAligner(
            matrix=db_mat,
            gap_open=4,
            gap_extend=2,
            block_size=256,
            z_drop=400,
            emit_cigar=True,
            both_strands=True,
        )
        idx = MapIndexer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k, w=w, canonical=True),
            max_occurrences=64,
        )(targets)
        maps = ReadMapper(aligner=aln, max_secondary=0, split_reads=False)(allele_seqs, idx)
        if len(maps) == 0 or not maps.has_cigars:
            return targets, Seqs.empty()
        q_idx = maps.query_indices.astype(np.intp, copy=False)
        q_span = (maps.query_intervals.ends - maps.query_intervals.starts).astype(np.float32, copy=False)
        q_lens = np.maximum(allele_seqs.lengths[q_idx].astype(np.float32, copy=False), np.float32(1.0))
        keep = (
            maps.is_primary
            & (maps.fidents >= np.float32(cls._DB_MIN_FIDENT))
            & ((q_span / q_lens) >= np.float32(cls._DB_MIN_QCOV))
        )
        if not bool(np.any(keep)):
            return targets, Seqs.empty()
        kept_maps = maps[keep]
        pile = Pileups.from_alignments(allele_seqs, targets, kept_maps, min_baseq=0)
        caller = ConsensusCaller(
            min_depth=3,
            min_indel_depth=max(1, int(min_indel_depth)),
            substitutions=False,
            indels=True,
        )
        polished = caller(pile, targets)
        matched = allele_seqs[np.unique(kept_maps.query_indices.astype(np.int32, copy=False))]
        return polished, matched

    @staticmethod
    def _replace_graph_contigs(graph: Assemblies, new_contigs: Seqs[Any]) -> Assemblies:
        new_lens = new_contigs.lengths.astype(np.int32, copy=False)
        s0, s1 = int(graph.node_offsets[0]), int(graph.node_offsets[-1])
        e0, e1 = int(graph.edge_indptr[s0]), int(graph.edge_indptr[s1])
        if e1 <= e0 or len(graph.edge_cigars) == 0:
            return graph.replace(contigs=new_contigs, contig_lengths=new_lens)
        n_v = s1 - s0
        ip = graph.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
        tg = (graph.edge_targets[e0:e1] - np.uint32(s0)).astype(np.int32, copy=False)
        e_src = np.repeat(np.arange(n_v, dtype=np.int32), np.diff(ip).astype(np.intp))
        raw_ovs = graph.edge_cigars[e0:e1].alignment_lengths.astype(np.int32, copy=False)
        max_ov = np.maximum(0, np.minimum(new_lens[e_src] - 1, new_lens[tg] - 1))
        clamped = np.minimum(raw_ovs, max_ov)
        if np.array_equal(clamped, raw_ovs):
            return graph.replace(contigs=new_contigs, contig_lengths=new_lens)
        return graph.replace(
            contigs=new_contigs,
            contig_lengths=new_lens,
            edge_cigars=Cigars.from_exact_matches(clamped),
        )

    @classmethod
    def polish_olc_candidates(
        cls,
        graph: Assemblies,
        reads: Reads,
        priors: PanPriors,
        *,
        max_plasmid_bp: int,
        allele_seqs: Seqs[Any] | None = None,
    ) -> tuple[Assemblies, int, int]:
        r"""Competitively recruit reads and polish candidate OLC unitigs with reads + indels-only DB alleles."""
        n_v = graph.total_nodes
        if len(graph) == 0 or n_v == 0 or len(reads) == 0:
            return graph, 0, 0
        act = graph.active_contigs
        u_lens = act.lengths.astype(np.int32, copy=False)
        u_circ = graph.is_circular_nodes
        eff_alleles = (
            allele_seqs
            if allele_seqs is not None
            else (priors.alleles.to_seqs() if len(priors.alleles) > 0 else Seqs.empty())
        )

        cand_mask = u_lens <= int(1.10 * max_plasmid_bp)
        cand_idx = np.flatnonzero(cand_mask).astype(np.int32)
        if len(cand_idx) == 0:
            return graph, 0, 0

        # Competitive whole-graph read recruitment (filter stuck-pore outliers and cap total recruitment bp).
        clean_reads, _, _ = cls._filter_long_reads(reads, max_bp=cls._MAX_RECRUIT_BP)
        if len(clean_reads) == 0:
            return graph, len(cand_idx), 0
        q_all = cls._plain_seqs(clean_reads)
        idx_comp = MapIndexer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=19, canonical=True),
            max_occurrences=64,
        )(act)
        comp_m = ReadMapper(aligner=None, max_secondary=0, split_reads=True)(q_all, idx_comp)
        if len(comp_m) == 0:
            return graph, len(cand_idx), 0

        c_q = comp_m.query_indices.astype(np.int32, copy=False)
        c_t = comp_m.target_indices.astype(np.int32, copy=False)
        per_u_reads: dict[int, Seqs[Any]] = {}
        rec_set: set[int] = set()
        for j, ui in enumerate(cand_idx.tolist()):
            hits_ui = np.unique(c_q[c_t == ui])
            if len(hits_ui) == 0:
                continue
            cap_ui = max(400_000, 25 * int(u_lens[ui]))
            h_lens = q_all.lengths[hits_ui].astype(np.int64, copy=False)
            if int(np.sum(h_lens, dtype=np.int64)) > cap_ui:
                ho = hits_ui[np.argsort(h_lens)[::-1]]
                nk = min(len(ho), int(np.searchsorted(np.cumsum(q_all.lengths[ho], dtype=np.int64), cap_ui)) + 1)
                hits_ui = ho[:nk]
            rec_set.update(hits_ui.tolist())
            per_u_reads[j] = q_all[np.sort(hits_ui).astype(np.int32, copy=False)]
        if not per_u_reads:
            return graph, len(cand_idx), 0

        cand_ids = [bytes(act.ids[int(ui)]) for ui in cand_idx.tolist()]
        cand_parts: list[bytes] = []
        for j, ui in enumerate(cand_idx.tolist()):
            if j not in per_u_reads:
                cand_parts.append(act[ui].seq.tobytes())
                continue
            u_one = act[np.array([ui], dtype=np.int32)]
            c_one = u_circ[np.array([ui], dtype=np.int32)]
            pol_one = cls.polish_seqs_with_reads(per_u_reads[j], u_one, c_one, rounds=((12, 7), (14, 9), (15, 9)))
            cand_parts.append(pol_one[0].seq.tobytes())

        cur = Seqs.from_parts(cand_ids, cand_parts)
        if len(eff_alleles) > 0:
            db_min_dp = min(4, max(2, priors.num_source_plasmids))
            pre_db = [cur[j].seq.tobytes() for j in range(len(cand_idx))]
            cur, hit_alleles = cls.polish_seqs_with_db_alleles(eff_alleles, cur, min_indel_depth=db_min_dp)
            if len(hit_alleles) > 0:
                post_parts: list[bytes] = []
                any_changed = False
                for j, ui in enumerate(cand_idx.tolist()):
                    b_cur = cur[j].seq.tobytes()
                    if j in per_u_reads and b_cur != pre_db[j]:
                        any_changed = True
                        u_one = Seqs.from_parts([cand_ids[j]], [b_cur])
                        c_one = u_circ[np.array([ui], dtype=np.int32)]
                        pol_one = cls.polish_seqs_with_reads(
                            per_u_reads[j], u_one, c_one, rounds=((15, 9),), rotate_circular=False
                        )
                        post_parts.append(pol_one[0].seq.tobytes())
                    else:
                        post_parts.append(b_cur)
                if any_changed:
                    cur = Seqs.from_parts(cand_ids, post_parts)
                    cur, _ = cls.polish_seqs_with_db_alleles(hit_alleles, cur, min_indel_depth=db_min_dp)

        out_parts = [act[i].seq.tobytes() for i in range(n_v)]
        for j, ui in enumerate(cand_idx.tolist()):
            out_parts[ui] = cur[j].seq.tobytes()
        new_contigs = Seqs.from_parts([bytes(x) for x in act.ids.tolist()], out_parts)
        return cls._replace_graph_contigs(graph, new_contigs), len(cand_idx), len(rec_set)

    @classmethod
    def polish_extracted_long(
        cls,
        plasmids: Assemblies,
        reads: Reads,
        priors: PanPriors,
        *,
        allele_seqs: Seqs[Any] | None = None,
        rounds: int = 1,
    ) -> Assemblies:
        r"""Run a final read + optional DB-allele indel polish pass across extracted long-read plasmids."""
        if len(plasmids) == 0 or plasmids.total_nodes == 0 or len(reads) == 0 or rounds <= 0:
            return plasmids
        act = plasmids.active_contigs
        clean_reads, _, _ = cls._filter_long_reads(reads, max_bp=cls._MAX_RECRUIT_BP)
        if len(clean_reads) == 0:
            return plasmids
        q_all = cls._plain_seqs(clean_reads)
        idx = MapIndexer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=15, canonical=True),
            max_occurrences=64,
        )(act)
        maps = ReadMapper(aligner=None, max_secondary=0, split_reads=True)(q_all, idx)
        if len(maps) == 0:
            return plasmids
        hits = np.unique(maps.query_indices.astype(np.int32, copy=False))
        cap_bp = max(600_000, 25 * int(np.sum(act.lengths, dtype=np.int64)))
        if int(np.sum(q_all.lengths[hits], dtype=np.int64)) > cap_bp:
            ho = hits[np.argsort(q_all.lengths[hits])[::-1]]
            nk = min(len(ho), int(np.searchsorted(np.cumsum(q_all.lengths[ho], dtype=np.int64), cap_bp)) + 1)
            hits = np.sort(ho[:nk])
        rec_q = q_all[hits]
        r_sched = tuple((15, 9) for _ in range(int(rounds)))
        cur = cls.polish_seqs_with_reads(rec_q, act, plasmids.is_circular_nodes, rounds=r_sched)
        eff_alleles = (
            allele_seqs
            if allele_seqs is not None
            else (priors.alleles.to_seqs() if len(priors.alleles) > 0 else Seqs.empty())
        )
        if len(eff_alleles) > 0:
            db_min_dp = min(4, max(2, priors.num_source_plasmids))
            cur, _ = cls.polish_seqs_with_db_alleles(eff_alleles, cur, min_indel_depth=db_min_dp)
        return cls._replace_graph_contigs(plasmids, cur).with_walks(SafeWalker(), node_cover=True)
