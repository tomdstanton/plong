r"""C-ABI bindings for `pl_assemble_*` Rust kernels (`NativeAssemble`)."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.types import Types

from plong._native.loader import Native, PlBuf, PlSeqsView


class PlReadLinksInputView(ctypes.Structure):
    _fields_ = (
        ("query_indices", ctypes.c_void_p),
        ("target_indices", ctypes.c_void_p),
        ("pair_ids", ctypes.c_void_p),
        ("query_starts", ctypes.c_void_p),
        ("query_ends", ctypes.c_void_p),
        ("target_starts", ctypes.c_void_p),
        ("target_ends", ctypes.c_void_p),
        ("strands", ctypes.c_void_p),
        ("is_primary", ctypes.c_void_p),
        ("n_mappings", ctypes.c_size_t),
        ("contig_lengths", ctypes.c_void_p),
        ("n_contigs", ctypes.c_size_t),
        ("max_tip_bp", ctypes.c_int32),
        ("max_gap_bp", ctypes.c_int32),
        ("min_align_bp", ctypes.c_int32),
        ("is_long_mode", ctypes.c_uint8),
    )


class PlReadLinksResult(ctypes.Structure):
    _fields_ = (
        ("n_links", ctypes.c_size_t),
        ("end_x", PlBuf),
        ("end_y", PlBuf),
        ("support", PlBuf),
        ("mean_gap_bp", PlBuf),
        ("std_gap_bp", PlBuf),
    )


class PlCorridorInputView(ctypes.Structure):
    _fields_ = (
        ("n_nodes", ctypes.c_size_t),
        ("contig_lengths", ctypes.c_void_p),
        ("edge_indptr", ctypes.c_void_p),
        ("edge_targets", ctypes.c_void_p),
        ("edge_types", ctypes.c_void_p),
        ("edge_overlaps", ctypes.c_void_p),
        ("n_edges", ctypes.c_size_t),
        ("is_anchor", ctypes.c_void_p),
        ("is_chr_arm", ctypes.c_void_p),
        ("max_corridor_bp", ctypes.c_int32),
        ("max_hops", ctypes.c_size_t),
    )


class PlCorridorResult(ctypes.Structure):
    _fields_ = (
        ("n_corridors", ctypes.c_size_t),
        ("end_x", PlBuf),
        ("end_y", PlBuf),
        ("net_gap_bp", PlBuf),
        ("step_unitigs", PlBuf),
        ("step_revs", PlBuf),
        ("step_ovs", PlBuf),
        ("close_ovs", PlBuf),
        ("offsets", PlBuf),
        ("lengths", PlBuf),
    )


class PlSolveInputView(ctypes.Structure):
    _fields_ = (
        ("n_nodes", ctypes.c_size_t),
        ("contig_lengths", ctypes.c_void_p),
        ("depths", ctypes.c_void_p),
        ("gc", ctypes.c_void_p),
        ("is_anchor", ctypes.c_void_p),
        ("is_chr_arm", ctypes.c_void_p),
        ("repeat_caps", ctypes.c_void_p),
        ("comm_ids", ctypes.c_void_p),
        ("comm_weights", ctypes.c_void_p),
        ("comm_width", ctypes.c_size_t),
        ("win_k", ctypes.c_size_t),
        ("tip_fams", ctypes.c_void_p),
        ("tip_poles", ctypes.c_void_p),
        ("tip_margins", ctypes.c_void_p),
        ("tip_sims", ctypes.c_void_p),
        ("n_families", ctypes.c_size_t),
        ("prior_offsets", ctypes.c_void_p),
        ("prior_lengths", ctypes.c_void_p),
        ("prior_edges", ctypes.c_void_p),
        ("prior_col_scores", ctypes.c_void_p),
        ("prior_inv_scores", ctypes.c_void_p),
        ("prior_mean_gaps", ctypes.c_void_p),
        ("prior_std_gaps", ctypes.c_void_p),
        ("n_prior_edges", ctypes.c_size_t),
        ("n_corridors", ctypes.c_size_t),
        ("cor_end_x", ctypes.c_void_p),
        ("cor_end_y", ctypes.c_void_p),
        ("cor_net_gap", ctypes.c_void_p),
        ("cor_step_unitigs", ctypes.c_void_p),
        ("cor_step_revs", ctypes.c_void_p),
        ("cor_step_ovs", ctypes.c_void_p),
        ("cor_close_ovs", ctypes.c_void_p),
        ("cor_offsets", ctypes.c_void_p),
        ("cor_lengths", ctypes.c_void_p),
        ("n_cor_steps", ctypes.c_size_t),
        ("n_pe_links", ctypes.c_size_t),
        ("pe_end_x", ctypes.c_void_p),
        ("pe_end_y", ctypes.c_void_p),
        ("pe_support", ctypes.c_void_p),
        ("pe_mean_gap", ctypes.c_void_p),
        ("n_long_links", ctypes.c_size_t),
        ("long_end_x", ctypes.c_void_p),
        ("long_end_y", ctypes.c_void_p),
        ("long_support", ctypes.c_void_p),
        ("long_mean_gap", ctypes.c_void_p),
        ("max_gap_bp", ctypes.c_int32),
        ("min_stitch_score", ctypes.c_float),
        ("min_stitch_margin", ctypes.c_float),
        ("min_link_score", ctypes.c_float),
    )


class PlSolveResult(ctypes.Structure):
    _fields_ = (
        ("n_matched", ctypes.c_size_t),
        ("m_end_x", PlBuf),
        ("m_end_y", PlBuf),
        ("m_score", PlBuf),
        ("m_margin", PlBuf),
        ("m_corridor_idx", PlBuf),
        ("m_est_gap_bp", PlBuf),
        ("m_pe_support", PlBuf),
        ("m_long_support", PlBuf),
        ("m_can_stitch", PlBuf),
        ("n_ambig", ctypes.c_size_t),
        ("a_end_x", PlBuf),
        ("a_end_y", PlBuf),
        ("a_score", PlBuf),
        ("a_corridor_idx", PlBuf),
    )


class PlContractInputView(ctypes.Structure):
    _fields_ = (
        ("contigs", PlSeqsView),
        ("depths", ctypes.c_void_p),
        ("kmer_counts", ctypes.c_void_p),
        ("n_nodes", ctypes.c_size_t),
        ("fills", PlSeqsView),
        ("n_chains", ctypes.c_size_t),
        ("chain_unitigs", ctypes.c_void_p),
        ("chain_revs", ctypes.c_void_p),
        ("chain_ovs", ctypes.c_void_p),
        ("chain_offsets", ctypes.c_void_p),
        ("chain_lengths", ctypes.c_void_p),
        ("chain_is_circular", ctypes.c_void_p),
        ("chain_close_ovs", ctypes.c_void_p),
        ("n_chain_steps", ctypes.c_size_t),
        ("consumed", ctypes.c_void_p),
        ("comp_lut", ctypes.c_void_p),
    )


class PlContractResult(ctypes.Structure):
    _fields_ = (
        ("n_out", ctypes.c_size_t),
        ("seqs", PlBuf),
        ("offsets", PlBuf),
        ("lengths", PlBuf),
        ("depths", PlBuf),
        ("kmer_counts", PlBuf),
        ("is_circular", PlBuf),
        ("rem_old_nodes", PlBuf),
    )


class PlOlcInputView(ctypes.Structure):
    _fields_ = (
        ("reads", PlSeqsView),
        ("n_reads", ctypes.c_size_t),
        ("query_indices", ctypes.c_void_p),
        ("target_indices", ctypes.c_void_p),
        ("query_starts", ctypes.c_void_p),
        ("query_ends", ctypes.c_void_p),
        ("target_starts", ctypes.c_void_p),
        ("target_ends", ctypes.c_void_p),
        ("strands", ctypes.c_void_p),
        ("n_chains", ctypes.c_size_t),
        ("comp_lut", ctypes.c_void_p),
        ("min_cov_span_bp", ctypes.c_int32),
        ("min_trimmed_bp", ctypes.c_int32),
        ("min_ov_bp", ctypes.c_int32),
        ("max_hang_bp", ctypes.c_int32),
        ("max_tip_bp", ctypes.c_int32),
        ("max_bubble_bp", ctypes.c_int32),
    )


class PlOlcResult(ctypes.Structure):
    _fields_ = (
        ("n_unitigs", ctypes.c_size_t),
        ("seqs", PlBuf),
        ("offsets", PlBuf),
        ("lengths", PlBuf),
        ("depths", PlBuf),
        ("is_circular", PlBuf),
        ("n_edges", ctypes.c_size_t),
        ("sources", PlBuf),
        ("targets", PlBuf),
        ("src_revs", PlBuf),
        ("tgt_revs", PlBuf),
        ("overlaps", PlBuf),
    )


@final
class NativeAssemble:
    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeAssemble is a static namespace and cannot be instantiated.")

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        return Native.bind_lazy(
            cls,
            lambda: (
                (
                    "pl_assemble_read_pole_links",
                    [ctypes.POINTER(PlReadLinksInputView), ctypes.POINTER(PlReadLinksResult)],
                    None,
                ),
                (
                    "pl_assemble_corridor_paths",
                    [ctypes.POINTER(PlCorridorInputView), ctypes.POINTER(PlCorridorResult)],
                    None,
                ),
                (
                    "pl_assemble_solve_stitching",
                    [ctypes.POINTER(PlSolveInputView), ctypes.POINTER(PlSolveResult)],
                    None,
                ),
                (
                    "pl_assemble_contract_walks",
                    [ctypes.POINTER(PlContractInputView), ctypes.POINTER(PlContractResult)],
                    None,
                ),
                (
                    "pl_assemble_olc_layout",
                    [ctypes.POINTER(PlOlcInputView), ctypes.POINTER(PlOlcResult)],
                    None,
                ),
            ),
        )

    @classmethod
    def read_pole_links(
        cls,
        query_indices: Types.UInt32Array,
        target_indices: Types.UInt32Array,
        pair_ids: Types.UInt32Array,
        query_starts: Types.Int32Array,
        query_ends: Types.Int32Array,
        target_starts: Types.Int32Array,
        target_ends: Types.Int32Array,
        strands: Types.Int8Array,
        is_primary: Types.BoolArray,
        contig_lengths: Types.Int32Array,
        *,
        max_tip_bp: int,
        max_gap_bp: int,
        min_align_bp: int,
        is_long_mode: bool,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.Float32Array, Types.Float32Array]:
        qi = np.ascontiguousarray(query_indices, dtype=np.uint32)
        ti = np.ascontiguousarray(target_indices, dtype=np.uint32)
        pi = np.ascontiguousarray(pair_ids, dtype=np.uint32)
        qs = np.ascontiguousarray(query_starts, dtype=np.int32)
        qe = np.ascontiguousarray(query_ends, dtype=np.int32)
        ts = np.ascontiguousarray(target_starts, dtype=np.int32)
        te = np.ascontiguousarray(target_ends, dtype=np.int32)
        st = np.ascontiguousarray(strands, dtype=np.int8)
        pr = np.ascontiguousarray(is_primary, dtype=np.uint8)
        cl = np.ascontiguousarray(contig_lengths, dtype=np.int32)
        view = PlReadLinksInputView(
            query_indices=Native.ptr(qi),
            target_indices=Native.ptr(ti),
            pair_ids=Native.ptr(pi),
            query_starts=Native.ptr(qs),
            query_ends=Native.ptr(qe),
            target_starts=Native.ptr(ts),
            target_ends=Native.ptr(te),
            strands=Native.ptr(st),
            is_primary=Native.ptr(pr),
            n_mappings=len(ti),
            contig_lengths=Native.ptr(cl),
            n_contigs=len(cl),
            max_tip_bp=int(max_tip_bp),
            max_gap_bp=int(max_gap_bp),
            min_align_bp=int(min_align_bp),
            is_long_mode=1 if is_long_mode else 0,
        )
        res = PlReadLinksResult()
        cls._lib().pl_assemble_read_pole_links(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.end_x, np.uint32),
            Native.take_array(res.end_y, np.uint32),
            Native.take_array(res.support, np.uint32),
            Native.take_array(res.mean_gap_bp, np.float32),
            Native.take_array(res.std_gap_bp, np.float32),
        )

    @classmethod
    def corridor_paths(
        cls,
        contig_lengths: Types.Int32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        edge_overlaps: Types.Int32Array,
        is_anchor: Types.BoolArray,
        is_chr_arm: Types.BoolArray,
        *,
        max_corridor_bp: int = 25_000,
        max_hops: int = 48,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        cl = np.ascontiguousarray(contig_lengths, dtype=np.int32)
        ip = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et = np.ascontiguousarray(edge_types, dtype=np.uint32)
        ov = np.ascontiguousarray(edge_overlaps, dtype=np.int32)
        anc = np.ascontiguousarray(is_anchor, dtype=np.uint8)
        chr_a = np.ascontiguousarray(is_chr_arm, dtype=np.uint8)
        view = PlCorridorInputView(
            n_nodes=len(cl),
            contig_lengths=Native.ptr(cl),
            edge_indptr=Native.ptr(ip),
            edge_targets=Native.ptr(tg),
            edge_types=Native.ptr(et),
            edge_overlaps=Native.ptr(ov),
            n_edges=len(tg),
            is_anchor=Native.ptr(anc),
            is_chr_arm=Native.ptr(chr_a),
            max_corridor_bp=int(max_corridor_bp),
            max_hops=int(max_hops),
        )
        res = PlCorridorResult()
        cls._lib().pl_assemble_corridor_paths(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.end_x, np.uint32),
            Native.take_array(res.end_y, np.uint32),
            Native.take_array(res.net_gap_bp, np.int32),
            Native.take_array(res.step_unitigs, np.int32),
            Native.take_array(res.step_revs, np.uint8),
            Native.take_array(res.step_ovs, np.int32),
            Native.take_array(res.close_ovs, np.int32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )

    @classmethod
    def solve_stitching(
        cls,
        contig_lengths: Types.Int32Array,
        depths: Types.Float32Array,
        gc: Types.Float32Array,
        is_anchor: Types.BoolArray,
        is_chr_arm: Types.BoolArray,
        repeat_caps: Types.Int32Array,
        comm_ids: Types.Int32Array[int, int],
        comm_weights: Types.Float32Array[int, int],
        tip_fams: Types.Int32Array[int, int],
        tip_poles: Types.UInt8Array[int, int],
        tip_margins: Types.Int32Array[int, int],
        tip_sims: Types.Float32Array[int, int],
        prior_offsets: Types.Int32Array,
        prior_lengths: Types.Int32Array,
        prior_edges: Types.UInt32Array,
        prior_col_scores: Types.Float32Array,
        prior_inv_scores: Types.Float32Array,
        prior_mean_gaps: Types.Float32Array,
        prior_std_gaps: Types.Float32Array,
        cor_end_x: Types.UInt32Array,
        cor_end_y: Types.UInt32Array,
        cor_net_gap: Types.Int32Array,
        cor_step_unitigs: Types.Int32Array,
        cor_step_revs: Types.UInt8Array,
        cor_step_ovs: Types.Int32Array,
        cor_close_ovs: Types.Int32Array,
        cor_offsets: Types.Int32Array,
        cor_lengths: Types.Int32Array,
        pe_end_x: Types.UInt32Array,
        pe_end_y: Types.UInt32Array,
        pe_support: Types.UInt32Array,
        pe_mean_gap: Types.Float32Array,
        long_end_x: Types.UInt32Array,
        long_end_y: Types.UInt32Array,
        long_support: Types.UInt32Array,
        long_mean_gap: Types.Float32Array,
        *,
        max_gap_bp: int = 25_000,
        min_stitch_score: float = 1.6,
        min_stitch_margin: float = 0.35,
        min_link_score: float = 0.6,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.BoolArray,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Float32Array,
        Types.Int32Array,
    ]:
        cl = np.ascontiguousarray(contig_lengths, dtype=np.int32)
        dp = np.ascontiguousarray(depths, dtype=np.float32)
        gc_c = np.ascontiguousarray(gc, dtype=np.float32)
        anc = np.ascontiguousarray(is_anchor, dtype=np.uint8)
        chr_a = np.ascontiguousarray(is_chr_arm, dtype=np.uint8)
        rcap = np.ascontiguousarray(repeat_caps, dtype=np.int32)
        cids = np.ascontiguousarray(comm_ids, dtype=np.int32)
        cwts = np.ascontiguousarray(comm_weights, dtype=np.float32)
        tf = np.ascontiguousarray(tip_fams, dtype=np.int32)
        tp = np.ascontiguousarray(tip_poles, dtype=np.uint8)
        tm = np.ascontiguousarray(tip_margins, dtype=np.int32)
        ts = np.ascontiguousarray(tip_sims, dtype=np.float32)
        po = np.ascontiguousarray(prior_offsets, dtype=np.int32)
        pl = np.ascontiguousarray(prior_lengths, dtype=np.int32)
        pe = np.ascontiguousarray(prior_edges, dtype=np.uint32)
        pcs = np.ascontiguousarray(prior_col_scores, dtype=np.float32)
        pis = np.ascontiguousarray(prior_inv_scores, dtype=np.float32)
        pmg = np.ascontiguousarray(prior_mean_gaps, dtype=np.float32)
        psg = np.ascontiguousarray(prior_std_gaps, dtype=np.float32)
        cex = np.ascontiguousarray(cor_end_x, dtype=np.uint32)
        cey = np.ascontiguousarray(cor_end_y, dtype=np.uint32)
        cng = np.ascontiguousarray(cor_net_gap, dtype=np.int32)
        csu = np.ascontiguousarray(cor_step_unitigs, dtype=np.int32)
        csr = np.ascontiguousarray(cor_step_revs, dtype=np.uint8)
        cso = np.ascontiguousarray(cor_step_ovs, dtype=np.int32)
        cco = np.ascontiguousarray(cor_close_ovs, dtype=np.int32)
        co = np.ascontiguousarray(cor_offsets, dtype=np.int32)
        cln = np.ascontiguousarray(cor_lengths, dtype=np.int32)
        pex = np.ascontiguousarray(pe_end_x, dtype=np.uint32)
        pey = np.ascontiguousarray(pe_end_y, dtype=np.uint32)
        psup = np.ascontiguousarray(pe_support, dtype=np.uint32)
        pgap = np.ascontiguousarray(pe_mean_gap, dtype=np.float32)
        lex = np.ascontiguousarray(long_end_x, dtype=np.uint32)
        ley = np.ascontiguousarray(long_end_y, dtype=np.uint32)
        lsup = np.ascontiguousarray(long_support, dtype=np.uint32)
        lgap = np.ascontiguousarray(long_mean_gap, dtype=np.float32)

        view = PlSolveInputView(
            n_nodes=len(cl),
            contig_lengths=Native.ptr(cl),
            depths=Native.ptr(dp),
            gc=Native.ptr(gc_c),
            is_anchor=Native.ptr(anc),
            is_chr_arm=Native.ptr(chr_a),
            repeat_caps=Native.ptr(rcap),
            comm_ids=Native.ptr(cids),
            comm_weights=Native.ptr(cwts),
            comm_width=int(cids.shape[1]) if cids.ndim == 2 else 0,
            win_k=int(tf.shape[1]) if tf.ndim == 2 else 0,
            tip_fams=Native.ptr(tf),
            tip_poles=Native.ptr(tp),
            tip_margins=Native.ptr(tm),
            tip_sims=Native.ptr(ts),
            n_families=len(po),
            prior_offsets=Native.ptr(po),
            prior_lengths=Native.ptr(pl),
            prior_edges=Native.ptr(pe),
            prior_col_scores=Native.ptr(pcs),
            prior_inv_scores=Native.ptr(pis),
            prior_mean_gaps=Native.ptr(pmg),
            prior_std_gaps=Native.ptr(psg),
            n_prior_edges=len(pe),
            n_corridors=len(cex),
            cor_end_x=Native.ptr(cex),
            cor_end_y=Native.ptr(cey),
            cor_net_gap=Native.ptr(cng),
            cor_step_unitigs=Native.ptr(csu),
            cor_step_revs=Native.ptr(csr),
            cor_step_ovs=Native.ptr(cso),
            cor_close_ovs=Native.ptr(cco),
            cor_offsets=Native.ptr(co),
            cor_lengths=Native.ptr(cln),
            n_cor_steps=len(csu),
            n_pe_links=len(pex),
            pe_end_x=Native.ptr(pex),
            pe_end_y=Native.ptr(pey),
            pe_support=Native.ptr(psup),
            pe_mean_gap=Native.ptr(pgap),
            n_long_links=len(lex),
            long_end_x=Native.ptr(lex),
            long_end_y=Native.ptr(ley),
            long_support=Native.ptr(lsup),
            long_mean_gap=Native.ptr(lgap),
            max_gap_bp=int(max_gap_bp),
            min_stitch_score=float(min_stitch_score),
            min_stitch_margin=float(min_stitch_margin),
            min_link_score=float(min_link_score),
        )
        res = PlSolveResult()
        cls._lib().pl_assemble_solve_stitching(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.m_end_x, np.uint32),
            Native.take_array(res.m_end_y, np.uint32),
            Native.take_array(res.m_score, np.float32),
            Native.take_array(res.m_margin, np.float32),
            Native.take_array(res.m_corridor_idx, np.int32),
            Native.take_array(res.m_est_gap_bp, np.int32),
            Native.take_array(res.m_pe_support, np.uint32),
            Native.take_array(res.m_long_support, np.uint32),
            Native.take_array(res.m_can_stitch, np.uint8).astype(np.bool_, copy=False),
            Native.take_array(res.a_end_x, np.uint32),
            Native.take_array(res.a_end_y, np.uint32),
            Native.take_array(res.a_score, np.float32),
            Native.take_array(res.a_corridor_idx, np.int32),
        )

    @classmethod
    def contract_walks(
        cls,
        contigs: Seqs[Any],
        depths: Types.Float32Array,
        kmer_counts: Types.UInt32Array,
        fills: Seqs[Any],
        chain_unitigs: Types.Int32Array,
        chain_revs: Types.UInt8Array,
        chain_ovs: Types.Int32Array,
        chain_offsets: Types.Int32Array,
        chain_lengths: Types.Int32Array,
        chain_is_circular: Types.BoolArray,
        chain_close_ovs: Types.Int32Array,
        consumed: Types.BoolArray,
    ) -> tuple[
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Float32Array,
        Types.UInt32Array,
        Types.BoolArray,
        Types.Int32Array,
    ]:
        dp = np.ascontiguousarray(depths, dtype=np.float32)
        kc = np.ascontiguousarray(kmer_counts, dtype=np.uint32)
        cu = np.ascontiguousarray(chain_unitigs, dtype=np.int32)
        cr = np.ascontiguousarray(chain_revs, dtype=np.uint8)
        co = np.ascontiguousarray(chain_ovs, dtype=np.int32)
        cof = np.ascontiguousarray(chain_offsets, dtype=np.int32)
        cln = np.ascontiguousarray(chain_lengths, dtype=np.int32)
        cc = np.ascontiguousarray(chain_is_circular, dtype=np.uint8)
        cco = np.ascontiguousarray(chain_close_ovs, dtype=np.int32)
        con = np.ascontiguousarray(consumed, dtype=np.uint8)
        lut = np.ascontiguousarray(Alphabet.DNA.complement_lut, dtype=np.uint8)

        view = PlContractInputView(
            contigs=Native.seqs_view(contigs),
            depths=Native.ptr(dp),
            kmer_counts=Native.ptr(kc),
            n_nodes=len(contigs),
            fills=Native.seqs_view(fills),
            n_chains=len(cof),
            chain_unitigs=Native.ptr(cu),
            chain_revs=Native.ptr(cr),
            chain_ovs=Native.ptr(co),
            chain_offsets=Native.ptr(cof),
            chain_lengths=Native.ptr(cln),
            chain_is_circular=Native.ptr(cc),
            chain_close_ovs=Native.ptr(cco),
            n_chain_steps=len(cu),
            consumed=Native.ptr(con),
            comp_lut=Native.ptr(lut),
        )
        res = PlContractResult()
        cls._lib().pl_assemble_contract_walks(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.seqs, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.depths, np.float32),
            Native.take_array(res.kmer_counts, np.uint32),
            Native.take_array(res.is_circular, np.uint8).astype(np.bool_, copy=False),
            Native.take_array(res.rem_old_nodes, np.int32),
        )

    @classmethod
    def olc_layout(
        cls,
        reads: Seqs[Any],
        query_indices: Types.UInt32Array,
        target_indices: Types.UInt32Array,
        query_starts: Types.Int32Array,
        query_ends: Types.Int32Array,
        target_starts: Types.Int32Array,
        target_ends: Types.Int32Array,
        strands: Types.Int8Array,
        *,
        min_cov_span_bp: int,
        min_trimmed_bp: int,
        min_ov_bp: int,
        max_hang_bp: int,
        max_tip_bp: int,
        max_bubble_bp: int,
    ) -> tuple[
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Float32Array,
        Types.BoolArray,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
    ]:
        qi = np.ascontiguousarray(query_indices, dtype=np.uint32)
        ti = np.ascontiguousarray(target_indices, dtype=np.uint32)
        qs = np.ascontiguousarray(query_starts, dtype=np.int32)
        qe = np.ascontiguousarray(query_ends, dtype=np.int32)
        ts = np.ascontiguousarray(target_starts, dtype=np.int32)
        te = np.ascontiguousarray(target_ends, dtype=np.int32)
        st = np.ascontiguousarray(strands, dtype=np.int8)
        lut = np.ascontiguousarray(Alphabet.DNA.complement_lut, dtype=np.uint8)

        view = PlOlcInputView(
            reads=Native.seqs_view(reads),
            n_reads=len(reads),
            query_indices=Native.ptr(qi),
            target_indices=Native.ptr(ti),
            query_starts=Native.ptr(qs),
            query_ends=Native.ptr(qe),
            target_starts=Native.ptr(ts),
            target_ends=Native.ptr(te),
            strands=Native.ptr(st),
            n_chains=len(qi),
            comp_lut=Native.ptr(lut),
            min_cov_span_bp=int(min_cov_span_bp),
            min_trimmed_bp=int(min_trimmed_bp),
            min_ov_bp=int(min_ov_bp),
            max_hang_bp=int(max_hang_bp),
            max_tip_bp=int(max_tip_bp),
            max_bubble_bp=int(max_bubble_bp),
        )
        res = PlOlcResult()
        cls._lib().pl_assemble_olc_layout(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.seqs, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.depths, np.float32),
            Native.take_array(res.is_circular, np.uint8).astype(np.bool_, copy=False),
            Native.take_array(res.sources, np.int32),
            Native.take_array(res.targets, np.int32),
            Native.take_array(res.src_revs, np.uint8),
            Native.take_array(res.tgt_revs, np.uint8),
            Native.take_array(res.overlaps, np.int32),
        )
