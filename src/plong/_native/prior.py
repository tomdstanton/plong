r"""C-ABI bindings for `pl_prior_build_transitions` (`NativePrior`)."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.interval import Intervals
from baclib.types import Types

from plong._native.loader import Native, PlBuf, PlIntervalsView


class PlPriorInputView(ctypes.Structure):
    _fields_ = (
        ("node_offsets", ctypes.c_void_p),
        ("n_plasmids", ctypes.c_size_t),
        ("circular", ctypes.c_void_p),
        ("lengths_bp", ctypes.c_void_p),
        ("contig_indices", ctypes.c_void_p),
        ("intervals", PlIntervalsView),
        ("family_ids", ctypes.c_void_p),
        ("n_nodes", ctypes.c_size_t),
        ("n_families", ctypes.c_size_t),
        ("plasmid_counts", ctypes.c_void_p),
        ("copy_counts", ctypes.c_void_p),
        ("max_hops", ctypes.c_size_t),
        ("hop_decay", ctypes.c_double),
        ("inv_discount", ctypes.c_double),
        ("shrinkage_tau", ctypes.c_double),
        ("max_transitions_per_pole", ctypes.c_size_t),
    )


class PlPriorBuildResult(ctypes.Structure):
    _fields_ = (
        ("entropy_5p", PlBuf),
        ("entropy_3p", PlBuf),
        ("specificity_5p", PlBuf),
        ("specificity_3p", PlBuf),
        ("src_ends", PlBuf),
        ("target_families", PlBuf),
        ("target_ends", PlBuf),
        ("collinear_scores", PlBuf),
        ("inverted_scores", PlBuf),
        ("mean_gaps_bp", PlBuf),
        ("std_gaps_bp", PlBuf),
        ("offsets", PlBuf),
        ("lengths", PlBuf),
    )


@final
class NativePrior:
    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativePrior is a static namespace and cannot be instantiated.")

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        return Native.bind_lazy(
            cls,
            lambda: (
                (
                    "pl_prior_build_transitions",
                    [ctypes.POINTER(PlPriorInputView), ctypes.POINTER(PlPriorBuildResult)],
                    None,
                ),
            ),
        )

    @classmethod
    def build_transitions(
        cls,
        node_offsets: Types.UInt32Array,
        circular: Types.BoolArray,
        lengths_bp: Types.Int64Array,
        contig_indices: Types.UInt32Array,
        intervals: Intervals,
        family_ids: Types.UInt32Array,
        n_families: int,
        plasmid_counts: Types.UInt32Array,
        copy_counts: Types.UInt32Array,
        *,
        max_hops: int = 6,
        hop_decay: float = 0.65,
        inv_discount: float = 0.45,
        shrinkage_tau: float = 1.5,
        max_transitions_per_pole: int = 64,
    ) -> tuple[
        Types.Float32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.UInt8Array,
        Types.UInt32Array,
        Types.UInt8Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        circ_u8 = np.ascontiguousarray(circular, dtype=np.uint8)
        lbp_c = np.ascontiguousarray(lengths_bp, dtype=np.int64)
        cidx_c = np.ascontiguousarray(contig_indices, dtype=np.uint32)
        fids_c = np.ascontiguousarray(family_ids, dtype=np.uint32)
        pc_c = np.ascontiguousarray(plasmid_counts, dtype=np.uint32)
        cc_c = np.ascontiguousarray(copy_counts, dtype=np.uint32)

        view = PlPriorInputView(
            node_offsets=Native.ptr(no_c),
            n_plasmids=max(len(no_c) - 1, 0),
            circular=Native.ptr(circ_u8),
            lengths_bp=Native.ptr(lbp_c),
            contig_indices=Native.ptr(cidx_c),
            intervals=Native.intervals_view(intervals),
            family_ids=Native.ptr(fids_c),
            n_nodes=len(fids_c),
            n_families=int(n_families),
            plasmid_counts=Native.ptr(pc_c),
            copy_counts=Native.ptr(cc_c),
            max_hops=int(max_hops),
            hop_decay=float(hop_decay),
            inv_discount=float(inv_discount),
            shrinkage_tau=float(shrinkage_tau),
            max_transitions_per_pole=int(max_transitions_per_pole),
        )
        res = PlPriorBuildResult()
        cls._lib().pl_prior_build_transitions(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.entropy_5p, np.float32),
            Native.take_array(res.entropy_3p, np.float32),
            Native.take_array(res.specificity_5p, np.float32),
            Native.take_array(res.specificity_3p, np.float32),
            Native.take_array(res.src_ends, np.uint8),
            Native.take_array(res.target_families, np.uint32),
            Native.take_array(res.target_ends, np.uint8),
            Native.take_array(res.collinear_scores, np.float32),
            Native.take_array(res.inverted_scores, np.float32),
            Native.take_array(res.mean_gaps_bp, np.float32),
            Native.take_array(res.std_gaps_bp, np.float32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )
