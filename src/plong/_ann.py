r"""Internal protein-annotation codec, liftover, feature conversion, and TSV helpers for `plong`."""

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.client.seqhub import ProteinAnnotations
from baclib.interval import Intervals
from baclib.math.sparse import CSRMatrix
from baclib.seq.genome import Genomes
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seqs
from baclib.types import Types


@final
class _Annotations:
    r"""Stateless helpers bridging `ProteinAnnotations`, `Features`, liftover, TSV, and visualization."""

    ANNOTATION_COLS: ClassVar[tuple[str, ...]] = (
        "accession",
        "description",
        "annotation_score",
        "fident",
        "query_coverage",
    )
    _UNIPROT_PREFIXES: ClassVar[tuple[bytes, ...]] = (
        b"UniProtKB/Swiss-Prot:",
        b"UniProtKB:",
        b"Swiss-Prot:",
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("_Annotations is a static namespace and cannot be instantiated.")

    @staticmethod
    def _pack_bytes(items: Sequence[bytes]) -> Types.BytesArray:
        if not items:
            return Types.EMPTY_BYTES
        arr = np.array(items, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    @staticmethod
    def empty_n(n: int, query_ids: Types.BytesArray | None = None) -> ProteinAnnotations:
        if n <= 0:
            return ProteinAnnotations.empty()
        z_b = np.zeros(n, dtype="|S1")
        q_ids = z_b if (query_ids is None or len(query_ids) != n) else query_ids
        nan_f = np.full(n, np.nan, dtype=np.float32)
        return ProteinAnnotations(
            query_ids=q_ids,
            accessions=z_b,
            descriptions=z_b,
            scores=nan_f,
            fidents=nan_f,
            query_coverages=nan_f,
        )

    @staticmethod
    def is_annotated(anns: ProteinAnnotations) -> Types.BoolArray:
        if len(anns) == 0:
            return Types.EMPTY_BOOL
        return (anns.accessions != b"") | (anns.descriptions != b"")

    @classmethod
    def num_annotated(cls, anns: ProteinAnnotations) -> int:
        return int(np.count_nonzero(cls.is_annotated(anns))) if len(anns) > 0 else 0

    @classmethod
    def to_features(cls, anns: ProteinAnnotations, intervals: Intervals) -> Features:
        n = len(intervals)
        if n == 0:
            return Features.empty()
        if len(anns) != n:
            raise ValueError(f"ProteinAnnotations length ({len(anns)}) must match intervals ({n}).")
        ann_mask = cls.is_annotated(anns)
        q_keys: list[bytes] = []
        q_vals: list[bytes] = []
        f_lens = np.zeros(n, dtype=np.int32)
        if bool(np.any(ann_mask)):
            accs = anns.accessions.tolist()
            descs = anns.descriptions.tolist()
            scores = anns.scores.tolist()
            fidents = anns.fidents.tolist()
            qcovs = anns.query_coverages.tolist()
            for i in np.flatnonzero(ann_mask).tolist():
                start_q = len(q_keys)
                if d := bytes(descs[i]).strip():
                    q_keys.append(b"product")
                    q_vals.append(d)
                if a := bytes(accs[i]).strip():
                    q_keys.append(b"db_xref")
                    q_vals.append(b"UniProtKB/Swiss-Prot:" + a)
                if np.isfinite(sc := float(scores[i])):
                    q_keys.append(b"score")
                    q_vals.append(f"{sc:.4f}".encode("ascii"))
                if np.isfinite(fi := float(fidents[i])):
                    q_keys.append(b"fident")
                    q_vals.append(f"{fi:.4f}".encode("ascii"))
                if np.isfinite(qc := float(qcovs[i])):
                    q_keys.append(b"query_coverage")
                    q_vals.append(f"{qc:.4f}".encode("ascii"))
                f_lens[i] = len(q_keys) - start_q

        if q_keys:
            v_lens = np.array([len(v) for v in q_vals], dtype=np.int32)
            v_offs = np.cumulative_sum(v_lens[:-1], dtype=np.int32, include_initial=True)
            v_u8 = np.frombuffer(b"".join(q_vals), dtype=np.uint8).copy()
            quals = Qualifiers(keys=cls._pack_bytes(q_keys), values=v_u8, offsets=v_offs, lengths=v_lens)
        else:
            quals = Qualifiers.empty()
        f_offs = np.cumulative_sum(f_lens[:-1], dtype=np.int32, include_initial=True)
        return Features(
            keys=np.full(n, int(FeatureKey.CDS), dtype=np.uint8),
            intervals=intervals,
            qualifiers=quals,
            offsets=f_offs,
            lengths=f_lens,
        )

    @classmethod
    def _parse_float_bytes(cls, arr: Types.BytesArray) -> Types.Float32Array:
        n = len(arr)
        out = np.full(n, np.nan, dtype=np.float32)
        if n == 0 or not bool(np.any(arr != b"")):
            return out
        for i in np.flatnonzero(arr != b"").tolist():
            try:
                val = float(bytes(arr[i]).strip())
                if np.isfinite(val):
                    out[i] = np.float32(val)
            except ValueError:
                continue
        return out

    @classmethod
    def from_features(cls, features: Features, query_ids: Types.BytesArray | None = None) -> ProteinAnnotations:
        n = len(features)
        if n == 0:
            return ProteinAnnotations.empty()
        descs = features.qualifier_values((b"product", b"description", b"note"))
        raw_acc = features.qualifier_values((b"uniprot_id", b"accession", b"db_xref"))
        acc_list: list[bytes] = []
        for raw in raw_acc.tolist():
            tok = bytes(raw).strip()
            if not tok:
                acc_list.append(b"")
                continue
            matched = False
            for pfx in cls._UNIPROT_PREFIXES:
                if tok.startswith(pfx):
                    acc_list.append(tok[len(pfx) :].strip())
                    matched = True
                    break
            if not matched:
                acc_list.append(b"" if b":" in tok else tok)
        scores = cls._parse_float_bytes(features.qualifier_values(b"score"))
        fidents = cls._parse_float_bytes(features.qualifier_values((b"fident", b"identity")))
        qcovs = cls._parse_float_bytes(features.qualifier_values(b"query_coverage"))
        q_ids = np.zeros(n, dtype="|S1") if (query_ids is None or len(query_ids) != n) else query_ids
        return ProteinAnnotations(
            query_ids=q_ids,
            accessions=cls._pack_bytes(acc_list),
            descriptions=descs,
            scores=scores,
            fidents=fidents,
            query_coverages=qcovs,
        )

    @classmethod
    def rank_key(cls, anns: ProteinAnnotations, idx: int) -> tuple[float, float]:
        sc = float(anns.scores[idx])
        fi = float(anns.fidents[idx])
        return (sc if np.isfinite(sc) else -1.0, fi if np.isfinite(fi) else -1.0)

    @classmethod
    def merge_into(
        cls,
        base: ProteinAnnotations,
        updates: ProteinAnnotations,
        target_indices: Types.Int32Array | Types.UInt32Array,
        *,
        query_ids: Types.BytesArray | None = None,
        overwrite: bool = False,
    ) -> ProteinAnnotations:
        n = len(base)
        if n == 0 or len(target_indices) == 0 or len(updates) == 0:
            return base if query_ids is None else base.replace(query_ids=query_ids)
        upd_mask = cls.is_annotated(updates)
        if not bool(np.any(upd_mask)):
            return base if query_ids is None else base.replace(query_ids=query_ids)
        base_mask = cls.is_annotated(base)
        acc = [bytes(x) for x in base.accessions.tolist()]
        desc = [bytes(x) for x in base.descriptions.tolist()]
        scores = base.scores.copy()
        fidents = base.fidents.copy()
        qcovs = base.query_coverages.copy()
        u_acc = updates.accessions.tolist()
        u_desc = updates.descriptions.tolist()
        u_sc = updates.scores.tolist()
        u_fi = updates.fidents.tolist()
        u_qc = updates.query_coverages.tolist()
        for src_i in np.flatnonzero(upd_mask).tolist():
            dst_i = int(target_indices[src_i])
            if not (0 <= dst_i < n):
                continue
            if overwrite or not bool(base_mask[dst_i]):
                acc[dst_i] = bytes(u_acc[src_i])
                desc[dst_i] = bytes(u_desc[src_i])
                scores[dst_i] = np.float32(u_sc[src_i])
                fidents[dst_i] = np.float32(u_fi[src_i])
                qcovs[dst_i] = np.float32(u_qc[src_i])
                base_mask[dst_i] = True
        q_arr = base.query_ids if (query_ids is None or len(query_ids) != n) else query_ids
        return ProteinAnnotations(
            query_ids=q_arr,
            accessions=cls._pack_bytes(acc),
            descriptions=cls._pack_bytes(desc),
            scores=scores,
            fidents=fidents,
            query_coverages=qcovs,
        )

    @classmethod
    def merge_compacted(
        cls,
        plasmids: Genomes,
        in_protein_ids: Types.UInt32Array,
        base_anns: ProteinAnnotations,
        u_old: int,
        u_total: int,
        protein_ids_arr: Types.BytesArray,
    ) -> ProteinAnnotations:
        has_base = len(base_anns) == u_old and cls.num_annotated(base_anns) > 0
        feats = plasmids.active_features
        in_anns = cls.from_features(feats) if len(feats) == plasmids.total_nodes else ProteinAnnotations.empty()
        has_in = cls.num_annotated(in_anns) > 0
        if not has_base and not has_in:
            return ProteinAnnotations.empty()
        if has_base:
            if u_total > u_old:
                merged = ProteinAnnotations.concat([base_anns, cls.empty_n(u_total - u_old)])
            else:
                merged = base_anns
            merged = merged.replace(query_ids=protein_ids_arr)
        else:
            merged = cls.empty_n(u_total, query_ids=protein_ids_arr)
        if has_in and len(in_protein_ids) == len(in_anns):
            merged = cls.merge_into(merged, in_anns, in_protein_ids, query_ids=protein_ids_arr, overwrite=False)
        return merged

    @classmethod
    def collapse_for_families(
        cls,
        pan_anns: ProteinAnnotations,
        prot_to_fam: Types.Int32Array,
        uniq_reps: Types.UInt32Array,
        fam_names: Types.BytesArray,
    ) -> ProteinAnnotations:
        n_fam = len(uniq_reps)
        if n_fam == 0 or len(pan_anns) == 0 or cls.num_annotated(pan_anns) == 0:
            return ProteinAnnotations.empty()
        ann_mask = cls.is_annotated(pan_anns)
        best_p = np.full(n_fam, -1, dtype=np.int32)
        best_key: list[tuple[float, float]] = [(-2.0, -2.0)] * n_fam
        for f, rep in enumerate(uniq_reps.tolist()):
            if int(rep) < len(pan_anns) and bool(ann_mask[int(rep)]):
                best_p[f] = int(rep)
                best_key[f] = cls.rank_key(pan_anns, int(rep))
        for p in np.flatnonzero(ann_mask).tolist():
            f = int(prot_to_fam[p])
            if f < 0 or best_p[f] == int(uniq_reps[f]):
                continue
            rk = cls.rank_key(pan_anns, p)
            if best_p[f] < 0 or rk > best_key[f]:
                best_p[f] = p
                best_key[f] = rk
        hit_f = np.flatnonzero(best_p >= 0).astype(np.int32)
        if len(hit_f) == 0:
            return ProteinAnnotations.empty()
        out = cls.empty_n(n_fam, query_ids=fam_names)
        return cls.merge_into(out, pan_anns[best_p[hit_f]], hit_f, query_ids=fam_names, overwrite=True)

    @classmethod
    def merge_protein_catalogs(
        cls,
        catalogs: Sequence[tuple[Seqs[Any], ProteinAnnotations]],
    ) -> tuple[Seqs[Any], ProteinAnnotations]:
        non_empty = [(p, a) for p, a in catalogs if len(p) > 0 and len(a) == len(p) and cls.num_annotated(a) > 0]
        if not non_empty:
            return Seqs.empty(), ProteinAnnotations.empty()
        if len(non_empty) == 1:
            return non_empty[0]
        all_p = Seqs.concat([p for p, _ in non_empty])
        all_a = ProteinAnnotations.concat([a for _, a in non_empty])
        uniq_p, inv, _ = all_p.deduplicate()
        u_cnt = len(uniq_p)
        ann_mask = cls.is_annotated(all_a)
        best_src = np.full(u_cnt, -1, dtype=np.int32)
        best_key: list[tuple[float, float]] = [(-2.0, -2.0)] * u_cnt
        for src_i in np.flatnonzero(ann_mask).tolist():
            u = int(inv[src_i])
            rk = cls.rank_key(all_a, src_i)
            if best_src[u] < 0 or rk > best_key[u]:
                best_src[u] = src_i
                best_key[u] = rk
        keep = best_src >= 0
        if not bool(np.any(keep)):
            return Seqs.empty(), ProteinAnnotations.empty()
        sel_p = uniq_p[keep]
        sel_a = all_a[best_src[keep]].replace(query_ids=sel_p.ids)
        return sel_p, sel_a

    @classmethod
    def lift_from_catalog(
        cls,
        queries: Seqs[Any],
        ref_prots: Seqs[Any],
        ref_anns: ProteinAnnotations,
        *,
        build_homology: Callable[..., tuple[CSRMatrix, int, int, int]],
        min_aa_identity: float = 0.50,
        min_aa_coverage: float = 0.70,
    ) -> ProteinAnnotations:
        n_q = len(queries)
        if n_q == 0:
            return ProteinAnnotations.empty()
        out = cls.empty_n(n_q, query_ids=queries.ids)
        if len(ref_prots) == 0 or len(ref_anns) != len(ref_prots):
            return out
        ann_mask = cls.is_annotated(ref_anns)
        if not bool(np.any(ann_mask)):
            return out
        sub_prots = ref_prots[ann_mask]
        sub_anns = ref_anns[ann_mask]
        n_ref = len(sub_prots)

        merged, inv, _ = queries.deduplicate(base=sub_prots)
        exact_q = np.flatnonzero(inv < np.uint32(n_ref)).astype(np.int32)
        if len(exact_q) > 0:
            out = cls.merge_into(out, sub_anns[inv[exact_q].astype(np.int32)], exact_q, query_ids=queries.ids)

        u_novel = len(merged) - n_ref
        if u_novel <= 0:
            return out
        nov_prots = merged[n_ref:]
        h_nov, _, _, _ = build_homology(
            nov_prots,
            sub_prots,
            min_aa_identity=float(min_aa_identity),
            min_aa_coverage=float(min_aa_coverage),
            max_homologs=8,
            include_diagonal=False,
        )
        if h_nov.nnz == 0:
            return out
        sub_sc = np.where(np.isfinite(sub_anns.scores), np.maximum(sub_anns.scores, np.float32(0.1)), np.float32(0.1))
        best_ref = np.full(u_novel, -1, dtype=np.int32)
        best_sim = np.zeros(u_novel, dtype=np.float32)
        ip, idx, vals = h_nov.indptr, h_nov.indices, h_nov.values
        for r in range(u_novel):
            rs, re = int(ip[r]), int(ip[r + 1])
            if re <= rs:
                continue
            r_idx, r_v = idx[rs:re], vals[rs:re]
            k_best = int(np.argmax(r_v * sub_sc[r_idx]))
            best_ref[r] = int(r_idx[k_best])
            best_sim[r] = np.float32(r_v[k_best])

        nov_q = np.flatnonzero(inv >= np.uint32(n_ref)).astype(np.int32)
        nov_u = (inv[nov_q] - np.uint32(n_ref)).astype(np.int32)
        matched_m = best_ref[nov_u] >= 0
        if not bool(np.any(matched_m)):
            return out
        dst_q = nov_q[matched_m]
        src_r = best_ref[nov_u[matched_m]]
        sims = best_sim[nov_u[matched_m]]
        lifted = sub_anns[src_r]
        scaled_fi = np.where(np.isfinite(lifted.fidents), lifted.fidents * sims, sims).astype(np.float32)
        lifted = lifted.replace(fidents=np.clip(scaled_fi, np.float32(0.0), np.float32(1.0)))
        return cls.merge_into(out, lifted, dst_q, query_ids=queries.ids)

    @classmethod
    def lift_to_genomes(
        cls,
        genomes: Genomes,
        ref_prots: Seqs[Any],
        ref_anns: ProteinAnnotations,
        *,
        build_homology: Callable[..., tuple[CSRMatrix, int, int, int]] | None = None,
        min_aa_identity: float = 0.35,
        min_aa_coverage: float = 0.70,
    ) -> Genomes:
        n_v = genomes.total_nodes
        if n_v == 0 or len(ref_prots) == 0 or len(ref_anns) != len(ref_prots) or cls.num_annotated(ref_anns) == 0:
            return genomes
        g_prots = genomes.translate()
        feats = genomes.active_features
        base_anns = (
            cls.from_features(feats, query_ids=g_prots.ids)
            if len(feats) == n_v
            else cls.empty_n(n_v, query_ids=g_prots.ids)
        )
        if bool(np.all(cls.is_annotated(base_anns))):
            return genomes
        if build_homology is not None:
            u_prots, inv_u, _ = g_prots.deduplicate()
            u_lifted = cls.lift_from_catalog(
                u_prots,
                ref_prots,
                ref_anns,
                build_homology=build_homology,
                min_aa_identity=float(min_aa_identity),
                min_aa_coverage=float(min_aa_coverage),
            )
            if cls.num_annotated(u_lifted) == 0:
                return genomes
            orf_lifted = u_lifted[inv_u.astype(np.int32, copy=False)]
            merged = cls.merge_into(
                base_anns, orf_lifted, np.arange(n_v, dtype=np.int32), query_ids=g_prots.ids, overwrite=False
            )
        else:
            _, inv, _ = g_prots.deduplicate(base=ref_prots)
            hit = np.flatnonzero(inv < np.uint32(len(ref_prots))).astype(np.int32)
            if len(hit) == 0:
                return genomes
            merged = cls.merge_into(
                base_anns, ref_anns[inv[hit].astype(np.int32)], hit, query_ids=g_prots.ids, overwrite=False
            )
        if cls.num_annotated(merged) == 0:
            return genomes
        return genomes.replace(features=cls.to_features(merged, genomes.active_intervals))

    @classmethod
    def annotations_for_unique_proteins(
        cls,
        genomes: Genomes,
        uniq_prots: Seqs[Any],
        act_p: Types.UInt32Array | None = None,
    ) -> ProteinAnnotations:
        u_cnt = len(uniq_prots)
        feats = genomes.active_features
        if u_cnt == 0 or len(feats) != genomes.total_nodes or genomes.total_nodes == 0:
            return ProteinAnnotations.empty()
        orf_anns = cls.from_features(feats)
        if cls.num_annotated(orf_anns) == 0:
            return ProteinAnnotations.empty()
        if act_p is None:
            _, act_p, _ = genomes.translate().deduplicate(base=uniq_prots)
        ann_mask = cls.is_annotated(orf_anns)
        best_orf = np.full(u_cnt, -1, dtype=np.int32)
        best_key: list[tuple[float, float]] = [(-2.0, -2.0)] * u_cnt
        for i in np.flatnonzero(ann_mask).tolist():
            u = int(act_p[i])
            if not (0 <= u < u_cnt):
                continue
            rk = cls.rank_key(orf_anns, i)
            if best_orf[u] < 0 or rk > best_key[u]:
                best_orf[u] = i
                best_key[u] = rk
        hit_u = np.flatnonzero(best_orf >= 0).astype(np.int32)
        if len(hit_u) == 0:
            return ProteinAnnotations.empty()
        out = cls.empty_n(u_cnt, query_ids=uniq_prots.ids)
        return cls.merge_into(out, orf_anns[best_orf[hit_u]], hit_u, query_ids=uniq_prots.ids, overwrite=True)

    @classmethod
    def extract_tsv_columns(
        cls,
        anns: ProteinAnnotations,
        n_rows: int,
        names: Sequence[str],
        *,
        na_rep: bytes = b"NA",
        indices: Types.UInt32Array | None = None,
    ) -> dict[str, Any]:
        want = [c for c in names if c in cls.ANNOTATION_COLS]
        if not want:
            return {}
        if n_rows == 0:
            empty_m: dict[str, Any] = {
                "accession": Types.EMPTY_BYTES,
                "description": Types.EMPTY_BYTES,
                "annotation_score": Types.EMPTY_F32,
                "fident": Types.EMPTY_F32,
                "query_coverage": Types.EMPTY_F32,
            }
            return {c: empty_m[c] for c in want}
        has_rows = len(anns) > 0 and (len(anns) == n_rows if indices is None else True)
        if has_rows and indices is not None:
            src = anns[indices.astype(np.int32, copy=False)]
        elif has_rows:
            src = anns
        else:
            src = cls.empty_n(n_rows)

        def _fill_na(arr: Types.BytesArray) -> Types.BytesArray:
            if not bool(np.any(arr == b"")):
                return arr
            w = max(int(arr.dtype.itemsize), len(na_rep), 1)
            return np.where(arr == b"", np.bytes_(na_rep), arr.astype(f"|S{w}")).astype(f"|S{w}")

        out: dict[str, Any] = {}
        for c in want:
            match c:
                case "accession":
                    out[c] = _fill_na(src.accessions)
                case "description":
                    out[c] = _fill_na(src.descriptions)
                case "annotation_score":
                    out[c] = src.scores
                case "fident":
                    out[c] = src.fidents
                case "query_coverage":
                    out[c] = src.query_coverages
        return out
