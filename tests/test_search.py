r"""Unit, CLI, streaming, and visualization tests for `plong.search` (`Searcher`, `SearchHits`, `plong search`)."""

import json
from pathlib import Path

import numpy as np
import pytest
from baclib.interval import Intervals
from baclib.io.store import BatchStore
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs

from plong.cli import App
from plong.compact import Compactor, PanPlasmids
from plong.compare import Comparator
from plong.io import Archive, StepEvent
from plong.pipeline import PlongPipeline
from plong.search import Searcher, SearchHitFlags, SearchHits
from plong.tables import GraphTables
from plong.viz import Visualizer

DATA_INCN_BACZ = Path(__file__).resolve().parent / "data" / "incn_smart.bacz"


class _SynthBuilder:
    """Deterministic synthetic plasmid + chromosome fixture builder for search tests."""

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
    def cds(cls, seed: int, n_codons: int = 100) -> bytes:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(cls._CODONS), size=n_codons - 2)
        return b"ATG" + b"".join(cls._CODONS[int(i)] for i in idx) + b"TAA"

    @classmethod
    def mutate_syn(cls, seq: bytes, positions: tuple[int, ...]) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        changed = 0
        for p in positions:
            alt = cls._SYN_MAP.get(codons[p])
            if alt is not None and alt != codons[p]:
                codons[p] = alt
                changed += 1
        assert changed == len(positions), "Requested synonymous mutation positions did not mutate"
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
            c_lens.append(max(cur + 100, 120))
            g_offs.append(len(starts))

        n = len(starts)
        orfs_batch = Orfs(
            intervals=Intervals(
                np.array(starts, dtype=np.int32),
                np.array(ends, dtype=np.int32),
                np.array(strands, dtype=np.int8),
            ),
            seqs=Seqs.from_parts(seq_ids, seq_vals) if n > 0 else Seqs.empty(),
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

    @classmethod
    def make_cohort(cls) -> tuple[PanPlasmids, Genomes]:
        bb_a = [(f"a{i}".encode(), cls.cds(1000 + i), 1) for i in range(10)]
        bb_b = [(f"b{i}".encode(), cls.cds(2000 + i), 1) for i in range(10)]
        bb_c = [(f"c{i}".encode(), cls.cds(3000 + i), 1) for i in range(10)]
        mobile = [(f"m{i}".encode(), cls.cds(4000 + i), 1) for i in range(3)]

        db_genomes = cls.build_genomes(
            [
                (b"db_A", True, bb_a + mobile),
                (b"db_B", True, bb_b + mobile),
                (b"db_C", True, bb_c),
            ]
        )
        db_pan = Compactor()(db_genomes)

        seq0 = bb_a[0][1]
        syn_pos = tuple(i for i in range(1, 90) if seq0[3 * i : 3 * i + 3] in cls._SYN_MAP)[:2]
        q_full_orfs = [(bb_a[0][0], cls.mutate_syn(seq0, syn_pos), 1)] + bb_a[1:] + mobile
        q_frag_orfs = bb_a[:5]
        chrom_hk = [(f"hk{i}".encode(), cls.cds(6000 + i), 1) for i in range(57)]
        q_chrom_orfs = chrom_hk[:25] + mobile + chrom_hk[25:]
        q_unrel_orfs = [(f"u{i}".encode(), cls.cds(8000 + i), 1) for i in range(10)]

        q_genomes = cls.build_genomes(
            [
                (b"q_full", True, q_full_orfs),
                (b"q_frag", False, q_frag_orfs),
                (b"q_chrom", False, q_chrom_orfs),
                (b"q_unrel", False, q_unrel_orfs),
                (b"q_short", False, []),
            ]
        )
        return db_pan, q_genomes


class TestSearchEngine:
    """Core Searcher Tool classification, coverage, divergence, streaming, dump, and DB append behavior."""

    def test_mixed_contigs_plasmid_vs_mobile_chromosome(self, tmp_path: Path) -> None:
        db_pan, q_genomes = _SynthBuilder.make_cohort()
        steps: list[StepEvent] = []
        with StepEvent.listen(steps.append):
            hits = Searcher()(q_genomes, db_pan)

        assert hits.num_targets == 3
        assert {ev.step for ev in steps} >= {"ingest", "homology", "prefilter", "align", "decompose", "divergence"}
        assert hits.plasmid_query_indices.tolist() == [0, 1]
        assert hits.mobile_only_query_indices.tolist() == [2]
        assert hits.hit_query_indices.tolist() == [0, 1, 2]
        assert np.array_equal(hits.plasmid_query_mask(5), np.array([True, True, False, False, False]))

        # 1. q_full: complete plasmid with 2 synonymous SNPs
        qf_hits = hits.for_query("q_full")
        assert len(qf_hits) >= 1
        top_qf = qf_hits[0]
        assert top_qf.query_name == b"q_full"
        assert top_qf.query_coverage == pytest.approx(1.0)
        assert hits.targets[top_qf.target_index].name == b"db_A"
        assert SearchHitFlags.PLASMID_HIT in top_qf.flags
        assert top_qf.divergence.nt_diffs == 2
        assert top_qf.divergence.ani < 1.0

        # 2. q_frag: 5-gene linear fragment of db_A
        top_fr = hits.for_query("q_frag")[0]
        assert top_fr.query_coverage == pytest.approx(1.0)
        assert hits.targets[top_fr.target_index].name == b"db_A"
        assert top_fr.target_coverage < 0.50
        assert SearchHitFlags.PLASMID_HIT in top_fr.flags
        assert SearchHitFlags.ASYMMETRIC_CONTAINMENT in top_fr.flags

        # 3. q_chrom: 60-gene chromosome carrying only the 3-gene mobile cassette -> mobile-only, NOT PLASMID_HIT
        qc_hits = hits.for_query("q_chrom")
        assert len(qc_hits) >= 1
        assert all(SearchHitFlags.PLASMID_HIT not in h.flags for h in qc_hits)
        assert qc_hits[0].query_coverage == pytest.approx(3.0 / 60.0)

        # 4. q_unrel and q_short: zero hits (including name longer than stored |S width)
        for nm in (b"q_unrel", b"q_short", b"very_long_absent_query_name"):
            assert len(hits.for_query(nm)) == 0
        assert len(hits.for_query(3)) == 0 and len(hits.for_query(4)) == 0

        # .bacz save / Archive.load round-trip
        out_bacz = tmp_path / "hits.bacz"
        Archive.save_atomic(hits, out_bacz)
        reloaded = Archive.load(out_bacz)
        assert isinstance(reloaded, SearchHits)
        assert reloaded == hits

    def test_bound_streaming_and_search_files_append_dump(self, tmp_path: Path) -> None:
        db_pan, q_genomes = _SynthBuilder.make_cohort()
        db_path = tmp_path / "pan.bacz"
        q_path = tmp_path / "queries.bacz"
        db_pan.save(db_path)
        BatchStore.from_batch(q_path, q_genomes, row_group_size=2).close()

        # Out-of-core BoundTool streaming matches single-batch search with shifted query_indices
        bound = Searcher().bind_targets(db_pan)
        stream_out = tmp_path / "stream_hits.bacz"
        with BatchStore.open(q_path, Genomes) as q_store:
            with bound.to_store(q_store, stream_out, row_group_size=2) as h_store:
                streamed = h_store.to_batch()
        full = Searcher()(q_genomes, db_pan)
        assert streamed == full
        assert streamed.plasmid_query_indices.tolist() == [0, 1]
        assert streamed.mobile_only_query_indices.tolist() == [2]

        # search_files dump_queries + append_db + in_place + duplicate policies
        matched_dump = tmp_path / "matched_genomes.bacz"
        all_dump = tmp_path / "all_genomes.bacz"
        new_db_path = tmp_path / "pan_extended.bacz"
        hits_out = tmp_path / "hits1.bacz"

        m1 = PlongPipeline().search_files(
            db_path,
            q_path,
            hits_out,
            searcher=Searcher(),
            dump_queries=matched_dump,
            append_db=new_db_path,
        )
        assert m1["n_appended"] == 2
        dumped_matched = Archive.load(matched_dump)
        assert isinstance(dumped_matched, Genomes)
        assert [bytes(nm) for nm in dumped_matched.names.tolist()] == [b"q_full", b"q_frag"]

        ext_pan = Archive.load(new_db_path)
        assert isinstance(ext_pan, PanPlasmids)
        assert [bytes(nm) for nm in ext_pan.names.tolist()] == [b"db_A", b"db_B", b"db_C", b"q_full", b"q_frag"]

        m2 = PlongPipeline().search_files(
            new_db_path,
            q_path,
            tmp_path / "hits2.bacz",
            searcher=Searcher(),
            dump_queries=all_dump,
            dump_all_queries=True,
            in_place=True,
            on_duplicate="skip",
        )
        assert m2["n_appended"] == 0 and m2["n_in_db_hits"] == 2
        assert len(Archive.load(all_dump)) == 5
        assert len(Archive.load(new_db_path)) == 5

        with pytest.raises(ValueError, match="Duplicate plasmid name"):
            PlongPipeline().search_files(
                new_db_path,
                q_path,
                tmp_path / "hits_err.bacz",
                searcher=Searcher(),
                in_place=True,
                on_duplicate="error",
            )

        cmp_path = tmp_path / "comparisons.bacz"
        Comparator()(db_pan).save(cmp_path)
        with pytest.raises(TypeError, match="PanPlasmids"):
            PlongPipeline().search_files(cmp_path, q_path, tmp_path / "bad.bacz", searcher=Searcher())

    def test_cli_search_streaming_and_viz_integration(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        db_pan, q_genomes = _SynthBuilder.make_cohort()
        db_path = tmp_path / "db.bacz"
        q_path = tmp_path / "queries.bacz"
        hits_path = tmp_path / "hits.bacz"
        stream_path = tmp_path / "hits_stream.bacz"
        dump_path = tmp_path / "dumped.bacz"
        db_pan.save(db_path)
        BatchStore.from_batch(q_path, q_genomes, row_group_size=2).close()

        App.CLI.run(["search", str(db_path), str(q_path), "-o", str(stream_path), "--batch-size", "2", "--json"])
        st_payload = json.loads(capsys.readouterr().out)
        assert st_payload["ok"] is True
        assert st_payload["result"]["n_queries"] == 5
        assert st_payload["result"]["n_plasmid_matches"] == 2
        assert st_payload["result"]["n_mobile_only"] == 1

        App.CLI.run(
            [
                "search",
                str(db_path),
                str(q_path),
                "-o",
                str(hits_path),
                "--dump-queries",
                str(dump_path),
                "--in-place",
                "--json",
            ]
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        res = payload["result"]
        assert res["n_queries"] == 5 and res["n_plasmid_matches"] == 2
        assert res["n_mobile_only"] == 1 and res["n_appended"] == 2
        assert len(Archive.load(dump_path)) == 2 and len(Archive.load(db_path)) == 5

        hits_obj = Archive.load(hits_path)
        assert isinstance(hits_obj, SearchHits)
        assert hits_obj == Archive.load(stream_path)
        pts, lnks = GraphTables.from_search(hits_obj)
        assert len(pts) == len(hits_obj.hit_query_indices) + len(np.unique(hits_obj.target_indices))
        assert len(lnks) == len(hits_obj)

        viz = Visualizer()
        insp = viz.inspect(hits_path)
        assert insp.kind == "search" and insp.default_view == "hits"
        html_doc = viz.to_html(hits_path)
        assert "plasmid hit" in html_doc and "mobile hit" in html_doc

    @pytest.mark.skipif(not DATA_INCN_BACZ.is_file(), reason="incn_smart.bacz test archive missing")
    def test_empirical_incn_search(self) -> None:
        incn = Genomes.load(DATA_INCN_BACZ)
        db_pan = Compactor()(incn[:6])
        hits = Searcher()(incn[:10], db_pan)
        assert hits.num_targets == 6
        for i in range(6):
            top = hits.for_query(i)[0]
            assert SearchHitFlags.PLASMID_HIT in top.flags
            assert SearchHitFlags.QUERY_IN_DB in top.flags
            assert top.divergence.nt_diffs == 0
