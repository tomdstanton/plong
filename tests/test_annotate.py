r"""Offline unit, `Tool` / `ChainPipeline`, liftover, TSV, and CLI tests for `plong.annotate`."""

import json
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.client.seqhub import ProteinAnnotations, SeqHubClient
from baclib.pipeline import ChainPipeline, Tool
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import Genomes
from baclib.seq.models import Seqs

from plong._ann import _Annotations
from plong.annotate import Annotator
from plong.assemble import PlasmidAssembler, PlasmidAssemblies
from plong.cli import App
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive
from plong.pipeline import PlongPipeline
from plong.prior import PanPriors, PanPriorsTsvWriter, PriorBuilder
from plong.search import Searcher
from plong.tsv import PanPlasmidsTsvWriter, PlasmidsTsvWriter
from plong.workflow import PlongWorkflow


class _AnnFixtures:
    r"""Deterministic coding-plasmid and offline SeqHub stub helpers."""

    _SD: bytes = b"AAGGAGGTGATAA"
    _SPACER: bytes = b"GCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCGAT" * 2
    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT TGT GAT GAA TTT GGT CAT ATT AAA CTG ATG AAT CCT CAA CGT TCT ACT GTT TGG TAT".split()
    )
    _CATALOG: tuple[tuple[str, str, float, float | None, float | None], ...] = (
        ("P14565", "DNA relaxase TraI", 0.94, 88.5, 96.0),
        ("P0A6F5", "Chaperonin GroEL", 0.91, None, None),
        ("P0A7Z4", "DNA-directed RNA polymerase subunit alpha", 0.87, 79.0, 91.5),
        ("P0A9Q1", "Alcohol dehydrogenase AdhE", 0.83, 72.5, 85.0),
        ("P0ABJ9", "Cytochrome bo(3) ubiquinol oxidase subunit 1", 0.80, 68.0, 82.0),
    )

    @classmethod
    def cds(cls, seed: int, n_codons: int = 160) -> bytes:
        rng = np.random.default_rng(seed)
        body = b"".join(cls._CODONS[int(i)] for i in rng.integers(0, len(cls._CODONS), size=n_codons - 2))
        return b"ATG" + body + b"TAA"

    @classmethod
    def mutate(cls, seq: bytes, n_mut: int = 24) -> bytes:
        codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
        idx_map = {c: i for i, c in enumerate(cls._CODONS)}
        for p in range(10, 10 + n_mut):
            codons[p] = cls._CODONS[(idx_map.get(codons[p], 0) + 4) % len(cls._CODONS)]
        return b"".join(codons)

    @classmethod
    def make_plasmid_dna(cls, orfs: Sequence[bytes]) -> bytes:
        parts = [cls._SPACER]
        for orf in orfs:
            parts.extend((cls._SD, orf, cls._SPACER))
        return b"".join(parts)

    @classmethod
    def build_cohort(cls) -> tuple[Seqs[Any], Genomes, PanPlasmids, bytes, bytes]:
        g_a = cls.cds(801)
        g_a_hom = cls.mutate(g_a, n_mut=24)
        g_b = cls.cds(802)
        g_c = cls.cds(803)
        g_d = cls.cds(804)
        dna_1 = cls.make_plasmid_dna([g_a, g_b, g_c])
        dna_2 = cls.make_plasmid_dna([g_a_hom, g_b, g_d])
        seqs = Seqs.from_parts([b"p1 [topology=circular]", b"p2 [topology=circular]"], [dna_1, dna_2])
        genomes = Extractor(gene_finder=GeneFinder(meta=True))(seqs)
        pan = Compactor()(genomes)
        return seqs, genomes, pan, dna_1, g_b

    @classmethod
    def stub_seqhub_class(cls, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        queried: list[str] = []
        seen_map: dict[str, dict[str, Any]] = {}

        async def _fake_apost_json(
            _self: SeqHubClient, endpoint: str, *, content: bytes = b"", **_kwargs: Any
        ) -> Mapping[str, Any]:
            assert endpoint == "protein-annotations"
            out: list[Mapping[str, Any]] = []
            for seq in json.loads(content)["sequences"]:
                queried.append(seq)
                if seq not in seen_map:
                    acc, desc, score, pid, qcov = cls._CATALOG[len(seen_map) % len(cls._CATALOG)]
                    seen_map[seq] = {
                        "id": acc,
                        "description": desc,
                        "score": score,
                        "percentIdentity": pid,
                        "queryCoverage": qcov,
                    }
                out.append(seen_map[seq])
            return {"annotations": out}

        monkeypatch.setattr(SeqHubClient, "apost_json", _fake_apost_json)
        return queried


class TestAnnotatorToolAndLiftover:
    def test_tool_contract_and_chain_pipeline_composition(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seqs, _, _, _, _ = _AnnFixtures.build_cohort()
        queried = _AnnFixtures.stub_seqhub_class(monkeypatch)
        monkeypatch.setenv("SEQHUB_TOKEN", "seqhub_offline_test_token")

        assert issubclass(Annotator, Tool)
        assert Annotator.input_type is PanPlasmids
        assert Annotator.output_type is PanPlasmids
        ann = Annotator(min_similarity=0.50)
        assert ann.is_streamable is False

        chain = Extractor(gene_finder=GeneFinder(meta=True)) | Compactor() | ann | PriorBuilder(min_similarity=0.50)
        assert isinstance(chain, ChainPipeline)
        assert chain.output_type is PanPriors
        reloaded = ChainPipeline.from_bytes(chain.to_bytes())
        assert reloaded.output_type is PanPriors

        priors = chain(seqs)
        assert isinstance(priors, PanPriors)
        assert len(queried) == 4
        assert _Annotations.num_annotated(priors.annotations) == len(priors)

        bad_in: Any = priors
        with pytest.raises(TypeError, match="PanPlasmids"):
            ann(bad_in)

    def test_pan_cluster_rep_dedup_broadcast_overwrite_and_invalid_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, pan, _, _ = _AnnFixtures.build_cohort()
        assert pan.num_proteins == 5
        queried = _AnnFixtures.stub_seqhub_class(monkeypatch)
        client = SeqHubClient(api_key="seqhub_offline_test_token")
        ann = Annotator(min_similarity=0.50)

        pan_ann, stats = ann.annotate_with_stats(pan, client=client)
        assert stats == {"n_proteins": 5, "n_clusters": 4, "n_queried": 4, "n_skipped": 0, "n_annotated": 5}
        assert len(queried) == 4 and len(pan_ann.annotations) == 5

        reps = pan.protein_cluster_reps(0.50)
        vals, counts = np.unique(reps, return_counts=True)
        pair_idx = np.flatnonzero(reps == int(vals[counts == 2][0])).tolist()
        assert len(pair_idx) == 2
        assert bytes(pan_ann.annotations.accessions[pair_idx[0]]) == bytes(pan_ann.annotations.accessions[pair_idx[1]])
        assert bytes(pan_ann.annotations.descriptions[pair_idx[0]]) == bytes(
            pan_ann.annotations.descriptions[pair_idx[1]]
        )
        assert bool(np.any(np.isnan(pan_ann.annotations.fidents)))

        # overwrite=False skips all already-annotated clusters with 0 API calls
        queried.clear()
        pan_skip, s_skip = ann.annotate_with_stats(pan_ann, client=client)
        assert s_skip["n_queried"] == 0 and s_skip["n_annotated"] == 5 and queried == []
        assert pan_skip.annotations.accessions.tolist() == pan_ann.annotations.accessions.tolist()

        # overwrite=True re-queries cluster representatives
        _, s_over = Annotator(min_similarity=0.50, overwrite=True).annotate_with_stats(pan_ann, client=client)
        assert s_over["n_queried"] == 4 and len(queried) == 4

        # .bacz round-trip preserves PanPlasmids.annotations
        pan_path = tmp_path / "pan_ann.bacz"
        pan_ann.save(pan_path)
        reloaded = Archive.load(pan_path)
        assert isinstance(reloaded, PanPlasmids)
        assert reloaded.annotations.accessions.tolist() == pan_ann.annotations.accessions.tolist()

        # Invalid/internal-* and >15,000 aa sequences are skipped cleanly without raising
        queried.clear()
        mixed = Seqs.from_parts(
            [b"ok", b"internal_star", b"too_long", b"trailing_star"],
            [b"MKVLAAGIVGLLLAAPAQAE", b"MKVL*AGIVG", b"M" * (SeqHubClient.MAX_SEQ_LENGTH + 1), b"MKVLAAGIVGLLLA*"],
        )
        res_anns, n_q, n_sk = ann._query_seqhub(mixed, client=client)
        assert n_q == 2 and n_sk == 2
        assert _Annotations.is_annotated(res_anns).tolist() == [True, False, False, True]

    def test_compactor_preserves_base_and_incoming_genome_features(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, pan, _, g_b = _AnnFixtures.build_cohort()
        _AnnFixtures.stub_seqhub_class(monkeypatch)
        pan_ann = Annotator(min_similarity=0.50)(pan, client=SeqHubClient(api_key="seqhub_offline_test_token"))

        g_e = _AnnFixtures.cds(805)
        dna_3 = _AnnFixtures.make_plasmid_dna([g_b, g_e])
        g_new = Extractor(gene_finder=GeneFinder(meta=True))(Seqs.from_parts([b"p3 [topology=circular]"], [dna_3]))
        inc_anns = ProteinAnnotations.from_dicts(
            [
                {"id": "", "description": "", "score": float("nan")},
                {
                    "id": "Q9X001",
                    "description": "Plasmid partition protein ParA",
                    "score": 0.96,
                    "percentIdentity": 92.0,
                    "queryCoverage": 98.0,
                },
            ],
            query_ids=g_new.active_seqs.ids,
        )
        g_new = g_new.replace(features=_Annotations.to_features(inc_anns, g_new.active_intervals))

        merged = Compactor()(g_new, pan_ann)
        assert merged.num_proteins == 6 and _Annotations.num_annotated(merged.annotations) == 6
        assert merged.annotations.accessions[:5].tolist() == pan_ann.annotations.accessions.tolist()
        assert bytes(merged.annotations.accessions[5]) == b"Q9X001"
        assert bytes(merged.annotations.descriptions[5]) == b"Plasmid partition protein ParA"

    def test_zero_network_downstream_carrythrough_and_tsv_columns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, genomes_raw, pan_raw, dna_1, _ = _AnnFixtures.build_cohort()
        _AnnFixtures.stub_seqhub_class(monkeypatch)
        pan_ann = Annotator(min_similarity=0.50)(pan_raw, client=SeqHubClient(api_key="seqhub_offline_test_token"))

        priors_ann = PriorBuilder(min_similarity=0.50)(pan_ann)
        priors_raw = PriorBuilder(min_similarity=0.50)(pan_raw)
        assert (
            _Annotations.num_annotated(priors_ann.annotations) == len(priors_ann) and len(priors_raw.annotations) == 0
        )

        buf_ann, buf_raw, buf_sel = BytesIO(), BytesIO(), BytesIO()
        PanPriorsTsvWriter(buf_ann, table="families").write(priors_ann)
        PanPriorsTsvWriter(buf_raw, table="families").write(priors_raw)
        PanPriorsTsvWriter(buf_sel, table="families", columns=("family", "accession", "description")).write(priors_raw)
        hdr_ann = buf_ann.getvalue().splitlines()[0].decode("ascii").split("\t")
        hdr_raw = buf_raw.getvalue().splitlines()[0].decode("ascii").split("\t")
        assert all(c in hdr_ann for c in Annotator.ANNOTATION_COLS)
        assert all(c not in hdr_raw for c in Annotator.ANNOTATION_COLS)
        assert buf_sel.getvalue().decode("utf-8").splitlines()[1].endswith("\tNA\tNA")

        buf_p_ann, buf_p_raw = BytesIO(), BytesIO()
        PanPlasmidsTsvWriter(buf_p_ann, table="proteins").write(pan_ann)
        PanPlasmidsTsvWriter(buf_p_raw, table="proteins").write(pan_raw)
        assert "description" in buf_p_ann.getvalue().splitlines()[0].decode("ascii").split("\t")
        assert "description" not in buf_p_raw.getvalue().splitlines()[0].decode("ascii").split("\t")

        raw_asm = Assemblies.from_seqs(Seqs.from_parts([b"u0"], [dna_1]), circular=[True])
        asm_ann = PlasmidAssembler(min_aa_identity=0.50)._attach_lifted_annotations(raw_asm, priors_ann)
        assert isinstance(asm_ann, PlasmidAssemblies) and isinstance(asm_ann, Assemblies)
        assert len(asm_ann.proteins) == 3 and _Annotations.num_annotated(asm_ann.annotations) == 3

        asm_path = tmp_path / "asm_ann.bacz"
        asm_ann.save(asm_path)
        asm_re = Archive.load(asm_path)
        assert isinstance(asm_re, PlasmidAssemblies)
        assert asm_re.annotations.accessions.tolist() == asm_ann.annotations.accessions.tolist()

        g_from_asm = Extractor(gene_finder=GeneFinder(meta=True))(asm_re)
        assert _Annotations.num_annotated(_Annotations.from_features(g_from_asm.active_features)) == 3

        buf_orf_ann, buf_orf_raw = BytesIO(), BytesIO()
        PlasmidsTsvWriter(buf_orf_ann, table="orfs").write(g_from_asm)
        PlasmidsTsvWriter(buf_orf_raw, table="orfs").write(genomes_raw)
        assert all(
            c in buf_orf_ann.getvalue().splitlines()[0].decode("ascii").split("\t") for c in Annotator.ANNOTATION_COLS
        )
        assert "accession" not in buf_orf_raw.getvalue().splitlines()[0].decode("ascii").split("\t")

    def test_cli_strict_pan_only_and_search_dump_liftover(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, genomes_raw, pan_raw, dna_1, g_b = _AnnFixtures.build_cohort()
        queried = _AnnFixtures.stub_seqhub_class(monkeypatch)
        monkeypatch.setenv("SEQHUB_TOKEN", "seqhub_offline_test_token")

        pan_p = tmp_path / "pan.bacz"
        out_p = tmp_path / "pan_ann.bacz"
        gen_p = tmp_path / "genomes.bacz"
        fa_p = tmp_path / "raw.fna"
        pan_raw.save(pan_p)
        genomes_raw.save(gen_p)
        fa_p.write_bytes(b">q1 [topology=circular]\n" + dna_1 + b"\n")

        App.CLI(["annotate", str(pan_p), "-o", str(out_p), "--min-similarity", "0.50", "--json"])
        payload = json.loads(capsys.readouterr().out.strip())
        assert payload["ok"] is True
        assert payload["result"]["n_clusters"] == 4 and payload["result"]["n_queried"] == 4
        assert payload["result"]["n_annotated"] == 5 and len(queried) == 4
        loaded = Archive.load(out_p)
        assert isinstance(loaded, PanPlasmids) and _Annotations.num_annotated(loaded.annotations) == 5

        # In-place update (-i) on PanPlasmids.bacz
        queried.clear()
        App.CLI(["annotate", str(pan_p), "-i", "--min-similarity", "0.50", "--json"])
        ip_payload = json.loads(capsys.readouterr().out.strip())
        assert ip_payload["ok"] is True and ip_payload["result"]["output"] == str(pan_p)
        ip_loaded = Archive.load(pan_p)
        assert isinstance(ip_loaded, PanPlasmids) and _Annotations.num_annotated(ip_loaded.annotations) == 5

        # Strict PanPlasmids-only CLI rejects Genomes .bacz and raw FASTA
        with pytest.raises(TypeError, match="PanPlasmids"):
            App.CLI(["annotate", str(gen_p), "-o", str(tmp_path / "bad.bacz")])
        with pytest.raises(TypeError, match="PanPlasmids"):
            App.CLI(["annotate", str(fa_p), "-o", str(tmp_path / "bad2.bacz")])
        with pytest.raises(TypeError, match="PanPlasmids"):
            App.CLI(["annotate", str(gen_p), "-i"])

        # plong search --dump-queries lifts annotations (exact + homologous) onto dumped Genomes.features
        q_dna = _AnnFixtures.make_plasmid_dna([_AnnFixtures.mutate(_AnnFixtures.cds(801), n_mut=30), g_b])
        q_fa = tmp_path / "query.fna"
        q_fa.write_bytes(b">q_hom [topology=circular]\n" + q_dna + b"\n")
        dumped_p = tmp_path / "dumped.bacz"
        wf = PlongWorkflow(pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True))))
        wf.search_files(
            pan_p,
            [q_fa],
            tmp_path / "hits.bacz",
            searcher=Searcher(
                min_prefilter_sim=0.0, min_gain=0.0, min_matched_genes=1, min_plasmid_coverage=0.1, min_plasmid_sim=0.1
            ),
            dump_queries=dumped_p,
        )
        dumped = Archive.load(dumped_p)
        assert isinstance(dumped, Genomes) and dumped.total_nodes == 2
        assert _Annotations.num_annotated(_Annotations.from_features(dumped.active_features)) == 2

        # Existing query Genomes.features are preserved without overwrite during homology liftover
        custom = ProteinAnnotations.from_dicts(
            [
                {"id": "Q0KEEP", "description": "Custom pre-annotated gene", "score": 0.99},
                {"id": "", "description": "", "score": float("nan")},
            ],
            query_ids=dumped.active_seqs.ids,
        )
        pre = dumped.replace(features=_Annotations.to_features(custom, dumped.active_intervals))
        lifted = _Annotations.lift_to_genomes(
            pre, ip_loaded.proteins, ip_loaded.annotations, build_homology=Compactor.build_homology_matrix
        )
        lifted_anns = _Annotations.from_features(lifted.active_features)
        assert bytes(lifted_anns.accessions[0]) == b"Q0KEEP" and bytes(lifted_anns.accessions[1]) != b""

        # Missing SEQHUB_TOKEN / SEQHUB_API_KEY raises clear ValueError
        monkeypatch.delenv("SEQHUB_TOKEN", raising=False)
        monkeypatch.delenv("SEQHUB_API_KEY", raising=False)
        with pytest.raises(ValueError, match="SEQHUB_TOKEN"):
            Annotator(min_similarity=0.50)(pan_raw)
