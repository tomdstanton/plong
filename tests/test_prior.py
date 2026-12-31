r"""Tests for precomputed pan-gene neighborhood priors (`PanPriors`, `PriorBuilder`, `plong prior`, `plong tsv`)."""

from io import BytesIO
from pathlib import Path

import numpy as np
from baclib.io.bacz import BaczWriter
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs

from plong.cli import App
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive, StepEvent
from plong.pipeline import PlongPipeline
from plong.prior import PanPrior, PanPriors, PanPriorsTsvWriter, PriorBuilder, PriorEdge
from plong.tsv import PlongTsv
from plong.workflow import PlongWorkflow


class _PriorSynth:
    r"""Deterministic synthetic cohort with conserved operons and a promiscuous mobile hub."""

    _CODONS: tuple[bytes, ...] = tuple(
        b"GCT GCC GAA GAG ATC CTG AAA AAG GTT GAC AAC CGT GGT TTC TAC CAG CCA ACT TGG ATG".split()
    )

    @classmethod
    def _sp(cls, rng: np.random.Generator, n: int = 120) -> bytes:
        return b"".join(cls._CODONS[i] for i in rng.integers(0, len(cls._CODONS), size=n // 3 + 2))[:n]

    @classmethod
    def _orf(cls, rng: np.random.Generator, n_codons: int = 230) -> bytes:
        body = b"".join(cls._CODONS[i] for i in rng.integers(0, len(cls._CODONS), size=n_codons))
        return b"AAGGAGGTGATAAATG" + body + b"TAA"

    @classmethod
    def build_pan(cls, seed: int = 31) -> tuple[PanPlasmids, bytes]:
        rng = np.random.default_rng(seed)
        hub = cls._orf(rng, 250)
        bb = [cls._orf(rng, 230) for _ in range(5)]
        core = b"".join(cls._sp(rng) + g for g in bb) + cls._sp(rng)
        # 3 plasmids sharing conserved backbone (bb0..bb4) + 3 distinct plasmids flanking `hub` with unrelated genes
        p1 = core + hub + cls._sp(rng)
        p2 = core + cls._sp(rng)
        p3 = core + cls._sp(rng)
        flank_seqs: list[bytes] = []
        for _ in range(4):
            left = cls._orf(rng, 220)
            right = cls._orf(rng, 220)
            flank_seqs.append(cls._sp(rng) + left + cls._sp(rng) + hub + cls._sp(rng) + right + cls._sp(rng))
        ids = [
            b"pl_a1 [topology=circular]",
            b"pl_a2 [topology=circular]",
            b"pl_a3 [topology=circular]",
            b"pl_h1 [topology=circular]",
            b"pl_h2 [topology=circular]",
            b"pl_h3 [topology=circular]",
            b"pl_h4 [topology=circular]",
        ]
        seqs = Seqs.from_parts(ids, [p1, p2, p3, *flank_seqs])
        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            seqs
        )
        assert isinstance(pan, PanPlasmids)
        hub_prot = GeneFinder(meta=True)(Seqs.from_parts([b"h"], [cls._sp(rng) + hub + cls._sp(rng)])).translate()
        assert len(hub_prot) >= 1
        return pan, hub_prot[int(np.argmax(hub_prot.lengths))].seq.tobytes()


class TestPanPriors:
    def test_empty_roundtrip_preserves_2d_schema(self, tmp_path: Path) -> None:
        empty = PanPriors.empty()
        assert len(empty) == 0
        assert empty.comm_top_ids.shape == (0, 4) and empty.comm_top_weights.shape == (0, 4)
        assert empty.num_source_plasmids == 0 and empty.num_transitions == 0 and empty.num_alleles == 0
        assert empty.max_source_plasmid_bp == 0

        raw = empty.to_bytes()
        restored = PanPriors.from_bytes(raw)
        assert restored == empty and restored.comm_top_ids.shape == (0, 4)

        bacz_p = tmp_path / "empty_prior.bacz"
        Archive.save_atomic(empty, bacz_p)
        loaded = Archive.load(bacz_p)
        assert isinstance(loaded, PanPriors) and loaded == empty

        tsv_f = PanPriorsTsvWriter.to_bytes(empty, table="families").decode().splitlines()
        tsv_t = PanPriorsTsvWriter.to_bytes(empty, table="transitions").decode().splitlines()
        assert len(tsv_f) == 1 and tsv_f[0].startswith("family\t")
        assert len(tsv_t) == 1 and tsv_t[0].startswith("src_family\t")

    def test_entropy_downweighting_multihop_inversions_and_bacz_stream(self, tmp_path: Path) -> None:
        pan, hub_aa = _PriorSynth.build_pan()
        steps: list[str] = []
        with StepEvent.listen(lambda ev: steps.append(ev.step)):
            priors = PriorBuilder(max_hops=4)(pan)
        assert steps == ["collapse", "communities", "transitions"]
        assert priors.num_source_plasmids == len(pan)
        assert priors.num_families >= 6
        assert priors.num_transitions > 0 and priors.num_communities >= 2
        assert priors.max_hops == 4
        assert priors.max_source_plasmid_bp == int(np.max(pan.lengths_bp))
        assert priors.num_alleles == pan.num_alleles and priors.num_alleles > 0

        # Zero-copy PanPrior view, BitPacked PriorEdge word, & KeyedBase lookup
        first = priors[0]
        assert isinstance(first, PanPrior)
        assert priors[first.name].name == first.name
        assert len(first) == int(priors.lengths[0]) and len(first.edges) == len(first)
        if len(first.edges) > 0:
            pe0 = PriorEdge(int(first.edges[0]))
            assert 0 <= pe0.TARGET_FAMILY < len(priors) and pe0.SRC_3P in (0, 1) and pe0.TGT_3P in (0, 1)
        assert first.comm_top_ids.shape == (4,) and first.comm_top_weights.shape == (4,)

        # Identify the promiscuous mobile hub family vs conserved single-copy backbone families
        hub_idx = next(i for i in range(len(priors)) if priors.proteins[i].seq.tobytes() == hub_aa)
        bb_indices = [i for i in range(len(priors)) if int(priors.plasmid_counts[i]) == 3 and i != hub_idx]
        assert len(bb_indices) >= 3
        hub_ent = float(priors.entropy_5p[hub_idx] + priors.entropy_3p[hub_idx])
        bb_ent = float(np.mean([priors.entropy_5p[i] + priors.entropy_3p[i] for i in bb_indices]))
        hub_spec = float(priors.specificity_5p[hub_idx] + priors.specificity_3p[hub_idx])
        bb_spec = float(np.mean([priors.specificity_5p[i] + priors.specificity_3p[i] for i in bb_indices]))
        assert hub_ent > bb_ent, f"Expected mobile hub entropy ({hub_ent}) > backbone ({bb_ent})"
        assert hub_spec < bb_spec, f"Expected mobile hub specificity ({hub_spec}) < backbone ({bb_spec})"

        # Novel inversion credit: purely collinear pairs still get attenuated positive inverted_scores
        assert bool(np.any(priors.collinear_scores > 0.0))
        pos = priors.collinear_scores > 0.0
        assert bool(np.all(priors.inverted_scores[pos] > 0.0))
        assert bool(np.all(priors.inverted_scores[pos] <= priors.collinear_scores[pos] + 1e-6))

        # Streamable .bacz v2 round-trip via BaczWriter with small row groups
        buf = BytesIO()
        with BaczWriter(buf, PanPriors, row_group_size=3) as w:
            w.write(priors)
        loaded = Archive.load(buf.getvalue())
        assert isinstance(loaded, PanPriors) and loaded == priors
        assert loaded.num_alleles == priors.num_alleles

        # Slicing PanPlasmids subsets embedded CodonDeltas alleles & keyframes without leaking excluded plasmids
        pan_sub = pan[np.array([0, 1, 2], dtype=np.int32)]
        sub_priors = PriorBuilder(max_hops=4)(pan_sub)
        assert isinstance(sub_priors, PanPriors)
        assert 0 < sub_priors.num_alleles < pan.num_alleles
        assert len(sub_priors.alleles.keyframes) <= len(pan.alleles.keyframes)
        sub_al_set = {bytes(s.seq) for s in sub_priors.alleles.to_seqs()}
        exp_al_set = {bytes(s.seq) for s in pan_sub.decode_active_seqs()}
        assert sub_al_set == exp_al_set

    def test_cli_prior_pipeline_and_tsv_tables(self, tmp_path: Path) -> None:
        pan, _ = _PriorSynth.build_pan(seed=41)
        pan_path = tmp_path / "pan.bacz"
        prior_path = tmp_path / "prior.bacz"
        Archive.save_atomic(pan, pan_path)

        res = App.CLI(["prior", str(pan_path), "--max-hops", "5", "-o", str(prior_path)])
        assert res["n_source_plasmids"] == len(pan)
        assert res["n_families"] >= 6 and res["n_transitions"] > 0 and res["max_hops"] == 5

        loaded = Archive.load(prior_path)
        assert isinstance(loaded, PanPriors)

        # PlongWorkflow.run_files target="priors" accepts both PanPlasmids and PanPriors
        wf = PlongWorkflow()
        via_pipe = wf.run_files(pan_path, target="priors")
        assert isinstance(via_pipe, PanPriors) and len(via_pipe) == len(loaded)
        assert wf.run_files(prior_path, target="priors") == loaded

        # TSV export supports both `families` (default) and `transitions`
        fam_tsv = tmp_path / "families.tsv"
        tr_tsv = tmp_path / "transitions.tsv"
        f_meta = PlongTsv.export(prior_path, fam_tsv)
        t_meta = PlongTsv.export(prior_path, tr_tsv, table="transitions")
        assert f_meta["table"] == "families" and t_meta["table"] == "transitions"

        fam_lines = fam_tsv.read_text(encoding="utf-8").splitlines()
        tr_lines = tr_tsv.read_text(encoding="utf-8").splitlines()
        assert fam_lines[0].startswith("family\tprotein_len\tplasmid_count\t")
        assert len(fam_lines) == 1 + len(loaded)
        assert (
            tr_lines[0]
            == "src_family\tsrc_end\ttarget_family\ttarget_end\tcollinear_score\tinverted_score\tmean_gap_bp\tstd_gap_bp"
        )
        assert len(tr_lines) == 1 + loaded.num_transitions
        first_tr = tr_lines[1].split("\t")
        assert first_tr[1] in ("5'", "3'") and first_tr[3] in ("5'", "3'")
