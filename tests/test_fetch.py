r"""Offline deterministic tests for `plong fetch` (`PlongWorkflow.fetch_plsdb` and `Fetch` CLI)."""

import io
import sys
from http.client import HTTPMessage
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
from baclib.client.ncbi import NcbiNuccoreClient
from baclib.client.plsdb import PlsdbClient
from baclib.io.auto import BioIO
from baclib.phylo.ranks import TaxonomicRank
from baclib.seq.assembly import Assemblies
from baclib.seq.gene import GeneFinder
from baclib.seq.models import Seqs
from baclib.types import Types

from plong.assemble import PlasmidAssembler
from plong.cli import App
from plong.compact import Compactor, PanPlasmids
from plong.extract import Extractor
from plong.io import Archive
from plong.pipeline import PlongPipeline
from plong.prior import PriorBuilder
from plong.workflow import PlongWorkflow


def _make_orf_dna(seed: int, target_bp: int) -> bytes:
    rng = np.random.default_rng(seed)
    codons = [
        b"GCT",
        b"GCC",
        b"GAA",
        b"GAG",
        b"ATC",
        b"CTG",
        b"AAA",
        b"AAG",
        b"GTT",
        b"GAC",
        b"AAC",
        b"CGT",
        b"GGT",
        b"TTC",
        b"TAC",
        b"CAG",
    ]
    sd = b"AAGGAGGTGATAA"
    sp = b"".join(codons[i] for i in rng.integers(0, len(codons), size=20))
    parts: list[bytes] = [sp]
    while sum(len(p) for p in parts) + 600 < target_bp:
        body = b"".join(codons[i] for i in rng.integers(0, len(codons), size=160))
        parts.extend([sd, b"ATG", body, b"TAA", sp])
    raw = b"".join(parts)
    if len(raw) < target_bp:
        pad = b"".join(codons[i] for i in rng.integers(0, len(codons), size=(target_bp - len(raw)) // 3 + 2))
        raw = (raw + pad)[:target_bp]
    return raw[:target_bp]


class _MockPlsdbClient(PlsdbClient):
    r"""Offline `PlsdbClient` returning deterministic accessions and sequences with optional retry faults."""

    def __init__(
        self,
        records: dict[str, tuple[bytes, bool, str | int]],
        *,
        fail_first_multi: bool = False,
        always_500: bool = False,
    ) -> None:
        super().__init__(polite_delay=0.0, max_concurrency=2, max_retries=1)
        self.records = records
        self.fail_first_multi = fail_first_multi
        self.always_500 = always_500
        self.filter_calls: list[dict[str, Any]] = []
        self.fetch_calls: list[list[str]] = []
        self._faulted = False

    def filter_accessions(
        self,
        *,
        circular: bool | None = None,
        taxids: Any = None,
        taxon_names: Any = None,
        taxon_rank: Any = TaxonomicRank.SPECIES,
        **kwargs: Any,
    ) -> Types.BytesArray:
        self.filter_calls.append(
            {"circular": circular, "taxids": taxids, "taxon_names": taxon_names, "taxon_rank": taxon_rank, **kwargs}
        )
        matched: list[bytes] = []
        for acc, (_, is_c, sp) in self.records.items():
            if circular is not None and is_c != circular:
                continue
            if taxids is not None and not (isinstance(sp, int) and sp == int(taxids)):
                continue
            if taxon_names is not None and str(sp) != str(taxon_names):
                continue
            matched.append(acc.encode("ascii"))
        return np.array(matched, dtype="S") if matched else Types.EMPTY_BYTES

    def fetch_seqs(self, plasmids: Any, *, poll_interval: float = 2.0, max_wait: float = 300.0) -> Seqs[Any]:
        del poll_interval, max_wait
        assert isinstance(plasmids, np.ndarray) and plasmids.dtype.kind == "S"
        acc_list = [bytes(a).decode("utf-8") for a in plasmids.tolist()]
        self.fetch_calls.append(acc_list)
        if self.always_500:
            raise HTTPError(
                "https://plsdb.example/api/fasta", 500, "Internal Server Error", HTTPMessage(), io.BytesIO(b"500")
            )
        if self.fail_first_multi and not self._faulted and len(acc_list) > 1:
            self._faulted = True
            raise URLError("simulated transient PLSDB timeout")
        if missing := [acc for acc in acc_list if acc not in self.records]:
            raise KeyError(f"PLSDB accession not found: {', '.join(missing)}")
        ids = [acc.encode("ascii") for acc in acc_list]
        seqs = [self.records[acc][0] for acc in acc_list]
        return Seqs.from_parts(ids, seqs) if ids else Seqs.empty()


class _MockNcbiClient(NcbiNuccoreClient):
    r"""Offline `NcbiNuccoreClient` returning deterministic sequences (including a legacy pipe header)."""

    def __init__(self, records: dict[str, tuple[bytes, bool, str | int]], *, pipe_acc: str = "NZ_CIRC01.1") -> None:
        super().__init__(polite_delay=0.0, max_concurrency=2, max_retries=1)
        self.records = records
        self.pipe_acc = pipe_acc
        self.fetch_calls: list[list[str]] = []

    def fetch_seqs(self, accessions: Any, *, batch_size: int = 200, **kwargs: Any) -> Seqs[Any]:
        del batch_size, kwargs
        assert isinstance(accessions, np.ndarray) and accessions.dtype.kind == "S"
        accs = [bytes(a).decode("utf-8") for a in accessions.tolist()]
        self.fetch_calls.append(accs)
        if missing := [acc for acc in accs if acc not in self.records]:
            raise KeyError(f"NCBI nuccore not found: {missing!r}")
        ids = [f"gi|1|ref|{acc}|".encode("ascii") if acc == self.pipe_acc else acc.encode("ascii") for acc in accs]
        seqs = [self.records[acc][0] for acc in accs]
        return Seqs.from_parts(ids, seqs) if ids else Seqs.empty()


class TestPlongFetch:
    @staticmethod
    def _sample_catalog() -> dict[str, tuple[bytes, bool, str | int]]:
        return {
            "NZ_SHORT01.1": (_make_orf_dna(1, 1_200), True, 573),
            "NZ_CIRC01.1": (_make_orf_dna(2, 3_600), True, 573),
            "NZ_CIRC02.1": (_make_orf_dna(3, 4_200), True, 562),
            "NZ_LIN01.1": (_make_orf_dna(4, 3_900), False, 573),
            "NZ_COINT01.1": (_make_orf_dna(7, 280_000), True, 287),
            "NZ_HUGE01.1": (_make_orf_dna(5, 380_000), True, 573),
            "NZ_SP01.1": (_make_orf_dna(6, 3_400), True, "Taxon_Alpha"),
        }

    def test_default_filters_and_topology_all_roundtrip(self, tmp_path: Path) -> None:
        client = _MockPlsdbClient(self._sample_catalog())
        out_bacz = tmp_path / "plsdb_default.bacz"
        res = PlongWorkflow.fetch_plsdb(out_bacz, client=client)
        assert res["n_matched_accessions"] == 6
        assert res["n_fetched"] == 6
        assert res["n_kept"] == 4
        assert res["n_circular"] == 4
        assert res["format"] == "bacz"

        loaded = Archive.load(out_bacz)
        assert isinstance(loaded, Seqs)
        assert len(loaded) == 4
        hdrs = [bytes(h) for h in loaded.ids.tolist()]
        assert all(b"[topology=circular]" in h for h in hdrs)
        assert all(2_000 <= int(ln) <= 350_000 for ln in loaded.lengths.tolist())
        assert any(int(ln) == 280_000 for ln in loaded.lengths.tolist())

        # topology="all" queries both circular and linear and preserves exact topology through Extractor
        out_all = tmp_path / "plsdb_all.bacz"
        res_all = PlongWorkflow.fetch_plsdb(out_all, topology="all", species=[573], client=client)
        assert res_all["n_kept"] == 2
        assert res_all["n_circular"] == 1
        genomes = PlongWorkflow(
            pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)))
        ).run_files([out_all], target="genomes")
        circ_by_name = {
            bytes(nm): bool(c) for nm, c in zip(genomes.names.tolist(), genomes.circular.tolist(), strict=True)
        }
        assert circ_by_name[b"NZ_CIRC01.1"] is True
        assert circ_by_name[b"NZ_LIN01.1"] is False

    def test_multi_species_underscore_fallback_and_fasta_output(self, tmp_path: Path) -> None:
        client = _MockPlsdbClient(self._sample_catalog(), fail_first_multi=True)
        out_fa = tmp_path / "sub" / "species.fna.gz"
        res = PlongWorkflow.fetch_plsdb(out_fa, species=["562", "Taxon Alpha"], chunk_size=10, client=client)
        assert res["format"] == "fasta"
        assert res["n_kept"] == 2
        assert any(call["taxon_names"] == "Taxon_Alpha" for call in client.filter_calls)
        seqs = BioIO.read(out_fa, Seqs)
        names = {bytes(h).split(None, 1)[0] for h in seqs.ids.tolist()}
        assert names == {b"NZ_CIRC02.1", b"NZ_SP01.1"}

    def test_exclude_incremental_update_and_empty_delta(self, tmp_path: Path) -> None:
        catalog = self._sample_catalog()
        client_v1 = _MockPlsdbClient({k: catalog[k] for k in ("NZ_CIRC01.1", "NZ_SHORT01.1")})
        v1_seqs = tmp_path / "v1_seqs.bacz"
        PlongWorkflow.fetch_plsdb(v1_seqs, species=[573], client=client_v1)

        pan_v1_path = tmp_path / "pan_v1.bacz"
        wf = PlongWorkflow(
            pipeline=PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor())
        )
        pan_v1 = wf.run_files([v1_seqs], target="pan")
        Archive.save_atomic(pan_v1, pan_v1_path)
        assert len(pan_v1) == 1

        # Exclude skips NZ_CIRC01.1 before fetch_seqs and fetches only newly available accessions
        client_v2 = _MockPlsdbClient(catalog)
        delta_path = tmp_path / "delta.bacz"
        res = PlongWorkflow.fetch_plsdb(delta_path, species=[573, 562], exclude=pan_v1_path, client=client_v2)
        assert res["n_excluded"] == 1
        assert all("NZ_CIRC01.1" not in batch for batch in client_v2.fetch_calls)
        assert res["n_kept"] == 1

        pan_v2 = wf.run_files([delta_path], target="pan", base=pan_v1_path)
        assert isinstance(pan_v2, PanPlasmids)
        assert len(pan_v2) == 2
        assert b"NZ_CIRC01.1" in pan_v2 and b"NZ_CIRC02.1" in pan_v2

        # Excluding all matched accessions emits a valid empty Seqs .bacz without any fetch_seqs call
        pan_v2_path = tmp_path / "pan_v2.bacz"
        Archive.save_atomic(pan_v2, pan_v2_path)
        client_v3 = _MockPlsdbClient({k: catalog[k] for k in ("NZ_CIRC01.1", "NZ_CIRC02.1")})
        empty_delta = tmp_path / "empty.bacz"
        res_empty = PlongWorkflow.fetch_plsdb(empty_delta, exclude=pan_v2_path, client=client_v3)
        assert res_empty["n_kept"] == 0
        assert client_v3.fetch_calls == []
        assert len(Archive.load(empty_delta)) == 0

    def test_fetch_cli_and_stdout_pipe_to_compact(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        catalog = self._sample_catalog()

        class _FakeClient(_MockPlsdbClient):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs
                super().__init__(catalog)

        monkeypatch.setattr("plong.workflow.PlsdbClient", _FakeClient)

        class _BufStream:
            def __init__(self, data: bytes = b"") -> None:
                self.buffer = io.BytesIO(data)

            def isatty(self) -> bool:
                return False

            def flush(self) -> None:
                self.buffer.flush()

        out_stream = _BufStream()
        monkeypatch.setattr(sys, "stdout", out_stream)
        App.CLI(["fetch", "-s", "573", "-s", "562", "--limit", "5"])
        streamed_seqs = out_stream.buffer.getvalue()
        assert len(streamed_seqs) > 0

        pan_out = tmp_path / "piped_pan.bacz"
        monkeypatch.setattr(sys, "stdin", _BufStream(streamed_seqs))
        App.CLI(["compact", "--meta", "-o", str(pan_out)])
        pan = Archive.load(pan_out)
        assert isinstance(pan, PanPlasmids)
        assert len(pan) == 2
        assert b"NZ_CIRC01.1" in pan and b"NZ_CIRC02.1" in pan

    def test_corroborated_db_proteins_blocks_singleton_chromosomal_contaminant(self) -> None:
        pl_dna = _make_orf_dna(101, 4_500)
        # Mutate ~6% of third-codon positions across two distinct plasmids to form ~85% AA homologs
        div_a = bytearray(_make_orf_dna(202, 2_200))
        div_b = bytearray(div_a)
        for pos in range(120, len(div_b) - 120, 45):
            div_b[pos] = ord("C") if div_b[pos] != ord("C") else ord("G")
        chr_contaminant = _make_orf_dna(303, 5_500)

        ids = [f"p_{i:02d} [topology=circular]".encode("ascii") for i in range(19)] + [b"mis_chr [topology=circular]"]
        seqs_list = [pl_dna] * 17 + [pl_dna[:1_800] + bytes(div_a), pl_dna[:1_800] + bytes(div_b), chr_contaminant]
        pan = PlongPipeline(extractor=Extractor(gene_finder=GeneFinder(meta=True)), compactor=Compactor()).to_pan()(
            Seqs.from_parts(ids, seqs_list)
        )
        assert isinstance(pan, PanPlasmids) and len(pan) == 20

        priors = PriorBuilder()(pan)
        base_d = int(pan.node_offsets[0])
        chr_s, chr_e = int(pan.node_offsets[19]) - base_d, int(pan.node_offsets[20]) - base_d
        chr_seqs = {pan.proteins[int(p)].seq.tobytes() for p in np.unique(pan.active_protein_ids[chr_s:chr_e]).tolist()}
        chr_fams = [i for i in range(len(priors)) if priors.proteins[i].seq.tobytes() in chr_seqs]
        assert len(chr_fams) >= 3 and all(int(priors.plasmid_counts[i]) == 1 for i in chr_fams)

        # Divergent homolog pair across plasmids 17 & 18 collapses into a corroborated family (plasmid_count >= 2)
        d17_s, d17_e = int(pan.node_offsets[17]) - base_d, int(pan.node_offsets[18]) - base_d
        d18_s, d18_e = int(pan.node_offsets[18]) - base_d, int(pan.node_offsets[19]) - base_d
        p17_only = set(pan.active_protein_ids[d17_s:d17_e].tolist()) - set(pan.active_protein_ids[:d17_s].tolist())
        p18_only = set(pan.active_protein_ids[d18_s:d18_e].tolist()) - set(pan.active_protein_ids[:d17_s].tolist())
        assert p17_only and p18_only
        div_fams = [
            i for i in range(len(priors)) if int(priors.member_counts[i]) >= 2 and int(priors.plasmid_counts[i]) >= 2
        ]
        assert len(div_fams) >= 1

        # Draft graph with 1-SNP chromosomal contaminant + real plasmid retains only the real plasmid
        chr_snp = bytearray(chr_contaminant)
        chr_snp[500] = ord("A") if chr_snp[500] != ord("A") else ord("T")
        raw = Assemblies.from_seqs(
            Seqs.from_parts([b"u_chr", b"u_pl"], [bytes(chr_snp), pl_dna]), circular=[False, False]
        )
        out = PlasmidAssembler(min_plasmid_bp=1_000, sample=b"iso")(raw, priors)
        assert len(out) == 1
        assert int(np.sum(out.contig_lengths)) == len(pl_dna)

    def test_plsdb_http_500_trips_circuit_breaker_to_ncbi_fallback(self, tmp_path: Path) -> None:
        catalog = self._sample_catalog()
        plsdb_client = _MockPlsdbClient(catalog, always_500=True)
        ncbi_client = _MockNcbiClient(catalog)
        out_bacz = tmp_path / "plsdb_500_fallback.bacz"
        res = PlongWorkflow.fetch_plsdb(
            out_bacz, topology="all", species=[573], chunk_size=2, client=plsdb_client, ncbi_client=ncbi_client
        )
        assert len(plsdb_client.fetch_calls) == 2
        assert len(ncbi_client.fetch_calls) == 2
        assert res["source"] == "ncbi"
        assert res["n_kept"] == 2
        assert res["n_circular"] == 1
        loaded = Archive.load(out_bacz)
        assert isinstance(loaded, Seqs)
        assert set(loaded.ids.tolist()) == {b"NZ_CIRC01.1 [topology=circular]", b"NZ_LIN01.1 [topology=linear]"}
