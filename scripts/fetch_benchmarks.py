"""Idempotent on-demand fetcher caching the empirical plasmid test cohort (`tests/data/sequences.fasta`)."""

from pathlib import Path

import numpy as np
from baclib.client.ncbi import NcbiNuccoreClient
from baclib.io.fasta import FastaWriter

DATA_DIR = Path(__file__).resolve().parent.parent / "tests" / "data"
ACCESSIONS_PATH = DATA_DIR / "accessions.txt"
SEQUENCES_PATH = DATA_DIR / "sequences.fasta"


def fetch_benchmarks() -> dict[str, str]:
    """Ensure `tests/data/sequences.fasta` is populated from `tests/data/accessions.txt`."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SEQUENCES_PATH.is_file() and SEQUENCES_PATH.stat().st_size > 0:
        return {str(SEQUENCES_PATH.name): f"cached ({SEQUENCES_PATH.stat().st_size:,} bytes)"}

    if not ACCESSIONS_PATH.is_file():
        raise FileNotFoundError(f"Missing accession manifest: {ACCESSIONS_PATH}")

    accessions = [ln.strip() for ln in ACCESSIONS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    acc_arr = np.array([a.encode("ascii") for a in accessions], dtype="S")
    with NcbiNuccoreClient() as nuc:
        seqs = nuc.fetch_seqs(acc_arr, truncate_id=False)
    with SEQUENCES_PATH.open("wb") as fh:
        FastaWriter(fh).write(seqs)

    status = {acc: f"downloaded ({int(ln):,} bp)" for acc, ln in zip(accessions, seqs.lengths.tolist(), strict=True)}
    status[str(SEQUENCES_PATH.name)] = (
        f"wrote {len(seqs)}/{len(accessions)} records ({SEQUENCES_PATH.stat().st_size:,} bytes)"
    )
    return status


if __name__ == "__main__":
    for k, v in fetch_benchmarks().items():
        print(f"{k}: {v}")
