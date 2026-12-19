"""Idempotent on-demand fetcher caching the empirical plasmid test cohort (`tests/data/sequences.fasta`)."""

from pathlib import Path

from baclib.client.ncbi import NcbiNuccoreClient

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
    chunks: list[bytes] = []
    status: dict[str, str] = {}

    with NcbiNuccoreClient() as nuc:
        for acc in accessions:
            raw_fa = nuc.fetch_fasta_bytes(acc)
            if raw_fa:
                chunks.append(raw_fa if raw_fa.endswith(b"\n") else raw_fa + b"\n")
                status[acc] = f"downloaded ({len(raw_fa):,} bytes)"
            else:
                status[acc] = "missing"

    payload = b"".join(chunks)
    SEQUENCES_PATH.write_bytes(payload)
    status[str(SEQUENCES_PATH.name)] = f"wrote {len(chunks)}/{len(accessions)} records ({len(payload):,} bytes)"
    return status


if __name__ == "__main__":
    for k, v in fetch_benchmarks().items():
        print(f"{k}: {v}")
