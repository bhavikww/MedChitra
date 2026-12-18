"""Bulk Indian/Global Drug Catalog Ingestion & 250k-SKU Latency Benchmark CLI.

Supports:
  - Open Indian commercial SKU CSVs (1mg/CDSCO/PharmEasy format: name, short_composition1, short_composition2, salt_composition)
  - Kaggle handwritten brand->generic CSVs (MEDICINE_NAME, GENERIC_NAME)
  - RxNorm / OpenFDA brand->salt exports (brand, salt)
  - Synthetic 50k/250k SKU FTS5 trigram scale & p95 latency verification
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import drug_catalog  # noqa: E402


def ingest_default_kaggle_brands(db_path: str | None = None) -> int:
    """Ingest curated brand->salt pairs from local Kaggle prescription CSVs (Train/Val only, not held-out Test)."""
    base = (
        Path(__file__).resolve().parent
        / "datasets"
        / "kaggle_raw"
        / "mamun1113__doctors-handwritten-prescription-bd-dataset"
        / "Doctor’s Handwritten Prescription BD dataset"
    )
    added = 0
    for split_csv in [
        base / "Training" / "training_training_labels.csv",
        base / "Training" / "training_labels.csv",
        base / "Validation" / "validation_labels.csv",
    ]:
        if split_csv.exists():
            added += drug_catalog.import_drug_csv(str(split_csv), db_path=db_path)
    return added


def benchmark_scale(num_skus: int = 50000, queries: int = 300) -> dict:
    """Generate a temporary N-SKU CSV, batch-ingest it, and benchmark p50/p95 lookup latency."""
    salts = [
        ("Paracetamol (650mg)", "paracetamol"),
        ("Amoxycillin (500mg) + Clavulanic Acid (125mg)", "amoxycillin_clavulanic_acid"),
        ("Metformin (500mg) + Glimepiride (2mg)", "metformin_glimepiride"),
        ("Atorvastatin (20mg)", "atorvastatin"),
        ("Telmisartan (40mg)", "telmisartan"),
        ("Pantoprazole (40mg) + Domperidone (30mg)", "pantoprazole_domperidone"),
        ("Azithromycin (500mg)", "azithromycin"),
        ("Levothyroxine (50mcg)", "levothyroxine"),
    ]
    prefixes = ["med", "nov", "cip", "sun", "dr", "zyd", "lup", "alk", "tor", "mac"]
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "indian_skus.csv")
        db_path = os.path.join(tmpdir, "scale_catalog.db")
        sample_brands: List[str] = []
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "salt_composition"])
            for i in range(num_skus):
                comp, _ = salts[i % len(salts)]
                brand = f"{prefixes[i % len(prefixes)]}care{i:06d}"
                if i % max(1, num_skus // 100) == 0:
                    sample_brands.append(brand)
                w.writerow([brand, comp])

        t_ing0 = time.perf_counter()
        added = drug_catalog.import_drug_csv(csv_path, db_path=db_path)
        ingest_s = time.perf_counter() - t_ing0
        db_mb = os.path.getsize(db_path) / (1024 * 1024)

        rng = random.Random(42)
        probe_list = (sample_brands * ((queries // max(1, len(sample_brands))) + 1))[:queries]
        # Mix 20% realistic OCR typos into probes so trigram fuzzy path is also benchmarked
        typo_probes: List[str] = []
        for idx, b in enumerate(probe_list):
            if idx % 5 == 0 and len(b) > 6:
                typo_probes.append(b[:-2] + b[-1])
            else:
                typo_probes.append(b)
        rng.shuffle(typo_probes)

        # Warm thread-local read connection once
        drug_catalog.lookup_drug(typo_probes[0], db_path=db_path)
        latencies_ms: List[float] = []
        hits = 0
        for q in typo_probes:
            t0 = time.perf_counter()
            res = drug_catalog.lookup_drug(q, db_path=db_path)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if res is not None:
                hits += 1

        latencies_ms.sort()
        p50 = statistics.median(latencies_ms)
        p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))]
        return {
            "target_skus": num_skus,
            "rows_added": added,
            "ingest_seconds": round(ingest_s, 2),
            "sqlite_db_size_mb": round(db_mb, 2),
            "queries": len(typo_probes),
            "hit_rate_pct": round((hits / len(typo_probes)) * 100.0, 2),
            "lookup_p50_ms": round(p50, 3),
            "lookup_p95_ms": round(p95, 3),
        }


def ingest_kaggle_india_skus(dataset_ref: str = "shudhanshusingh/az-medicine-dataset-of-india", db_path: str | None = None) -> int:
    """Download and ingest an open Indian commercial medicine CSV dataset from Kaggle via KAGGLE_API_TOKEN."""
    import import_kaggle_datasets

    dest = Path(__file__).resolve().parent / "datasets" / "india_drugs"
    extracted = import_kaggle_datasets.download_kaggle_dataset(dataset_ref, dest)
    csvs = sorted(extracted.rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not csvs:
        raise FileNotFoundError(f"No CSV file found inside downloaded Kaggle archive {extracted}")
    return drug_catalog.import_drug_csv(str(csvs[0]), db_path=db_path)


def ingest_hf_india_skus(
    repo_id: str = "1-800-LLMs/indian-medicines",
    filename: str = "indian-medicines_train.csv",
    db_path: str | None = None,
) -> dict:
    """Download and ingest a public Indian medicine composition CSV from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    dest_dir = Path(__file__).resolve().parent / "datasets" / "india_drugs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_csv = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(dest_dir),
    )
    t0 = time.perf_counter()
    added = drug_catalog.import_drug_csv(local_csv, db_path=db_path)
    return {
        "repo_id": repo_id,
        "csv_path": local_csv,
        "added": added,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "catalog_stats": drug_catalog.catalog_stats(db_path=db_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest Indian/RxNorm CSV catalogs or benchmark 250k FTS5 scale.")
    parser.add_argument("--csv", help="Path to CSV with brand/MEDICINE_NAME + salt/composition columns.")
    parser.add_argument("--kaggle-brands", action="store_true", help="Ingest non-test Kaggle brand->salt CSVs.")
    parser.add_argument("--kaggle-india-csv", nargs="?", const="shudhanshusingh/az-medicine-dataset-of-india", help="Download and ingest 250k Indian medicine CSV dataset from Kaggle.")
    parser.add_argument("--hf-india-csv", nargs="?", const="1-800-LLMs/indian-medicines", help="Download and ingest public Indian medicine CSV from HuggingFace.")
    parser.add_argument("--benchmark-scale", type=int, default=0, help="Run N-SKU ingestion & <3ms lookup benchmark.")
    args = parser.parse_args()

    if args.csv:
        added = drug_catalog.import_drug_csv(args.csv)
        print(f"Ingested {added} entries from {args.csv}")
    if args.kaggle_brands:
        added = ingest_default_kaggle_brands()
        print(f"Ingested {added} brand aliases from Kaggle Train/Val labels")
    if args.kaggle_india_csv:
        added = ingest_kaggle_india_skus(args.kaggle_india_csv)
        print(f"Ingested {added} Indian SKU brand entries from Kaggle {args.kaggle_india_csv}")
    if args.hf_india_csv:
        import json
        print(json.dumps(ingest_hf_india_skus(repo_id=args.hf_india_csv), indent=2))
    if args.benchmark_scale > 0:
        import json
        print(json.dumps(benchmark_scale(args.benchmark_scale), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
