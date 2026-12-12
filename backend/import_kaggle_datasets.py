"""Download Kaggle handwritten prescription datasets, extract test cases, and build 90/10 Adaption splits."""

import argparse
import csv
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import services  # noqa: E402
from validate_and_split import validate_and_split  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

DEFAULT_KAGGLE_DATASETS = [
    "mehaksingal/illegible-medical-prescription-images-dataset",
    "mamun1113/doctors-handwritten-prescription-bd-dataset",
    "priyanshuyav13/synthetic-medical-prescription-ocr-dataset",
    "nadaarfaoui/ocr-processed-handwritten-prescriptions",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _get_kaggle_token() -> str:
    tok = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        raise ValueError("KAGGLE_API_TOKEN is not set in backend/.env")
    return tok


def search_kaggle_datasets(query: str = "prescription", limit: int = 10) -> List[Dict[str, Any]]:
    tok = _get_kaggle_token()
    resp = httpx.get(
        "https://www.kaggle.com/api/v1/datasets/list",
        params={"search": query, "pageSize": limit},
        headers={"Authorization": f"Bearer {tok}"},
        timeout=20.0,
    )
    resp.raise_for_status()
    return resp.json()


def download_kaggle_dataset(dataset_ref: str, dest_dir: Path) -> Path:
    """Download and unzip a Kaggle dataset ref (<owner>/<slug>) using Bearer token auth."""
    tok = _get_kaggle_token()
    slug = dataset_ref.replace("/", "__")
    extract_dir = dest_dir / slug
    if extract_dir.exists() and any(extract_dir.rglob("*")):
        return extract_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{slug}.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset_ref}"

    with httpx.stream(
        "GET",
        url,
        headers={"Authorization": f"Bearer {tok}"},
        follow_redirects=True,
        timeout=120.0,
    ) as resp:
        resp.raise_for_status()
        with zip_path.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                fh.write(chunk)

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    zip_path.unlink(missing_ok=True)
    return extract_dir


def _collect_csv_labels(root: Path) -> Dict[str, str]:
    """Read any CSV label files in a downloaded Kaggle dataset to capture image->text metadata."""
    labels: Dict[str, str] = {}
    for csv_path in root.rglob("*.csv"):
        try:
            with csv_path.open("r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    vals = [str(v).strip() for v in row.values() if v and str(v).strip()]
                    if len(vals) >= 2:
                        labels[Path(vals[0]).name.lower()] = " | ".join(vals[1:3])
        except Exception:
            continue
    return labels


def import_kaggle_cases(
    dataset_refs: List[str],
    samples_per_dataset: int = 4,
    out_root: Optional[Path] = None,
    run_ocr: bool = True,
) -> Dict[str, Any]:
    """Download Kaggle datasets, sample diverse Rx images, run OCR+enrichment, and split 90/10."""
    dataset_dir = out_root or Path(services.get_dataset_dir())
    raw_dir = dataset_dir / "kaggle_raw"
    cases_dir = dataset_dir / "kaggle_test_cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = dataset_dir / "medchitra_real.jsonl"
    manifest_path = cases_dir / "kaggle_manifest.json"

    imported_cases: List[Dict[str, Any]] = []
    all_items = []
    errors: List[str] = []

    for ref in dataset_refs:
        try:
            extracted_root = download_kaggle_dataset(ref, raw_dir)
            csv_labels = _collect_csv_labels(extracted_root)
            all_imgs = sorted(
                p for p in extracted_root.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            # Pick evenly spaced samples across the dataset for diversity
            if len(all_imgs) > samples_per_dataset:
                step = max(1, len(all_imgs) // samples_per_dataset)
                picked = [all_imgs[i * step] for i in range(samples_per_dataset)]
            else:
                picked = all_imgs

            slug = ref.split("/")[-1][:24]
            for idx, src_img in enumerate(picked, start=1):
                case_name = f"{slug}_{idx:02d}{src_img.suffix.lower()}"
                dest_img = cases_dir / case_name
                dest_img.write_bytes(src_img.read_bytes())

                case_entry: Dict[str, Any] = {
                    "case_id": case_name,
                    "source_dataset": ref,
                    "image_path": str(dest_img),
                    "kaggle_label_hint": csv_labels.get(src_img.name.lower()),
                    "extracted_lines": [],
                    "items": [],
                    "engine": None,
                }
                if run_ocr:
                    try:
                        lines, items, engine, _ = services.extract_and_cross_verify(
                            dest_img.read_bytes()
                        )
                        case_entry["extracted_lines"] = lines
                        case_entry["items"] = [it.model_dump() for it in items]
                        case_entry["engine"] = engine
                        all_items.extend(items)
                    except Exception as ocr_exc:
                        errors.append(f"{case_name}: {ocr_exc}")
                imported_cases.append(case_entry)
        except Exception as ds_exc:
            errors.append(f"{ref}: {ds_exc}")

    manifest_path.write_text(json.dumps(imported_cases, indent=2), encoding="utf-8")

    appended_rows = 0
    split_report = None
    if all_items:
        appended_rows = services.append_verified_items_to_dataset(
            all_items, dataset_path=str(jsonl_path)
        )
    if jsonl_path.exists():
        split_report = validate_and_split(str(jsonl_path), out_dir=str(dataset_dir))

    return {
        "datasets_processed": len(dataset_refs),
        "cases_imported": len(imported_cases),
        "manifest_path": str(manifest_path),
        "training_rows_appended": appended_rows,
        "split_report": split_report,
        "errors": errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import Kaggle handwritten prescription datasets into MedChitra test cases & training splits."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_KAGGLE_DATASETS,
        help="Kaggle dataset refs (<owner>/<slug>)",
    )
    parser.add_argument("--samples", type=int, default=4, help="Images to sample per dataset (default 4)")
    parser.add_argument("--skip-ocr", action="store_true", help="Only download/sample images without running OCR")
    args = parser.parse_args(argv)

    summary = import_kaggle_cases(
        dataset_refs=args.datasets,
        samples_per_dataset=args.samples,
        run_ocr=not args.skip_ocr,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
