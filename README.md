# MedChitra

Pharmacist-verified, zero-text visual and multilingual voice medication guide (`en`, `hi`, `ta`) built for phones, tablets, laptops, smartwatches, smart alarm clocks, and voice assistants.

## Two-Front Architecture & URLs

| Surface | URL | Purpose |
| :--- | :--- | :--- |
| **Patient / Customer App** | `http://127.0.0.1:8000/` | Upload prescription, track live pharmacist verification progress, and view verified schedule. |
| **Zero-Text Patient Card** | `http://127.0.0.1:8000/?mode=patient` | Strictly zero-word 4-slot visual board (`morning`, `afternoon`, `evening`, `night`) with blurred scenic backgrounds & voice cues. |
| **Smart Alarm Clock** | `http://127.0.0.1:8000/?mode=clock` | Bedside clock display with chimes, snooze, and auto voice alerts. |
| **Smartwatch Mode** | `http://127.0.0.1:8000/?mode=watch` | Compact wrist-sized single-slot reminder view. |
| **Pharmacist & Dev Portal** | `http://127.0.0.1:8000/pharmacist.html` | Restricted queue behind `POST /api/pharmacist/login` (default access key: `medchitra-pharm-2026`) for reviewing OCR/cross-verification results, approving plans, and running dataset QC. |

---

## 1. Environment Setup

Copy `backend/.env.example` to `backend/.env` and set your keys:

```bash
cd /Users/bhavik/Downloads/medchitra_workspace/backend
cp .env.example .env
```

Environment variables supported in `backend/.env`:
* `GEMINI_API_KEY` — Gemini Vision OCR, Google Search pill appearance lookup, and fallback parsing.
* `GEMINI_VISION_MODEL` *(optional)* — Gemini model ID (defaults to `gemini-3.5-flash-lite`).
* `ADAPTION_API_KEY`, `ADAPTION_BASE_URL`, `ADAPTION_MODEL_ID` *(optional)* — Fine-tuned Adaption parser; when set, runs dual-model cross-verification against Gemini Vision.
* `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` *(optional)* — Multilingual voice synthesis (falls back to browser `speechSynthesis` if unset).
* `PHARMACIST_ACCESS_KEY` *(optional)* — Access key for `/pharmacist.html` (defaults to `medchitra-pharm-2026`).

---

## 2. Terminal Setup & Run Commands

### First-Time Install
```bash
cd /Users/bhavik/Downloads/medchitra_workspace/backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Start the Server
From `backend/` (with `venv` activated):
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Or from the workspace root using the shared launcher (safe if a server may already be running on port `8000`):
```bash
cd /Users/bhavik/Downloads/medchitra_workspace
backend/venv/bin/python backend/ensure_server.py
```

### Access from Phone, Tablet, Watch, or Smart Clock on the Same Wi-Fi
Find your Mac's local IP and open `http://<YOUR_MAC_IP>:8000/?mode=patient` (or `clock` / `watch`):
```bash
ipconfig getifaddr en0
```

---

## 3. Run Directly Inside the IDE

Open **Run and Debug** (`Cmd + Shift + D`) and choose one of the configured targets in `.vscode/launch.json`:
* **`MedChitra: Launch Both (Patient + Pharmacist)`** — starts one shared FastAPI server and opens both Chrome windows side-by-side.
* **`MedChitra: Launch Patient App in Chrome`** — opens `http://127.0.0.1:8000`.
* **`MedChitra: Launch Pharmacist Portal in Chrome`** — opens `http://127.0.0.1:8000/pharmacist.html`.

Or open **Terminal → Run Task** for `.vscode/tasks.json` tasks:
* `MedChitra: Start Server`
* `MedChitra: Run Tests`
* `MedChitra: Validate & Split Dataset`
* `MedChitra: Run Multi-Style OCR Benchmark`
* `MedChitra: Install Dependencies`

---

## 4. OCR, Cross-Verification & Zero-Word Pipeline

1. **Image Normalization (`_prepare_image_part`):** Auto-orients phone uploads (`exif_transpose`) and flattens palette (`P`) / transparent (`RGBA`) images onto a white `RGB` JPEG before calling Gemini Vision.
2. **Structured Vision OCR (`extract_structured_batch_with_gemini`):** Extracts `raw_ocr_line` and 10-field normalized dosing objects using `GEMINI_VISION_MODEL` with retries.
3. **Dual-Model Cross-Verification (`cross_verify_items`):** When `ADAPTION_*` is configured, compares Adaption vs. Gemini Vision outputs field-by-field and flags any disagreement for pharmacist review (`needs_pharmacist_review = True`).
4. **Web Pill Appearance Lookup (`enrich_pill_appearance_via_web`):** Uses Gemini + Google Search grounding to fill missing `pill_color` / `pill_shape` gaps from public drug appearance data.
5. **Pharmacist Approval → Zero-Word Format (`build_zero_word_payload`):** Publishes `zero_word_v1` tokens (`GET /api/device/zero-word/{plan_id}`) and logs verified OCR rows to `backend/datasets/medchitra_real.jsonl`.

---

## 5. Run Tests

Runs all 12 unit & API tests (SQLite persistence, two-front auth isolation, deterministic review rules, dataset QC/split, cross-verification, zero-word format, `P`/`RGBA` image conversion, multi-style shorthand, and Gemini schema validation):

```bash
cd /Users/bhavik/Downloads/medchitra_workspace
backend/venv/bin/python backend/test_medchitra.py
```

---

## 6. Handwritten OCR Benchmark & Active Learning (`train_and_eval_ocr.py`)

Benchmarks multi-style prescriptions (Indian `1-0-1`, spaced `1 --- 1`, US/Latin `PO q12h`/`qhs`, syrups/inhalers, fractional `1/2` doses) and exports verified training rows + 90/10 Adaption splits (`backend/datasets/rx_fewshot_seed.jsonl` + `medchitra_real.jsonl` also feed live few-shot active learning into `build_vision_prompt`):

```bash
cd /Users/bhavik/Downloads/medchitra_workspace
backend/venv/bin/python backend/train_and_eval_ocr.py --export-training
```

Batch-process a folder of real handwritten prescription photos into `medchitra_real_train.jsonl` / `medchitra_real_val.jsonl`:
```bash
backend/venv/bin/python backend/train_and_eval_ocr.py --folder path/to/prescriptions
```

Offline local macOS Vision + rule benchmark only:
```bash
backend/venv/bin/python backend/train_and_eval_ocr.py --local-only
```

---

## 7. Adaption Dataset QC & 90/10 Split (`validate_and_split.py`)

Validates all 10 schema fields in `medchitra_real.jsonl`, isolates broken rows to `medchitra_invalid.jsonl` (only if any fail), prints `needs_pharmacist_review` and `dosage_form` balance stats, and writes stratified `medchitra_real_train.jsonl` (90%) and `medchitra_real_val.jsonl` (10%):

```bash
cd /Users/bhavik/Downloads/medchitra_workspace
backend/venv/bin/python backend/validate_and_split.py backend/datasets/medchitra_real.jsonl
```

Optional flags:
```bash
backend/venv/bin/python backend/validate_and_split.py path/to/medchitra_real.jsonl --out-dir path/to/output --val-ratio 0.1 --seed 42
```

---

## 8. Kaggle Handwritten Rx Import (`import_kaggle_datasets.py`) & Google Colab Multi-Front Training

Configure `KAGGLE_API_TOKEN` in `backend/.env`, then pull real handwritten prescription datasets from Kaggle, extract evenly spaced test cases into `backend/datasets/kaggle_test_cases/`, run OCR + pill enrichment, and build stratified 90/10 Adaption splits (`medchitra_real_train.jsonl`, `medchitra_real_val.jsonl`):

```bash
cd /Users/bhavik/Downloads/medchitra_workspace
backend/venv/bin/python backend/import_kaggle_datasets.py --samples 3
```

To fine-tune the Adaption/OpenAI-compatible model on a free Colab T4 GPU across all 3 data fronts (Front 1: Kaggle real handwritten Rx, Front 2: multi-convention shorthand `rx_fewshot_seed.jsonl`, Front 3: synthetic OCR noise + deterministic safety review flags):

1. Open [colab/medchitra_colab_trainer.ipynb](colab/medchitra_colab_trainer.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Add `KAGGLE_API_TOKEN` / `GEMINI_API_KEY` to Colab Secrets or upload `backend/datasets/medchitra_real_train.jsonl`, `medchitra_real_val.jsonl`, and `rx_fewshot_seed.jsonl` in Cell 2.
3. Run Cells 1–8 to train `Qwen2.5-3B-Instruct` via Unsloth QLoRA, evaluate exact 10-field accuracy on `medchitra_real_val.jsonl`, and save weights to Google Drive.
4. *(Optional)* Run Cell 9 to start an OpenAI-compatible vLLM endpoint and copy the printed `ADAPTION_API_KEY`, `ADAPTION_BASE_URL`, and `ADAPTION_MODEL_ID` into `backend/.env`.

---

## 9. Health Check & Troubleshooting

Check server status and API key readiness:
```bash
curl http://127.0.0.1:8000/health
```

If an upload falls back to `manual_pharmacist_entry`, open `http://127.0.0.1:8000/pharmacist.html` to inspect the exact OCR error message in the review workbench (customers never see raw backend errors).

If port `8000` is stuck or occupied by an older process:
```bash
lsof -ti :8000 | xargs kill
```
