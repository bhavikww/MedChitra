# MedChitra

Pharmacist-verified, zero-text visual and multilingual voice medication guide (**English `en` & Hindi `hi`** native offline MMS-TTS + cloud `edge-tts` fallback) built for phones, tablets, laptops, smartwatches, smart alarm clocks, and voice assistants.

## Two-Front Architecture & URLs

| Surface | URL | Purpose |
| :--- | :--- | :--- |
| **Patient / Customer App** | `http://127.0.0.1:8000/` | Multi-frame prescription upload (up to 4 photos), live SSE pharmacist verification progress, and verified schedule. |
| **Zero-Text Patient Card** | `http://127.0.0.1:8000/?mode=patient` | Strictly zero-word 4-slot visual board (`morning`, `afternoon`, `evening`, `night`) with blurred scenic backgrounds & voice cues. |
| **Smart Alarm Clock** | `http://127.0.0.1:8000/?mode=clock` | Bedside clock display with chimes, snooze, and auto voice alerts. |
| **Smartwatch Mode** | `http://127.0.0.1:8000/?mode=watch` | Compact wrist-sized single-slot reminder view. |
| **Pharmacist & Dev Portal** | `http://127.0.0.1:8000/pharmacist.html` | Restricted verification workbench authenticated against DB-backed PBKDF2 pharmacist accounts (`POST /api/pharmacist/login`), with council/NPI license verification, immutable hash-chained audit logs, PHI encryption checks, and dataset QC. |

---

## 1. Environment Setup

Copy `backend/.env.example` to `backend/.env` and set your keys:

```bash
cd /Users/bhavik/Desktop/medchitra_workspace/backend
cp .env.example .env
```

Environment variables supported in `backend/.env`:
* `GEMINI_API_KEY` — Gemini Vision OCR, Google Search pill appearance lookup, and fallback parsing.
* `GEMINI_VISION_MODEL` *(optional)* — Gemini model ID (defaults to `gemini-2.5-flash-lite`).
* `ADAPTION_API_KEY`, `ADAPTION_BASE_URL`, `ADAPTION_MODEL_ID`, `ADAPTION_TIMEOUT_SECONDS` *(optional)* — Fine-tuned Adaption parser (defaults to 12s timeout); when set, runs dual-model cross-verification against Gemini Vision.
* `ADAPTION_BACKUP_API_KEY`, `ADAPTION_BACKUP_BASE_URL`, `ADAPTION_BACKUP_MODEL_ID` *(optional)* — Secondary/local OpenAI-compatible Adaption backup (e.g., Ollama / `llama-server` running `medchitra-rx-v1` or `qwen2.5:3b`).
* `VLM_OCR_API_KEY`, `VLM_OCR_BASE_URL`, `VLM_OCR_MODEL_ID` *(optional)* — OpenAI-compatible Vision-Language Model fallback (e.g., `qwen2.5vl:7b`) when Gemini Vision is unavailable.
* `OPENAI_API_KEY` *(optional)* — Powers end-of-pipeline clinical/chemistry/patient-health verification (`OPENAI_CLINICAL_MODEL`, default `gpt-4.1-mini`), dormant Vision tie-breaker/last-resort OCR (`OPENAI_VISION_MODEL`, default `gpt-4.1`; `OPENAI_VISION_TIEBREAKER=true`), and on-demand voice transcription (`OPENAI_TRANSCRIBE_MODEL`, default `gpt-4o-mini-transcribe`).
* `HF_TOKEN` *(optional)* — Hugging Face access token (used for downloading/serving Hugging Face TTS models and Colab training).
* `CUSTOM_TTS_BASE_URL`, `CUSTOM_TTS_API_KEY` *(optional)* — Remote Colab/GPU expressive `ai4bharat/indic-parler-tts` server endpoint (default key: `medchitra-tts-key`).
* `HF_LOCAL_TTS_ENABLED`, `TTS_MODULATION_PRESET` *(optional)* — Local offline Hugging Face `MMS-TTS` (`en`/`hi`) with analog DSP modulation (`HF_LOCAL_TTS_ENABLED=true`, presets: `warm_caregiver`, `crisp_clinical`, `gentle_slow`).
* `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` *(optional)* — Multilingual voice synthesis (automatically falls back to Custom TTS → Local HF `MMS-TTS` → `edge-tts` if unset).
* `MEDCHITRA_PHARM_ADMIN_USER`, `MEDCHITRA_PHARM_ADMIN_PASSWORD`, `MEDCHITRA_PHARM_ADMIN_LICENSE` *(optional)* — Seeds initial verified admin pharmacist (`pharmacist_accounts`, salted PBKDF2-HMAC-SHA256) when DB is empty.
* `MEDCHITRA_ENCRYPTION_KEY`, `MEDCHITRA_SIGNING_SECRET`, `MEDCHITRA_CORS_ORIGINS`, `MEDCHITRA_PHI_BUCKET_DIR` *(optional)* — Custom Fernet/AES-256-GCM master key, HMAC signing secret, allowed CORS origins, and external envelope-encrypted object directory (`phi_obj://` auto-generated into git-ignored `backend/.env.prod` via `setup_prod_keys.py`).
* `VAPID_PUBLIC_KEY`, `VAPID_PRIVATE_KEY`, `VAPID_SUBJECT`, `MEDCHITRA_REMINDER_WORKER` *(optional)* — Web Push notifications (`pywebpush`) and background adherence scheduler (`whatsapp` voice notes via Meta Cloud API, regional `ivr` DTMF via Twilio + `MEDCHITRA_WEBHOOK_SECRET`).
* `MEDCHITRA_STRICT_KYC`, `ABDM_HPR_BASE_URL`, `ABDM_HPR_API_TOKEN` *(optional)* — Live ABDM Healthcare Professionals Registry (HPR) / State Council KYC verification gate (`pending_kyc -> verified`).
* `DATABASE_URL`, `REDIS_URL`, `PHI_S3_BUCKET`, `PHI_S3_ENDPOINT_URL` *(optional)* — Production multi-worker runtime PostgreSQL (`psycopg` adapter + `postgres_schema.py`), Redis Pub/Sub SSE & scheduler locking, and S3/R2 KMS-encrypted PHI bucket storage.
* `KAGGLE_API_TOKEN` *(optional)* — Kaggle API token for `import_kaggle_datasets.py`, `ingest_india_drugs.py`, and Colab training notebooks.

*(Secrets and runtime artifacts — `backend/.env`, `backend/.env.prod`, `backend/phi_bucket/`, `backend/*.db`, `backend/datasets/*.jsonl`, `backend/datasets/india_drugs/`, `backend/models/`, and `backend/audio_cache/` — are excluded from git via `.gitignore`.)*

---

## 2. Terminal Setup & Run Commands

### First-Time Install *(Python 3.11 or 3.12 recommended; Python 3.9 also runs cleanly)*
```bash
cd /Users/bhavik/Desktop/medchitra_workspace/backend
python3.12 -m venv venv || python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-prod.txt  # Optional: redis, psycopg, sqlalchemy, alembic, pywebpush, boto3
```

### Start the Server
From `backend/` (with `venv` activated):
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Or from the workspace root using the shared launcher (safe if a server may already be running on port `8000`):
```bash
cd /Users/bhavik/Desktop/medchitra_workspace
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

`.vscode/settings.json` binds `${workspaceFolder}/backend/venv/bin/python` automatically and disables stale terminal `.env` caching (`"python.terminal.useEnvFile": false`), since backend entrypoints load `backend/.env` and `backend/.env.prod` dynamically via `python-dotenv`.

Or open **Terminal → Run Task** for `.vscode/tasks.json` tasks:
* `MedChitra: Start Server`
* `MedChitra: Run Tests`
* `MedChitra: Validate & Split Dataset`
* `MedChitra: Import Kaggle Datasets`
* `MedChitra: Run Multi-Style OCR Benchmark`
* `MedChitra: Run Evaluation Suite`
* `MedChitra: Install Dependencies`

---

## 4. Modular Architecture, Safety Guards & Verification Pipeline

The backend is organized into focused modules behind `backend/services.py`:
* **`backend/ocr_pipeline.py`:** Laplacian blur/contrast/resolution pre-flight gate (`assess_image_readability`, `POST /api/requests/check-quality`), RapidOCR/layout PII redaction cropper (`redact_prescription_pii`), image normalization (`_prepare_image_part`), multi-frame CV OCR, glued shorthand repair (`OnceWeekly`, `ACx`, `HSx`, `1/2-0-1/2` fractional tuples), and multi-style rule parser (`1/2` tabs, `mL`, `weekly_days`, `prn_sos`, `taper`).
* **`backend/drug_catalog.py` & `backend/ingest_india_drugs.py`:** Offline SQLite FTS5 + `brands_trigram` Indian + global drug knowledge graph (`drug_catalog.db`, **`0.06 ms` p50 / `<0.2 ms` p95** lookup via `GET /api/drugs/search`), populated with **4,597** canonical salts/FDCs, **186,815** brand aliases, **472,340** indexed Indian commercial SKU rows, **86** high-alert entries, **16** DDI rules, and batched CSV/Kaggle/HuggingFace ingestion (`import_drug_csv`).
* **`backend/clinical_audit.py`:** Offline FTS5 safety & interaction checks (`run_clinical_safety_checks`, including FDC hidden active-ingredient duplicates like `Dolo 650` + `Combiflam`, high-dose 60,000 IU Vitamin D3 & daily Methotrexate weekly-schedule traps, and unvetted bulk SKU fail-safes), OpenAI `gpt-4.1-mini` clinical/chemistry/patient-health audit (`build_full_clinical_audit`), and `gpt-4o-mini-transcribe` dictation/voice-intent (`POST /api/pharmacist/dictate-note`, `/api/assistant/voice-intent`).
* **`backend/schedule_engine.py` & `backend/reminder_worker.py`:** Patient-timezone-aware scheduling (`compute_schedule_state`), `start_date`/`end_date` course auto-expiry, zero-word token compiler (`build_zero_word_payload` with half-pill, mL cup, weekly/SOS cues, and **pharmacist-captured blister strip thumbnails**), printable SVG **Color-Dot Strip Stickers** (`GET /api/patient-plan/{plan_id}/stickers.svg`), RFC 5545 calendar export (`calendar.ics`), Service Worker Web Push (`frontend/sw.js` + `pywebpush`), and idempotent `reminder_dispatches` delivery worker (`POST /api/patient-plan/{plan_id}/reminders/dispatch`, `/reminders/history`, WhatsApp voice notes, and signature-verified regional IVR DTMF callback `POST /api/webhooks/ivr/dtmf`).
* **`backend/tts_router.py`:** Offline-first multilingual TTS router (`backend/audio_cache/` → `CUSTOM_TTS_BASE_URL` → pre-warmed local HF `MMS-TTS` `en`/`hi` with `local_files_only=True` → ElevenLabs → `edge-tts`).
* **`backend/security.py`, `backend/hpr_registry.py`, `backend/infra_adapters.py`, `backend/postgres_schema.py` & `backend/db.py`:** Dual SQLite/PostgreSQL runtime backend (`DATABASE_URL` SQL translator + schema/data migrator), Redis Pub/Sub SSE broker & distributed scheduler lock (`REDIS_URL`), AES-256-GCM per-object Envelope PHI storage (`phi_obj://` / `PHI_S3_BUCKET` S3 KMS), header PII pixel redaction **before** persistence, 128-bit CSPRNG IDs + HMAC capability tokens / Caregiver PIN rate-limiting, ABDM HPR / State Pharmacy Council KYC gate (`POST /api/pharmacist/accounts/{username}/verify-hpr` enforcing `403` until `verified`), immutable hash-chained `audit_logs`, short-TTL image auto-expiry (`12h` pre-approval / `15m` post-approval), and DPDP Right-to-Erasure (`DELETE /api/patient-plan/{plan_id}`).
* **Regulatory Compliance (CDSCO / HIPAA / DPDP Act 2023):** Explicit informed consent (`consent_accepted`), opt-in Cloud AI (`cloud_ai_consent=false` enforces **100% offline local-only AI**), text PHI scrubbing (`scrub_text_phi`), strict CORS + HTTP security headers, and public intended-use disclosure (`GET /api/compliance/notice`).

Pipeline flow on upload:
1. **Blur & Readability Gate + PII Redaction:** Rejects/warns on blurry or blank photos in `<100ms` and masks patient name/phone/address boxes before sending `redacted_bytes` to external Vision models.
2. **True Dual-Path Vision Cross-Check (`extract_and_cross_verify`):** Runs Path A (Gemini Vision) and Path B independently on redacted pixels (`VLM_OCR_*` or multi-frame CV OCR `RapidOCR`/`Tesseract`/`macOS Vision` + Adaption `ADAPTION_*`/`Rules`) in parallel, cross-checks both drug names and dosing schedules (`cross_verify_items` + `cross_verify_pixel_paths` with `dual_vision_independent=True`) to catch hallucinated or dropped lines, and triggers dormant `gpt-4.1` tie-breaker (`resolve_disagreement_with_openai_vision`) only on disagreement (or last-resort OCR if Gemini, VLM, and local CV all fail).
3. **FTS5 Safety Audit & Zero-Word Publish:** Checks pill appearance, FDC hidden active-salt duplicates, daily dose limits, weekly Methotrexate traps, and drug-drug interactions offline via `drug_catalog.py`, then publishes `zero_word_v1` tokens and logs verified OCR rows to `backend/datasets/medchitra_real.jsonl`.

---

## 5. Run Tests & ML Evaluation Harness

Runs all 34 unit, API, security, and compliance tests (SQLite/PostgreSQL runtime parity, AES-256-GCM envelope PHI storage + pre-storage PII redaction + TTL purge, capability tokens & Caregiver PIN rate-limiting, DB-backed PBKDF2 pharmacist auth + ABDM HPR KYC gate + brute-force lockout, strict CORS & HTTP security headers, consent gate & Zero-Cloud offline privacy mode, text PHI scrubbing, hash-chained audit logs & DPDP Right-to-Erasure, 472k-row FTS5 trigram catalog + FDC/fuzzy/DDI safety rules, true independent dual-vision hallucination/drop detection, stratified zero-leakage dataset QC, blister thumbnails + SVG Color-Dot stickers, idempotent reminder dispatch + IVR DTMF webhooks, half-pill/mL/weekly/ICS/VAPID flows, clinical chemistry audits, local HF `MMS-TTS` pre-warming/caching, and Colab notebook validation):

```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python -m unittest backend/test_medchitra.py -v
```

Run the quantitative ML & clinical safety evaluation harness (supports `--fail-on-unsafe`, `--full-pipeline`, and real handwritten photo benchmarks via `--kaggle-crops` and `--kaggle-full`):

```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python backend/eval_suite.py --fail-on-unsafe
backend/venv/bin/python backend/eval_suite.py --full-pipeline --kaggle-crops 20 --kaggle-full 15 --fail-on-unsafe
```

---

## 6. Handwritten OCR Benchmark & Active Learning (`train_and_eval_ocr.py`)

Benchmarks multi-style prescriptions (Indian `1-0-1`, spaced `1 --- 1`, US/Latin `PO q12h`/`qhs`, syrups/inhalers, fractional `1/2` doses) and exports verified training rows + 90/10 Adaption splits (`backend/datasets/rx_fewshot_seed.jsonl` + `medchitra_real.jsonl` also feed live few-shot active learning into `build_vision_prompt`):

```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python backend/train_and_eval_ocr.py --export-training
```

Batch-process a folder of real handwritten prescription photos into `medchitra_real_train.jsonl` / `medchitra_real_val.jsonl`:
```bash
backend/venv/bin/python backend/train_and_eval_ocr.py --folder path/to/prescriptions
```

Offline local CV (`RapidOCR` / `Tesseract` / `macOS Vision`) + rule benchmark only:
```bash
backend/venv/bin/python backend/train_and_eval_ocr.py --local-only
```

---

## 7. Expanded Clinical Datasets, QC & Stratified Splits (`expand_datasets.py`, `validate_and_split.py`)

Build the expanded, deduplicated, zero-leakage multi-convention clinical corpus (**2,875** validated rows stratified 80/10/10 into `medchitra_real_train.jsonl` (**2,283**), `medchitra_real_val.jsonl` (**297**), and `medchitra_real_test.jsonl` (**295**) across all 7 dosage forms, Kaggle handwritten BD brand pairs, US/Latin/Indian shorthands, FDCs, high-alert salts, and OCR noise, plus **52** `rx_fewshot_seed.jsonl` exemplars):

```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python backend/expand_datasets.py
```

Validate all 10 schema fields in `medchitra_real.jsonl` (pass `--out-dir /tmp/qc_check` when running QC standalone so your 80/10/10 stratified train/val/test splits stay intact):

```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python backend/validate_and_split.py backend/datasets/medchitra_real.jsonl --out-dir /tmp/qc_check
```

---

## 8. Local TTS Calibration & Google Colab Training (`colab/`)

### Local Hugging Face MMS-TTS Calibration (`calibrate_tts.py`)
Downloads `facebook/mms-tts-eng` and `facebook/mms-tts-hin` (`en`, `hi`) into `backend/models/`, benchmarks modulation presets (`warm_caregiver`, `calm_analog_natural`, `crisp_clinical`), saves `backend/models/tts_modulation_profile.json`, and pre-warms `backend/audio_cache/`:
```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python backend/calibrate_tts.py
```

### Kaggle Handwritten Rx Import (`import_kaggle_datasets.py`) & Adaption QLoRA Training (`medchitra_colab_trainer.ipynb`)
Configure `KAGGLE_API_TOKEN` in `backend/.env`, then pull real handwritten prescription datasets from Kaggle, extract evenly spaced test cases into `backend/datasets/kaggle_test_cases/`, run OCR + pill enrichment, and build stratified 90/10 Adaption splits (`medchitra_real_train.jsonl`, `medchitra_real_val.jsonl`):

```bash
cd /Users/bhavik/Desktop/medchitra_workspace
backend/venv/bin/python backend/import_kaggle_datasets.py --samples 3
```

To fine-tune the Adaption/OpenAI-compatible model on a free Colab T4 GPU across all 3 data fronts (Front 1: Kaggle real handwritten Rx, Front 2: multi-convention shorthand `rx_fewshot_seed.jsonl`, Front 3: synthetic OCR noise + deterministic safety review flags):

1. Open [colab/medchitra_colab_trainer.ipynb](colab/medchitra_colab_trainer.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Add `KAGGLE_API_TOKEN` / `GEMINI_API_KEY` to Colab Secrets or upload `backend/datasets/medchitra_real_train.jsonl`, `medchitra_real_val.jsonl`, `medchitra_real_test.jsonl`, and `rx_fewshot_seed.jsonl` in Cell 2.
3. Run Cells 1–8 to train `Qwen2.5-3B-Instruct` via Unsloth QLoRA (with automatic holdout leakage filtering in Cell 4), evaluate exact 10-field accuracy + false-negative safety rate on both `medchitra_real_val.jsonl` and `medchitra_real_test.jsonl`, and save weights to Google Drive.
4. *(Optional)* Run Cell 9 to start an OpenAI-compatible vLLM endpoint and copy the printed `ADAPTION_API_KEY`, `ADAPTION_BASE_URL`, and `ADAPTION_MODEL_ID` into `backend/.env`.

### Expressive Voice Training — English & Hindi (`medchitra_tts_trainer.ipynb`)
To fine-tune `ai4bharat/indic-parler-tts` (Apache 2.0) on a Colab T4/L4 GPU (~110 GB disk safe via `streaming=True` + cache pruning) for warm caregiver voice modulation across **English (`en`) and Hindi (`hi`)**:

1. Open [colab/medchitra_tts_trainer.ipynb](colab/medchitra_tts_trainer.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Add `HF_TOKEN` (and optional `KAGGLE_API_TOKEN`) to Colab Secrets (`🔑` sidebar) and toggle **Notebook access** ON.
3. Run Cell 1 (if `pip` upgrades `huggingface_hub` or `transformers`, click **Runtime → Restart session** once before running Cell 2), then run Cells 2–6 to stream English + Hindi samples (`ai4bharat/IndicVoices` Hindi + `librispeech_asr` English), train LoRA weights within 110 GB disk, and back up to Google Drive (`/content/drive/MyDrive/medchitra_indic_parler_tts`).
4. *(Optional)* Run Cell 7 to serve `/tts` via `cloudflared` and paste `CUSTOM_TTS_BASE_URL` and `CUSTOM_TTS_API_KEY=medchitra-tts-key` into `backend/.env`.

---

## 9. Health Check & Troubleshooting

Check server status and API/model readiness:
```bash
curl http://127.0.0.1:8000/health
```

If an upload falls back to `manual_pharmacist_entry`, open `http://127.0.0.1:8000/pharmacist.html` to inspect the exact OCR error message in the review workbench (customers never see raw backend errors).

If port `8000` is stuck or occupied by an older process:
```bash
lsof -ti :8000 | xargs kill
```
