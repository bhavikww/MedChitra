import importlib.util
import io
import os
import sys
import tempfile
import unittest
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

import db  # noqa: E402
import validate_and_split as vas  # noqa: E402


class TestValidateAndSplit(unittest.TestCase):
    def _make_flat_row(self, idx: int, review: bool, form: str = "tablet") -> str:
        return (
            f'{{"raw_line": "Med {idx} 1-0-1", "medicine_name": "Med {idx}", '
            f'"dosage_form": "{form}", "pill_color": "white", "pill_shape": "round", '
            f'"morning_count": 1, "afternoon_count": 0, "night_count": 1, '
            f'"food_timing": "{"any_time" if review else "after_food"}", '
            f'"duration_days": 5, "needs_pharmacist_review": {"true" if review else "false"}}}'
        )

    def test_strict_validation_invalid_isolation_and_stratified_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "medchitra_real.jsonl")
            rows = [self._make_flat_row(i, review=(i % 5 == 0), form="syrup" if i % 4 == 0 else "tablet") for i in range(20)]
            # Add malformed rows: bad JSON, empty OCR, bad category, negative count
            rows.append("{not valid json")
            rows.append('{"raw_line": "  ", "medicine_name": "X", "dosage_form": "tablet", "pill_color": "white", "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0, "food_timing": "after_food", "duration_days": 3, "needs_pharmacist_review": false}')
            rows.append('{"raw_line": "Cap Y", "medicine_name": "Y", "dosage_form": "powder", "pill_color": "white", "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0, "food_timing": "after_food", "duration_days": 3, "needs_pharmacist_review": false}')
            rows.append('{"raw_line": "Tab Z", "medicine_name": "Z", "dosage_form": "tablet", "pill_color": "white", "pill_shape": "round", "morning_count": -1, "afternoon_count": 0, "night_count": 0, "food_timing": "after_food", "duration_days": 3, "needs_pharmacist_review": false}')

            with open(in_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(rows) + "\n")

            report = vas.validate_and_split(in_path, out_dir=tmp, val_ratio=0.1, seed=7)
            self.assertEqual(report["total_rows"], 24)
            self.assertEqual(report["valid_rows"], 20)
            self.assertEqual(report["invalid_rows"], 4)
            self.assertEqual(report["needs_pharmacist_review_true"], 4)
            self.assertEqual(report["needs_pharmacist_review_false"], 16)
            self.assertEqual(report["dosage_form_counts"]["syrup"], 5)
            self.assertEqual(report["dosage_form_counts"]["tablet"], 15)
            self.assertEqual(report["train_rows"] + report["val_rows"], 20)
            self.assertTrue(os.path.isfile(report["invalid_path"]))

            # Check stratified ratio in val split (1 of 4 true + 2 of 16 false -> 33.3% or close)
            with open(report["val_path"], "r", encoding="utf-8") as vfh:
                val_targets = [vas.validate_row(line.strip())[1] for line in vfh if line.strip()]
            self.assertTrue(any(t["needs_pharmacist_review"] for t in val_targets))
            self.assertTrue(any(not t["needs_pharmacist_review"] for t in val_targets))

    def test_no_invalid_file_when_all_rows_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "medchitra_real.jsonl")
            with open(in_path, "w", encoding="utf-8") as fh:
                for i in range(10):
                    fh.write(self._make_flat_row(i, review=(i < 2)) + "\n")
            report = vas.validate_and_split(in_path, out_dir=tmp)
            self.assertEqual(report["invalid_rows"], 0)
            self.assertIsNone(report["invalid_path"])
            self.assertFalse(os.path.exists(os.path.join(tmp, "medchitra_invalid.jsonl")))


class TestSqlitePersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["MEDCHITRA_DB_PATH"] = os.path.join(self.tmp.name, "test_medchitra.db")
        db.init_db()

    def tearDown(self) -> None:
        os.environ.pop("MEDCHITRA_DB_PATH", None)
        self.tmp.cleanup()

    def test_plan_save_get_and_schedule_update(self) -> None:
        items = [
            {
                "medicine_name": "Dolo 650mg",
                "dosage_form": "tablet",
                "pill_color": "white",
                "pill_shape": "oval",
                "morning_count": 1,
                "afternoon_count": 0,
                "night_count": 1,
                "food_timing": "after_food",
                "duration_days": 5,
                "needs_pharmacist_review": False,
            }
        ]
        saved = db.save_plan(
            plan_id="plan1234",
            language="en",
            items=items,
            slot_times={"morning": "08:00", "afternoon": "13:00", "night": "21:00"},
            patient_label="Ward A",
            pharmacist={
                "name": "Dr. Ananya Rao",
                "qualification": "B.Pharm",
                "license_id": "RPH-101",
            },
        )
        self.assertEqual(saved["plan_id"], "plan1234")
        self.assertEqual(saved["pharmacist"]["name"], "Dr. Ananya Rao")

        loaded = db.get_plan("plan1234")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["items"][0]["medicine_name"], "Dolo 650mg")

        updated = db.update_plan_schedule(
            "plan1234",
            {"morning": "07:30", "afternoon": "13:30", "night": "21:30"},
            language="hi",
        )
        self.assertEqual(updated["language"], "hi")
        self.assertEqual(updated["slot_times"]["morning"], "07:30")

    def test_adherence_and_device_pairing(self) -> None:
        db.save_plan(
            plan_id="plan5678",
            language="ta",
            items=[],
            slot_times={"morning": "08:00", "afternoon": "13:00", "night": "21:00"},
        )
        now = datetime(2026, 12, 10, 8, 15, 0)
        evt1 = db.record_dose_event(
            plan_id="plan5678",
            slot="morning",
            status="snoozed",
            device_type="smart_clock",
            snooze_minutes=15,
            now=now,
        )
        self.assertEqual(evt1["status"], "snoozed")
        self.assertEqual(evt1["snooze_until"], "2026-12-10T08:30:00")

        evt2 = db.record_dose_event(
            plan_id="plan5678",
            slot="morning",
            status="taken",
            device_type="watch",
            now=now,
        )
        self.assertEqual(evt2["status"], "taken")

        adh = db.get_daily_adherence("plan5678", dose_date="2026-12-10")
        self.assertEqual(adh["morning"]["status"], "taken")
        self.assertEqual(adh["morning"]["device_type"], "watch")

        d1 = db.pair_device("plan5678", "Bedside Clock", "smart_clock")
        d2 = db.pair_device("plan5678", "Bedside Clock", "smart_clock")
        self.assertEqual(d1["device_id"], d2["device_id"])
        devices = db.list_devices("plan5678")
        self.assertEqual(len(devices), 1)


if importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"):
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from PIL import Image
    import main as app_main
    from schemas import DosingItem
    import services
    from services import (
        ExtractedLine,
        Medication10Field,
        _coerce_extracted_line,
        _prepare_image_part,
        compute_needs_pharmacist_review,
        cross_verify_items,
        enrich_pill_appearance_via_web,
        filter_and_group_rx_lines,
        parse_line_with_rules,
    )

    class TestApiEndpoints(unittest.TestCase):
        def setUp(self) -> None:
            import security
            import main as app_main

            self.tmp = tempfile.TemporaryDirectory()
            self._orig_gemini_key = os.environ.pop("GEMINI_API_KEY", None)
            self._orig_openai_key = os.environ.pop("OPENAI_API_KEY", None)
            os.environ["MEDCHITRA_DB_PATH"] = os.path.join(self.tmp.name, "api_test.db")
            os.environ["MEDCHITRA_DATASET_DIR"] = os.path.join(self.tmp.name, "datasets")
            os.environ["MEDCHITRA_PHI_KEY_FILE"] = os.path.join(self.tmp.name, ".phi.key")
            os.environ["MEDCHITRA_SIGNING_KEY_FILE"] = os.path.join(self.tmp.name, ".sig.key")
            os.environ["MEDCHITRA_PHARM_ADMIN_PASSWORD"] = "test-secret-key"
            os.environ["PHARMACIST_ACCESS_KEY"] = "test-secret-key"
            security.rate_limiter.clear()
            db.clear_pharmacist_sessions()
            services._ADAPTION_COOLDOWN_UNTIL.clear()
            self.client = TestClient(app_main.app)

        def tearDown(self) -> None:
            os.environ.pop("MEDCHITRA_DB_PATH", None)
            os.environ.pop("MEDCHITRA_DATASET_DIR", None)
            os.environ.pop("MEDCHITRA_PHI_KEY_FILE", None)
            os.environ.pop("MEDCHITRA_SIGNING_KEY_FILE", None)
            os.environ.pop("MEDCHITRA_PHARM_ADMIN_PASSWORD", None)
            os.environ.pop("PHARMACIST_ACCESS_KEY", None)
            if self._orig_gemini_key is not None:
                os.environ["GEMINI_API_KEY"] = self._orig_gemini_key
            if self._orig_openai_key is not None:
                os.environ["OPENAI_API_KEY"] = self._orig_openai_key
            self.tmp.cleanup()

        def _pharm_headers(self):
            res = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "test-secret-key"},
            )
            self.assertEqual(res.status_code, 200, res.text)
            return {"X-Pharmacist-Token": res.json()["token"]}

        def test_two_front_separation_and_approval_flow(self) -> None:
            # 1. Customer uploads an image (works even without Gemini key -> queued for pharmacist)
            img = Image.new("RGB", (40, 40), color="white")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)
            upload_res = self.client.post(
                "/api/requests/upload",
                files={"file": ("rx.png", buf, "image/png")},
                data={"language": "hi", "patient_note": "Morning at 7am please", "cloud_ai_consent": "true"},
            )
            self.assertEqual(upload_res.status_code, 200)
            req_data = upload_res.json()
            req_id = req_data["request_id"]
            req_headers = {"X-Patient-Token": req_data["request_token"]}
            self.assertEqual(req_data["status"], "uploaded")
            self.assertEqual(req_data["progress_percent"], 25)
            # Customer status payload must never leak internal draft/image/error fields
            self.assertNotIn("draft_items", req_data)
            self.assertNotIn("image_data_url", req_data)
            self.assertNotIn("cross_verification", req_data)

            # 2. Unauthenticated user cannot access pharmacist queue or approve
            self.assertEqual(self.client.get("/api/pharmacist/queue").status_code, 401)
            self.assertEqual(
                self.client.post(f"/api/pharmacist/requests/{req_id}/claim").status_code,
                401,
            )

            # 3. Wrong pharmacist password rejected
            bad_login = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "wrong-key"},
            )
            self.assertEqual(bad_login.status_code, 401)

            # 4. Verified pharmacist logs in (identity loaded strictly from server registry)
            login_res = self.client.post(
                "/api/pharmacist/login",
                json={
                    "username": "ananya.rao",
                    "password": "test-secret-key",
                },
            )
            self.assertEqual(login_res.status_code, 200)
            headers = {"X-Pharmacist-Token": login_res.json()["token"]}

            # 5. Pharmacist sees uploaded image in queue (stored PII-redacted) and claims it
            queue_res = self.client.get("/api/pharmacist/queue", headers=headers)
            self.assertEqual(queue_res.status_code, 200)
            self.assertEqual(len(queue_res.json()["requests"]), 1)
            self.assertTrue(queue_res.json()["requests"][0]["image_data_url"].startswith("data:image/"))
            cv_queue = queue_res.json()["requests"][0]["cross_verification"]
            self.assertEqual(cv_queue["overall_status"], "ocr_error")
            self.assertIn("GEMINI_API_KEY", cv_queue["error"])

            claim_res = self.client.post(f"/api/pharmacist/requests/{req_id}/claim", headers=headers)
            self.assertEqual(claim_res.status_code, 200)

            # Customer progress tracker now shows under_review + verified pharmacist details
            cust_status = self.client.get(f"/api/requests/{req_id}", headers=req_headers).json()
            self.assertEqual(cust_status["status"], "under_review")
            self.assertEqual(cust_status["progress_percent"], 75)
            self.assertEqual(cust_status["pharmacist"]["name"], "Dr. Ananya Rao")
            self.assertEqual(cust_status["pharmacist"]["license_id"], "RPH-KA-48291")

            # 6. Pharmacist approves with verified meds & alarm times
            approve_res = self.client.post(
                f"/api/pharmacist/requests/{req_id}/approve",
                headers=headers,
                json={
                    "language": "hi",
                    "slot_times": {"morning": "07:00", "afternoon": "13:00", "night": "21:00"},
                    "notes": "Take after breakfast.",
                    "items": [
                        {
                            "medicine_name": "Dolo 650mg",
                            "dosage_form": "tablet",
                            "pill_color": "white",
                            "pill_shape": "oval",
                            "morning_count": 1,
                            "afternoon_count": 0,
                            "night_count": 1,
                            "food_timing": "after_food",
                            "duration_days": 5,
                            "needs_pharmacist_review": True,
                        }
                    ],
                },
            )
            self.assertEqual(approve_res.status_code, 200)
            cust_done = self.client.get(f"/api/requests/{req_id}", headers=req_headers).json()
            self.assertEqual(cust_done["status"], "approved")
            self.assertEqual(cust_done["progress_percent"], 100)
            self.assertIsNotNone(cust_done["pharmacist"]["verified_at"])
            self.assertEqual(cust_done["pharmacist"]["notes"], "Take after breakfast.")
            self.assertFalse(cust_done["plan"]["items"][0]["needs_pharmacist_review"])

            # 7. Sample submission + reject flow
            sample_res = self.client.post("/api/requests/sample", json={"language": "en"})
            self.assertEqual(sample_res.status_code, 200)
            sample_id = sample_res.json()["request_id"]
            sample_headers = {"X-Patient-Token": sample_res.json()["request_token"]}
            rej_res = self.client.post(
                f"/api/pharmacist/requests/{sample_id}/reject",
                headers=headers,
                json={"reason": "Blurry prescription photo."},
            )
            self.assertEqual(rej_res.status_code, 200)
            cust_rej = self.client.get(f"/api/requests/{sample_id}", headers=sample_headers).json()
            self.assertEqual(cust_rej["status"], "rejected")
            self.assertEqual(cust_rej["rejection_reason"], "Blurry prescription photo.")

        def test_full_plan_device_and_assistant_flow(self) -> None:
            res = self.client.post(
                "/api/approve-plan",
                headers=self._pharm_headers(),
                json={
                    "language": "en",
                    "slot_times": {"morning": "08:00", "afternoon": "13:00", "night": "21:00"},
                    "items": [
                        {
                            "medicine_name": "Dolo 650mg",
                            "dosage_form": "tablet",
                            "pill_color": "white",
                            "pill_shape": "oval",
                            "morning_count": 1,
                            "afternoon_count": 0,
                            "night_count": 1,
                            "food_timing": "after_food",
                            "duration_days": 5,
                            "needs_pharmacist_review": False,
                        }
                    ],
                },
            )
            self.assertEqual(res.status_code, 200)
            plan_id = res.json()["plan_id"]
            plan_headers = {"X-Patient-Token": res.json()["plan_token"]}

            pair_res = self.client.post(
                f"/api/device/pair/{plan_id}",
                headers=plan_headers,
                json={"device_name": "Bedroom Echo Show", "device_type": "smart_clock"},
            )
            self.assertEqual(pair_res.status_code, 200)
            self.assertEqual(len(pair_res.json()["devices"]), 1)

            next_res = self.client.get(f"/api/device/next-dose/{plan_id}?slot=morning", headers=plan_headers)
            self.assertEqual(next_res.status_code, 200)
            self.assertIn("Morning: take 1 dose", next_res.json()["voice_cue_text"])

            intent_res = self.client.post(
                "/api/assistant/intent",
                headers=plan_headers,
                json={"plan_id": plan_id, "intent": "mark_taken", "slot": "morning"},
            )
            self.assertEqual(intent_res.status_code, 200)
            self.assertEqual(
                intent_res.json()["schedule_state"]["slots"]["morning"]["status"], "taken"
            )

        def test_deterministic_pharmacist_review_rule(self) -> None:
            complete = DosingItem(
                medicine_name="Dolo 650mg",
                morning_count=1,
                afternoon_count=0,
                night_count=1,
                food_timing="after_food",
                duration_days=5,
            )
            self.assertFalse(compute_needs_pharmacist_review(complete))

            missing_duration = complete.model_copy(update={"duration_days": None})
            self.assertTrue(compute_needs_pharmacist_review(missing_duration))

            ambiguous_food = complete.model_copy(update={"food_timing": "any_time"})
            self.assertTrue(compute_needs_pharmacist_review(ambiguous_food))

            zero_doses = complete.model_copy(update={"morning_count": 0, "night_count": 0})
            self.assertTrue(compute_needs_pharmacist_review(zero_doses))

        def test_pharmacist_dataset_export_validate_and_download(self) -> None:
            # Unauthenticated request must be blocked
            self.assertEqual(self.client.post("/api/pharmacist/dataset/validate-split").status_code, 401)

            login_res = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "test-secret-key"},
            )
            headers = {"X-Pharmacist-Token": login_res.json()["token"]}

            # Submit sample prescription and approve it -> auto-appends to medchitra_real.jsonl
            sample_req = self.client.post("/api/requests/sample", json={"language": "en"}).json()
            req_id = sample_req["request_id"]
            approve_res = self.client.post(
                f"/api/pharmacist/requests/{req_id}/approve",
                headers=headers,
                json={
                    "language": "en",
                    "items": [
                        {
                            "raw_line": "Tab Dolo 650mg 1-0-1 PC x 5 days",
                            "medicine_name": "Dolo 650mg",
                            "dosage_form": "tablet",
                            "pill_color": "white",
                            "pill_shape": "oval",
                            "morning_count": 1,
                            "afternoon_count": 0,
                            "night_count": 1,
                            "food_timing": "after_food",
                            "duration_days": 5,
                            "needs_pharmacist_review": False,
                        },
                        {
                            "raw_line": "Tab Cetirizine 10mg 0-0-1",
                            "medicine_name": "Cetirizine 10mg",
                            "dosage_form": "tablet",
                            "pill_color": "blue",
                            "pill_shape": "round",
                            "morning_count": 0,
                            "afternoon_count": 0,
                            "night_count": 1,
                            "food_timing": "any_time",
                            "duration_days": None,
                            "needs_pharmacist_review": True,
                        },
                    ],
                },
            )
            self.assertEqual(approve_res.status_code, 200)

            qc_res = self.client.post("/api/pharmacist/dataset/validate-split", headers=headers)
            self.assertEqual(qc_res.status_code, 200)
            qc_data = qc_res.json()
            self.assertEqual(qc_data["valid_rows"], 2)
            self.assertEqual(qc_data["invalid_rows"], 0)
            self.assertEqual(qc_data["needs_pharmacist_review_true"], 1)
            self.assertEqual(qc_data["needs_pharmacist_review_false"], 1)

            dl_train = self.client.get("/api/pharmacist/dataset/download/train", headers=headers)
            self.assertEqual(dl_train.status_code, 200)
            self.assertIn("Dolo 650mg", dl_train.text)

        def test_cross_verification_and_zero_word_format(self) -> None:
            adp_match = DosingItem(
                raw_line="Cap Omez 20mg 1-0-0 AC x 14d",
                medicine_name="Omez 20mg",
                dosage_form="capsule",
                pill_color="other",
                pill_shape="capsule",
                morning_count=1,
                afternoon_count=0,
                night_count=0,
                food_timing="before_food",
                duration_days=14,
            )
            gem_match = adp_match.model_copy(update={"pill_color": "orange"})
            refined, summary = cross_verify_items([adp_match], [gem_match])
            self.assertEqual(summary["overall_status"], "verified_match")
            self.assertEqual(refined[0].pill_color, "orange")
            self.assertFalse(refined[0].needs_pharmacist_review)

            # Mismatch on dose count must force needs_pharmacist_review = True
            gem_mismatch = adp_match.model_copy(update={"night_count": 1})
            flagged, mismatch_summary = cross_verify_items([adp_match], [gem_mismatch])
            self.assertEqual(mismatch_summary["overall_status"], "mismatch_detected")
            self.assertEqual(mismatch_summary["mismatch_count"], 1)
            self.assertTrue(flagged[0].needs_pharmacist_review)

            # Zero-word endpoint must omit medicine names and expose only visual/audio tokens
            item_with_evening = refined[0].model_copy(update={"evening_count": 1})
            plan_res = self.client.post(
                "/api/approve-plan",
                headers=self._pharm_headers(),
                json={"language": "en", "items": [item_with_evening.model_dump()]},
            ).json()
            plan_id = plan_res["plan_id"]
            zw = self.client.get(f"/api/device/zero-word/{plan_id}", headers={"X-Patient-Token": plan_res["plan_token"]}).json()
            self.assertEqual(zw["format"], "zero_word_v1")
            self.assertNotIn("Omez", str(zw))
            self.assertEqual(zw["slots"]["morning"]["slot_icon"], "sunrise")
            self.assertEqual(zw["slots"]["morning"]["bg_image"], "/assets/bg-morning.jpg")
            self.assertEqual(zw["slots"]["afternoon"]["bg_image"], "/assets/bg-afternoon.jpg")
            self.assertEqual(zw["slots"]["evening"]["slot_icon"], "sunset")
            self.assertEqual(zw["slots"]["evening"]["bg_image"], "/assets/bg-evening.jpg")
            self.assertEqual(zw["slots"]["night"]["bg_image"], "/assets/bg-night.jpg")
            self.assertEqual(zw["slots"]["morning"]["groups"][0]["food_icon"], "before_food")
            self.assertEqual(
                zw["slots"]["morning"]["groups"][0]["pills"],
                [{"color": "orange", "shape": "capsule"}],
            )
            self.assertEqual(
                zw["slots"]["evening"]["groups"][0]["pills"],
                [{"color": "orange", "shape": "capsule"}],
            )

        def test_mode_p_image_normalization_and_web_pill_enrichment(self) -> None:
            # Verify palette mode="P" and transparent RGBA PNGs convert cleanly to RGB JPEG bytes
            for mode in ("P", "RGBA"):
                img = Image.new(mode, (32, 32))
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                part = _prepare_image_part(buf.getvalue())
                self.assertEqual(part.inline_data.mime_type, "image/jpeg")
                converted = Image.open(io.BytesIO(part.inline_data.data))
                self.assertEqual(converted.mode, "RGB")

            # Verify coercion from structured Vision schema + web pill appearance enrichment
            entry = ExtractedLine(
                raw_ocr_line="Digoxin 0.125 mg tablets da no.7 S 1 dd 1 tablet",
                normalized=Medication10Field(
                    medicine_name="Digoxin 0.125 mg",
                    dosage_form="tablet",
                    pill_color="unknown",
                    pill_shape="unknown",
                    morning_count=1.0,
                    afternoon_count=0.0,
                    night_count=0.0,
                    food_timing="unknown",
                    duration_days=7,
                    needs_pharmacist_review=False,
                ),
            )
            coerced = _coerce_extracted_line(entry)
            self.assertEqual(coerced.pill_color, "other")
            self.assertEqual(coerced.pill_shape, "other")
            self.assertEqual(coerced.food_timing, "any_time")
            self.assertTrue(coerced.needs_pharmacist_review)

            from google import genai
            from google.genai import _transformers
            schema_dump = _transformers.t_schema(
                genai.Client(api_key="dummy"), services.PrescriptionBatch
            ).model_dump(exclude_none=True)
            self.assertNotIn("default", str(schema_dump))

            with patch.object(
                services, "lookup_pill_appearance_online", return_value=("white", "round")
            ):
                enriched, cnt = enrich_pill_appearance_via_web([coerced])
            self.assertEqual(cnt, 1)
            self.assertEqual(enriched[0].pill_color, "white")
            self.assertEqual(enriched[0].pill_shape, "round")

        def test_local_rx_line_grouping_rules_and_catalog_enrichment(self) -> None:
            raw_ocr = [
                "C.O. Jones",
                "25 El Caro Street",
                "Date",
                "March 10, 2009",
                "Patient Name:",
                "Joseph McIntyre",
                "RX:",
                "Azithromycin 200 mg/5mL",
                "Day 1: 15 mL",
                "Day 2: 7.5 mL",
                "Dispense 5 mg/mL solution, 30 mL",
                "Refills: 0",
                "Tab Dolo 650mg 1-0-1 PC x 5 days",
                "Cap Omez 20mg 1-0-0 AC x 14 days",
            ]
            grouped = filter_and_group_rx_lines(raw_ocr)
            self.assertEqual(len(grouped), 3)
            self.assertIn("Azithromycin 200 mg/5mL", grouped[0])
            self.assertIn("Day 1: 15 mL", grouped[0])

            parsed = [parse_line_with_rules(line) for line in grouped]
            self.assertEqual(parsed[0].dosage_form, "syrup")
            self.assertTrue(parsed[0].needs_pharmacist_review)
            self.assertEqual(parsed[1].medicine_name, "Dolo 650mg")
            self.assertEqual((parsed[1].morning_count, parsed[1].night_count), (1, 1))
            self.assertEqual(parsed[1].food_timing, "after_food")
            self.assertEqual(parsed[1].duration_days, 5)
            self.assertEqual(parsed[2].medicine_name, "Omez 20mg")
            self.assertEqual(parsed[2].dosage_form, "capsule")
            self.assertEqual(parsed[2].food_timing, "before_food")

            enriched, cnt = enrich_pill_appearance_via_web(parsed)
            self.assertGreaterEqual(cnt, 2)
            self.assertEqual(enriched[1].pill_color, "white")
            self.assertEqual(enriched[1].pill_shape, "oval")
            self.assertEqual(enriched[2].pill_color, "orange")
            self.assertEqual(enriched[2].pill_shape, "capsule")

        def test_multistyle_shorthand_fractional_doses_and_active_learning_prompt(self) -> None:
            # 1. Fractional 0.5 dose must stay >=1 slot indicator and flag review
            frac = ExtractedLine(
                raw_ocr_line="Tab Alprax 0.25mg 1/2 tab HS SOS",
                normalized=Medication10Field(
                    medicine_name="Alprax 0.25mg",
                    dosage_form="tablet",
                    pill_color="unknown",
                    pill_shape="unknown",
                    morning_count=0.0,
                    afternoon_count=0.0,
                    night_count=0.5,
                    food_timing="anytime",
                    duration_days=None,
                    needs_pharmacist_review=False,
                ),
            )
            coerced = _coerce_extracted_line(frac)
            self.assertEqual(coerced.night_count, 1)
            self.assertTrue(coerced.needs_pharmacist_review)

            # 2. Rule parser handles Latin/US q12h, x 5/7, and x 2 wks
            r1 = parse_line_with_rules("Amoxicillin 500 mg caps PO q12h with food x 5/7")
            self.assertEqual(r1.dosage_form, "capsule")
            self.assertEqual((r1.morning_count, r1.night_count), (1, 1))
            self.assertEqual(r1.food_timing, "with_food")
            self.assertEqual(r1.duration_days, 5)

            r2 = parse_line_with_rules("Tab Metformin 500mg 1 --- 1 BF x 2 wks")
            self.assertEqual((r2.morning_count, r2.night_count), (1, 1))
            self.assertEqual(r2.food_timing, "before_food")
            self.assertEqual(r2.duration_days, 14)

            # 3. Active-learning prompt includes seed + verified real examples
            services.append_verified_items_to_dataset([r2])
            prompt = services.build_vision_prompt()
            self.assertIn("Reference examples:", prompt)
            self.assertIn("Metformin", prompt)

        def test_multi_endpoint_adaption_failover_and_parallel_processing(self) -> None:
            import json
            from types import SimpleNamespace

            class _FakeClient:
                def __init__(self, base_url: str, **_kwargs):
                    self.base_url = base_url
                    self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

                def _create(self, **_kwargs):
                    if "primary-down" in self.base_url:
                        raise TimeoutError("colab tunnel disconnected")
                    payload = {
                        "medicine_name": "Dolo 650mg",
                        "dosage_form": "tablet",
                        "pill_color": "white",
                        "pill_shape": "oval",
                        "morning_count": 1,
                        "afternoon_count": 0,
                        "night_count": 1,
                        "food_timing": "after_food",
                        "duration_days": 5,
                        "needs_pharmacist_review": False,
                    }
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
                    )

            with patch.dict(
                os.environ,
                {
                    "ADAPTION_API_KEY": "k1",
                    "ADAPTION_BASE_URL": "https://primary-down.example/v1",
                    "ADAPTION_MODEL_ID": "medchitra-rx-v1",
                    "ADAPTION_BACKUP_API_KEY": "ollama",
                    "ADAPTION_BACKUP_BASE_URL": "http://127.0.0.1:11434/v1",
                    "ADAPTION_BACKUP_MODEL_ID": "qwen2.5:3b",
                },
            ), patch.object(services, "OpenAI", side_effect=lambda **kw: _FakeClient(**kw)):
                items, engine = services.process_prescription_lines(
                    ["Tab Dolo 650mg 1-0-1 PC x5d", "Tab Dolo 650mg 1-0-1 PC x5d"]
                )
            self.assertEqual(engine, "adaption_finetuned")
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0].medicine_name, "Dolo 650mg")
            self.assertFalse(items[0].needs_pharmacist_review)

        def test_cross_platform_multiframe_cv_ocr_and_upload_api(self) -> None:
            from PIL import ImageDraw

            def _make_rx_png(text: str) -> bytes:
                im = Image.new("RGB", (600, 140), "white")
                ImageDraw.Draw(im).text((30, 50), text, fill="black")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                return buf.getvalue()

            frame1 = _make_rx_png("Tab Dolo 650mg 1-0-1 PC x5d")
            frame2 = _make_rx_png("Cap Omez 20mg 1-0-0 AC x14d")

            with patch.dict(
                os.environ,
                {
                    "ADAPTION_API_KEY": "",
                    "ADAPTION_BASE_URL": "",
                    "ADAPTION_MODEL_ID": "",
                    "ADAPTION_BACKUP_BASE_URL": "",
                    "VLM_OCR_BASE_URL": "",
                },
            ):
                res = self.client.post(
                    "/api/requests/upload",
                    data={"language": "en"},
                    files=[
                        ("file", ("frame1.png", frame1, "image/png")),
                        ("frames", ("frame2.png", frame2, "image/png")),
                    ],
                )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "ai_parsed")
            self.assertNotIn("extracted_lines", body)

            login_res = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "test-secret-key"},
            )
            self.assertEqual(login_res.status_code, 200)
            headers = {"X-Pharmacist-Token": login_res.json()["token"]}
            q_res = self.client.get("/api/pharmacist/queue", headers=headers)
            self.assertEqual(q_res.status_code, 200)
            queued = next(r for r in q_res.json()["requests"] if r["request_id"] == body["request_id"])
            self.assertTrue(queued["parser_engine_used"].startswith("rapidocr_cv+"))
            joined = " | ".join(queued["extracted_lines"]).lower()
            self.assertIn("dolo", joined)
            self.assertIn("omez", joined)

        def test_clinical_safety_checks_and_vlm_tts_fallbacks(self) -> None:
            # 1. Clinical safety: duplicate paracetamol, warfarin+aspirin interaction, metformin > 2550mg/day
            items = [
                DosingItem(
                    raw_line="Tab Dolo 650mg 1-0-1 PC x5d",
                    medicine_name="Dolo 650mg",
                    morning_count=1,
                    night_count=1,
                    food_timing="after_food",
                    duration_days=5,
                    needs_pharmacist_review=False,
                ),
                DosingItem(
                    raw_line="Tab Crocin 500mg 1-0-1 PC x5d",
                    medicine_name="Crocin 500mg",
                    morning_count=1,
                    night_count=1,
                    food_timing="after_food",
                    duration_days=5,
                    needs_pharmacist_review=False,
                ),
                DosingItem(
                    raw_line="Tab Warfarin 5mg OD PC x30d",
                    medicine_name="Warfarin 5mg",
                    morning_count=1,
                    food_timing="after_food",
                    duration_days=30,
                    needs_pharmacist_review=False,
                ),
                DosingItem(
                    raw_line="Tab Aspirin 75mg OD PC x30d",
                    medicine_name="Aspirin 75mg",
                    morning_count=1,
                    food_timing="after_food",
                    duration_days=30,
                    needs_pharmacist_review=False,
                ),
                DosingItem(
                    raw_line="Tab Metformin 1000mg TDS PC x30d",
                    medicine_name="Metformin 1000mg",
                    morning_count=1,
                    afternoon_count=1,
                    night_count=1,
                    food_timing="after_food",
                    duration_days=30,
                    needs_pharmacist_review=False,
                ),
            ]
            flagged, warnings = services.run_clinical_safety_checks(items)
            warn_types = {w["type"] for w in warnings}
            self.assertIn("duplicate_therapy", warn_types)
            self.assertIn("drug_interaction", warn_types)
            self.assertIn("max_daily_dose_exceeded", warn_types)
            self.assertTrue(all(it.needs_pharmacist_review for it in flagged))

            # 2. VLM fallback when Gemini fails & VLM_OCR_* configured
            img = Image.new("RGB", (32, 32), "white")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            vlm_item = DosingItem(
                raw_line="Tab Dolo 650mg 1-0-1 PC x5d",
                medicine_name="Dolo 650mg",
                morning_count=1,
                night_count=1,
                food_timing="after_food",
                duration_days=5,
                needs_pharmacist_review=False,
            )
            with patch.dict(
                os.environ,
                {
                    "VLM_OCR_BASE_URL": "http://127.0.0.1:11434/v1",
                    "VLM_OCR_MODEL_ID": "qwen2.5vl:7b",
                    "ADAPTION_API_KEY": "",
                    "ADAPTION_BASE_URL": "",
                    "ADAPTION_MODEL_ID": "",
                    "ADAPTION_BACKUP_BASE_URL": "",
                },
            ), patch.object(
                services,
                "extract_structured_batch_with_vlm_fallback",
                return_value=(["Tab Dolo 650mg 1-0-1 PC x5d"], [vlm_item]),
            ):
                lines, out_items, eng, summary = services.extract_and_cross_verify(buf.getvalue())
            self.assertEqual(eng, "vlm_fallback")
            self.assertEqual(summary["overall_status"], "vlm_fallback")
            self.assertEqual(len(out_items), 1)

            # 3. Cross-platform TTS fallback (edge-tts) when ElevenLabs is unset
            plan_res = self.client.post(
                "/api/approve-plan",
                headers=self._pharm_headers(),
                json={"language": "hi", "items": [vlm_item.model_dump()]},
            ).json()
            plan_id = plan_res["plan_id"]
            plan_headers = {"X-Patient-Token": plan_res["plan_token"]}

            class _FakeComm:
                def __init__(self, _text: str, _voice: str):
                    pass

                async def stream(self):
                    yield {"type": "audio", "data": b"ID3FAKEMP3BYTES"}

            import edge_tts

            services._AUDIO_CACHE.clear()
            with patch.dict(
                os.environ,
                {
                    "ELEVENLABS_API_KEY": "",
                    "HF_LOCAL_TTS_ENABLED": "false",
                    "CUSTOM_TTS_BASE_URL": "",
                    "MEDCHITRA_AUDIO_CACHE_DIR": os.path.join(self.tmp.name, "audio_cache"),
                },
            ), patch.object(edge_tts, "Communicate", _FakeComm):
                tts_res = self.client.get(f"/api/device/voice-cue/{plan_id}/morning", headers=plan_headers)
            self.assertEqual(tts_res.status_code, 200)
            self.assertEqual(tts_res.headers.get("x-tts-provider"), "edge_tts")
            self.assertEqual(tts_res.content, b"ID3FAKEMP3BYTES")

        def test_openai_clinical_chemistry_and_patient_health_audit(self) -> None:
            import json
            from types import SimpleNamespace

            sample_res = self.client.post(
                "/api/requests/sample",
                json={
                    "language": "en",
                    "patient_note": "Age 68, history of gastric ulcer and CKD stage 2",
                    "cloud_ai_consent": True,
                },
            ).json()
            req_id = sample_res["request_id"]

            login_res = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "test-secret-key"},
            ).json()
            headers = {"X-Pharmacist-Token": login_res["token"]}
            queued = next(
                r
                for r in self.client.get("/api/pharmacist/queue", headers=headers).json()["requests"]
                if r["request_id"] == req_id
            )

            mock_report = {
                "overall_risk": "caution",
                "prescription_alignment_ok": True,
                "alignment_notes": "All 4 items match raw prescription lines.",
                "patient_health_notes": "Monitor renal function in CKD stage 2; Pan-D PPI helps protect gastric mucosa.",
                "medicine_chemistry_profiles": [
                    {
                        "medicine_name": "Pan-D",
                        "active_ingredients": ["Pantoprazole (40mg)", "Domperidone (30mg SR)"],
                        "chemical_class": "Substituted benzimidazole PPI + D2 receptor antagonist",
                        "ph_food_absorption_note": "Acid-labile enteric-coated pantoprazole requires before_food dosing for optimal parietal H+/K+-ATPase binding.",
                        "patient_health_considerations": "Beneficial for gastric ulcer history; monitor QT with domperidone.",
                        "dosage_verified": True,
                    }
                ],
                "interactions": [],
                "warnings": [
                    {
                        "severity": "medium",
                        "type": "patient_health",
                        "medicine_name": "Pan-D",
                        "message": "Confirm QTc status in age 68 before sustained domperidone use.",
                    }
                ],
            }

            class _FakeOpenAI:
                def __init__(self, **_kwargs):
                    self.chat = SimpleNamespace(
                        completions=SimpleNamespace(
                            create=lambda **_kw: SimpleNamespace(
                                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(mock_report)))]
                            )
                        )
                    )

            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}), patch.object(
                services, "OpenAI", side_effect=lambda **kw: _FakeOpenAI(**kw)
            ):
                cv_res = self.client.post(
                    f"/api/pharmacist/requests/{req_id}/clinical-verify",
                    headers=headers,
                    json={"items": queued["draft_items"]},
                )
                self.assertEqual(cv_res.status_code, 200)
                cv_body = cv_res.json()
                self.assertEqual(cv_body["clinical_verification"]["overall_risk"], "caution")
                self.assertEqual(
                    cv_body["clinical_verification"]["medicine_chemistry_profiles"][0]["active_ingredients"][0],
                    "Pantoprazole (40mg)",
                )
                self.assertTrue(any(w["type"] == "patient_health" for w in cv_body["safety_warnings"]))

                approve_res = self.client.post(
                    f"/api/pharmacist/requests/{req_id}/approve",
                    headers=headers,
                    json={"items": queued["draft_items"], "language": "en"},
                )
                self.assertEqual(approve_res.status_code, 200)
                app_body = approve_res.json()
                self.assertEqual(app_body["clinical_verification"]["overall_risk"], "caution")
                self.assertIn("clinical_verification", app_body["request"]["cross_verification"])

        def test_openai_vision_dormant_until_disagreement_or_last_resort(self) -> None:
            import json
            from types import SimpleNamespace

            img = Image.new("RGB", (32, 32), "white")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            img_bytes = buf.getvalue()

            agree_item = DosingItem(
                raw_line="Tab Dolo 650mg 1-0-1 PC x5d",
                medicine_name="Dolo 650mg",
                morning_count=1,
                night_count=1,
                food_timing="after_food",
                duration_days=5,
                needs_pharmacist_review=False,
            )

            # 1. When Gemini & Adaption agree, OpenAI Vision + Clinical stay dormant during reading
            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "sk-test-key",
                    "ADAPTION_API_KEY": "k",
                    "ADAPTION_BASE_URL": "http://localhost:9999/v1",
                    "ADAPTION_MODEL_ID": "medchitra-rx-v1",
                },
            ), patch.object(
                services,
                "extract_structured_batch_with_gemini",
                return_value=(["Tab Dolo 650mg 1-0-1 PC x5d"], [agree_item]),
            ), patch.object(
                services,
                "process_prescription_lines",
                return_value=([agree_item], "adaption_finetuned"),
            ), patch.object(
                services, "OpenAI"
            ) as mock_oa, patch.object(
                services, "extract_structured_batch_with_openai_vision_last_resort"
            ) as mock_last:
                _, _, eng, summary = services.extract_and_cross_verify(img_bytes)
            self.assertEqual(eng, "adaption_finetuned+gemini_cross_verified")
            self.assertFalse(summary.get("tie_breaker_used", False))
            self.assertNotIn("clinical_verification", summary)
            mock_oa.assert_not_called()
            mock_last.assert_not_called()

            # 2. When Gemini & Adaption disagree, gpt-4.1 tie-breaker wakes up ONLY for disputed items
            disagree_gem = agree_item.model_copy(update={"night_count": 0, "afternoon_count": 1})
            tie_payload = {
                "resolutions": [
                    {
                        "raw_line": "Tab Dolo 650mg 1-0-1 PC x5d",
                        "medicine_name": "Dolo 650mg",
                        "dosage_form": "tablet",
                        "morning_count": 1,
                        "afternoon_count": 0,
                        "evening_count": 0,
                        "night_count": 1,
                        "food_timing": "after_food",
                        "duration_days": 5,
                        "confidence_note": "Confirmed 1-0-1 handwriting.",
                    }
                ]
            }

            class _FakeTieBreaker:
                def __init__(self, **_kwargs):
                    self.chat = SimpleNamespace(
                        completions=SimpleNamespace(
                            create=lambda **_kw: SimpleNamespace(
                                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(tie_payload)))]
                            )
                        )
                    )

            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "sk-test-key",
                    "ADAPTION_API_KEY": "k",
                    "ADAPTION_BASE_URL": "http://localhost:9999/v1",
                    "ADAPTION_MODEL_ID": "medchitra-rx-v1",
                },
            ), patch.object(
                services,
                "extract_structured_batch_with_gemini",
                return_value=(["Tab Dolo 650mg 1-0-1 PC x5d"], [disagree_gem]),
            ), patch.object(
                services,
                "process_prescription_lines",
                return_value=([agree_item], "adaption_finetuned"),
            ), patch.object(
                services, "OpenAI", side_effect=lambda **kw: _FakeTieBreaker(**kw)
            ):
                _, tied_items, tied_eng, tied_summary = services.extract_and_cross_verify(img_bytes)
            self.assertIn("+openai_tiebreaker", tied_eng)
            self.assertTrue(tied_summary["tie_breaker_used"])
            self.assertEqual(tied_items[0].night_count, 1)
            self.assertTrue(tied_items[0].needs_pharmacist_review)

            # 3. Last-resort OCR wakes up ONLY when Gemini, VLM, and local CV OCR all fail/empty
            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "sk-test-key",
                    "ADAPTION_API_KEY": "",
                    "ADAPTION_BASE_URL": "",
                    "ADAPTION_MODEL_ID": "",
                    "VLM_OCR_BASE_URL": "",
                },
            ), patch.object(
                services, "extract_lines_with_local_cv", return_value=([], "rapidocr_cv")
            ), patch.object(
                services,
                "extract_structured_batch_with_openai_vision_last_resort",
                return_value=(["Tab Dolo 650mg 1-0-1 PC x5d"], [agree_item]),
            ) as mock_last_resort:
                lines, last_items, last_eng, last_sum = services.extract_and_cross_verify(img_bytes)
            mock_last_resort.assert_called_once()
            self.assertEqual(last_eng, "openai_vision_last_resort")
            self.assertEqual(last_sum["overall_status"], "openai_last_resort_ocr")
            self.assertEqual(len(last_items), 1)

        def test_voice_dictation_and_voice_intent_endpoints(self) -> None:
            from types import SimpleNamespace

            plan_res = self.client.post(
                "/api/approve-plan",
                headers=self._pharm_headers(),
                json={
                    "language": "en",
                    "cloud_ai_consent": True,
                    "items": [
                        {
                            "raw_line": "Tab Dolo 650mg 1-0-1 PC x5d",
                            "medicine_name": "Dolo 650mg",
                            "dosage_form": "tablet",
                            "pill_color": "white",
                            "pill_shape": "oval",
                            "morning_count": 1,
                            "afternoon_count": 0,
                            "night_count": 1,
                            "food_timing": "after_food",
                            "duration_days": 5,
                            "needs_pharmacist_review": False,
                        }
                    ],
                },
            ).json()
            plan_id = plan_res["plan_id"]

            login_res = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "test-secret-key"},
            ).json()
            headers = {"X-Pharmacist-Token": login_res["token"]}

            class _FakeTranscribeClient:
                def __init__(self, **_kwargs):
                    self.audio = SimpleNamespace(
                        transcriptions=SimpleNamespace(
                            create=lambda **kw: SimpleNamespace(
                                text="Take after breakfast with water."
                                if "note" in kw["file"][0]
                                else "Mark my morning medicine as taken"
                            )
                        )
                    )

            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}), patch.object(
                services, "OpenAI", side_effect=lambda **kw: _FakeTranscribeClient(**kw)
            ):
                dict_res = self.client.post(
                    "/api/pharmacist/dictate-note",
                    headers=headers,
                    files={"audio": ("note.webm", b"FAKEAUDIOBYTES", "audio/webm")},
                )
                self.assertEqual(dict_res.status_code, 200)
                self.assertEqual(dict_res.json()["text"], "Take after breakfast with water.")

                voice_res = self.client.post(
                    "/api/assistant/voice-intent",
                    headers={"X-Patient-Token": plan_res["plan_token"]},
                    data={"plan_id": plan_id, "device_type": "voice_assistant"},
                    files={"audio": ("query.webm", b"FAKEAUDIOBYTES", "audio/webm")},
                )
                self.assertEqual(voice_res.status_code, 200)
                vb = voice_res.json()
                self.assertEqual(vb["transcript"], "Mark my morning medicine as taken")
                self.assertEqual(vb["detected_intent"], "mark_taken")
                self.assertEqual(vb["detected_slot"], "morning")
                self.assertEqual(vb["schedule_state"]["slots"]["morning"]["status"], "taken")

        def test_oversized_image_downscale_and_adaption_cooldown_skip(self) -> None:
            # 1. Oversized 3200x2400 camera image must downscale to <=1600px while preserving aspect ratio
            big_img = Image.new("RGB", (3200, 2400), "white")
            buf = io.BytesIO()
            big_img.save(buf, format="JPEG")
            part = _prepare_image_part(buf.getvalue())
            resized = Image.open(io.BytesIO(part.inline_data.data))
            self.assertLessEqual(max(resized.size), 1600)
            self.assertEqual(resized.size, (1600, 1200))

            # 2. Dead Adaption endpoint enters cooldown and fast-falls back to Gemini Vision without re-parsing
            gem_item = DosingItem(
                raw_line="Tab Dolo 650mg 1-0-1 PC x5d",
                medicine_name="Dolo 650mg",
                pill_color="white",
                pill_shape="oval",
                morning_count=1,
                night_count=1,
                food_timing="after_food",
                duration_days=5,
                needs_pharmacist_review=False,
            )
            calls = {"n": 0}

            class _DeadOpenAI:
                def __init__(self, **_kwargs):
                    calls["n"] += 1
                    raise ConnectionError("tunnel down")

            with patch.dict(
                os.environ,
                {
                    "ADAPTION_API_KEY": "k",
                    "ADAPTION_BASE_URL": "https://dead-tunnel.example/v1",
                    "ADAPTION_MODEL_ID": "medchitra-rx-v1",
                },
            ), patch.object(
                services,
                "extract_structured_batch_with_gemini",
                return_value=(["Tab Dolo 650mg 1-0-1 PC x5d"], [gem_item]),
            ), patch.object(
                services, "OpenAI", side_effect=lambda **kw: _DeadOpenAI(**kw)
            ):
                lines1, items1, eng1, _ = services.extract_and_cross_verify(buf.getvalue())
                lines2, items2, eng2, _ = services.extract_and_cross_verify(buf.getvalue())

            self.assertEqual(calls["n"], 1)  # Second call skipped dead endpoint via cooldown!
            self.assertEqual(eng1, "gemini_vision")
            self.assertEqual(eng2, "gemini_vision")
            self.assertEqual(items1[0].medicine_name, "Dolo 650mg")
            self.assertEqual(items2[0].medicine_name, "Dolo 650mg")

        def test_local_hf_tts_modulation_disk_cache_and_colab_notebook(self) -> None:
            import json
            from pathlib import Path
            import numpy as np

            # 1. Verify analog voice modulation DSP shapes waveform cleanly without clipping
            sr = 16000
            t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
            raw_sig = 0.4 * np.sin(2 * np.pi * 240 * t) + 0.1 * np.sin(2 * np.pi * 7600 * t)
            mod = services.apply_analog_voice_modulation(
                raw_sig, sr, services.TTS_MODULATION_PRESETS["warm_caregiver"]
            )
            self.assertEqual(mod.shape, raw_sig.shape)
            self.assertFalse(np.isnan(mod).any())
            self.assertLessEqual(float(np.max(np.abs(mod))), 0.921)

            # 2. Verify hybrid router hits hf_mms_tts first, writes disk cache, and reuses disk cache
            plan_res = self.client.post(
                "/api/approve-plan",
                headers=self._pharm_headers(),
                json={
                    "language": "hi",
                    "items": [
                        {
                            "raw_line": "Tab Dolo 650mg 1-0-1 PC x5d",
                            "medicine_name": "Dolo 650mg",
                            "morning_count": 1,
                            "night_count": 1,
                            "food_timing": "after_food",
                            "duration_days": 5,
                            "needs_pharmacist_review": False,
                        }
                    ],
                },
            ).json()
            plan_id = plan_res["plan_id"]
            cache_dir = os.path.join(self.tmp.name, "hf_audio_cache")
            services._AUDIO_CACHE.clear()
            with patch.dict(
                os.environ,
                {
                    "CUSTOM_TTS_BASE_URL": "",
                    "HF_LOCAL_TTS_ENABLED": "true",
                    "MEDCHITRA_AUDIO_CACHE_DIR": cache_dir,
                },
            ), patch.object(
                services,
                "synthesize_with_hf_mms",
                return_value=(b"RIFFFAKEWAVE", {"duration_seconds": 1.2}),
            ) as mock_hf:
                r1 = self.client.get(
                    f"/api/device/voice-cue/{plan_id}/morning",
                    headers={"X-Patient-Token": plan_res["plan_token"]},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.headers.get("x-tts-provider"), "hf_mms_tts")
                self.assertIn("audio/wav", r1.headers.get("content-type", ""))
                self.assertEqual(mock_hf.call_count, 1)

                # Simulate server RAM cache clear -> must serve from persistent disk cache
                services._AUDIO_CACHE.clear()
                r2 = self.client.get(
                    f"/api/device/voice-cue/{plan_id}/morning",
                    headers={"X-Patient-Token": plan_res["plan_token"]},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.headers.get("x-tts-provider"), "hf_mms_tts_cached")
                self.assertEqual(mock_hf.call_count, 1)

            # 3. Verify Colab TTS trainer notebook structure
            nb_path = Path(__file__).resolve().parent.parent / "colab" / "medchitra_tts_trainer.ipynb"
            self.assertTrue(nb_path.exists())
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
            self.assertIn("ai4bharat/indic-parler-tts", src)
            self.assertIn("IndicVoices", src)
            self.assertIn("CUSTOM_TTS_BASE_URL", src)


class TestKaggleAndColab(unittest.TestCase):
    def test_kaggle_importer_extracts_cases_csv_labels_and_splits(self):
        import io
        import json
        import zipfile
        from pathlib import Path
        from unittest.mock import patch
        import import_kaggle_datasets
        import services
        from schemas import DosingItem

        # Build an in-memory ZIP mimicking a Kaggle dataset archive
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("labels.csv", "filename,medicine\nrx_01.png,Dolo 650mg\nrx_02.png,Azithral 500mg\n")
            zf.writestr("images/rx_01.png", b"\x89PNG\r\n\x1a\nFAKEPNG1")
            zf.writestr("images/rx_02.png", b"\x89PNG\r\n\x1a\nFAKEPNG2")
        zip_bytes = zip_buf.getvalue()

        class _FakeStreamResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_bytes(self, chunk_size=65536):
                yield zip_bytes

        sample_item = DosingItem(
            raw_line="Tab Dolo 650mg 1-0-1 PC x5d",
            medicine_name="Dolo 650mg",
            dosage_form="tablet",
            pill_color="white",
            pill_shape="oval",
            morning_count=1,
            afternoon_count=0,
            night_count=1,
            food_timing="after_food",
            duration_days=5,
            needs_pharmacist_review=False,
        )

        with tempfile.TemporaryDirectory() as tmp_dir, patch.dict(
            os.environ, {"KAGGLE_API_TOKEN": "KGAT_test_token"}
        ), patch.object(
            import_kaggle_datasets.httpx, "stream", return_value=_FakeStreamResp()
        ), patch.object(
            services,
            "extract_and_cross_verify",
            return_value=(["Tab Dolo 650mg 1-0-1 PC x5d"], [sample_item], "mock_ocr", {}),
        ):
            summary = import_kaggle_datasets.import_kaggle_cases(
                dataset_refs=["org/handwritten-rx"],
                samples_per_dataset=2,
                out_root=Path(tmp_dir),
                run_ocr=True,
            )

            self.assertEqual(summary["cases_imported"], 2)
            self.assertEqual(summary["training_rows_appended"], 2)
            self.assertEqual(summary["errors"], [])
            manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(manifest), 2)
            self.assertEqual(manifest[0]["kaggle_label_hint"], "Dolo 650mg")
            self.assertIsNotNone(summary["split_report"])
            self.assertEqual(summary["split_report"]["valid_rows"], 2)

    def test_colab_notebook_valid_json_and_matches_schema(self):
        import json
        from pathlib import Path

        nb_path = Path(__file__).resolve().parent.parent / "colab" / "medchitra_colab_trainer.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing Colab notebook at {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 8)
        all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("build_adaption_prompt", all_source)
        self.assertIn("needs_pharmacist_review", all_source)
        self.assertIn("rx_fewshot_seed.jsonl", all_source)
        self.assertIn("medchitra_real_train.jsonl", all_source)
        self.assertIn("inject_ocr_noise", all_source)

    def test_blur_gate_pii_redaction_and_encrypted_phi_ttl(self):
        import sqlite3
        from datetime import timedelta
        from PIL import ImageDraw
        import eval_suite
        import ocr_pipeline

        sharp_bytes = eval_suite._render_eval_rx(
            ["City Care Clinic", "Patient Name: R. Sharma", "Phone: 9876543210"],
            ["Tab Dolo 650mg 1-0-1 PC x 5 days"],
            blur=False,
        )
        blur_bytes = eval_suite._render_eval_rx(
            ["City Care Clinic"],
            ["Tab Dolo 650mg 1-0-1 PC x 5 days"],
            blur=True,
        )
        blank_img = Image.new("RGB", (300, 300), "white")
        blank_buf = io.BytesIO()
        blank_img.save(blank_buf, format="PNG")

        qc_sharp = ocr_pipeline.assess_image_readability(sharp_bytes)
        qc_blur = ocr_pipeline.assess_image_readability(blur_bytes)
        qc_blank = ocr_pipeline.assess_image_readability(blank_buf.getvalue())
        self.assertTrue(qc_sharp["readable"])
        self.assertFalse(qc_blur["readable"])
        self.assertTrue(qc_blur["is_blurry"])
        self.assertFalse(qc_blank["readable"])
        self.assertTrue(qc_blank["is_blank"])

        redacted_bytes, pii_rep = ocr_pipeline.redact_prescription_pii(sharp_bytes)
        self.assertGreaterEqual(pii_rep["redacted_boxes"], 1)
        redacted_lines, _ = ocr_pipeline.extract_lines_with_local_cv(redacted_bytes)
        joined_redacted = " ".join(redacted_lines).lower()
        self.assertNotIn("9876543210", joined_redacted)
        self.assertIn("dolo", joined_redacted)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ,
            {"MEDCHITRA_DB_PATH": os.path.join(tmp, "phi_test.db"), "MEDCHITRA_PHI_BUCKET_DIR": "", "PHI_S3_BUCKET": ""},
        ):
            try:
                db.init_db()
                db.create_prescription_request(
                    request_id="phi001",
                    status="uploaded",
                    image_data_url="data:image/png;base64,SECRET_RX_IMAGE",
                    extracted_lines=[],
                    parser_engine_used="manual",
                    draft_items=[],
                    language="en",
                    slot_times={"morning": "08:00", "afternoon": "13:00", "evening": "18:00", "night": "21:00"},
                )
                # Raw SQLite row must store encrypted ciphertext, not plaintext base64
                conn = sqlite3.connect(os.environ["MEDCHITRA_DB_PATH"])
                raw_stored = conn.execute(
                    "SELECT image_data_url FROM prescription_requests WHERE request_id = 'phi001'"
                ).fetchone()[0]
                conn.close()
                self.assertTrue(raw_stored.startswith("enc:fernet:"))
                self.assertNotIn("SECRET_RX_IMAGE", raw_stored)

                loaded = db.get_prescription_request("phi001")
                self.assertEqual(loaded["image_data_url"], "data:image/png;base64,SECRET_RX_IMAGE")

                # Auto-TTL purge removes expired image data
                purged = db.purge_expired_request_images(now=datetime.now() + timedelta(hours=30))
                self.assertEqual(purged, 1)
                loaded_after = db.get_prescription_request("phi001")
                self.assertIsNone(loaded_after["image_data_url"])
            finally:
                os.environ.pop("MEDCHITRA_DB_PATH", None)

    def test_fts5_catalog_safety_half_ml_weekly_ics_and_eval_suite(self):
        import drug_catalog
        import eval_suite
        import main as app_main
        from fastapi.testclient import TestClient
        from schemas import DosingItem

        with tempfile.TemporaryDirectory() as tmp:
            import security

            os.environ["MEDCHITRA_DB_PATH"] = os.path.join(tmp, "upgrades_test.db")
            os.environ["MEDCHITRA_DATASET_DIR"] = os.path.join(tmp, "datasets")
            os.environ["MEDCHITRA_PHI_KEY_FILE"] = os.path.join(tmp, ".phi.key")
            os.environ["MEDCHITRA_SIGNING_KEY_FILE"] = os.path.join(tmp, ".sig.key")
            os.environ["MEDCHITRA_PHARM_ADMIN_PASSWORD"] = "test-secret-key"
            security.rate_limiter.clear()
            db.clear_pharmacist_sessions()
            try:
                client = TestClient(app_main.app)
                pharm_login = client.post(
                    "/api/pharmacist/login",
                    json={"username": "ananya.rao", "password": "test-secret-key"},
                )
                pharm_headers = {"X-Pharmacist-Token": pharm_login.json()["token"]}

                # 1. Offline SQLite FTS5 drug catalog lookup (<5ms)
                dolo = drug_catalog.lookup_drug("Dolo 650mg")
                self.assertIsNotNone(dolo)
                self.assertEqual(dolo["canonical_salt"], "paracetamol")
                search_res = client.get("/api/drugs/search?q=methotrexate")
                self.assertEqual(search_res.status_code, 200)
                self.assertEqual(search_res.json()["results"][0]["canonical_salt"], "methotrexate")

                # 2. Clinical safety checks catch weekly Methotrexate & Clopidogrel+Omeprazole
                unsafe_items = [
                    DosingItem(
                        raw_line="Tab Methotrexate 15mg OD PC x 30d",
                        medicine_name="Methotrexate 15mg",
                        morning_count=1,
                        food_timing="after_food",
                        duration_days=30,
                        needs_pharmacist_review=False,
                    ),
                    DosingItem(
                        raw_line="Tab Clopidogrel 75mg OD PC x 30d",
                        medicine_name="Clopidogrel 75mg",
                        morning_count=1,
                        food_timing="after_food",
                        duration_days=30,
                        needs_pharmacist_review=False,
                    ),
                    DosingItem(
                        raw_line="Cap Omez 20mg 1-0-0 AC x 30d",
                        medicine_name="Omez 20mg",
                        dosage_form="capsule",
                        morning_count=1,
                        food_timing="before_food",
                        duration_days=30,
                        needs_pharmacist_review=False,
                    ),
                ]
                flagged, warnings = services.run_clinical_safety_checks(unsafe_items)
                self.assertTrue(all(it.needs_pharmacist_review for it in flagged))
                warn_types = {w["type"] for w in warnings}
                self.assertIn("weekly_schedule_risk", warn_types)
                self.assertIn("drug_interaction", warn_types)

                # 3. Half-pill, mL syrup, weekly_days, .ics calendar & reminder dispatch
                plan_res = client.post(
                    "/api/approve-plan",
                    headers=pharm_headers,
                    json={
                        "language": "hi",
                        "timezone": "Asia/Kolkata",
                        "items": [
                            {
                                "raw_line": "Tab Alprax 0.25mg 1/2 tab HS",
                                "medicine_name": "Alprax 0.25mg",
                                "dosage_form": "tablet",
                                "pill_color": "white",
                                "pill_shape": "oval",
                                "morning_count": 0,
                                "afternoon_count": 0,
                                "night_count": 1,
                                "dose_numerator": 1,
                                "dose_denominator": 2,
                                "food_timing": "after_food",
                                "duration_days": 5,
                                "needs_pharmacist_review": False,
                            },
                            {
                                "raw_line": "Syp Zincovit 5 mL OD PC x 5d",
                                "medicine_name": "Zincovit",
                                "dosage_form": "syrup",
                                "pill_color": "orange",
                                "pill_shape": "other",
                                "morning_count": 1,
                                "dose_amount_ml": 5.0,
                                "food_timing": "after_food",
                                "duration_days": 5,
                                "needs_pharmacist_review": False,
                            },
                        ],
                    },
                ).json()
                plan_id = plan_res["plan_id"]
                plan_headers = {"X-Patient-Token": plan_res["plan_token"]}
                zw = client.get(f"/api/device/zero-word/{plan_id}", headers=plan_headers).json()
                self.assertEqual(zw["slots"]["night"]["groups"][0]["dose_denominator"], 2)
                self.assertEqual(zw["slots"]["morning"]["groups"][0]["dose_amount_ml"], 5.0)

                ics_res = client.get(f"/api/patient-plan/{plan_id}/calendar.ics", headers=plan_headers)
                self.assertEqual(ics_res.status_code, 200)
                self.assertIn("BEGIN:VCALENDAR", ics_res.text)
                self.assertIn("BEGIN:VALARM", ics_res.text)

                sub_res = client.post(
                    f"/api/patient-plan/{plan_id}/push-subscribe",
                    headers=plan_headers,
                    json={"endpoint": "https://push.example/sub/abc", "whatsapp_number": "+919999999999"},
                )
                self.assertEqual(sub_res.status_code, 200)
                rem_res = client.post(f"/api/patient-plan/{plan_id}/check-reminders", headers=plan_headers)
                self.assertEqual(rem_res.status_code, 200)
                self.assertEqual(rem_res.json()["subscription_count"], 1)

                # 4. Evaluation harness achieves 0% false-negative safety rate
                ev = eval_suite.evaluate_suite()
                self.assertEqual(ev["metrics"]["false_negative_safety_rate_pct"], 0.0)
                self.assertTrue(ev["metrics"]["blur_gate_caught_blurry"])
                self.assertEqual(ev["metrics"]["line_recall_pct"], 100.0)
            finally:
                os.environ.pop("MEDCHITRA_DB_PATH", None)
                os.environ.pop("MEDCHITRA_DATASET_DIR", None)
                os.environ.pop("MEDCHITRA_PHI_KEY_FILE", None)
                os.environ.pop("MEDCHITRA_SIGNING_KEY_FILE", None)
                os.environ.pop("MEDCHITRA_PHARM_ADMIN_PASSWORD", None)


class TestExpandedAIArchitecture(unittest.TestCase):
    def test_true_dual_vision_catches_hallucination_and_drop(self) -> None:
        import eval_suite
        import services

        # Render a crisp synthetic Rx >= 120px so parallel pixel OCR runs on redacted image
        img_bytes = eval_suite._render_eval_rx(
            ["Apex Clinic", "Patient Name: R. Kumar"],
            ["Tab Azithral 500mg 1-0-0 PC x 3 days", "Tab Dolo 650mg 1-0-1 PC x 5 days"],
        )

        # Mock Gemini Vision to hallucinate "Ambroxol 30mg" and drop Dolo 650mg
        hallucinated = [
            DosingItem(
                raw_line="Tab Ambroxol 30mg 1-0-0 PC x 3 days",
                medicine_name="Ambroxol 30mg",
                dosage_form="tablet",
                pill_color="white",
                pill_shape="round",
                morning_count=1,
                afternoon_count=0,
                evening_count=0,
                night_count=0,
                food_timing="after_food",
                duration_days=3,
                needs_pharmacist_review=False,
            )
        ]

        # Build minimal fake raw Gemini batch output matching 1 hallucinated drug
        with (
            patch.object(services, "extract_structured_batch_with_gemini", return_value=(["Tab Ambroxol 30mg 1-0-0 PC x 3 days"], hallucinated)),
            patch.object(services, "enrich_pill_appearance_via_web", side_effect=lambda items: (items, 0)),
            patch.object(services, "resolve_disagreement_with_openai_vision", side_effect=lambda _b, items, summ, **_kw: (items, summ)),
            patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key", "ADAPTION_BASE_URL": ""}, clear=False),
        ):
            _lines, final_items, _engine, summary = services.extract_and_cross_verify(img_bytes)

        self.assertTrue(summary["dual_vision_independent"])
        px = summary.get("pixel_cross_check") or {}
        self.assertGreaterEqual(px.get("pixel_lines_count", 0), 2)
        self.assertEqual(px.get("status"), "disagreement_detected")
        self.assertGreater(summary.get("mismatch_count", 0), 0)
        self.assertIn("Ambroxol 30mg", px.get("unmatched_vision_items") or [])
        self.assertGreaterEqual(len(px.get("missed_by_vision") or []), 2)
        self.assertTrue(any(item.needs_pharmacist_review for item in final_items))

    def test_expanded_fts5_catalog_fdc_fuzzy_and_interactions(self) -> None:
        import clinical_audit
        import drug_catalog

        with tempfile.TemporaryDirectory() as tmp_cat, patch.dict(
            os.environ, {"MEDCHITRA_CATALOG_DB_PATH": os.path.join(tmp_cat, "cat_test.db")}
        ):
            self._run_catalog_and_interaction_assertions(clinical_audit, drug_catalog)

    def _run_catalog_and_interaction_assertions(self, clinical_audit, drug_catalog) -> None:
        drug_catalog.init_drug_catalog(force_rebuild=True)
        stats = drug_catalog.catalog_stats()
        self.assertGreaterEqual(stats["canonical_entries"], 170)
        self.assertGreaterEqual(stats["brand_aliases"], 550)
        self.assertGreaterEqual(stats["interaction_rules"], 16)

        # Syrups, drops, inhalers, topicals/sachets now resolve in catalog
        for brand in ("Cremaffin", "Candibiotic", "Betadine", "Volini", "Duolin", "Econorm"):
            self.assertIsNotNone(drug_catalog.lookup_drug(brand), f"Missing catalog hit for {brand}")

        # Parser fixes: duration strength immunity, inhaler puff count, thyroid before-breakfast fasting
        import ocr_pipeline
        mox = ocr_pipeline.parse_line_with_rules("Mox 500mg capsule PO q8h after meals x 5d")
        self.assertEqual(mox.duration_days, 5)
        inh = ocr_pipeline.parse_line_with_rules("MDI Budecort 200 Inhaler 2 puffs BD x 30 days")
        self.assertEqual((inh.morning_count, inh.afternoon_count, inh.night_count), (1, 0, 1))
        thy = ocr_pipeline.parse_line_with_rules("Tab Thyronorm 100mcg 1 - 0 - 0 30min before breakfast x 30d")
        self.assertEqual(thy.food_timing, "empty_stomach")
        dup = ocr_pipeline.parse_line_with_rules("Syp Duphalac Syrup 5ml BD daily x 1O days")
        self.assertEqual(dup.duration_days, 10)
        self.assertEqual(dup.medicine_name, "Duphalac Syrup")
        lat_sig = ocr_pipeline.parse_line_with_rules("Cap Amoxicillin 500mg Sig: i cap PO tid #21")
        self.assertEqual(lat_sig.duration_days, 7)
        self.assertEqual(lat_sig.medicine_name, "Amoxicillin 500mg")
        ocr_o = ocr_pipeline.parse_line_with_rules("Tab Bacmax 5O0mg 1-0-1 x 5 days")
        self.assertEqual(ocr_o.medicine_name, "Bacmax 500mg")

        # OCR typo fuzzy matching + Kaggle South Asian brand resolution
        typo_hit = drug_catalog.lookup_drug("Paracetmol 500mg")
        self.assertIsNotNone(typo_hit)
        self.assertEqual(typo_hit["canonical_salt"], "paracetamol")

        napa_hit = drug_catalog.lookup_drug("Napa 500mg")
        self.assertIsNotNone(napa_hit)
        self.assertEqual(napa_hit["canonical_salt"], "paracetamol")

        sergel_hit = drug_catalog.lookup_drug("Sergel 20mg")
        self.assertIsNotNone(sergel_hit)
        self.assertEqual(sergel_hit["canonical_salt"], "esomeprazole")

        # FDC hidden active ingredient check: Dolo 650mg + Combiflam (Ibuprofen + Paracetamol)
        fdc_items = [
            DosingItem(
                raw_line="Tab Dolo 650mg 1-0-1 PC x 5 days",
                medicine_name="Dolo 650mg",
                dosage_form="tablet",
                morning_count=1,
                afternoon_count=0,
                night_count=1,
                food_timing="after_food",
                duration_days=5,
                needs_pharmacist_review=False,
            ),
            DosingItem(
                raw_line="Tab Combiflam 1-0-1 PC x 5 days",
                medicine_name="Combiflam",
                dosage_form="tablet",
                morning_count=1,
                afternoon_count=0,
                night_count=1,
                food_timing="after_food",
                duration_days=5,
                needs_pharmacist_review=False,
            ),
        ]
        checked_fdc, fdc_warnings = clinical_audit.run_clinical_safety_checks(fdc_items)
        self.assertTrue(all(x.needs_pharmacist_review for x in checked_fdc))
        self.assertTrue(
            any(
                w.get("type") == "duplicate_ingredient" and "paracetamol" in w.get("message", "").lower()
                for w in fdc_warnings
            )
        )

        # Expanded interaction rules: Clopidogrel + Esomeprazole
        ddi_items = [
            DosingItem(
                raw_line="Tab Clopidogrel 75mg OD PC x 30d",
                medicine_name="Clopidogrel 75mg",
                dosage_form="tablet",
                morning_count=1,
                food_timing="after_food",
                duration_days=30,
            ),
            DosingItem(
                raw_line="Cap Sergel 20mg OD AC x 30d",
                medicine_name="Sergel 20mg",
                dosage_form="capsule",
                morning_count=1,
                food_timing="before_food",
                duration_days=30,
            ),
        ]
        _, ddi_warnings = clinical_audit.run_clinical_safety_checks(ddi_items)
        self.assertTrue(
            any(
                w.get("type") == "drug_interaction"
                and "clopidogrel" in w.get("message", "").lower()
                and "esomeprazole" in w.get("message", "").lower()
                for w in ddi_warnings
            )
        )

    def test_expanded_datasets_qc_and_zero_leakage(self) -> None:
        import json
        import re
        from pathlib import Path
        import validate_and_split

        ds_dir = Path(__file__).resolve().parent / "datasets"
        seed_rows = [json.loads(l) for l in (ds_dir / "rx_fewshot_seed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(seed_rows), 50)

        def _load_and_validate(fname: str):
            raw_lines = [l for l in (ds_dir / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
            keys = set()
            forms = set()
            for raw in raw_lines:
                ocr_txt, target, err = validate_and_split.validate_row(raw)
                self.assertIsNone(err, f"{fname} invalid row: {err}")
                assert ocr_txt is not None and target is not None
                keys.add(re.sub(r"\s+", " ", ocr_txt.strip().lower()))
                forms.add(target["dosage_form"])
            return raw_lines, keys, forms

        all_rows, _, _ = _load_and_validate("medchitra_real.jsonl")
        tr_rows, tr_keys, _ = _load_and_validate("medchitra_real_train.jsonl")
        va_rows, va_keys, va_forms = _load_and_validate("medchitra_real_val.jsonl")
        te_rows, te_keys, te_forms = _load_and_validate("medchitra_real_test.jsonl")

        self.assertGreaterEqual(len(all_rows), 2000)
        self.assertGreaterEqual(len(tr_rows), 1500)
        self.assertGreaterEqual(len(va_rows), 200)
        self.assertGreaterEqual(len(te_rows), 200)
        self.assertEqual(len(tr_keys & va_keys), 0)
        self.assertEqual(len(tr_keys & te_keys), 0)
        self.assertEqual(len(va_keys & te_keys), 0)
        self.assertEqual(va_forms, {"tablet", "capsule", "syrup", "drops", "injection", "inhaler", "other"})
        self.assertEqual(te_forms, {"tablet", "capsule", "syrup", "drops", "injection", "inhaler", "other"})


class TestSecurityPrivacyAndCompliance(unittest.TestCase):
    def setUp(self) -> None:
        import security
        import main as app_main

        self.tmp = tempfile.TemporaryDirectory()
        os.environ["MEDCHITRA_DB_PATH"] = os.path.join(self.tmp.name, "sec_test.db")
        os.environ["MEDCHITRA_DATASET_DIR"] = os.path.join(self.tmp.name, "datasets")
        os.environ["MEDCHITRA_PHI_KEY_FILE"] = os.path.join(self.tmp.name, ".phi.key")
        os.environ["MEDCHITRA_SIGNING_KEY_FILE"] = os.path.join(self.tmp.name, ".sig.key")
        os.environ["MEDCHITRA_PHARM_ADMIN_PASSWORD"] = "StrongPharmPass!99"
        security.rate_limiter.clear()
        db.clear_pharmacist_sessions()
        self.client = TestClient(app_main.app)

    def tearDown(self) -> None:
        for k in (
            "MEDCHITRA_DB_PATH",
            "MEDCHITRA_DATASET_DIR",
            "MEDCHITRA_PHI_KEY_FILE",
            "MEDCHITRA_SIGNING_KEY_FILE",
            "MEDCHITRA_PHARM_ADMIN_PASSWORD",
        ):
            os.environ.pop(k, None)
        self.tmp.cleanup()

    def test_zero_plaintext_phi_capability_tokens_pin_and_security_headers(self) -> None:
        import sqlite3
        import eval_suite

        img_bytes = eval_suite._render_eval_rx(
            ["Apollo Clinic", "Patient Name: R. Sharma", "Phone: 9876543210"],
            ["Tab Dolo 650mg 1-0-1 PC x 5 days"],
        )

        # 1. Missing informed consent rejected (422)
        no_consent = self.client.post(
            "/api/requests/upload",
            files={"file": ("rx.png", img_bytes, "image/png")},
            data={"language": "en", "consent_accepted": "false"},
        )
        self.assertEqual(no_consent.status_code, 422)

        # 2. Upload with consent & caregiver PIN in 100% offline privacy mode
        up = self.client.post(
            "/api/requests/upload",
            files={"file": ("rx.png", img_bytes, "image/png")},
            data={
                "language": "en",
                "patient_note": "Patient Name: Rahul Sharma, Phone: 9876543210, allergic to sulfa",
                "consent_accepted": "true",
                "cloud_ai_consent": "false",
                "pin": "4321",
            },
        )
        self.assertEqual(up.status_code, 200)
        body = up.json()
        req_id = body["request_id"]
        req_tok = body["request_token"]
        self.assertTrue(req_id.startswith("req_") and len(req_id) >= 20)
        self.assertEqual(up.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(up.headers.get("x-frame-options"), "DENY")
        self.assertEqual(up.headers.get("referrer-policy"), "no-referrer")
        self.assertIn("no-store", up.headers.get("cache-control", ""))

        # 3. Verify raw SQLite stores zero plaintext PHI (image + patient_note are Fernet-encrypted)
        conn = sqlite3.connect(os.environ["MEDCHITRA_DB_PATH"])
        row = conn.execute(
            "SELECT image_data_url, patient_note, pin_hash FROM prescription_requests WHERE request_id = ?",
            (req_id,),
        ).fetchone()
        conn.close()
        self.assertTrue(row[0].startswith("enc:fernet:"))
        self.assertNotIn("base64", row[0])
        self.assertTrue(row[1].startswith("enc:fernet:"))
        self.assertNotIn("Rahul", row[1])
        self.assertIsNotNone(row[2])

        # 4. Unauthenticated request/plan access without token or PIN MUST fail (401)
        self.assertEqual(self.client.get(f"/api/requests/{req_id}").status_code, 401)
        self.assertEqual(self.client.get(f"/api/requests/{req_id}?token=forged").status_code, 401)
        self.assertEqual(self.client.get(f"/api/requests/{req_id}", headers={"X-Patient-Token": req_tok}).status_code, 200)
        self.assertEqual(self.client.get(f"/api/requests/{req_id}", headers={"X-Caregiver-Pin": "4321"}).status_code, 200)
        self.assertEqual(self.client.get(f"/api/requests/{req_id}", headers={"X-Caregiver-Pin": "9999"}).status_code, 401)

    def test_cors_blocks_untrusted_origins_and_pharmacist_auth_lockout_and_roles(self) -> None:
        # Untrusted origin must NOT receive Access-Control-Allow-Origin: *
        evil_res = self.client.get("/health", headers={"Origin": "https://evil.example"})
        self.assertEqual(evil_res.status_code, 200)
        self.assertIsNone(evil_res.headers.get("access-control-allow-origin"))

        # Trusted localhost origin allowed cleanly
        ok_res = self.client.get("/health", headers={"Origin": "http://127.0.0.1:8000"})
        self.assertEqual(ok_res.headers.get("access-control-allow-origin"), "http://127.0.0.1:8000")

        # 5 wrong login attempts trigger account lockout (423)
        for idx in range(5):
            r = self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": f"bad-pass-{idx}"},
            )
            expected_code = 423 if idx == 4 else 401
            self.assertEqual(r.status_code, expected_code)

        # Even valid password rejected while locked (423), until cleared/unlocked
        locked = self.client.post(
            "/api/pharmacist/login",
            json={"username": "ananya.rao", "password": "StrongPharmPass!99"},
        )
        self.assertEqual(locked.status_code, 423)

        # Reset lockout via DB for admin test
        with db.get_connection() as conn:
            conn.execute("UPDATE pharmacist_accounts SET failed_attempts = 0, locked_until = NULL")

        admin_login = self.client.post(
            "/api/pharmacist/login",
            json={"username": "ananya.rao", "password": "StrongPharmPass!99"},
        )
        self.assertEqual(admin_login.status_code, 200)
        admin_hdrs = {"X-Pharmacist-Token": admin_login.json()["token"]}

        # Invalid license ID format rejected (422)
        bad_acct = self.client.post(
            "/api/pharmacist/accounts",
            headers=admin_hdrs,
            json={
                "username": "fake.user",
                "password": "ValidPassword123",
                "name": "Fake User",
                "qualification": "B.Pharm",
                "license_id": "FAKE123",
            },
        )
        self.assertEqual(bad_acct.status_code, 422)

        # Provision non-admin pharmacist with valid council license & verify RBAC (cannot create admin users)
        good_acct = self.client.post(
            "/api/pharmacist/accounts",
            headers=admin_hdrs,
            json={
                "username": "meera.nair",
                "password": "MeeraStrongPass!1",
                "name": "Dr. Meera Nair",
                "qualification": "M.Pharm, Pharm.D",
                "license_id": "RPH-KA-77120",
                "role": "pharmacist",
            },
        )
        self.assertEqual(good_acct.status_code, 200)
        meera_login = self.client.post(
            "/api/pharmacist/login",
            json={"username": "meera.nair", "password": "MeeraStrongPass!1"},
        ).json()
        meera_hdrs = {"X-Pharmacist-Token": meera_login["token"]}
        rbac_deny = self.client.post(
            "/api/pharmacist/accounts",
            headers=meera_hdrs,
            json={
                "username": "other.pharm",
                "password": "OtherStrongPass!1",
                "name": "Other Pharm",
                "qualification": "B.Pharm",
                "license_id": "RPH-MH-88123",
            },
        )
        self.assertEqual(rbac_deny.status_code, 403)

        # Logout revokes SQLite session immediately
        out = self.client.post("/api/pharmacist/logout", headers=meera_hdrs)
        self.assertEqual(out.status_code, 200)
        self.assertEqual(self.client.get("/api/pharmacist/queue", headers=meera_hdrs).status_code, 401)

    def test_zero_cloud_mode_phi_scrubbing_audit_chain_and_dpdp_erasure(self) -> None:
        import eval_suite
        import security

        # 1. PII scrubbing strips personal details while preserving drug dosages
        raw_ctx = "Patient Name: Sita Verma, DOB: 12/04/1958, Phone: +91 9811122334, Email: sita@example.com, takes Metformin 500mg and Dolo 650mg"
        scrubbed, cnt = security.scrub_text_phi(raw_ctx)
        self.assertGreaterEqual(cnt, 4)
        self.assertNotIn("Sita Verma", scrubbed)
        self.assertNotIn("9811122334", scrubbed)
        self.assertNotIn("sita@example.com", scrubbed)
        self.assertIn("500mg", scrubbed)
        self.assertIn("650mg", scrubbed)

        # 2. Public compliance notice reports non-SaMD CDS & retention framing
        notice = self.client.get("/api/compliance/notice").json()
        self.assertIn("Non-SaMD", notice["classification"])
        self.assertTrue(notice["cloud_ai_posture"]["offline_zero_cloud_mode_supported"])

        # 3. With cloud_ai_consent=false, external Gemini/OpenAI must NEVER be called even if keys set
        img_bytes = eval_suite._render_eval_rx(
            ["Metro Clinic", "Patient Name: A. Singh"],
            ["Tab Dolo 650mg 1-0-1 PC x 5 days"],
        )
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "fake-gem", "OPENAI_API_KEY": "fake-oai"}),
            patch.object(services, "extract_structured_batch_with_gemini") as mock_gem,
            patch.object(services, "resolve_disagreement_with_openai_vision") as mock_oai,
        ):
            up = self.client.post(
                "/api/requests/upload",
                files={"file": ("rx.png", img_bytes, "image/png")},
                data={"language": "en", "consent_accepted": "true", "cloud_ai_consent": "false"},
            )
            mock_gem.assert_not_called()
            mock_oai.assert_not_called()

        self.assertEqual(up.status_code, 200)
        req_id = up.json()["request_id"]
        req_tok = up.json()["request_token"]

        # Approve request, verify capability-gated plan access & compliance hash chain, then DPDP erase
        admin_hdrs = {
            "X-Pharmacist-Token": self.client.post(
                "/api/pharmacist/login",
                json={"username": "ananya.rao", "password": "StrongPharmPass!99"},
            ).json()["token"]
        }
        approve = self.client.post(
            f"/api/pharmacist/requests/{req_id}/approve",
            headers=admin_hdrs,
            json={
                "language": "en",
                "items": [
                    {
                        "raw_line": "Tab Dolo 650mg 1-0-1 PC x 5 days",
                        "medicine_name": "Dolo 650mg",
                        "morning_count": 1,
                        "night_count": 1,
                        "food_timing": "after_food",
                        "duration_days": 5,
                        "needs_pharmacist_review": False,
                    }
                ],
            },
        )
        self.assertEqual(approve.status_code, 200)
        plan_id = approve.json()["plan"]["plan_id"]
        plan_tok = approve.json()["plan"]["plan_token"]

        # Compliance report checks zero plaintext PHI & valid immutable audit hash chain
        comp = self.client.get("/api/pharmacist/compliance-report", headers=admin_hdrs).json()
        self.assertTrue(comp["phi_encryption_at_rest"]["zero_plaintext_phi"])
        self.assertTrue(comp["auth_and_audit"]["audit_chain"]["valid"])
        self.assertGreaterEqual(comp["auth_and_audit"]["audit_chain"]["checked_entries"], 3)

        # Unauthenticated DELETE fails (401); authenticated patient token DELETE wipes everything cleanly
        self.assertEqual(self.client.delete(f"/api/patient-plan/{plan_id}").status_code, 401)
        erased = self.client.delete(
            f"/api/patient-plan/{plan_id}",
            headers={"X-Patient-Token": plan_tok},
        )
        self.assertEqual(erased.status_code, 200)
        self.assertEqual(erased.json()["deleted_plans"], 1)
        self.assertEqual(
            self.client.get(f"/api/patient-plan/{plan_id}", headers={"X-Patient-Token": plan_tok}).status_code,
            404,
        )
        self.assertEqual(
            self.client.get(f"/api/requests/{req_id}", headers={"X-Patient-Token": req_tok}).status_code,
            404,
        )


class TestProductionScalePillars(unittest.TestCase):
    """Verify Blister/QR Stickers, Idempotent Reminders + IVR Webhook, ABDM HPR Gate, Envelope PHI & FTS5 Trigram."""

    def setUp(self) -> None:
        from fastapi.testclient import TestClient
        import db
        import main as app_main
        import security

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env_keys = (
            "MEDCHITRA_DB_PATH",
            "MEDCHITRA_DATASET_DIR",
            "MEDCHITRA_PHI_KEY_FILE",
            "MEDCHITRA_SIGNING_KEY_FILE",
            "MEDCHITRA_PHI_BUCKET_DIR",
            "MEDCHITRA_PHARM_ADMIN_PASSWORD",
            "MEDCHITRA_WEBHOOK_SECRET",
            "MEDCHITRA_STRICT_KYC",
        )
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in env_keys])
        os.environ["MEDCHITRA_DB_PATH"] = os.path.join(self.tmp.name, "prod_scale.db")
        os.environ["MEDCHITRA_DATASET_DIR"] = os.path.join(self.tmp.name, "datasets")
        os.environ["MEDCHITRA_PHI_KEY_FILE"] = os.path.join(self.tmp.name, ".phi.key")
        os.environ["MEDCHITRA_SIGNING_KEY_FILE"] = os.path.join(self.tmp.name, ".sig.key")
        os.environ["MEDCHITRA_PHI_BUCKET_DIR"] = os.path.join(self.tmp.name, "phi_bucket")
        os.environ["MEDCHITRA_PHARM_ADMIN_PASSWORD"] = "StrongPharmPass!99"
        os.environ["MEDCHITRA_WEBHOOK_SECRET"] = "test-ivr-hmac-secret"
        security.rate_limiter.clear()
        db.clear_pharmacist_sessions()
        self.client = TestClient(app_main.app)

    def tearDown(self) -> None:
        pass

    def test_blister_stickers_idempotent_reminders_and_ivr_dtmf(self) -> None:
        import asyncio
        from datetime import datetime
        import reminder_worker

        tok = self.client.post(
            "/api/pharmacist/login",
            json={"username": "ananya.rao", "password": "StrongPharmPass!99"},
        ).json()["token"]
        hdrs = {"X-Pharmacist-Token": tok}

        tiny_thumb = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA=="
        plan_res = self.client.post(
            "/api/approve-plan",
            headers=hdrs,
            json={
                "language": "hi",
                "timezone": "Asia/Kolkata",
                "items": [
                    {
                        "raw_line": "Tab Metoprolol 50mg 1-0-1 PC",
                        "medicine_name": "Metoprolol 50mg",
                        "pill_color": "white",
                        "pill_shape": "round",
                        "morning_count": 1,
                        "night_count": 1,
                        "food_timing": "after_food",
                        "blister_thumb_url": tiny_thumb,
                        "package_visual_tag": "Silver Foil Strip",
                        "needs_pharmacist_review": False,
                    }
                ],
            },
        )
        self.assertEqual(plan_res.status_code, 200)
        plan_id = plan_res.json()["plan_id"]
        plan_tok = plan_res.json()["plan_token"]

        # 1. Blister thumbnail appears in Zero-Word patient view
        zw = self.client.get(f"/api/device/zero-word/{plan_id}", headers={"X-Patient-Token": plan_tok}).json()
        self.assertEqual(zw["slots"]["morning"]["groups"][0]["blister_thumb_url"], tiny_thumb)
        self.assertEqual(zw["slots"]["morning"]["groups"][0]["package_visual_tag"], "Silver Foil Strip")

        # 2. Printable Color-Dot QR Strip Stickers SVG
        svg_res = self.client.get(f"/api/patient-plan/{plan_id}/stickers.svg", headers={"X-Patient-Token": plan_tok})
        self.assertEqual(svg_res.status_code, 200)
        self.assertIn("image/svg+xml", svg_res.headers.get("content-type", ""))
        self.assertIn("#F59E0B", svg_res.text)
        self.assertIn("Metoprolol 50mg", svg_res.text)

        # 3. Omnichannel push + whatsapp subscribe and idempotent dispatch at 08:05
        self.client.post(
            f"/api/patient-plan/{plan_id}/push-subscribe",
            headers={"X-Patient-Token": plan_tok},
            json={"endpoint": "https://push.local/dev1", "channel": "webpush"},
        )
        self.client.post(
            f"/api/patient-plan/{plan_id}/push-subscribe",
            headers={"X-Patient-Token": plan_tok},
            json={"endpoint": "whatsapp:+919876543210", "channel": "whatsapp", "whatsapp_number": "+919876543210"},
        )
        morning_due_dt = datetime(2026, 12, 16, 8, 5, 0)
        first_run = asyncio.run(reminder_worker.run_reminder_dispatch_cycle(now=morning_due_dt, plan_id_filter=plan_id))
        self.assertEqual(first_run["dispatched_count"], 2)
        second_run = asyncio.run(reminder_worker.run_reminder_dispatch_cycle(now=morning_due_dt, plan_id_filter=plan_id))
        self.assertEqual(second_run["dispatched_count"], 0)
        self.assertEqual(second_run["skipped_duplicates"], 2)

        hist = self.client.get(
            f"/api/patient-plan/{plan_id}/reminders/history",
            headers={"X-Patient-Token": plan_tok},
        ).json()
        self.assertEqual(len(hist["dispatches"]), 2)

        # 4. Signed IVR DTMF callback (rejects missing secret; Digits=1 records 'taken')
        bad_ivr = self.client.post(f"/api/webhooks/ivr/dtmf?plan_id={plan_id}&slot=morning&Digits=1")
        self.assertEqual(bad_ivr.status_code, 403)
        good_ivr = self.client.post(
            f"/api/webhooks/ivr/dtmf?plan_id={plan_id}&slot=morning&Digits=1",
            headers={"X-MedChitra-Webhook-Secret": "test-ivr-hmac-secret"},
        )
        self.assertEqual(good_ivr.status_code, 200)
        self.assertIn("<Response><Say>", good_ivr.text)
        plan_after = self.client.get(f"/api/patient-plan/{plan_id}", headers={"X-Patient-Token": plan_tok}).json()
        self.assertEqual(plan_after["adherence"]["morning"]["status"], "taken")

    def test_hpr_kyc_gate_and_envelope_phi_object_lifecycle(self) -> None:
        import sqlite3
        import eval_suite

        os.environ["MEDCHITRA_STRICT_KYC"] = "true"
        admin_tok = self.client.post(
            "/api/pharmacist/login",
            json={"username": "ananya.rao", "password": "StrongPharmPass!99"},
        ).json()["token"]
        admin_hdrs = {"X-Pharmacist-Token": admin_tok}

        # Create pharmacist without ABDM HPR ID -> pending_kyc under strict KYC
        created = self.client.post(
            "/api/pharmacist/accounts",
            headers=admin_hdrs,
            json={
                "username": "ravi.kulkarni",
                "password": "PharmUserPass!22",
                "name": "Ravi Kulkarni",
                "qualification": "B.Pharm",
                "license_id": "RPH-MH-90211",
                "council_registry": "PCI-MH",
            },
        )
        self.assertEqual(created.status_code, 200)
        self.assertEqual(created.json()["account"]["verification_status"], "pending_kyc")

        # Pending pharmacist cannot approve prescriptions (403)
        ravi_tok = self.client.post(
            "/api/pharmacist/login",
            json={"username": "ravi.kulkarni", "password": "PharmUserPass!22"},
        ).json()["token"]
        blocked = self.client.post(
            "/api/approve-plan",
            headers={"X-Pharmacist-Token": ravi_tok},
            json={
                "language": "en",
                "items": [{"medicine_name": "Dolo 650", "morning_count": 1}],
            },
        )
        self.assertEqual(blocked.status_code, 403)

        # Admin verifies Ravi via ABDM HPR ID -> login refreshed -> clinical approve succeeds
        ver = self.client.post(
            "/api/pharmacist/accounts/ravi.kulkarni/verify-hpr",
            headers=admin_hdrs,
            data={"hpr_id": "12-3456-7890-1234"},
        )
        self.assertEqual(ver.status_code, 200)
        self.assertEqual(ver.json()["account"]["verification_status"], "verified")

        ravi_tok2 = self.client.post(
            "/api/pharmacist/login",
            json={"username": "ravi.kulkarni", "password": "PharmUserPass!22"},
        ).json()["token"]
        allowed = self.client.post(
            "/api/approve-plan",
            headers={"X-Pharmacist-Token": ravi_tok2},
            json={
                "language": "en",
                "items": [{"medicine_name": "Dolo 650", "morning_count": 1, "needs_pharmacist_review": False}],
            },
        )
        self.assertEqual(allowed.status_code, 200)

        # Envelope object storage writes phi_obj:// outside SQLite row & deletes file on erasure
        img_bytes = eval_suite._render_eval_rx(["Clinic"], ["Tab Dolo 650mg 1-0-1 PC x 5d"])
        up = self.client.post(
            "/api/requests/upload",
            files={"file": ("rx.png", img_bytes, "image/png")},
            data={"language": "en", "consent_accepted": "true", "cloud_ai_consent": "false"},
        )
        self.assertEqual(up.status_code, 200)
        req_id = up.json()["request_id"]
        req_tok = up.json()["request_token"]

        conn = sqlite3.connect(os.environ["MEDCHITRA_DB_PATH"])
        stored_ref = conn.execute("SELECT image_data_url FROM prescription_requests WHERE request_id = ?", (req_id,)).fetchone()[0]
        conn.close()
        self.assertTrue(str(stored_ref).startswith("phi_obj://"))
        obj_file = str(stored_ref)[len("phi_obj://") :]
        self.assertTrue(os.path.exists(obj_file))

        # Request deletion wipes external encrypted object cleanly
        del_res = self.client.delete(f"/api/requests/{req_id}", headers={"X-Patient-Token": req_tok})
        self.assertEqual(del_res.status_code, 200)
        self.assertFalse(os.path.exists(obj_file))

        infra = self.client.get("/api/pharmacist/infra-status", headers=admin_hdrs).json()
        self.assertEqual(infra["phi_storage_backend"], "local_envelope_dir")

    def test_fts5_trigram_batch_import_and_kaggle_photo_eval_smoke(self) -> None:
        import csv
        import drug_catalog
        import eval_suite

        cat_db = os.path.join(self.tmp.name, "trigram_cat.db")
        csv_path = os.path.join(self.tmp.name, "indian_brands.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "short_composition1", "short_composition2"])
            w.writerow(["Clavam 625 Duo", "Amoxycillin (500mg)", "Clavulanic Acid (125mg)"])
            w.writerow(["Aciloc 150", "Ranitidine (150mg)", ""])

        added = drug_catalog.import_drug_csv(csv_path, db_path=cat_db)
        self.assertGreaterEqual(added, 2)
        # Trigram fuzzy typo resolution on newly imported Indian brand
        typo_hit = drug_catalog.lookup_drug("Clavm 625", db_path=cat_db)
        self.assertIsNotNone(typo_hit)
        self.assertIn("amoxycillin", typo_hit["active_salts"])

        # Real Kaggle handwritten photo harness runs cleanly
        k_res = eval_suite.evaluate_kaggle_real_photos(crop_limit=3, full_limit=1, use_cloud_pipeline=False)
        self.assertIn("handwritten_crops", k_res)
        self.assertIn("messy_full_prescriptions", k_res)

    def test_fractional_tuple_fix_base_salt_matching_vapid_and_postgres_adapter(self) -> None:
        from pathlib import Path
        import db
        import drug_catalog
        import eval_suite
        import ocr_pipeline

        # 1. Regression: '1/2-0-1/2' & glued OCR shorthand tokens ('OnceWeekly', 'ACx', 'HSx')
        half_pair = ocr_pipeline.parse_line_with_rules("Tab Atenolol 50mg 1/2-0-1/2 PC x 30 days")
        self.assertEqual((half_pair.morning_count, half_pair.afternoon_count, half_pair.night_count), (1, 0, 1))
        self.assertEqual((half_pair.dose_numerator, half_pair.dose_denominator), (1, 2))
        self.assertEqual(half_pair.duration_days, 30)

        mtx_glued = ocr_pipeline.parse_line_with_rules("Tab Methotrexate 7.5mg OnceWeekly (Mon) ACx 12wks")
        self.assertEqual((mtx_glued.morning_count, mtx_glued.frequency_type, mtx_glued.food_timing, mtx_glued.duration_days), (1, "weekly_days", "before_food", 84))
        self.assertEqual(mtx_glued.weekly_days, ["mon"])
        warf_glued = ocr_pipeline.parse_line_with_rules("TabWarfarin5mg OD HSx 30 days")
        self.assertEqual((warf_glued.morning_count, warf_glued.night_count, warf_glued.duration_days), (0, 1, 30))

        # Gemini coercion preserves 1/2-0-1/2 schedule even when Gemini emits 0.5/integer mismatch
        gem_entry = ocr_pipeline.ExtractedLine(
            raw_ocr_line="Tab Atenolol 50mg 1/2-0-1/2 PC x 30 days",
            normalized=ocr_pipeline.Medication10Field(
                medicine_name="Atenolol 50mg",
                dosage_form="tablet",
                pill_color="white",
                pill_shape="round",
                morning_count=0.5,
                afternoon_count=0.0,
                night_count=0.5,
                food_timing="after_food",
                duration_days=None,
                needs_pharmacist_review=True,
            ),
        )
        coerced = ocr_pipeline._coerce_extracted_line(gem_entry)
        self.assertEqual((coerced.morning_count, coerced.afternoon_count, coerced.night_count), (1, 0, 1))
        self.assertEqual((coerced.dose_numerator, coerced.dose_denominator), (1, 2))
        self.assertEqual(coerced.duration_days, 30)

        # 2. Base-salt normalization matches Cetirizine Hydrochloride -> cetirizine
        cet = drug_catalog.lookup_drug("Alatrol")
        self.assertTrue(eval_suite._salt_matches("Cetirizine Hydrochloride", cet))
        az = drug_catalog.lookup_drug("Azithral 500")
        self.assertTrue(eval_suite._salt_matches("Azithromycin Dihydrate", az))

        # 3. VAPID public key endpoint & Service Worker push/notification listeners wired
        vapid = self.client.get("/api/push/vapid-public-key")
        self.assertEqual(vapid.status_code, 200)
        self.assertIn("vapid_public_key", vapid.json())
        fe_dir = Path(__file__).resolve().parent.parent / "frontend"
        sw_txt = (fe_dir / "sw.js").read_text(encoding="utf-8")
        self.assertIn('addEventListener("push"', sw_txt)
        self.assertIn('addEventListener("notificationclick"', sw_txt)
        idx_txt = (fe_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("/api/push/vapid-public-key", idx_txt)
        self.assertIn("savePhoneReminderOptIn", idx_txt)
        pharm_txt = (fe_dir / "pharmacist.html").read_text(encoding="utf-8")
        self.assertIn("/api/pharmacist/infra-status", pharm_txt)
        self.assertIn("verify-hpr", pharm_txt)
        self.assertIn("provisionPharmacist", pharm_txt)
        self.assertIn("local_offline_fts5_only", pharm_txt)

        # 4. PostgreSQL SQL translator preserves string literals, handles INSERT OR IGNORE & RETURNING id
        pg_ins, ret_id = db._translate_sql_for_postgres(
            "INSERT OR IGNORE INTO reminder_dispatches (plan_id, dose_date) VALUES (?, 'a?b')"
        )
        self.assertFalse(ret_id)
        self.assertIn("%s", pg_ins)
        self.assertIn("'a?b'", pg_ins)
        self.assertIn("ON CONFLICT DO NOTHING", pg_ins)

        pg_audit, ret_id2 = db._translate_sql_for_postgres(
            "INSERT INTO dose_events (plan_id, status) VALUES (?, ?)"
        )
        self.assertTrue(ret_id2)
        self.assertTrue(pg_audit.endswith("RETURNING id"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
