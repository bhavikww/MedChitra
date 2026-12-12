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
            self.tmp = tempfile.TemporaryDirectory()
            self._orig_gemini_key = os.environ.pop("GEMINI_API_KEY", None)
            os.environ["MEDCHITRA_DB_PATH"] = os.path.join(self.tmp.name, "api_test.db")
            os.environ["MEDCHITRA_DATASET_DIR"] = os.path.join(self.tmp.name, "datasets")
            os.environ["PHARMACIST_ACCESS_KEY"] = "test-secret-key"
            app_main.PHARMACIST_SESSIONS.clear()
            self.client = TestClient(app_main.app)

        def tearDown(self) -> None:
            os.environ.pop("MEDCHITRA_DB_PATH", None)
            os.environ.pop("MEDCHITRA_DATASET_DIR", None)
            os.environ.pop("PHARMACIST_ACCESS_KEY", None)
            if self._orig_gemini_key is not None:
                os.environ["GEMINI_API_KEY"] = self._orig_gemini_key
            self.tmp.cleanup()

        def test_two_front_separation_and_approval_flow(self) -> None:
            # 1. Customer uploads an image (works even without Gemini key -> queued for pharmacist)
            img = Image.new("RGB", (40, 40), color="white")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)
            upload_res = self.client.post(
                "/api/requests/upload",
                files={"file": ("rx.png", buf, "image/png")},
                data={"language": "hi", "patient_note": "Morning at 7am please"},
            )
            self.assertEqual(upload_res.status_code, 200)
            req_data = upload_res.json()
            req_id = req_data["request_id"]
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

            # 3. Wrong pharmacist key rejected
            bad_login = self.client.post(
                "/api/pharmacist/login",
                json={"access_key": "wrong-key"},
            )
            self.assertEqual(bad_login.status_code, 401)

            # 4. Verified pharmacist logs in
            login_res = self.client.post(
                "/api/pharmacist/login",
                json={
                    "access_key": "test-secret-key",
                    "name": "Dr. Vikram Mehta",
                    "qualification": "Pharm.D, RPh",
                    "license_id": "RPH-99210",
                    "pharmacy_name": "City Care Pharmacy",
                },
            )
            self.assertEqual(login_res.status_code, 200)
            headers = {"X-Pharmacist-Token": login_res.json()["token"]}

            # 5. Pharmacist sees uploaded image in queue and claims it
            queue_res = self.client.get("/api/pharmacist/queue", headers=headers)
            self.assertEqual(queue_res.status_code, 200)
            self.assertEqual(len(queue_res.json()["requests"]), 1)
            self.assertTrue(queue_res.json()["requests"][0]["image_data_url"].startswith("data:image/png"))
            cv_queue = queue_res.json()["requests"][0]["cross_verification"]
            self.assertEqual(cv_queue["overall_status"], "ocr_error")
            self.assertIn("GEMINI_API_KEY", cv_queue["error"])

            claim_res = self.client.post(f"/api/pharmacist/requests/{req_id}/claim", headers=headers)
            self.assertEqual(claim_res.status_code, 200)

            # Customer progress tracker now shows under_review + pharmacist details
            cust_status = self.client.get(f"/api/requests/{req_id}").json()
            self.assertEqual(cust_status["status"], "under_review")
            self.assertEqual(cust_status["progress_percent"], 75)
            self.assertEqual(cust_status["pharmacist"]["name"], "Dr. Vikram Mehta")
            self.assertEqual(cust_status["pharmacist"]["qualification"], "Pharm.D, RPh")
            self.assertEqual(cust_status["pharmacist"]["license_id"], "RPH-99210")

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
            cust_done = self.client.get(f"/api/requests/{req_id}").json()
            self.assertEqual(cust_done["status"], "approved")
            self.assertEqual(cust_done["progress_percent"], 100)
            self.assertIsNotNone(cust_done["pharmacist"]["verified_at"])
            self.assertEqual(cust_done["pharmacist"]["notes"], "Take after breakfast.")
            self.assertFalse(cust_done["plan"]["items"][0]["needs_pharmacist_review"])

            # 7. Sample submission + reject flow
            sample_res = self.client.post("/api/requests/sample", json={"language": "en"})
            self.assertEqual(sample_res.status_code, 200)
            sample_id = sample_res.json()["request_id"]
            rej_res = self.client.post(
                f"/api/pharmacist/requests/{sample_id}/reject",
                headers=headers,
                json={"reason": "Blurry prescription photo."},
            )
            self.assertEqual(rej_res.status_code, 200)
            cust_rej = self.client.get(f"/api/requests/{sample_id}").json()
            self.assertEqual(cust_rej["status"], "rejected")
            self.assertEqual(cust_rej["rejection_reason"], "Blurry prescription photo.")

        def test_full_plan_device_and_assistant_flow(self) -> None:
            res = self.client.post(
                "/api/approve-plan",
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

            pair_res = self.client.post(
                f"/api/device/pair/{plan_id}",
                json={"device_name": "Bedroom Echo Show", "device_type": "smart_clock"},
            )
            self.assertEqual(pair_res.status_code, 200)
            self.assertEqual(len(pair_res.json()["devices"]), 1)

            next_res = self.client.get(f"/api/device/next-dose/{plan_id}?slot=morning")
            self.assertEqual(next_res.status_code, 200)
            self.assertIn("Morning: take 1 dose", next_res.json()["voice_cue_text"])

            intent_res = self.client.post(
                "/api/assistant/intent",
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
                json={"access_key": "test-secret-key"},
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
                json={"language": "en", "items": [item_with_evening.model_dump()]},
            ).json()
            plan_id = plan_res["plan_id"]
            zw = self.client.get(f"/api/device/zero-word/{plan_id}").json()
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
