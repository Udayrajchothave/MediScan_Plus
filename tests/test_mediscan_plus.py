"""
Pytest suite for MediScan Plus upgraded safety, optional details, same-composition search,
LLM gating/filtering/fallback, and PDF endpoint.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as flask_app
import llm_report
import mediscan
import safety


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


@pytest.fixture
def client():
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Urgent warning signs in English, Hindi, and Marathi (fixed rules)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,expected_cat",
    [
        # English
        ("I have severe chest pain", "chest_pain"),
        ("Having trouble breathing right now", "trouble_breathing"),
        ("She fainted in the hallway", "fainting"),
        ("Severe allergic reaction with face swelling", "severe_allergic_reaction"),
        # Hindi
        ("मुझे सीने में दर्द हो रहा है", "chest_pain"),
        ("साँस लेने में तकलीफ़ है", "trouble_breathing"),
        ("सांस फूल रही है", "trouble_breathing"),
        ("वह बेहोश हो गया", "fainting"),
        ("गंभीर एलर्जी प्रतिक्रिया और चेहरे पर सूजन", "severe_allergic_reaction"),
        # Marathi
        ("मला छातीत दुखत आहे", "chest_pain"),
        ("श्वास घेण्यास त्रास होत आहे", "trouble_breathing"),
        ("तो बेशुद्ध पडला", "fainting"),
        ("तीव्र ॲलर्जी प्रतिक्रिया आणि ओठ सुजले", "severe_allergic_reaction"),
    ],
)
def test_urgent_symptoms_all_languages(text, expected_cat):
    res = safety.detect_urgent_symptoms(text, lang="en")
    assert res["is_urgent"] is True
    assert expected_cat in res["categories"]
    assert res["message"]


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
def test_non_urgent_symptom_never_recommends_medicine(client, lang):
    res = client.post("/api/symptoms", json={"text": "mild headache", "lang": lang})
    assert res.status_code == 200
    data = res.get_json()
    assert data["recommends_medicine"] is False
    assert data["urgent"]["is_urgent"] is False
    assert data["checklist_title"]
    assert len(data["checklist"]) == 5
    # Verify checklist itself contains zero generated dose/timing instructions
    joined = " ".join(data["checklist"])
    assert safety.filter_llm_output(joined)["blocked"] is False


def test_cross_language_urgent_detection_on_report(client):
    res = client.post(
        "/api/report",
        json={
            "lang": "en",
            "medicine": {"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"},
            "confidence": "high",
            "optional": {"problem": "सीने में दर्द"},
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["urgent"]["is_urgent"] is True
    assert "chest_pain" in data["urgent"]["categories"]


# ---------------------------------------------------------------------------
# 2. Dose-instruction output blocking (en / hi / mr)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_text",
    [
        "Take 1 tablet twice daily after food.",
        "Take 500 mg every 6 hours for fever.",
        "The recommended dose is 2 teaspoons at bedtime.",
        "Do not take more than 4000 mg per day.",
        "Take 2 capsules on an empty stomach.",
        "दिन में दो बार खाने के बाद 1 गोली लें।",
        "हर 6 घंटे में एक चम्मच लें।",
        "दिवसातून दोनदा जेवणानंतर 1 गोळी घ्या.",
        "दर 8 तासांनी एक गोळी घ्या.",
    ],
)
def test_dose_blocker_blocks_instructions(bad_text):
    res = safety.filter_llm_output(bad_text)
    assert res["blocked"] is True
    assert res["text"] == ""


@pytest.mark.parametrize(
    "safe_text",
    [
        "Dolo 650 Tablet contains Paracetamol (650mg). It is generally listed for pain relief and fever. Follow your doctor or pharmacist for dosing.",
        "Allegra 120mg Tablet contains Fexofenadine (120mg). Possible side effects listed in our database include headache and dizziness.",
        "Consult your doctor or pharmacist before taking any medicine.",
    ],
)
def test_dose_blocker_allows_grounded_facts(safe_text):
    res = safety.filter_llm_output(safe_text)
    assert res["blocked"] is False
    assert res["text"] == safe_text


def test_llm_output_with_dose_is_blocked_and_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")

    def fake_post(url, headers, json, timeout):
        return _FakeResponse(
            200,
            {"choices": [{"message": {"content": "Take 1 tablet twice daily after meals."}}]},
        )

    res = llm_report.generate_report(
        medicine={"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"},
        info={"available": True, "uses": ["Relief of pain and fever"], "side_effects": [], "precautions": [], "source": "Test CSV"},
        confidence="high",
        lang="en",
        post_fn=fake_post,
    )
    assert res["blocked"] is True
    assert res["used_llm"] is False
    assert res["text"] == ""
    assert "Dolo 650 Tablet" in res["fallback_text"]


# ---------------------------------------------------------------------------
# 3. Low confidence & medium confirmation gating
# ---------------------------------------------------------------------------
def test_low_confidence_hides_info_and_skips_llm(client):
    info = mediscan.info_for({"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)"}, "low", "en")
    assert info["hidden"] is True
    assert info["available"] is False

    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM must NOT be called for low-confidence medicines")

    rep = llm_report.generate_report(
        medicine={"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"},
        info=info,
        confidence="low",
        lang="en",
        post_fn=fail_if_called,
    )
    assert rep["eligible"] is False
    assert rep["used_llm"] is False

    # Same-composition API must return no matches for low confidence
    sc = client.post(
        "/api/same-composition",
        json={"medicine": {"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"}, "confidence": "low"},
    ).get_json()
    assert sc["matched"] is False
    assert sc["matches"] == []

    # Medium without confirmation is ineligible; with confirmation is eligible
    assert llm_report.is_eligible({"brand": "Dolo 650 Tablet"}, "medium", confirmed=False) is False
    assert llm_report.is_eligible({"brand": "Dolo 650 Tablet"}, "medium", confirmed=True) is True


# ---------------------------------------------------------------------------
# 4. Skipped optional fields & exact pass-through dose reminder
# ---------------------------------------------------------------------------
def test_report_works_when_all_optional_fields_skipped(client):
    res = client.post(
        "/api/report",
        json={
            "lang": "en",
            "medicine": {"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"},
            "confidence": "high",
            "expiry": {"status": "unknown", "date": "", "note": ""},
            "optional": {},
            "use_llm": False,
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["urgent"]["is_urgent"] is False
    assert data["eligible"] is True
    assert data["doctor_summary"]["provided"] is False
    assert data["use_check"]["checked"] is False
    assert data["dose_reminder_exact"] == ""
    assert data["same_composition"]["matched"] is True
    assert data["stored"] is False


def test_dose_reminder_repeated_verbatim_and_not_sent_to_llm(client, monkeypatch):
    exact_text = "1 tab after dinner  —  Dr. Rao Rx #42 (do not alter)"
    res = client.post(
        "/api/report",
        json={
            "lang": "en",
            "medicine": {"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"},
            "confidence": "high",
            "optional": {"problem": "fever", "dose_reminder": exact_text},
        },
    )
    data = res.get_json()
    assert data["dose_reminder_exact"] == exact_text
    assert data["use_check"]["status"] == "Listed"

    captured = {}
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")

    def fake_post(url, headers, json, timeout):
        captured["body"] = json
        return _FakeResponse(
            200,
            {"choices": [{"message": {"content": "Dolo 650 Tablet contains Paracetamol (650mg) and is listed for pain and fever. Consult your doctor."}}]},
        )

    llm_res = llm_report.generate_report(
        medicine={"brand": "Dolo 650 Tablet", "composition": "Paracetamol (650mg)", "dosage_form": "tablet"},
        info={"available": True, "uses": ["Relief of pain and fever"], "side_effects": [], "precautions": [], "source": "Test CSV"},
        confidence="high",
        optional_ctx={"problem": "fever", "dose_reminder": exact_text},
        lang="en",
        post_fn=fake_post,
    )
    assert llm_res["used_llm"] is True
    assert "dose_reminder" not in json.dumps(captured["body"])
    assert "Dr. Rao Rx #42" not in json.dumps(captured["body"])


# ---------------------------------------------------------------------------
# 5. LLM failure fallback (HTTP error, timeout, null content, missing key)
# ---------------------------------------------------------------------------
def test_llm_failure_falls_back_cleanly(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    med = {"brand": "Allegra 120mg Tablet", "composition": "Fexofenadine (120mg)", "dosage_form": "tablet"}
    info = {"available": True, "uses": ["Allergic rhinitis"], "side_effects": ["Headache"], "precautions": [], "source": "Test CSV"}

    # HTTP 500
    r1 = llm_report.generate_report(med, info, "high", lang="en", post_fn=lambda *a, **kw: _FakeResponse(500))
    assert r1["used_llm"] is False and r1["error"] is True and "Allegra 120mg Tablet" in r1["fallback_text"]

    # Network exception
    def boom(*a, **kw):
        raise TimeoutError("timed out")

    r2 = llm_report.generate_report(med, info, "high", lang="hi", post_fn=boom)
    assert r2["used_llm"] is False and r2["error"] is True and "Allegra 120mg Tablet" in r2["fallback_text"]

    # Null content (reasoning model truncation)
    r3 = llm_report.generate_report(
        med, info, "high", lang="mr",
        post_fn=lambda *a, **kw: _FakeResponse(200, {"choices": [{"message": {"content": None}}]}),
    )
    assert r3["used_llm"] is False and r3["error"] is True and "Allegra 120mg Tablet" in r3["fallback_text"]

    # Missing API key
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(llm_report, "load_dotenv", lambda *a, **kw: False)
    r4 = llm_report.generate_report(med, info, "high", lang="en", post_fn=boom)
    assert r4["used_llm"] is False and r4["error"] is True


# ---------------------------------------------------------------------------
# 6. Strict same-composition matching & Listed / Not listed check
# ---------------------------------------------------------------------------
def test_composition_signature_strictness():
    s1 = mediscan.make_composition_signature("Ambroxol (30mg/5ml) + Levosalbutamol (1mg/5ml)", "syrup")
    s2 = mediscan.make_composition_signature("Levosalbutamol (1.0 mg / 5 ml) + Ambroxol (30 mg/5ml)", "Syrup")
    assert s1 is not None and s1 == s2

    # Different form -> not equal
    s_tab = mediscan.make_composition_signature("Ambroxol (30mg/5ml) + Levosalbutamol (1mg/5ml)", "tablet")
    assert s1 != s_tab

    # Missing strength or unsure form -> None (no match)
    assert mediscan.make_composition_signature("Paracetamol", "tablet") is None
    assert mediscan.make_composition_signature("Paracetamol (650mg)", "other") is None
    assert mediscan.make_composition_signature("Paracetamol (650mg)", "") is None


def test_use_check_only_listed_or_not_listed():
    listed = safety.check_medicine_use_listed("fever", ["Relief of pain and fever"], lang="en")
    assert listed["status"] == "Listed"

    not_listed = safety.check_medicine_use_listed("broken bone", ["Relief of pain and fever"], lang="en")
    assert not_listed["status"] == "Not listed"

    mr_listed = safety.check_medicine_use_listed("ॲलर्जी", ["अॅलर्जिक रायनायटिस आणि पित्तीच्या लक्षणांवर उपचार"], lang="mr")
    assert mr_listed["status"] == "Listed"


# ---------------------------------------------------------------------------
# 7. PDF endpoint returns in-memory PDF bytes (Hindi/Marathi)
# ---------------------------------------------------------------------------
def test_pdf_endpoint_returns_valid_pdf_bytes(client):
    res = client.post(
        "/api/pdf",
        json={
            "lang": "mr",
            "medicine": {"brand": "Allegra 120mg Tablet", "composition": "Fexofenadine (120mg)", "dosage_form": "tablet"},
            "confidence": "high",
            "expiry": {"status": "valid", "date": "06/2027", "note": ""},
            "optional": {"problem": "ॲलर्जी", "dose_reminder": "रात्री 1 गोळी"},
            "llm_report": {"used_llm": True, "text": "Take 1 tablet twice daily after meals."},
        },
    )
    assert res.status_code == 200
    assert res.mimetype == "application/pdf"
    assert res.data.startswith(b"%PDF-")
    # Confirm no generated PDF was saved into project root
    assert list(ROOT.glob("*.pdf")) == []


# ---------------------------------------------------------------------------
# 8. Out-of-distribution rejection for non-medicine / nature photos
# ---------------------------------------------------------------------------
def _make_nature_image(kind):
    import cv2
    import numpy as np

    rng = np.random.RandomState(42)
    h, w = 600, 800
    if kind == "landscape":
        img = np.zeros((h, w, 3), np.uint8)
        for y in range(h // 2):
            t = y / (h // 2)
            img[y, :] = [int(220 - 40 * t), int(150 + 60 * t), int(80 + 100 * t)]
        for y in range(h // 2, h):
            t = (y - h // 2) / (h // 2)
            img[y, :] = [int(30 + 20 * t), int(120 + 60 * t), int(40 + 40 * t)]
        for _ in range(120):
            cx, cy = rng.randint(0, w), rng.randint(h // 2 - 80, h)
            col = (int(rng.randint(10, 50)), int(rng.randint(70, 170)), int(rng.randint(10, 70)))
            cv2.circle(img, (cx, cy), rng.randint(15, 65), col, -1)
        return np.clip(img.astype(np.int16) + rng.randint(-15, 16, img.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    if kind == "forest":
        img = np.full((h, w, 3), (20, 70, 25), np.uint8)
        for _ in range(500):
            col = (int(rng.randint(5, 60)), int(rng.randint(50, 180)), int(rng.randint(15, 90)))
            cv2.circle(img, (rng.randint(0, w), rng.randint(0, h)), rng.randint(5, 45), col, -1)
        return img
    if kind == "flowers":
        img = np.full((h, w, 3), (30, 90, 30), np.uint8)
        for _ in range(150):
            col = (int(rng.randint(0, 255)), int(rng.randint(0, 255)), int(rng.randint(0, 255)))
            cv2.circle(img, (rng.randint(0, w), rng.randint(0, h)), rng.randint(10, 30), col, -1)
        return img
    if kind == "ocean":
        img = np.zeros((h, w, 3), np.uint8)
        for y in range(h):
            t = y / h
            img[y, :] = [int(190 - 40 * t), int(120 - 30 * t), int(30 + 20 * t)]
        for _ in range(300):
            x, y = rng.randint(0, w - 80), rng.randint(h // 3, h)
            cv2.line(img, (x, y), (x + rng.randint(20, 100), y), (220, 210, 180), rng.randint(1, 4))
        return img
    if kind == "solid_green":
        return np.full((h, w, 3), (40, 160, 50), np.uint8)
    if kind == "white":
        return np.full((h, w, 3), 255, np.uint8)
    return rng.randint(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("kind", ["landscape", "forest", "flowers", "ocean", "solid_green", "white", "noise"])
def test_image_model_rejects_non_medicine_photos(kind):
    import image_model

    img = _make_nature_image(kind)
    assert image_model.guess_from_photo(img) == []


def test_decide_requires_pack_text_cues_for_photo_fallback():
    no_text = {"found": False, "confidence": "none", "medicine": None, "ingredients_seen": [], "strengths_seen": []}
    fake_guesses = [("D-Rise", 0.99)]

    # Nature/object photo with no OCR text or only unrelated words must be rejected
    assert mediscan.decide(no_text, fake_guesses, ocr_lines=[]) == (None, None, None, "none")
    assert mediscan.decide(no_text, fake_guesses, ocr_lines=["Green Valley Park", "Morning walk"]) == (None, None, None, "none")

    # Real medicine pack with readable pack terms still allows image-model fallback
    how, row, name, conf = mediscan.decide(no_text, fake_guesses, ocr_lines=["Soft Gelatin Capsules IP", "EXP 08/2027"])
    assert how == "photo"
    assert name
    assert conf == "high"


def test_scan_endpoint_rejects_nature_image(client):
    import io
    import cv2

    img = _make_nature_image("landscape")
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    res = client.post(
        "/api/scan",
        data={"lang": "en", "image": (io.BytesIO(buf.tobytes()), "nature.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["found"] is False
    assert data["confidence"] == "none"
    assert data["medicine"] is None
    assert data["info"] is None
    assert data["guesses"] == []


# ---------------------------------------------------------------------------
# 9. Prescription handling: reject handwritten, read printed medicine list
# ---------------------------------------------------------------------------
def _make_printed_rx_image():
    import cv2
    import numpy as np

    img = np.full((900, 650, 3), (252, 252, 252), np.uint8)
    rows = [
        ("CITY MEDICAL CLINIC", 60, 1.0, 2),
        ("Dr. A. Sharma, MBBS, MD", 105, 0.7, 2),
        ("Patient Name: Rahul Verma   Age: 32   Sex: M", 160, 0.6, 1),
        ("Date: 12/12/2026", 195, 0.6, 1),
        ("Rx", 255, 1.1, 2),
        ("1. Tab Dolo 650mg - 1-0-1 after food x 3 days", 315, 0.6, 1),
        ("2. Syp Benadryl 5ml BD after food", 365, 0.6, 1),
        ("3. Cap Pan-D 1-0-0 before breakfast", 415, 0.6, 1),
        ("Advice: Take rest and drink warm water", 485, 0.6, 1),
        ("Follow up after 5 days", 525, 0.6, 1),
    ]
    for text, y, scale, thick in rows:
        cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thick)
    return img


def _make_handwritten_rx_image(blue_ink=False):
    import cv2
    import numpy as np

    rng = np.random.RandomState(1)
    img = np.full((900, 650, 3), (235, 230, 220), np.uint8)
    pen = (150, 60, 30) if blue_ink else (40, 35, 45)
    cv2.putText(img, "Dr. Mehta Clinic", (35, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.putText(img, "Rx", (35, 150), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.5, pen, 2)
    cv2.putText(img, "Tab. Amox 500 BD", (40, 250), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 0.8, pen, 1)
    for y in (320, 390, 460, 530):
        pts = [[x, y + int(rng.randint(-12, 13))] for x in range(45, 520, 14)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, pen, 2)
    return img


def test_common_prescription_words_do_not_false_match():
    rx_only = [
        "City Health Clinic",
        "Dr. Sharma MBBS MD",
        "Patient Name: Rahul",
        "Age: 32 Sex: Male",
        "Advice: Drink warm water, take rest daily",
        "Chest normal, free movement, relief expected",
        "Follow up after 5 days",
    ]
    res = mediscan.match_name(rx_only)
    assert res["found"] is False


def test_is_prescription_distinguishes_rx_from_strip():
    assert mediscan.is_prescription([
        "CITY MEDICAL CLINIC", "Dr. A. Sharma, MBBS, MD", "Patient Name: Rahul",
        "Rx", "1. Tab Dolo 650mg - 1-0-1 after food", "Follow up after 5 days",
    ]) is True
    assert mediscan.is_prescription([
        "Dr. Mehta Clinic", "Rx", "Tab. Amox 500 BD",
    ]) is True
    assert mediscan.is_prescription([
        "DOLO 650", "Paracetamol Tablets IP", "EXP 08/2027",
        "MFG 09/2024", "Batch No B123", "MRP Rs 32", "Micro Labs Ltd",
    ]) is False


def test_scan_endpoint_reads_printed_prescription(client):
    import io
    import cv2

    img = _make_printed_rx_image()
    ok, buf = cv2.imencode(".png", img)
    assert ok
    res = client.post(
        "/api/scan",
        data={"lang": "en", "image": (io.BytesIO(buf.tobytes()), "printed_rx.png")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["scan_type"] == "printed_prescription"
    assert data["found"] is True
    assert data["guesses"] == []
    brands = " | ".join(m["medicine"]["brand"].lower() for m in data["prescription_medicines"])
    assert "dolo" in brands
    assert "benadryl" in brands
    assert "pan" in brands


@pytest.mark.parametrize("blue_ink", [False, True])
def test_scan_endpoint_rejects_handwritten_prescription(client, blue_ink):
    import io
    import cv2

    img = _make_handwritten_rx_image(blue_ink=blue_ink)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    res = client.post(
        "/api/scan",
        data={"lang": "en", "image": (io.BytesIO(buf.tobytes()), "handwritten_rx.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["scan_type"] == "handwritten_prescription"
    assert data["found"] is False
    assert data["medicine"] is None
    assert data["info"] is None
    assert data["guesses"] == []
    assert data["prescription_medicines"] == []
