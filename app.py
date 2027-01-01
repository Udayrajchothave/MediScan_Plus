"""
app.py - the website.

Run:   python app.py        then open   http://127.0.0.1:5000
"""
import io
import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file

import llm_report
import mediscan
import pdf_report
import safety
import settings
import texts

load_dotenv(settings.BASE / ".env")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024       # photos up to 15 MB

LANGUAGES = ("en", "hi", "mr")


def safe_lang(value):
    return value if value in LANGUAGES else "en"


def _clean_medicine(raw):
    raw = raw if isinstance(raw, dict) else {}
    return {
        "brand": str(raw.get("brand", "")),
        "composition": str(raw.get("composition", "")),
        "manufacturer": str(raw.get("manufacturer", "")),
        "dosage_form": str(raw.get("dosage_form", "")),
        "therapeutic_class": str(raw.get("therapeutic_class", "")),
    }


def _safe_confidence(value):
    return value if value in ("high", "medium", "low") else "low"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/labels/<lang>")
def labels(lang):
    """All fixed texts of the page in the chosen language."""
    return jsonify(texts.get_labels(safe_lang(lang)))


@app.route("/api/scan", methods=["POST"])
def scan():
    lang = safe_lang(request.form.get("lang", "en"))
    file = request.files.get("image")
    if file is None:
        return jsonify({"error": texts.get_labels(lang)["error"]}), 400

    # The photo is read from memory and is NEVER saved to disk (privacy).
    data = np.frombuffer(file.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": texts.get_labels(lang)["error"]}), 400
    try:
        return jsonify(mediscan.analyse_image(image, lang))
    except Exception as error:                              # show a friendly message, print the real one
        print("scan error:", error)
        return jsonify({"error": texts.get_labels(lang)["error"]}), 500


@app.route("/api/info", methods=["POST"])
def info():
    """Uses / side effects / precautions in another language (when changing language after a scan)."""
    body = request.get_json(silent=True) or {}
    medicine = _clean_medicine(body.get("medicine"))
    lang = safe_lang(body.get("lang", "en"))
    confidence = _safe_confidence(body.get("confidence", "low"))
    return jsonify(mediscan.info_for(medicine, confidence, lang))


@app.route("/api/same-composition", methods=["POST"])
def same_composition():
    """Strict same-composition search (all ingredients + strengths + dosage form).
    Only shown for high-confidence or user-confirmed medicines."""
    body = request.get_json(silent=True) or {}
    medicine = _clean_medicine(body.get("medicine"))
    confidence = _safe_confidence(body.get("confidence", "low"))
    confirmed = bool(body.get("confirmed", False))
    if not llm_report.is_eligible(medicine, confidence, confirmed=confirmed):
        return jsonify({"matched": False, "unsure": True, "signature": None, "total_matches": 0, "matches": []})
    return jsonify(mediscan.find_same_composition(medicine))


@app.route("/api/report", methods=["POST"])
def report():
    """Build optional doctor summary, Listed/Not listed check, exact dose reminder,
    same-composition matches, and optional grounded LLM report. Nothing is stored."""
    body = request.get_json(silent=True) or {}
    lang = safe_lang(body.get("lang", "en"))
    medicine = _clean_medicine(body.get("medicine"))
    confidence = _safe_confidence(body.get("confidence", "low"))
    confirmed = bool(body.get("confirmed", False))
    not_in_list = bool(body.get("not_in_list", False))
    expiry = body.get("expiry") if isinstance(body.get("expiry"), dict) else {"status": "unknown", "date": "", "note": ""}
    use_llm = bool(body.get("use_llm", False))
    optional_ctx = safety.clean_optional_context(body.get("optional"))

    # Fixed urgent warning check comes BEFORE everything else
    urgent = safety.check_all_urgent_inputs(optional_ctx, lang=lang)
    doctor_summary = safety.build_doctor_summary(optional_ctx, lang=lang)

    eligible = llm_report.is_eligible(medicine, confidence, confirmed=confirmed, not_in_list=not_in_list)
    if eligible:
        med_info = mediscan.info_for(medicine, "high" if confirmed else confidence, lang)
        same_comp = mediscan.find_same_composition(medicine)
    else:
        med_info = mediscan.no_info(hidden=(confidence == "low"))
        same_comp = {"matched": False, "unsure": True, "signature": None, "total_matches": 0, "matches": []}

    # Suggested-medicine check strictly against listed uses (English + localized)
    all_uses = list(med_info.get("uses_en") or []) + list(med_info.get("uses") or [])
    use_check = safety.check_medicine_use_listed(optional_ctx.get("problem", ""), all_uses, lang=lang)

    llm_res = None
    if use_llm:
        llm_res = llm_report.generate_report(
            medicine=medicine,
            info=med_info,
            confidence=confidence,
            confirmed=confirmed,
            expiry=expiry,
            optional_ctx=optional_ctx,
            lang=lang,
            not_in_list=not_in_list,
        )

    return jsonify({
        "lang": lang,
        "urgent": urgent,
        "eligible": eligible,
        "doctor_summary": doctor_summary,
        "use_check": use_check,
        "dose_reminder_exact": optional_ctx.get("dose_reminder", ""),
        "same_composition": same_comp,
        "llm_report": llm_res,
        "info": med_info,
        "stored": False,
    })


@app.route("/api/pdf", methods=["POST"])
def download_pdf():
    """Generate a downloadable PDF report in memory (proper Hindi/Marathi Devanagari shaping).
    Never stores the generated PDF or user details on disk."""
    body = request.get_json(silent=True) or {}
    lang = safe_lang(body.get("lang", "en"))
    medicine = _clean_medicine(body.get("medicine"))
    confidence = _safe_confidence(body.get("confidence", "low"))
    confirmed = bool(body.get("confirmed", False))
    not_in_list = bool(body.get("not_in_list", False))
    expiry = body.get("expiry") if isinstance(body.get("expiry"), dict) else {"status": "unknown", "date": "", "note": ""}
    optional_ctx = safety.clean_optional_context(body.get("optional"))
    urgent = safety.check_all_urgent_inputs(optional_ctx, lang=lang)
    doctor_summary = safety.build_doctor_summary(optional_ctx, lang=lang)

    eligible = llm_report.is_eligible(medicine, confidence, confirmed=confirmed, not_in_list=not_in_list)
    if eligible:
        med_info = body.get("info") if isinstance(body.get("info"), dict) and body["info"].get("available") else mediscan.info_for(medicine, "high" if confirmed else confidence, lang)
        same_comp = body.get("same_composition") if isinstance(body.get("same_composition"), dict) else mediscan.find_same_composition(medicine)
    else:
        med_info = mediscan.no_info(hidden=(confidence == "low"))
        same_comp = {"matched": False, "unsure": True, "signature": None, "total_matches": 0, "matches": []}

    all_uses = list(med_info.get("uses_en") or []) + list(med_info.get("uses") or [])
    use_check = safety.check_medicine_use_listed(optional_ctx.get("problem", ""), all_uses, lang=lang)

    # Only include LLM report text if it passes the dose blocker again on the server
    incoming_llm = body.get("llm_report") if isinstance(body.get("llm_report"), dict) else None
    safe_llm = None
    if incoming_llm:
        if incoming_llm.get("used_llm") and incoming_llm.get("text"):
            filtered = safety.filter_llm_output(incoming_llm["text"])
            if filtered["blocked"]:
                safe_llm = {"used_llm": False, "blocked": True, "text": ""}
            else:
                safe_llm = {"used_llm": True, "blocked": False, "text": filtered["text"]}
        else:
            safe_llm = {"used_llm": False, "blocked": bool(incoming_llm.get("blocked")), "error": bool(incoming_llm.get("error")), "text": ""}

    payload = {
        "lang": lang,
        "medicine": medicine,
        "confidence": confidence,
        "confirmed": confirmed,
        "how": body.get("how"),
        "not_in_list": not_in_list,
        "expiry": expiry,
        "info": med_info,
        "same_composition": same_comp,
        "urgent": urgent,
        "doctor_summary": doctor_summary,
        "use_check": use_check,
        "dose_reminder_exact": optional_ctx.get("dose_reminder", ""),
        "llm_report": safe_llm,
    }
    try:
        pdf_bytes = pdf_report.generate_pdf_bytes(payload)
    except Exception as error:
        print("PDF error:", error)
        return jsonify({"error": texts.get_labels(lang)["pdf_error"]}), 500

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"mediscan_report_{lang}.pdf",
    )


@app.route("/api/symptoms", methods=["POST"])
def symptoms():
    """Requirement 5: symptoms only get a safety message, never a medicine.
    Urgent warning signs are detected by fixed rules in all three languages and flagged first."""
    body = request.get_json(silent=True) or {}
    lang = safe_lang(body.get("lang", "en"))
    return jsonify(texts.symptom_advice(body.get("text", ""), lang))


if __name__ == "__main__":
    print("Loading medicine data and the OCR model (the first time takes a minute)...")
    mediscan.get_data()
    mediscan.get_ocr()
    print("Ready!  Open http://127.0.0.1:5000")
    app.run(debug=False, port=5000)
