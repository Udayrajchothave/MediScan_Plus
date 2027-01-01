"""
llm_report.py - optional grounded LLM explanation strictly limited to retrieved data.

Rules:
- Only runs for high-confidence or user-confirmed (medium) medicines.
- Reads LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_TIMEOUT_SECONDS from .env.
- Never sends uploaded photos or exact dose_reminder text.
- Stores nothing (zero logging of user inputs or API keys).
- Blocks any LLM output containing dose, frequency, or timing instructions.
- Falls back cleanly to a non-LLM report built from retrieved data on any failure.
"""
import os
import requests
from dotenv import load_dotenv

import safety
import settings
import texts

ENV_PATH = settings.BASE / ".env"
load_dotenv(ENV_PATH)

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script, हिन्दी)",
    "mr": "Marathi (Devanagari script, मराठी)",
}


def get_llm_config():
    """Read LLM settings from environment (.env)."""
    load_dotenv(ENV_PATH, override=False)
    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    try:
        timeout = max(5, min(120, int(os.getenv("LLM_TIMEOUT_SECONDS", "25"))))
    except ValueError:
        timeout = 25
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "timeout": timeout,
        "configured": bool(base_url and api_key and model),
    }


def is_eligible(medicine, confidence, confirmed=False, not_in_list=False):
    """LLM report is allowed ONLY for high-confidence or user-confirmed medium medicines."""
    if not_in_list or not medicine or not str(medicine.get("brand", "")).strip():
        return False
    if confidence == "high":
        return True
    if confidence == "medium" and bool(confirmed):
        return True
    return False


def build_retrieved_payload(medicine, info, expiry=None, optional_ctx=None, lang="en"):
    """Select ONLY the allowed retrieved fields + non-dose optional context sent to the LLM.
    Photos and dose_reminder are explicitly excluded."""
    info = info or {}
    expiry = expiry or {}
    sent_fields = ["medicine name", "composition", "dosage form", "manufacturer", "expiry status"]
    retrieved = {
        "brand": str(medicine.get("brand", "")).strip(),
        "composition": str(medicine.get("composition", "")).strip(),
        "dosage_form": str(medicine.get("dosage_form", "")).strip(),
        "manufacturer": str(medicine.get("manufacturer", "")).strip(),
        "therapeutic_class": str(medicine.get("therapeutic_class", "")).strip(),
        "expiry_status": str(expiry.get("status", "unknown")),
        "expiry_date": str(expiry.get("date", "")),
        "listed_uses": list(info.get("uses") or []),
        "possible_side_effects": list(info.get("side_effects") or []),
        "precautions": list(info.get("precautions") or []),
        "source": str(info.get("source", "")),
        "info_available": bool(info.get("available")),
    }
    if retrieved["listed_uses"]:
        sent_fields.append("listed uses")
    if retrieved["possible_side_effects"]:
        sent_fields.append("possible side effects")
    if retrieved["precautions"]:
        sent_fields.append("precautions")

    user_context = {}
    if isinstance(optional_ctx, dict):
        # Explicitly exclude dose_reminder so exact prescription dosing text is never sent to LLM
        for key in ("problem", "duration", "age", "allergies", "other_medicines"):
            val = str(optional_ctx.get(key, "")).strip()
            if val:
                user_context[key] = val
                sent_fields.append(f"optional {key.replace('_', ' ')}")

    return {
        "language": LANG_NAMES.get(lang, "English"),
        "retrieved_data": retrieved,
        "optional_doctor_notes": user_context,
    }, sent_fields


def build_fallback_report(medicine, info, expiry=None, lang="en"):
    """Plain structured report built purely from retrieved data (no LLM)."""
    lbl = texts.get_labels(lang)
    info = info or {}
    expiry = expiry or {}
    lines = []
    if medicine and medicine.get("brand"):
        lines.append(f"{lbl['medicine_name']}: {medicine['brand']}")
    if medicine and medicine.get("composition"):
        lines.append(f"{lbl['composition']}: {medicine['composition']}")
    if medicine and medicine.get("dosage_form"):
        lines.append(f"{lbl['form']}: {medicine['dosage_form']}")
    exp_status = expiry.get("status", "unknown")
    exp_label = lbl.get(f"exp_{exp_status}", exp_status)
    exp_date = f" ({expiry['date']})" if expiry.get("date") else ""
    lines.append(f"{lbl['expiry']}: {exp_label}{exp_date}")
    if info.get("available"):
        if info.get("uses"):
            lines.append(f"{lbl['uses']} " + "; ".join(info["uses"]))
        if info.get("side_effects"):
            lines.append(f"{lbl['side_effects']}: " + "; ".join(info["side_effects"]))
        if info.get("precautions"):
            lines.append(f"{lbl['precautions']}: " + "; ".join(info["precautions"]))
        if info.get("source"):
            lines.append(f"{lbl['source_label']}: {info['source']}")
    else:
        lines.append(lbl["no_info"])
    lines.append(f"{lbl['dose_title']}: {lbl['dose_text']}")
    lines.append(lbl["always_consult"])
    return "\n".join(lines)


def _system_prompt(lang):
    lang_name = LANG_NAMES.get(lang, "English")
    return (
        "You are MediScan Plus, a cautious medicine information helper.\n"
        f"Write your entire answer in {lang_name} using plain, simple, elderly-friendly language.\n"
        "STRICT RULES:\n"
        "1. Use ONLY the facts provided in 'retrieved_data' and summarize 'optional_doctor_notes' if present.\n"
        "2. Do NOT add outside medical facts, drug interactions, or claims not in 'retrieved_data'.\n"
        "3. If a field is empty or unavailable, clearly state that it is not listed in our database.\n"
        "4. NEVER diagnose any condition, NEVER choose or recommend a medicine, and NEVER advise switching brands.\n"
        "5. NEVER write any dose, dosage, quantity (such as 1 tablet, 2 capsules, 5 ml, mg to take), frequency "
        "(twice daily, every 6 hours, etc.), timing (before/after meals, morning/night, empty stomach), or treatment duration.\n"
        "6. Always end with a brief reminder to follow a doctor or pharmacist.\n"
        "7. Format clearly with short headings and bullet points."
    )


def generate_report(medicine, info, confidence, confirmed=False, expiry=None,
                    optional_ctx=None, lang="en", not_in_list=False, post_fn=None):
    """Generate a grounded LLM report when eligible, with safety filtering and clean fallback.
    post_fn can be injected in tests to mock requests.post without hitting the network."""
    lbl = texts.get_labels(lang)
    fallback = build_fallback_report(medicine, info, expiry=expiry, lang=lang)

    if not is_eligible(medicine, confidence, confirmed=confirmed, not_in_list=not_in_list):
        return {
            "eligible": False,
            "used_llm": False,
            "blocked": False,
            "error": False,
            "text": "",
            "fallback_text": fallback if confidence != "low" else "",
            "message": lbl["llm_needs_confirm"],
            "sent_fields": [],
            "stored": False,
        }

    payload, sent_fields = build_retrieved_payload(medicine, info, expiry=expiry, optional_ctx=optional_ctx, lang=lang)
    cfg = get_llm_config()
    if not cfg["configured"]:
        return {
            "eligible": True,
            "used_llm": False,
            "blocked": False,
            "error": True,
            "text": "",
            "fallback_text": fallback,
            "message": lbl["llm_unavailable"],
            "sent_fields": sent_fields,
            "stored": False,
        }

    import json
    request_body = {
        "model": cfg["model"],
        "temperature": 0.1,
        "max_tokens": 1200,
        "messages": [
            {"role": "system", "content": _system_prompt(lang)},
            {
                "role": "user",
                "content": (
                    "Create a clear, concise medicine summary using ONLY the JSON data below.\n"
                    "Do not include any dose, quantity-to-take, frequency, or timing instructions.\n\n"
                    + json.dumps(payload, ensure_ascii=False)
                ),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    url = f"{cfg['base_url']}/chat/completions"
    http_post = post_fn or requests.post

    try:
        resp = http_post(url, headers=headers, json=request_body, timeout=cfg["timeout"])
        if resp.status_code != 200:
            print(f"LLM API returned status {resp.status_code}")
            return {
                "eligible": True,
                "used_llm": False,
                "blocked": False,
                "error": True,
                "text": "",
                "fallback_text": fallback,
                "message": lbl["llm_unavailable"],
                "sent_fields": sent_fields,
                "stored": False,
            }
        data = resp.json()
        raw_text = (data["choices"][0]["message"].get("content") or "").strip()
        if not raw_text:
            return {
                "eligible": True,
                "used_llm": False,
                "blocked": False,
                "error": True,
                "text": "",
                "fallback_text": fallback,
                "message": lbl["llm_unavailable"],
                "sent_fields": sent_fields,
                "stored": False,
            }
    except Exception as error:
        print("LLM report failed:", type(error).__name__)
        return {
            "eligible": True,
            "used_llm": False,
            "blocked": False,
            "error": True,
            "text": "",
            "fallback_text": fallback,
            "message": lbl["llm_unavailable"],
            "sent_fields": sent_fields,
            "stored": False,
        }

    filtered = safety.filter_llm_output(raw_text)
    if filtered["blocked"]:
        return {
            "eligible": True,
            "used_llm": False,
            "blocked": True,
            "blocked_rule": filtered["rule"],
            "error": False,
            "text": "",
            "fallback_text": fallback,
            "message": lbl["llm_blocked"],
            "sent_fields": sent_fields,
            "stored": False,
        }

    return {
        "eligible": True,
        "used_llm": bool(filtered["text"]),
        "blocked": False,
        "error": False,
        "text": filtered["text"],
        "fallback_text": fallback,
        "message": "" if filtered["text"] else lbl["llm_unavailable"],
        "model": cfg["model"],
        "sent_fields": sent_fields,
        "stored": False,
    }
