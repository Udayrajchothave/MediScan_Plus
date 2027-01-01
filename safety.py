"""
safety.py - fixed safety rules, urgent symptom detection, dose-instruction blocking,
and optional-input helpers (zero LLM calls, zero disk storage).
"""
import re
from rapidfuzz import fuzz

import texts


def _normalize_text(text):
    """Lowercase and normalize common Devanagari spelling variants for rule matching."""
    t = str(text or "").lower()
    # Normalize nukta / chandrabindu / Marathi-Hindi variants
    t = t.replace("\u093c", "")          # nukta (फ़ -> फ, ज़ -> ज)
    t = t.replace("\u0901", "\u0902")    # chandrabindu -> anusvara (साँस -> सांस)
    t = t.replace("\u0905\u0945", "\u0972")    # decomposed अॅ -> precomposed ॲ
    t = t.replace("\u090d", "\u0972")          # ऍ -> ॲ
    t = t.replace("\u0905\u0949", "\u0911")    # decomposed ऑ -> precomposed ऑ
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ---------------------------------------------------------------------------
# 1. Fixed urgent warning sign rules (English, Hindi, Marathi)
# ---------------------------------------------------------------------------
URGENT_RULES = {
    "chest_pain": [
        # English
        r"\bchest\s*(pain|ache|tightness|pressure|heaviness|discomfort|squeezing|burning)\b",
        r"\bpain\s+in\s+(my\s+|the\s+)?chest\b",
        r"\bheart\s*(attack|pain)\b",
        r"\bcrushing\s+chest\b",
        # Hindi
        r"सीने\s*में\s*(दर्द|दबाव|जकड़न|जकडन|भारीपन|जलन)",
        r"छाती\s*में\s*(दर्द|दबाव|जकड़न|जकडन|भारीपन|जलन)",
        r"दिल\s*का\s*दौरा",
        # Marathi
        r"छातीत\s*(दुख|वेदना|दाब|जडपणा|जड|अस्वस्थ|जळजळ|कळ)",
        r"छाती\s*(दुखते|दुखणे|दुखत|दाब|जड)",
        r"हृदयविकाराचा\s*झटका",
    ],
    "trouble_breathing": [
        # English
        r"\b(trouble|difficulty|hard|struggling|unable|cannot|can'?t)\s*(to\s+|with\s+|in\s+)?breath(e|ing)\b",
        r"\bshort(ness)?\s*of\s*breath\b",
        r"\bbreathless(ness)?\b",
        r"\bgasping\s*(for\s*air)?\b",
        r"\bchok(e|ing)\b",
        r"\bsuffocat(e|ing|ion)\b",
        r"\bsevere\s+wheez(e|ing)\b",
        r"\bnot\s+breathing\b",
        # Hindi
        r"सांस\s*(लेने\s*में\s*(तकलीफ|दिक्कत|कठिनाई|परेशानी|समस्या)|फूल(\s*(रही|रहा|ती|ता)|ना|ने)|नहीं\s*आ\s*रही|रुक)",
        r"दम\s*घुट(ना|ने|रहा|रही)",
        # Marathi
        r"श्वास\s*(घेण्यास\s*(त्रास|कठीण|अडचण)|घ्यायला\s*(त्रास|अडचण|कठीण)|लाग(णे|तो|त)|थांब|गुदमरणे)",
        r"श्वासाचा\s*त्रास",
        r"दम\s*(लागणे|लागतो|कोंडणे|गुदमरणे)",
    ],
    "fainting": [
        # English
        r"\bfaint(ed|ing|s)?\b",
        r"\bpassed\s*out\b",
        r"\bpass\s*out\b",
        r"\bunconscious(ness)?\b",
        r"\bloss\s*of\s*consciousness\b",
        r"\blost\s*consciousness\b",
        r"\bblack(ed|ing)?\s*out\b",
        r"\bcollaps(e|ed|ing)\b",
        r"\bnot\s*waking\s*up\b",
        # Hindi
        r"बेहोश(ी)?",
        r"अचेत",
        r"चक्कर\s*आकर\s*गिर",
        r"होश\s*(खो|नहीं)",
        # Marathi
        r"बेशुद्ध(ी)?",
        r"शुद्ध\s*(हरपली|गेली|नाही)",
        r"घेरी\s*(येणे|आली|येते)",
        r"चक्कर\s*येऊन\s*पड",
    ],
    "severe_allergic_reaction": [
        # English
        r"\bsevere\s+allerg(y|ic)(\s+reaction)?\b",
        r"\banaphyla(xis|ctic)\b",
        r"\bswell(ing|ed)?\s+(of|in|on|around)\s+(my\s+|the\s+)?(face|lips?|tongue|throat|eyes?|mouth)\b",
        r"\b(face|lips?|tongue|throat|mouth)\s+(is|are|got)?\s*sw(ollen|elling|ell)\b",
        r"\bthroat\s*(closing|tight|tightness|blocked|constriction)\b",
        r"\bdifficulty\s*swallowing\b",
        r"\ballergic\s*reaction\b.*\b(breath|swell|throat|hives|rash)\b",
        r"\bhives\b.*\b(swell|breath|throat|face)\b",
        # Hindi
        r"गंभीर\s*एलर्जी(\s*प्रतिक्रिया)?",
        r"तीव्र\s*एलर्जी",
        r"(चेहरे|चेहरा|होंठ|जीभ|गले|गला|मुंह)\s*(पर|में)?\s*सूज(न|ा|ी)?",
        r"गला\s*(बंद|बैठ|घुट)",
        r"निगलने\s*में\s*(तकलीफ|दिक्कत|कठिनाई)",
        # Marathi
        r"(तीव्र|गंभीर)\s*(अॅलर्जी|ॲलर्जी|एलर्जी)(\s*प्रतिक्रिया)?",
        r"(चेहऱ्यावर|चेहरा|ओठ|जीभ|घसा|तोंड)\s*(सूज|सुजणे|सुजले|सुजली|सुजला)",
        r"घसा\s*(बंद|अडक|आवळ)",
        r"गिळण्यास\s*त्रास",
    ],
}

_COMPILED_URGENT = {
    category: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for category, patterns in URGENT_RULES.items()
}


def detect_urgent_symptoms(text, lang="en"):
    """Detect urgent warning signs by fixed rules across English, Hindi, and Marathi."""
    normalized = _normalize_text(text)
    if not normalized:
        return {"is_urgent": False, "categories": [], "labels": [], "message": ""}

    matched = []
    for category, patterns in _COMPILED_URGENT.items():
        if any(p.search(normalized) for p in patterns):
            matched.append(category)

    if not matched:
        return {"is_urgent": False, "categories": [], "labels": [], "message": ""}

    lbl = texts.get_labels(lang)
    cat_labels = [lbl.get(f"urgent_cat_{c}", c.replace("_", " ").title()) for c in matched]
    return {
        "is_urgent": True,
        "categories": matched,
        "labels": cat_labels,
        "message": lbl["urgent_warning_message"],
    }


# ---------------------------------------------------------------------------
# 2. Block LLM output containing dose / timing / frequency instructions
# ---------------------------------------------------------------------------
DOSE_BLOCK_RULES = [
    # Directive verbs + quantity/units
    (
        "en_take_amount",
        re.compile(
            r"\b(take|consume|swallow|administer|give|use|apply|drink|inject|inhale)\s+"
            r"(?:only\s+|about\s+|up\s+to\s+|at\s+least\s+|roughly\s+|a\s+|an\s+|half\s+(?:a\s+)?|"
            r"one|two|three|four|five|six|½|¼|¾|\d+(?:\.\d+)?(?:\s*[-–to]+\s*\d+(?:\.\d+)?)?)\s*"
            r"(tablets?|tabs?|capsules?|caps?|pills?|drops?|teaspoons?|tablespoons?|tsp|tbsp|"
            r"sachets?|spoons?|puffs?|sprays?|ml|mL|mg|mcg|g|iu|dose|doses|times?)\b",
            re.IGNORECASE,
        ),
    ),
    # Standalone dosing unit count (avoid matching brand names like "Dolo 650 Tablet")
    (
        "en_unit_quantity",
        re.compile(
            r"(?<!\w)(?:½|¼|¾|\b[1-9](?:\.\d+)?(?:\s*[-–to]+\s*\d+(?:\.\d+)?)?|\b(?:one|two|three|four|half\s+a))\s+"
            r"(tablets?|tabs?|capsules?|caps?|pills?|drops?|teaspoons?|tablespoons?|tsp|tbsp|"
            r"sachets?|spoons?|puffs?|sprays?)\b"
            r"|\b\d+(?:\.\d+)?\s+(tablets|capsules|pills|drops|teaspoons|tablespoons|sachets|spoons|puffs|sprays)\b",
            re.IGNORECASE,
        ),
    ),
    # Explicit dosage / maximum dose statements with numbers
    (
        "en_dose_statement",
        re.compile(
            r"\b(recommended|usual|standard|typical|normal|starting|initial|adult|child|pediatric|"
            r"daily|maximum|max|minimum|min|safe)\s+(dosage|dose)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_dosage_colon_or_is",
        re.compile(
            r"\b(dose|dosage)\s*(:|is|of|=)\s*(?:up\s+to\s+|about\s+|a\s+|one|two|three|\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "en_amount_per_period",
        re.compile(
            r"\b\d+(?:\.\d+)?\s*(mg|mcg|ml|g|iu)\s*(per|/|\s+every|\s+each|\s+a|\s+in\s+a)\s*"
            r"(day|daily|hour|hr|hrs|morning|night|evening|dose|24\s*hours?)\b",
            re.IGNORECASE,
        ),
    ),
    # Frequency / schedule / meal timing
    (
        "en_frequency",
        re.compile(
            r"\b(once|twice|thrice|two\s+times?|three\s+times?|four\s+times?|1\s*time|2\s*times?|3\s*times?|4\s*times?)\s*"
            r"(a\s+day|daily|per\s+day|every\s+day)\b"
            r"|\bevery\s+\d+(?:\s*[-–to]+\s*\d+)?\s*(hours?|hrs?|h|days?|minutes?|mins?)\b"
            r"|\b(q\d+h|bid|tid|qid|tds|bd|od\s+dose)\b"
            r"|\b(for|continue\s+for)\s+\d+(?:\s*[-–to]+\s*\d+)?\s*(days?|weeks?)\b"
            r"|\b(morning\s+and\s+(?:night|evening)|before\s+(?:meals?|food|breakfast|lunch|dinner|bed|sleep(?:ing)?)|"
            r"after\s+(?:meals?|food|breakfast|lunch|dinner)|with\s+(?:meals?|food)|"
            r"on\s+an\s+empty\s+stomach|at\s+bedtime)\b",
            re.IGNORECASE,
        ),
    ),
    # Direct numeric mg/ml with directive "more than / exceeding / not exceed"
    (
        "en_max_mg",
        re.compile(
            r"\b(more\s+than|less\s+than|exceed(?:ing)?|not\s+exceed)\s+\d+(?:\.\d+)?\s*(mg|mcg|ml|g|iu|tablets?|capsules?|pills?)\b",
            re.IGNORECASE,
        ),
    ),
    # Hindi dose / frequency / timing
    (
        "hi_dose",
        re.compile(
            r"(दिन\s*में\s*(एक|दो|तीन|चार|\d+)\s*बार"
            r"|हर\s*\d+\s*घं?टे"
            r"|सुबह\s*(और|व|-)\s*(शाम|रात)"
            r"|सुबह\s*दोपहर\s*शाम"
            r"|(खाने|भोजन)\s*(से\s*पहले|के\s*बाद)"
            r"|खाली\s*पेट"
            r"|सोने\s*से\s*पहले"
            r"|(एक|दो|तीन|आधी|\d+(?:\.\d+)?)\s*(गोली|गोलियां|गोलियाँ|कैप्सूल|चम्मच|बूंद|बूंदें|मिली|एमएल)"
            r"|\d+(?:\.\d+)?\s*(ml|mg)\s*(लें|ले|खाएं|खाएँ|पिएं|पिएँ)"
            r"|\d+\s*दिन\s*(तक|के\s*लिए)\s*(लें|खाएं|खाएँ))",
            re.IGNORECASE,
        ),
    ),
    # Marathi dose / frequency / timing
    (
        "mr_dose",
        re.compile(
            r"(दिवसातून\s*(एकदा|दोनदा|तीनदा|चारदा|\d+\s*वेळा)"
            r"|दर\s*\d+\s*तासां?(नी)?"
            r"|सकाळी\s*(आणि|व|-)\s*(संध्याकाळी|रात्री)"
            r"|सकाळ\s*दुपार\s*संध्याकाळ"
            r"|जेवण्यापूर्वी|जेवणानंतर|उपाशी\s*पोटी|झोपण्यापूर्वी"
            r"|(एक|दोन|तीन|अर्धी|\d+(?:\.\d+)?)\s*(गोळी|गोळ्या|कॅप्सूल|चमचा|चमचे|थेंब|मिली|एमएल)"
            r"|\d+(?:\.\d+)?\s*(ml|mg)\s*(घ्या|खा|प्या)"
            r"|\d+\s*दिवस\s*(घ्या|खा|चालू\s*ठेवा))",
            re.IGNORECASE,
        ),
    ),
]


def check_dose_instructions(text):
    """Return (blocked: bool, rule_name: str | None) if text contains dose/timing instructions."""
    normalized = _normalize_text(text)
    if not normalized:
        return False, None
    for rule_name, pattern in DOSE_BLOCK_RULES:
        if pattern.search(normalized):
            return True, rule_name
    return False, None


def filter_llm_output(text):
    """Filter LLM text to block any output containing dose, frequency, or timing instructions."""
    raw = str(text or "").strip()
    if not raw:
        return {"blocked": False, "rule": None, "text": ""}
    blocked, rule = check_dose_instructions(raw)
    if blocked:
        return {"blocked": True, "rule": rule, "text": ""}
    return {"blocked": False, "rule": None, "text": raw}


# ---------------------------------------------------------------------------
# 3. Suggested-medicine check: ONLY "Listed" or "Not listed"
# ---------------------------------------------------------------------------
_USE_SYNONYMS = {
    "fever": ("fever", "pyrexia", "temperature", "बुखार", "ताप"),
    "pain": ("pain", "ache", "analgesic", "दर्द", "दुखणे", "वेदना"),
    "headache": ("headache", "migraine", "head pain", "सिरदर्द", "डोकेदुखी"),
    "cold": ("cold", "common cold", "runny nose", "nasal", "sneezing", "सर्दी", "जुकाम"),
    "cough": ("cough", "खांसी", "खोकला"),
    "allergy": ("allergy", "allergic", "rhinitis", "urticaria", "hives", "itching", "एलर्जी", "एलर्जिक", "पित्ती", "अॅलर्जी", "ॲलर्जी", "ॲलर्जिक", "खाज"),
    "acidity": ("acidity", "acid reflux", "gerd", "heartburn", "peptic", "ulcer", "indigestion", "एसिडिटी", "पित्त", "गैस"),
    "vomiting": ("vomit", "vomiting", "nausea", "emesis", "मतली", "उल्टी", "मळमळ", "उलटी"),
    "diarrhea": ("diarrhea", "diarrhoea", "loose motion", "दस्त", "जुलाब"),
    "stomach_pain": ("stomach pain", "abdominal pain", "cramps", "spasm", "colic", "पेट दर्द", "पोटदुखी"),
    "hypertension": ("hypertension", "high blood pressure", "blood pressure", "bp", "उच्च रक्तचाप", "रक्तदाब"),
    "diabetes": ("diabetes", "blood sugar", "glucose", "type 2", "मधुमेह", "शुगर"),
    "infection": ("infection", "bacterial", "antibiotic", "संक्रमण", "संसर्ग"),
    "anxiety": ("anxiety", "panic", "stress", "चिंता", "तनाव"),
    "inflammation": ("inflammation", "swelling", "inflammatory", "arthritis", "सूजन", "सूज"),
    "vitamin_d": ("vitamin d", "cholecalciferol", "bone", "विटामिन डी"),
    "tremor": ("tremor", "tremors", "कंपन"),
}

_STOP_CHECK_WORDS = {
    "i", "me", "my", "have", "having", "has", "had", "am", "is", "are", "was", "the", "a", "an",
    "for", "of", "in", "on", "with", "and", "or", "to", "very", "bad", "mild", "severe", "some",
    "from", "since", "days", "day", "feeling", "feel", "problem", "issue", "suffering", "getting",
    "treatment", "relief", "prevention", "control", "management", "symptoms", "symptom",
}


def _problem_tokens(text):
    norm = _normalize_text(text)
    words = re.findall(r"[a-z0-9\u0900-\u097f]+", norm)
    return [w for w in words if len(w) >= 2 and w not in _STOP_CHECK_WORDS]


def check_medicine_use_listed(problem, uses_list, lang="en"):
    """
    Strictly check whether the scanned medicine's listed uses mention the user's problem.
    Returns ONLY status "Listed" or "Not listed" — never recommends or chooses a medicine.
    """
    lbl = texts.get_labels(lang)
    cleaned_problem = _normalize_text(problem)
    if not cleaned_problem:
        return {
            "checked": False,
            "status": "Not listed",
            "status_label": lbl["check_not_listed"],
            "note": lbl["check_skipped_note"],
        }

    uses = [str(u).strip() for u in (uses_list or []) if str(u).strip()]
    if not uses:
        return {
            "checked": True,
            "status": "Not listed",
            "status_label": lbl["check_not_listed"],
            "note": lbl["check_no_uses_note"],
        }

    uses_joined = _normalize_text(" ; ".join(uses))
    tokens = _problem_tokens(cleaned_problem)
    is_listed = False

    # 1. Direct phrase match (problem inside listed uses)
    if len(cleaned_problem) >= 3 and re.search(rf"(?<!\w){re.escape(cleaned_problem)}(?!\w)", uses_joined):
        is_listed = True

    # 2. Meaningful token match (exact word boundary or strict fuzzy for long words)
    if not is_listed:
        use_words = re.findall(r"[a-z0-9\u0900-\u097f]+", uses_joined)
        for tok in tokens:
            if len(tok) >= 3 and tok in use_words:
                is_listed = True
                break
            if len(tok) >= 5 and any(fuzz.ratio(tok, uw) >= 88 for uw in use_words if len(uw) >= 5):
                is_listed = True
                break

    # 3. Synonym group match (both problem and uses hit the same medical concept)
    if not is_listed:
        for terms in _USE_SYNONYMS.values():
            p_hit = any(
                (re.search(rf"(?<!\w){re.escape(t)}(?!\w)", cleaned_problem) if t.isascii() else t in cleaned_problem)
                for t in terms
            )
            u_hit = any(
                (re.search(rf"(?<!\w){re.escape(t)}(?!\w)", uses_joined) if t.isascii() else t in uses_joined)
                for t in terms
            )
            if p_hit and u_hit:
                is_listed = True
                break

    status = "Listed" if is_listed else "Not listed"
    return {
        "checked": True,
        "status": status,
        "status_label": lbl["check_listed"] if is_listed else lbl["check_not_listed"],
        "note": lbl["check_disclaimer"],
    }


# ---------------------------------------------------------------------------
# 4. Optional user context & doctor summary (nothing stored!)
# ---------------------------------------------------------------------------
OPTIONAL_MAX_LEN = {
    "problem": 300,
    "duration": 120,
    "age": 40,
    "allergies": 300,
    "other_medicines": 400,
    "dose_reminder": 500,
}


def clean_optional_context(payload):
    """Sanitize optional fields while keeping dose_reminder verbatim (exact user text)."""
    src = payload if isinstance(payload, dict) else {}
    ctx = {}
    for key, max_len in OPTIONAL_MAX_LEN.items():
        val = src.get(key, "")
        if val is None:
            val = ""
        val = str(val)
        if key == "dose_reminder":
            # Keep user's prescription/label text EXACTLY as typed (only bound length & check whitespace-only)
            ctx[key] = val[:max_len] if val.strip() else ""
        else:
            ctx[key] = val.strip()[:max_len]
    return ctx


def has_optional_context(ctx):
    """True if at least one optional field was provided."""
    return any(bool(ctx.get(k)) for k in OPTIONAL_MAX_LEN)


def build_doctor_summary(ctx, lang="en"):
    """Build a structured summary of optional user-entered details for a doctor (no diagnosis)."""
    lbl = texts.get_labels(lang)
    fields = [
        ("problem", lbl["opt_problem"]),
        ("duration", lbl["opt_duration"]),
        ("age", lbl["opt_age"]),
        ("allergies", lbl["opt_allergies"]),
        ("other_medicines", lbl["opt_other_medicines"]),
    ]
    items = []
    for key, label in fields:
        value = (ctx.get(key) or "").strip()
        if value:
            items.append({"field": key, "label": label, "value": value})

    return {
        "provided": bool(items),
        "title": lbl["doctor_summary_title"],
        "items": items,
        "text": "\n".join(f"{it['label']}: {it['value']}" for it in items) if items else "",
        "dose_reminder_exact": ctx.get("dose_reminder", ""),
    }


def check_all_urgent_inputs(ctx=None, extra_text="", lang="en"):
    """Check urgent warning signs across problem, extra symptom text, and allergies."""
    parts = [str(extra_text or "")]
    if isinstance(ctx, dict):
        parts.append(str(ctx.get("problem", "")))
        parts.append(str(ctx.get("allergies", "")))
    return detect_urgent_symptoms(" ; ".join(p for p in parts if p.strip()), lang=lang)
