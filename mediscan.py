"""
mediscan.py 

    photo
      -> 1. read the text on the photo (OCR)
      -> 2. find the medicine NAME in your CSV
      -> 3. if the text is not enough, the image model GUESSES the medicine from the photo
      -> 4. find the expiry date
      -> 5. show what the medicine is used for (from your files)
      -> 6. English / Hindi / Marathi

Your dataset files are only READ. Nothing in your data folder is changed or created.
"""
import re
import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

import image_model
import settings
import texts

# ===========================================================================
# 1. SMALL TEXT HELPERS
# ===========================================================================
FORM_WORDS = {"tablet", "tablets", "capsule", "capsules", "syrup", "injection", "cream", "gel", "drops",
              "drop", "ointment", "suspension", "solution", "lotion", "powder", "sachet", "inhaler",
              "spray", "infusion", "shampoo", "oral"}
# words printed on every pack that are NOT the medicine name
STOP_WORDS = FORM_WORDS | {
    "ip", "bp", "usp", "each", "film", "coated", "uncoated", "contains", "contain", "mfg", "mfd", "exp",
    "expiry", "date", "batch", "b", "no", "store", "below", "protect", "from", "light", "moisture", "keep",
    "out", "reach", "children", "schedule", "warning", "price", "mrp", "rs", "inclusive", "all", "taxes",
    "manufactured", "marketed", "by", "ltd", "pvt", "limited", "pharma", "pharmaceuticals", "lic", "the",
    "of", "and", "for", "use", "only", "per", "tab", "strip", "mg", "mcg", "ml", "dispersible", "sustained",
    "release", "extended", "prolonged"}

# Common English / prescription words that collide with brand names in the 244k-row Indian medicine CSV
# (e.g. "rest" -> "Rest Tablet", "daily" -> "Daily Tablet", "chest" -> "Chest Tablet", "medicine" -> "Medicaine")
COMMON_NON_BRAND_WORDS = {
    "rest", "daily", "chest", "relief", "free", "normal", "medicine", "medicines", "medicaine",
    "morning", "evening", "night", "afternoon", "before", "after", "food", "meal", "meals",
    "dinner", "lunch", "breakfast", "water", "warm", "cold", "fever", "cough", "pain", "body",
    "head", "headache", "acidity", "throat", "stomach", "vomiting", "nausea", "allergy",
    "infection", "weakness", "dizzy", "days", "week", "weeks", "twice", "thrice", "once",
    "take", "sleep", "calm", "care", "life", "plus", "health", "safe", "good", "best",
    "pure", "fresh", "clear", "active", "total", "super", "ultra", "fast", "easy", "soft",
    "mild", "help", "well", "fine", "true", "next", "empty", "full", "half", "hour", "hours",
    "times", "time", "date", "note", "name", "review", "visit", "follow", "drink", "avoid",
    "check", "test", "report", "reports", "high", "blood", "sugar", "pulse", "pressure",
    "weight", "height", "patient", "doctor", "clinic", "hospital", "medical", "centre",
    "center", "advice", "diagnosis", "history", "signature", "address", "phone", "mobile",
    "email", "thank", "thanks", "please", "liquid", "steam", "gargle", "saline", "soup",
    "juice", "milk", "coffee", "fruit", "fruits", "oily", "spicy", "salt", "bring",
    "complaints", "symptoms", "temperature", "prescription", "physician", "surgeon",
    "general", "consulting", "pharmacy", "chemist",
}


def squash(text):
    """'Dolo-650 Tablet' -> 'dolo 650 tablet'"""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(text).lower())).strip()


def brand_key(name):
    """'Dolo 650 Tablet' -> 'dolo 650'  (the form word is removed)"""
    return " ".join(w for w in squash(name).split() if w not in FORM_WORDS)


def folder_to_key(folder_name):
    """Photo-folder name -> brand key.   'Alprax 0-25' -> 'alprax 0 25'   'Dolo-650' -> 'dolo 650'"""
    return brand_key(folder_name.replace("-", " "))


def comp_key(text):
    """'Paracetamol  (650mg)' -> 'paracetamol(650mg)'"""
    return re.sub(r"\s+", "", str(text).lower())


def _normalize_strength(raw_strength):
    """Normalize a strength string strictly, returning '' if missing or ambiguous.
    Example: '500 mg' -> '500mg', '0.50 mg / 5 ml' -> '0.5mg/5ml'."""
    s = re.sub(r"\s+", "", str(raw_strength or "").lower())
    if not s or not re.search(r"\d", s):
        return ""
    # Reject ambiguous or range strings
    if s in {"-", "na", "n/a", "qs", "q.s."} or "to" in s:
        return ""
    # Normalize trailing zeros in decimal numbers (e.g. 0.50 -> 0.5, 500.0 -> 500)
    def _clean_num(m):
        num = m.group(0)
        if "." in num:
            num = num.rstrip("0").rstrip(".")
        return num
    s = re.sub(r"\d+\.\d+", _clean_num, s)
    # Require a recognized unit or ratio (mg, mcg, g, kg, ml, l, iu, %, w/w, w/v, v/v, meq, mmol, million, billion, spores, units)
    if not re.search(r"(mg|mcg|ug|gm|g|kg|ml|l|iu|%|w/w|w/v|v/v|meq|mmol|unit|spore|billion|million)", s):
        return ""
    return s


def _normalize_dosage_form(form):
    """Normalize dosage form; return '' if missing or too generic/unsure."""
    f = re.sub(r"\s+", " ", str(form or "").strip().lower())
    if not f or f in {"other", "unknown", "n/a", "na", "none", "misc"}:
        return ""
    # Singularize common plural endings cleanly
    if f.endswith("s") and f not in {"drops", "respules", "granules", "lozenges", "capsules_keep"}:
        if f in {"tablets", "capsules", "syrups", "injections", "suspensions", "solutions", "creams", "gels", "ointments", "powders", "sprays", "inhalers", "sachets", "lotions"}:
            f = f[:-1]
    return f


def parse_composition_items(composition_text):
    """Parse 'Amoxycillin (500mg) + Clavulanic Acid (125mg)' into a sorted tuple of
    (ingredient_name, normalized_strength) pairs.
    Returns None if ANY ingredient is missing a valid strength or the text is ambiguous."""
    raw = str(composition_text or "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split("+")]
    if not parts or any(not p for p in parts):
        return None
    parsed = []
    for part in parts:
        # Expect "<name> (<strength>)" — require all ingredients to carry an explicit strength
        m = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", part)
        if not m:
            return None
        name = re.sub(r"\s+", " ", m.group(1).strip().lower())
        strength = _normalize_strength(m.group(2))
        if not name or not strength:
            return None
        parsed.append((name, strength))
    return tuple(sorted(parsed))


def make_composition_signature(composition_text, dosage_form):
    """Build a strict exact-match key: (normalized_form, sorted_ingredients_with_strengths).
    Returns None if unsure (missing/generic dosage form or incomplete ingredient/strength info)."""
    form = _normalize_dosage_form(dosage_form)
    items = parse_composition_items(composition_text)
    if not form or not items:
        return None
    return (form, items)


# ===========================================================================
# 2. READ YOUR CSV FILES (in memory only)
# ===========================================================================
def split_into_items(text):
    """The dataset joins items together: 'Pain reliefTreatment of Fever' -> ['Pain relief', 'Treatment of Fever']"""
    text = re.sub(r"(?<=[a-z\)])(?=[A-Z])", " ", str(text))
    small = {"of", "and", "or", "in", "for", "to", "the", "with", "by", "on", "at", "a"}
    items, current = [], []
    for word in text.split():
        if word[0].isupper() and current and current[-1].lower() not in small:
            items.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        items.append(" ".join(current))
    return [i.strip() for i in items if i.strip()]


class Data:
    """Holds your medicine files in memory."""


# text columns of the catalogue csv: uses, side effects, and precautions in English, Hindi and Marathi
TEXT_COLUMNS = [
    "uses_en", "uses_hi", "uses_mr",
    "side_effects_en", "side_effects_hi", "side_effects_mr",
    "precautions_en", "precautions_hi", "precautions_mr",
    "info_source",
]


def first_file(*names):
    """The first of these files that exists in your data folder (the updated '_1' file is preferred)."""
    for name in names:
        try:
            return settings.find_data_file(name)
        except FileNotFoundError:
            pass
    raise FileNotFoundError("Please copy " + " or ".join(names) + " into the folder: " + str(settings.DATA))


_data = None


def get_data():
    """Reads your 3 files once (about 10 seconds) and prepares fast look-up tables."""
    global _data
    if _data is not None:
        return _data
    d = Data()

    # ---- catalogue: indian_medicine_data.csv (+ dosage form from the second csv) ----
    cat = pd.read_csv(first_file("indian_medicine_data_1.csv", "indian_medicine_data.csv"),
                      dtype=str, low_memory=False).fillna("")
    cat = cat.rename(columns={"name": "brand", "manufacturer_name": "manufacturer"})
    extra_path = first_file("indian_pharmaceutical_products_clean_1.csv", "indian_pharmaceutical_products_clean.csv")
    extra_cols = ["brand_name", "dosage_form", "therapeutic_class", "is_discontinued", "price_inr"]
    try:
        extra = pd.read_csv(extra_path, usecols=extra_cols, dtype=str, low_memory=False).fillna("")
    except ValueError:
        extra = pd.read_csv(extra_path, usecols=["brand_name", "dosage_form", "therapeutic_class"],
                            dtype=str, low_memory=False).fillna("")
        extra["is_discontinued"] = ""
        extra["price_inr"] = ""
    if len(extra) == len(cat) and (extra["brand_name"].values == cat["brand"].values).all():
        cat["dosage_form"] = extra["dosage_form"].values
        cat["therapeutic_class"] = extra["therapeutic_class"].values
        cat["is_discontinued"] = extra["is_discontinued"].values
        cat["price_inr"] = extra["price_inr"].values
    else:
        cat["dosage_form"], cat["therapeutic_class"] = "", ""
        cat["is_discontinued"], cat["price_inr"] = "", ""
    parts = []
    for a, b in zip(cat["short_composition1"], cat["short_composition2"]):
        parts.append(" + ".join(re.sub(r"\s+", " ", str(x)).strip() for x in (a, b) if str(x).strip()))
    cat["composition"] = parts
    cat["ingredients"] = [
        "|".join(re.sub(r"\(.*?\)", "", p).strip().lower() for p in c.split("+") if p.strip()) for c in parts]
    cat["key"] = cat["brand"].map(brand_key)
    cat["comp_key"] = cat["composition"].map(comp_key)
    for column in TEXT_COLUMNS:                       # older csv files do not have these columns
        if column not in cat.columns:
            cat[column] = ""
    if "is_discontinued" not in cat.columns:
        cat["is_discontinued"] = ""
    cat = cat[cat["key"] != ""]
    cat = cat.drop_duplicates(subset=["key", "manufacturer", "comp_key"])
    d.cat = cat[["brand", "manufacturer", "dosage_form", "therapeutic_class", "composition",
                 "ingredients", "key", "comp_key", "is_discontinued", "price_inr"] + TEXT_COLUMNS].reset_index(drop=True)
    d.keys = list(d.cat["key"].unique())
    d.row_of_brand = {}                               # brand name -> row (a row that has uses is preferred)
    for number, (brand, uses) in enumerate(zip(d.cat["brand"], d.cat["uses_en"])):
        if brand.lower() not in d.row_of_brand or uses:
            d.row_of_brand.setdefault(brand.lower(), number)
            if uses:
                d.row_of_brand[brand.lower()] = number
    d.rows_of_key = d.cat.groupby("key").indices

    # Exact composition + dosage form lookup table (strict: all ingredients + strengths + form)
    d.rows_of_exact_sig = {}
    for idx, (comp, form) in enumerate(zip(d.cat["composition"], d.cat["dosage_form"])):
        sig = make_composition_signature(comp, form)
        if sig is not None:
            d.rows_of_exact_sig.setdefault(sig, []).append(idx)

    salt = {"hydrochloride", "sodium", "potassium", "calcium", "sulphate", "sulfate", "phosphate", "acid",
            "hcl", "magnesium", "chloride", "citrate", "acetate"}
    names = set()
    for text in d.cat["ingredients"]:
        names.update(n for n in text.split("|") if len(n) >= 6 and n not in salt)
    d.ingredients = sorted(names)
    d.ingredient_set = set(d.ingredients)

    # ---- uses and side effects: the parquet file ----
    kb = pd.read_parquet(settings.find_data_file("train-00000-of-00001.parquet"))
    for col in kb.columns:
        kb[col] = kb[col].astype(str).replace("nan", "")
    kb["key"] = kb["name"].map(brand_key)
    kb["comp_key"] = kb["composition"].map(comp_key)
    kb = kb.drop_duplicates(subset=["key"]).reset_index(drop=True)
    d.kb = kb
    d.kb_row_of_key = {k: i for i, k in enumerate(kb["key"])}
    d.kb_row_of_comp = {}
    for i, c in enumerate(kb["comp_key"]):
        if c:
            d.kb_row_of_comp.setdefault(c, i)
    _data = d
    return d


def find_same_composition(medicine, limit=10):
    """Strict same-composition search: match ALL ingredients, strengths, and dosage form from the CSV.
    If composition or dosage form is missing, incomplete, or ambiguous, return no match."""
    if not medicine:
        return {"matched": False, "unsure": True, "signature": None, "total_matches": 0, "matches": []}

    sig = make_composition_signature(medicine.get("composition", ""), medicine.get("dosage_form", ""))
    if sig is None:
        return {"matched": False, "unsure": True, "signature": None, "total_matches": 0, "matches": []}

    d = get_data()
    candidate_indices = d.rows_of_exact_sig.get(sig, [])
    current_brand = str(medicine.get("brand", "")).strip().lower()
    current_key = brand_key(current_brand)

    matches = []
    seen_brands = set()
    for idx in candidate_indices:
        row = d.cat.iloc[idx]
        row_brand = str(row["brand"]).strip()
        row_key = str(row["key"]).strip()
        # Exclude the scanned brand itself
        if row_brand.lower() == current_brand or (current_key and row_key == current_key):
            continue
        if row_brand.lower() in seen_brands:
            continue
        seen_brands.add(row_brand.lower())
        disc_raw = str(row.get("is_discontinued", "")).strip().lower()
        discontinued = disc_raw in {"true", "1", "yes"}
        matches.append({
            "brand": row_brand,
            "manufacturer": str(row["manufacturer"]).strip(),
            "composition": str(row["composition"]).strip(),
            "dosage_form": str(row["dosage_form"]).strip(),
            "price_inr": str(row.get("price_inr", "")).strip(),
            "is_discontinued": discontinued,
        })

    # Active medicines first, then alphabetical
    matches.sort(key=lambda m: (m["is_discontinued"], m["brand"].lower()))
    sig_display = {
        "dosage_form": sig[0],
        "ingredients": [{"name": n, "strength": s} for n, s in sig[1]],
    }
    return {
        "matched": bool(matches),
        "unsure": False,
        "signature": sig_display,
        "total_matches": len(matches),
        "matches": matches[:limit],
    }


# ===========================================================================
# 3. READ THE TEXT ON THE PHOTO (OCR)
# ===========================================================================
_ocr = None


def get_ocr():
    """RapidOCR (PaddleOCR models) - loaded once, no GPU needed."""
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def photo_versions(image, long_side=1280):
    """A normal copy and a sharper copy (more contrast) - the OCR reads some words better on each."""
    scale = long_side / max(image.shape[:2])
    normal = cv2.resize(image, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    light, a, b = cv2.split(cv2.cvtColor(normal, cv2.COLOR_BGR2LAB))
    light = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(light)
    sharp = cv2.cvtColor(cv2.merge([light, a, b]), cv2.COLOR_LAB2BGR)
    sharp = cv2.addWeighted(sharp, 1.5, cv2.GaussianBlur(sharp, (0, 0), 3), -0.5, 0)
    return {"normal": normal, "sharp": sharp}


def ocr_boxes(picture, min_score=0.4):
    """[{'text', 'score', 'box'}, ...] found in one picture."""
    result, _ = get_ocr()(picture)
    return [{"text": t.strip(), "score": float(s), "box": b} for b, t, s in (result or [])
            if t.strip() and float(s) >= min_score]


def read_text(image):
    """All text lines of the photo. Tries the cropped strip normal + sharp; if no medicine name is found
    it turns the photo (strips are often upside down or sideways)."""
    strip = image_model.crop_strip(image)
    versions = photo_versions(strip)
    lines = []

    def read(picture, turn=None):
        if turn is not None:
            picture = cv2.rotate(picture, turn)
        for item in ocr_boxes(picture):
            if item["text"] not in lines:
                lines.append(item["text"])
        return match_name(lines)

    read(versions["normal"])
    match = read(versions["sharp"])
    for turn in (cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        if match["found"]:
            break
        match = read(versions["normal"], turn)
    return lines


# ===========================================================================
# 4. FIND THE MEDICINE NAME IN YOUR CSV (from the text)
# ===========================================================================
def word_groups(lines, max_words=4, max_groups=80):
    """['DOLO 650', 'Paracetamol Tablets'] -> ['paracetamol', 'dolo 650', 'dolo', ...]"""
    groups = []
    for line in lines:
        words = [w for w in squash(line).split() if w not in STOP_WORDS]
        for size in range(1, max_words + 1):
            for start in range(len(words) - size + 1):
                g = " ".join(words[start:start + size])
                if len(g) >= 4 and re.search(r"[a-z]", g):
                    groups.append(g)
    return sorted(dict.fromkeys(groups), key=len, reverse=True)[:max_groups]


def find_ingredients(lines):
    """Ingredient names (paracetamol ...) seen in the text, even if the OCR glued the words together."""
    glued = [squash(l).replace(" ", "") for l in lines if len(squash(l)) >= 6]
    found = []
    for name in get_data().ingredients:
        n = name.replace(" ", "")
        if any(fuzz.partial_ratio(n, line) >= 88 and len(line) >= 0.8 * len(n) for line in glued):
            found.append(name)
    return found


def find_strengths(lines):
    """'Paracetamol 650 mg' -> ['650mg']"""
    found = re.findall(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|iu)\b", " ".join(lines).lower())
    return list(dict.fromkeys(n + u for n, u in found))


def match_name(lines):
    """Compares the text with the brand names of your CSV (RapidFuzz allows small OCR mistakes).
    Returns {'found', 'confidence': high|medium|low|none, 'medicine': row, ...}"""
    d = get_data()
    ingredients, strengths = find_ingredients(lines), find_strengths(lines)
    result = {"found": False, "confidence": "none", "score": 0, "medicine": None, "ambiguous": False,
              "ingredients_seen": ingredients, "strengths_seen": strengths}

    # score the brand names that look like some part of the text.
    # Short words must match almost exactly, otherwise 'random' would match 'Ranidom'.
    scores = {}
    for g in word_groups(lines):
        if " " not in g and g in COMMON_NON_BRAND_WORDS:
            continue
        for key, score, _ in process.extract(g, d.keys, scorer=fuzz.ratio, limit=3,
                                             score_cutoff=95 if len(g) < 8 else 88):
            if " " not in key and key in COMMON_NON_BRAND_WORDS:
                continue
            scores[key] = max(score, scores.get(key, 0))
    if not scores:
        return result
    # a plain ingredient name ('paracetamol') says less than a brand name ('dolo 650')
    best_key, best_score = max(scores.items(), key=lambda kv: (kv[1] - (5 if kv[0] in d.ingredient_set else 0), len(kv[0])))

    rows = d.cat.iloc[d.rows_of_key[best_key]]
    with_strength = [any(s in ck for s in strengths) for ck in rows["comp_key"]]    # use the printed strength
    if strengths and any(with_strength):
        rows = rows[with_strength]
    ambiguous = rows["comp_key"].nunique() > 1
    text = squash(" ".join(lines))                                                  # prefer the printed company
    makers = [fuzz.partial_ratio(squash(m), text) if m else 0 for m in rows["manufacturer"]]
    row = rows.iloc[int(np.argmax(makers))] if max(makers) >= 85 else rows.iloc[0]

    agrees = any(fuzz.ratio(i, n) >= 85 for i in ingredients for n in row["ingredients"].split("|"))
    strength_ok = not strengths or any(s in row["comp_key"] for s in strengths)
    if best_score >= 92 and agrees and strength_ok and not ambiguous:
        confidence = "high"
    elif best_score >= 88 and (agrees or not ingredients) and strength_ok:
        confidence = "medium"
    else:
        confidence = "low"
    result.update(found=True, confidence=confidence, score=best_score, ambiguous=ambiguous, medicine=row.to_dict())
    return result


def find_in_csv(medicine_name):
    """A medicine name (for example from the image model) -> its row in your CSV, or None."""
    d = get_data()
    key = folder_to_key(medicine_name)
    hit = process.extractOne(key, d.keys, scorer=fuzz.ratio, score_cutoff=88)
    return d.cat.iloc[d.rows_of_key[hit[0]][0]].to_dict() if hit else None


# ===========================================================================
# 5. EXPIRY DATE   (if we are not sure: 'unknown' - never 'valid' by guessing)
# ===========================================================================
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
          "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
NUMBER_DATE = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])\s*[/\-.]\s*(\d{4}|\d{2})(?!\d)")      # 08/2026  08-26
SPACE_DATE = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])\s+(20\d{2})(?!\d)")                    # 08 2026
WORD_DATE = re.compile(r"([A-Z]{3,9})[\s.\-/,]*(\d{4}|\d{2})(?!\d)")                     # AUG 2026  AUG-26


def all_dates(text):
    """Every month/year in the text: [(position, month, year)]"""
    found = [(m.start(), int(m.group(1)), m.group(2)) for p in (NUMBER_DATE, SPACE_DATE) for m in p.finditer(text)]
    for m in WORD_DATE.finditer(text):
        if m.group(1)[:3].lower() in MONTHS:
            found.append((m.start(), MONTHS[m.group(1)[:3].lower()], m.group(2)))
    dates = []
    for pos, month, y in found:
        year = int(y) + 2000 if len(y) == 2 else int(y)
        if 2000 <= year <= 2100:
            dates.append((pos, month, year))
    return dates


def find_expiry(lines, today=None):
    """{'status': valid | expiring_soon | expired | unknown, 'date': '08/2026', 'note': ''}"""
    today = today or datetime.date.today()
    text = " ".join(lines).upper()
    for w in ("EXP.", "EXPIRY", "EXPIRES", "EXPIRE"):
        text = text.replace(w, "EXP ")
    with_exp, without_exp = [], []
    for pos, month, year in all_dates(text):
        before = text[max(0, pos - 14):pos]
        if re.search(r"EXP|EXR|EXD|\bXP", before):                 # OCR sometimes drops the E of EXP
            with_exp.append((month, year))
        elif not re.search(r"MFG|MFD|MANUF|PREP", before):         # ignore manufacturing dates
            without_exp.append((month, year))
    with_exp = list(dict.fromkeys(with_exp))

    if len(with_exp) == 1:
        month, year = with_exp[0]
        left = (year - today.year) * 12 + (month - today.month)
        status = "expired" if left < 0 else "expiring_soon" if left <= 2 else "valid"
        return {"status": status, "date": f"{month:02d}/{year}", "note": ""}
    if len(with_exp) > 1:
        return {"status": "unknown", "date": "", "note": "Several expiry dates were read: "
                + ", ".join(f"{m:02d}/{y}" for m, y in with_exp)}
    if without_exp:
        return {"status": "unknown", "date": "", "note": "A date was seen but it is not marked EXP: "
                + ", ".join(f"{m:02d}/{y}" for m, y in list(dict.fromkeys(without_exp))[:2])}
    return {"status": "unknown", "date": "", "note": ""}


# ===========================================================================
# 6. WHAT THE MEDICINE IS USED FOR (from your files) + translation
# ===========================================================================
_translations = {}


def translate_list(items, lang):
    """English -> Hindi / Marathi (deep-translator, needs internet). Returns (items, worked)."""
    if lang == "en" or not items:
        return items, True
    try:
        from deep_translator import GoogleTranslator
        tr = GoogleTranslator(source="en", target=lang)
        for item in items:
            if (item, lang) not in _translations:
                _translations[(item, lang)] = tr.translate(item)
        return [_translations[(item, lang)] for item in items], True
    except Exception as error:
        print("Translation failed:", error)   # see the reason here in the terminal
        return items, False                   # show English and tell the user


def no_info(hidden=False):
    return {"available": False, "hidden": hidden, "uses": [], "uses_en": [], "side_effects": [],
            "precautions": [], "source": "", "reviewed": False, "from_other_brand": False,
            "other_brand_name": "", "machine_translated": False, "translation_failed": False}


def split_csv_items(text):
    """'Relief of pain; Fever' -> ['Relief of pain', 'Fever']"""
    return [part.strip() for part in str(text).split(";") if part.strip()]


def info_from_csv(medicine, lang):
    """Uses / side effects / precautions written in the catalogue csv itself (with ready Hindi and Marathi text).
    Returns None if this medicine has none there."""
    d = get_data()
    number = d.row_of_brand.get(str(medicine["brand"]).lower())
    if number is None:
        return None
    row = d.cat.iloc[number]
    if not (row["uses_en"] or row["side_effects_en"] or row.get("precautions_en", "")):
        return None
    info, translated_ok = no_info(), True
    info.update(available=True, source=row["info_source"] or settings.KB_SOURCE,
                uses_en=split_csv_items(row["uses_en"]))
    for field, name in (("uses", "uses"), ("side_effects", "side_effects"), ("precautions", "precautions")):
        english = row.get(field + "_en", "")
        if not english:
            continue
        own = row.get(field + "_" + lang, "") if lang != "en" else english
        if lang == "en" or (own and own != english):          # a real Hindi / Marathi text is written in the csv
            info[name] = split_csv_items(own)
        else:                                                 # only English there: translate it
            info[name], ok = translate_list(split_csv_items(english), lang)
            translated_ok = translated_ok and ok
            info["machine_translated"] = info["machine_translated"] or ok
    info["translation_failed"] = not translated_ok
    return info


def info_for(medicine, confidence, lang="en"):
    """Uses, side effects, and precautions of a medicine. Low confidence -> nothing is shown (it could be another medicine)."""
    if confidence == "low":
        return no_info(hidden=True)
    from_csv = info_from_csv(medicine, lang)
    if from_csv is not None:
        return from_csv
    d = get_data()
    info = no_info()
    row_number = d.kb_row_of_key.get(brand_key(medicine["brand"]))
    if row_number is None and medicine.get("composition"):
        row_number = d.kb_row_of_comp.get(comp_key(medicine["composition"]))     # same composition, other brand
        info["from_other_brand"] = row_number is not None
    if row_number is None:
        return info
    row = d.kb.iloc[row_number]
    uses_en = split_into_items(row["uses"])
    info.update(available=True, source=settings.KB_SOURCE,
                uses=uses_en, uses_en=uses_en, side_effects=split_into_items(row["side_effects"]),
                precautions=[], other_brand_name=row["name"] if info["from_other_brand"] else "")
    if lang != "en":
        info["uses"], ok1 = translate_list(info["uses"], lang)
        info["side_effects"], ok2 = translate_list(info["side_effects"], lang)
        info["machine_translated"], info["translation_failed"] = ok1 and ok2, not (ok1 and ok2)
    return info


# ===========================================================================
# 7. PUT IT ALL TOGETHER
# ===========================================================================
def same_medicine(brand, folder_name):
    """Do a CSV brand and a photo-folder name mean the same medicine?"""
    a, b = brand_key(brand).replace(" ", ""), folder_to_key(folder_name).replace(" ", "")
    return fuzz.ratio(a, b) >= 80


# Words printed specifically on medicine packs (NOT prescription shorthand like Rx/Tab/ml/mg),
# so a handwritten prescription cannot trick decide() into trusting a pure image-model guess.
PACK_TEXT_WORDS = {
    "ip", "bp", "usp", "exp", "expiry", "mfg", "mfd", "batch", "mrp", "pharma", "pharmaceuticals",
    "contains", "contain", "composition", "coated", "uncoated", "dispersible", "sustained",
    "extended", "prolonged", "manufactured", "marketed", "moisture", "protect", "store",
    "tablet", "tablets", "capsule", "capsules", "injection", "suspension", "solution",
    "lotion", "ointment", "sachet", "inhaler", "oral", "lic", "pvt", "ltd", "limited",
    "inclusive", "taxes", "schedule",
}


def has_medicine_text_cues(lines, text_match):
    """Return True when OCR found real medicine-pack evidence (brand, ingredient, strength with unit,
    or pack-specific terms). Excludes bare prescription shorthand like Rx/Tab/Syp so non-strip
    photos cannot trigger a random syrup/tablet guess from the image model."""
    t = text_match or {}
    if t.get("found") or t.get("ingredients_seen"):
        return True
    if not lines:
        return False
    joined = squash(" ".join(lines))
    words = set(joined.split())
    if words & PACK_TEXT_WORDS:
        return True
    return False


# ===========================================================================
# 7b. PRESCRIPTION DETECTION (printed reader vs handwritten rejection)
# ===========================================================================
RX_FORM_PREFIX_RE = re.compile(
    r"^\s*(?:\d+\s*[.):\-]\s*)?"
    r"(tab(?:let)?s?|cap(?:sule)?s?|syp|syrup|susp(?:ension)?|inj(?:ection)?|drop(?:s)?|"
    r"oint(?:ment)?|gel|cream|spray|inhaler|sachet|lotion|sol(?:ution)?)"
    r"(?:\.|\s+|(?=[A-Z]))",
    re.IGNORECASE,
)

RX_DOSAGE_TAIL_RE = re.compile(
    r"(?:\s*[-–—:,]\s*|\s+)"
    r"(?:\d\s*[-/]\s*\d\s*[-/]\s*\d|"
    r"(?:od|bd|bid|tds|tid|qid|qds|sos|stat|hs|ac|pc)\b|"
    r"(?:once|twice|thrice)\s*(?:daily|a\s*day)|"
    r"(?:before|after)\s*(?:food|meal|meals|breakfast|lunch|dinner|bed)|"
    r"(?:for|x)\s*\d+\s*(?:day|days|week|weeks|month|months)\b|"
    r"at\s*bed\s*time|bed\s*time|empty\s*stomach).*$",
    re.IGNORECASE,
)

RX_HEADER_NOISE_RE = re.compile(
    r"(clinic|hospital|nursing\s*home|polyclinic|medical\s*cent|health\s*cent|"
    r"patient\s*name|\bpatient\b|\bdoctor\b|\bdr\.?\s+[a-z]|\bmbbs\b|\bbams\b|\bbhms\b|"
    r"\bdiagnosis\b|\badvice\b|follow\s*up|followup|review\s*after|next\s*visit|"
    r"signature|\breg\.?\s*no|\buhid\b|\bopd\b|\bipd\b|\bcomplaints\b|\bvitals\b|"
    r"\bpulse\b|\btemp(?:erature)?\b|\bspo2\b|\bweight\b|\baddress\b|\bphone\b|\bmobile\b|"
    r"\bdate\s*:|\bage\s*:|\bsex\s*:|\bgender\s*:)",
    re.IGNORECASE,
)

RX_FORM_MAP = {
    "tab": "tablet", "tablet": "tablet", "tablets": "tablet",
    "cap": "capsule", "capsule": "capsule", "capsules": "capsule",
    "syp": "syrup", "syrup": "syrup", "susp": "suspension", "suspension": "suspension",
    "inj": "injection", "injection": "injection",
    "drop": "drops", "drops": "drops",
    "oint": "ointment", "ointment": "ointment",
    "gel": "gel", "cream": "cream", "spray": "spray",
    "inhaler": "inhaler", "sachet": "sachet", "lotion": "lotion",
    "sol": "solution", "solution": "solution",
}


def _normalize_rx_text(text):
    """Add spaces into common RapidOCR-glued prescription tokens (e.g. '2.SypBenadryl' -> '2. Syp Benadryl')."""
    s = str(text or "")
    s = re.sub(r"(\d+[.)])(?=[A-Za-z])", r"\1 ", s)
    s = re.sub(r"(?i)\b(patientname|afterfood|beforefood|aftermeal|beforebreakfast|afterbreakfast|afterdinner|afterlunch|followup|medicalclinic|take\s*rest|warmwater)\b",
               lambda m: {
                   "patientname": "patient name",
                   "afterfood": "after food",
                   "beforefood": "before food",
                   "aftermeal": "after meal",
                   "beforebreakfast": "before breakfast",
                   "afterbreakfast": "after breakfast",
                   "afterdinner": "after dinner",
                   "afterlunch": "after lunch",
                   "followup": "follow up",
                   "medicalclinic": "medical clinic",
                   "warmwater": "warm water",
               }.get(m.group(0).lower(), m.group(0)), s)
    s = re.sub(r"(?i)\b(tab|cap|syp|syrup|inj|susp|oint|drop|drops)\.?(?=[A-Z][a-z])", r"\1 ", s)
    # Split glued brand + strength (e.g. 'Benadryl5ml' -> 'Benadryl 5ml', 'Dolo650mg' -> 'Dolo 650mg')
    s = re.sub(r"(?i)([a-z])(\d+(?:\.\d+)?\s*(?:mg|mcg|ml|gm|iu))\b", r"\1 \2", s)
    s = re.sub(r"(?i)\b(od|bd|bid|tds|tid|qid|sos)(?=[a-z])", r"\1 ", s)
    s = re.sub(r"(?i)([a-z0-9])(\d\s*-\s*\d\s*-\s*\d)", r"\1 \2", s)
    s = re.sub(r"(?i)(\d-\d-\d)([a-z])", r"\1 \2", s)
    s = re.sub(r"(?i)(age:\d+)(sex:)", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_prescription(lines):
    """Return True if OCR lines look like a doctor's prescription rather than a medicine strip."""
    if not lines:
        return False
    norm_lines = [_normalize_rx_text(l) for l in lines if str(l).strip()]
    joined = " | ".join(norm_lines)
    low = joined.lower()

    rx_score = 0
    has_rx_header = False

    # Strong clinical/header cues
    if re.search(r"(?:^|[^a-z])(rx|r/x)(?:[^a-z]|$)|℞", low):
        rx_score += 3
        has_rx_header = True
    if re.search(r"\bpatient\b|\bpatient name\b", low):
        rx_score += 2
        has_rx_header = True
    if re.search(r"\bdr\.?\s+[a-z]|\bdoctor\b|\bmbbs\b|\bbams\b|\bbhms\b", low):
        rx_score += 2
        has_rx_header = True
    if re.search(r"\bclinic\b|\bhospital\b|\bnursing home\b|\bpolyclinic\b|\bmedical cent", low):
        rx_score += 2
        has_rx_header = True
    if re.search(r"\bdiagnosis\b|\bcomplaints\b|\bc/o\b|\bh/o\b|\badvice\b|follow\s*up|\bopd\b|\buhid\b|\breg\.?\s*no\b|\bsignature\b", low):
        rx_score += 2
    if re.search(r"\bage\b", low) and re.search(r"\bsex\b|\bmale\b|\bfemale\b|\bgender\b", low):
        rx_score += 2

    # Prescription-style medicine & dosing shorthand lines
    med_line_count = 0
    for ln in norm_lines:
        if RX_FORM_PREFIX_RE.match(ln):
            med_line_count += 1
    if med_line_count >= 1:
        rx_score += min(3, med_line_count)
    if re.search(r"\b\d\s*-\s*\d\s*-\s*\d\b", low):
        rx_score += 2
    if re.search(r"\b(od|bd|bid|tds|tid|qid|sos|stat)\b", low):
        rx_score += 1
    if re.search(r"(twice|thrice|once)\s*daily|(after|before)\s*(food|meal|breakfast|lunch|dinner)", low):
        rx_score += 1

    # Medicine-strip packaging cues
    pack_score = 0
    for pat in (
        r"\bmfg\b|\bmfd\b|\bmanufactured\b",
        r"\bexp\b|\bexpiry\b",
        r"\bbatch\b|\bb\.?\s*no\b",
        r"\bmrp\b|inclusive of all taxes",
        r"\blic\.?\s*no\b|\bpvt\.?\s*ltd\b|\bmarketed by\b",
        r"each\s+(?:film\s+)?(?:un)?coated|store below|protect from light|keep out of reach",
    ):
        if re.search(pat, low):
            pack_score += 2

    if rx_score >= 3 and rx_score > pack_score:
        return True
    if has_rx_header and rx_score >= 2 and pack_score == 0:
        return True
    return False


def _ocr_ink_and_pen_stats(image, ocr_items):
    """Estimate (ocr_ink_coverage, blue_pen_ratio) inside the prescription body."""
    h, w = image.shape[:2]
    scale = 1280 / max(h, w)
    resized = cv2.resize(image, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold picks out dark ink/text strokes even under uneven phone lighting
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 18) > 0
    # Remove long horizontal/vertical rules and page borders so dividers don't count as unread handwriting
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, rw // 10), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, rh // 10)))
    rules = (cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, h_kernel) > 0) | \
            (cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, v_kernel) > 0)
    ink = ink & (~rules)

    # Ignore narrow outer margin (page edges)
    margin_y, margin_x = int(rh * 0.04), int(rw * 0.04)
    body_mask = np.zeros((rh, rw), dtype=bool)
    body_mask[int(rh * 0.18):rh - margin_y, margin_x:rw - margin_x] = True

    # Build mask of all OCR boxes (slightly dilated to allow tight padding)
    box_mask = np.zeros((rh, rw), dtype=np.uint8)
    for item in ocr_items:
        box = item.get("box")
        if box is None:
            continue
        pts = np.array(box, dtype=np.int32)
        if pts.shape == (4, 2):
            cv2.fillConvexPoly(box_mask, pts, 255)
    box_mask = cv2.dilate(box_mask, np.ones((15, 15), np.uint8)) > 0

    all_ink = ink[margin_y:rh - margin_y, margin_x:rw - margin_x]
    all_ink_count = int(all_ink.sum())
    if all_ink_count < 100:
        return 1.0, 0.0
    covered = int((ink & box_mask)[margin_y:rh - margin_y, margin_x:rw - margin_x].sum())
    coverage = covered / max(all_ink_count, 1)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    blue_pen = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 145) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 25) & (hsv[:, :, 2] <= 225)
    body_ink_count = int((ink & body_mask).sum())
    blue_ratio = int((ink & body_mask & blue_pen).sum()) / max(body_ink_count, 1) if body_ink_count >= 80 else 0.0
    return float(coverage), float(blue_ratio)


def classify_prescription(image, ocr_items):
    """Classify a prescription image as 'printed' or 'handwritten'.
    Conservative by design: any handwritten cue causes safe rejection."""
    items = [it for it in (ocr_items or []) if str(it.get("text", "")).strip()]
    if not items:
        return "handwritten", {"reason": "no_text"}

    scores = [float(it.get("score", 0.0)) for it in items]
    avg_score = float(np.mean(scores))
    high_conf_frac = sum(s >= 0.85 for s in scores) / len(scores)
    n_good = sum(s >= 0.80 for s in scores)

    # Check box angle consistency (relative variance handles uniformly tilted photos of printed Rx)
    angles = []
    for it in items:
        box = it.get("box")
        if box is not None:
            pts = np.array(box, dtype=np.float32)
            if pts.shape == (4, 2):
                dx, dy = pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1]
                if abs(dx) > 5 or abs(dy) > 5:
                    angles.append(float(np.degrees(np.arctan2(dy, dx))))
    angle_std = float(np.std(angles)) if len(angles) >= 3 else 0.0

    # Check ink coverage and blue/indigo pen ink in the body
    coverage, blue_ratio = _ocr_ink_and_pen_stats(image, items)

    stats = {
        "n_lines": len(items),
        "n_good": n_good,
        "avg_score": round(avg_score, 3),
        "high_conf_frac": round(high_conf_frac, 3),
        "angle_std": round(angle_std, 2),
        "ink_coverage": round(coverage, 3),
        "blue_pen_ratio": round(blue_ratio, 3),
    }
    if n_good < 3:
        return "handwritten", {**stats, "reason": "too_few_clear_lines"}
    if avg_score < 0.85 or high_conf_frac < 0.65:
        return "handwritten", {**stats, "reason": "low_ocr_confidence"}
    if blue_ratio >= 0.25:
        return "handwritten", {**stats, "reason": "blue_pen_ink"}
    if coverage < 0.45:
        return "handwritten", {**stats, "reason": "unrecognized_ink_strokes"}
    if angle_std > 3.5:
        return "handwritten", {**stats, "reason": "irregular_line_angles"}
    return "printed", {**stats, "reason": "ok"}


def _match_rx_candidate(raw_candidate, form_hint, strength_list, with_strength_num=""):
    """Match a cleaned medicine candidate from a printed prescription against the CSV.
    Tries brand+strength number first (e.g. 'dolo 650' -> 'Dolo 650 Tablet' instead of 'Dolo Drops')."""
    d = get_data()
    search_sources = [s for s in (with_strength_num, raw_candidate) if s]
    phrases = []
    for src in search_sources:
        ck = brand_key(src)
        words = [w for w in ck.split() if w not in STOP_WORDS]
        for size in (min(3, len(words)), min(2, len(words)), 1):
            if size <= 0:
                continue
            p = " ".join(words[:size])
            if len(p) >= 3 and re.search(r"[a-z]", p) and p not in phrases:
                phrases.append(p)
    if not phrases:
        return None, 0.0, "none"

    def _pick_best_row(key):
        rows = d.cat.iloc[d.rows_of_key[key]]
        form_matched = False
        if form_hint:
            form_mask = [str(f).strip().lower() == form_hint or form_hint in str(f).strip().lower() for f in rows["dosage_form"]]
            if any(form_mask):
                rows = rows[form_mask]
                form_matched = True
        if strength_list:
            st_mask = [any(s in ck for s in strength_list) for ck in rows["comp_key"]]
            if any(st_mask):
                rows = rows[st_mask]
        with_info = [bool(u) for u in rows["uses_en"]]
        row = rows[with_info].iloc[0] if any(with_info) else rows.iloc[0]
        return row.to_dict(), form_matched

    best_hit = None
    best_rank = (-1.0, -1, -1, -1)
    best_score = 0.0
    for p in phrases:
        if " " not in p and p in COMMON_NON_BRAND_WORDS:
            continue
        cutoff = 92 if len(p) >= 6 else 95
        for key, score, _ in process.extract(p, d.keys, scorer=fuzz.ratio, limit=5, score_cutoff=cutoff):
            if " " not in key and key in COMMON_NON_BRAND_WORDS:
                continue
            _, form_ok = _pick_best_row(key)
            has_num = 1 if re.search(r"\d", key) else 0
            rank = (float(score), 1 if form_ok else 0, has_num, 1 if key == p else 0)
            if rank > best_rank:
                best_rank = rank
                best_hit = key
                best_score = float(score)
        # Stop early when we already have an exact match that also agrees on dosage form
        if best_hit and best_score >= 98 and best_rank[1] == 1:
            break

    # Fallback: match release-suffix brands like "Pan-D" -> "pan d pr" / "pan d sr" when form matches
    if not best_hit:
        release_suffixes = {"pr", "sr", "xr", "er", "cr", "dr", "mr", "dt", "md", "ds", "plus"}
        for p in phrases:
            if len(p) < 4 or (" " not in p and p in COMMON_NON_BRAND_WORDS):
                continue
            prefix = p + " "
            candidates = [k for k in d.keys if k.startswith(prefix)]
            for key in candidates:
                rest = key[len(prefix):].strip()
                if rest not in release_suffixes:
                    continue
                _, form_ok = _pick_best_row(key)
                if form_hint and not form_ok:
                    continue
                best_hit = key
                best_score = 92.0
                break
            if best_hit:
                break

    if not best_hit:
        return None, 0.0, "none"

    row_dict, _ = _pick_best_row(best_hit)
    confidence = "high" if best_score >= 95 and (form_hint or strength_list) else "medium"
    return row_dict, best_score, confidence


def extract_prescription_medicines(ocr_items, lang="en"):
    """Extract matched medicines (NO generated doses/timings) from a printed prescription."""
    results = []
    seen_keys = set()
    for item in ocr_items or []:
        if float(item.get("score", 0.0)) < 0.85:
            continue
        raw = _normalize_rx_text(item.get("text", ""))
        if not raw or len(raw) < 4:
            continue
        # Check if line has medicine-line indicator (Tab/Cap/Syp/Inj prefix or strength unit)
        m_prefix = RX_FORM_PREFIX_RE.match(raw)
        has_strength = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|gm|iu)\b", raw.lower()))
        if not m_prefix and not has_strength:
            continue
        # Skip header/footer/advice lines even if they mention a number/unit
        if not m_prefix and RX_HEADER_NOISE_RE.search(raw):
            continue

        form_hint = ""
        body = raw
        if m_prefix:
            prefix_tok = m_prefix.group(1).lower().rstrip(".")
            form_hint = RX_FORM_MAP.get(prefix_tok, "")
            body = raw[m_prefix.end():].strip()

        # Strip dosing tail (1-0-1, BD, after food, for 5 days, etc.) without inventing any dose
        strengths = find_strengths([body])
        body_no_tail = RX_DOSAGE_TAIL_RE.sub("", body).strip(" -–—:,.")
        # Variant keeping the number ("Dolo 650") helps match "Dolo 650 Tablet" over "Dolo Drops"
        body_with_num = re.sub(r"(?i)\b(\d+(?:\.\d+)?)\s*(?:mg|mcg|ml|gm|iu)\b", r"\1", body_no_tail)
        body_with_num = re.sub(r"\s+", " ", body_with_num).strip(" -–—:,.")
        body_clean = re.sub(r"(?i)\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|gm|iu)\b", " ", body_no_tail)
        body_clean = re.sub(r"\s+", " ", body_clean).strip(" -–—:,.")
        if not body_clean and not body_with_num:
            continue

        row, score, confidence = _match_rx_candidate(body_clean, form_hint, strengths, with_strength_num=body_with_num)
        if row is None:
            continue
        key = row["key"]
        if key in seen_keys:
            continue
        seen_keys.add(key)

        med = {k: row[k] for k in ("brand", "composition", "manufacturer", "dosage_form", "therapeutic_class")}
        results.append({
            "medicine": med,
            "confidence": confidence,
            "score": round(score, 1),
            "info": info_for(row, confidence, lang),
        })
    return results


def read_text_with_meta(image):
    """Run RapidOCR on the resized full image first (ideal for prescriptions and clear strips).
    Returns {'lines': [...], 'items': [...], 'avg_score': float}."""
    scale = 1280 / max(image.shape[:2])
    resized = cv2.resize(image, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    items = ocr_boxes(resized)
    lines = list(dict.fromkeys(it["text"] for it in items))
    avg_score = float(np.mean([it["score"] for it in items])) if items else 0.0
    return {"lines": lines, "items": items, "avg_score": avg_score}


def decide(text_match, guesses, ocr_lines=None):
    """Chooses between what the TEXT says and what the PHOTO MODEL guesses.
    Returns (how, medicine_row_or_None, name, confidence)."""
    best_name, best_p = guesses[0] if guesses else (None, 0.0)
    t = text_match

    if t["found"] and t["confidence"] == "high":
        agree = best_name is not None and same_medicine(t["medicine"]["brand"], best_name)
        return ("both" if agree else "text"), t["medicine"], t["medicine"]["brand"], "high"

    if t["found"] and t["confidence"] == "medium":
        if best_name and same_medicine(t["medicine"]["brand"], best_name):
            return "both", t["medicine"], t["medicine"]["brand"], "high"        # text + photo agree
        if best_p < 0.5:
            return "text", t["medicine"], t["medicine"]["brand"], "medium"      # photo model is not sure: keep the text

    has_cues = True if ocr_lines is None else has_medicine_text_cues(ocr_lines, t)
    if best_name and best_p >= 0.3 and has_cues:                                # text is weak, but pack cues exist: trust the photo model
        row = find_in_csv(best_name)
        return "photo", row, (row["brand"] if row else best_name), ("high" if best_p >= 0.7 else "medium")

    if t["found"]:
        return "text", t["medicine"], t["medicine"]["brand"], "low"
    return None, None, None, "none"


def analyse_image(image, lang="en"):
    """image: file path or OpenCV image.  lang: en / hi / mr.  Returns everything the website shows."""
    image = image_model.load_image(image)
    labels = texts.get_labels(lang)

    # First read full image so prescription headers/layouts are never cropped away.
    full_meta = read_text_with_meta(image)
    if is_prescription(full_meta["lines"]):
        rx_style, rx_stats = classify_prescription(image, full_meta["items"])
        if rx_style == "handwritten":
            return {
                "lang": lang, "scan_type": "handwritten_prescription",
                "found": False, "confidence": "none", "how": None, "medicine": None,
                "not_in_list": False, "needs_confirmation": False,
                "expiry": {"status": "unknown", "date": "", "note": ""},
                "info": None, "same_composition": None,
                "prescription_medicines": [], "prescription_stats": rx_stats,
                "message": labels["handwritten_rx_msg"],
                "ocr_lines": full_meta["lines"], "guesses": [],
                "dose_note": labels["dose_text"], "disclaimer": labels["always_consult"],
            }
        rx_meds = extract_prescription_medicines(full_meta["items"], lang=lang)
        conf = "high" if rx_meds and all(m["confidence"] == "high" for m in rx_meds) else ("medium" if rx_meds else "none")
        return {
            "lang": lang, "scan_type": "printed_prescription",
            "found": bool(rx_meds), "confidence": conf, "how": "prescription" if rx_meds else None,
            "medicine": rx_meds[0]["medicine"] if len(rx_meds) == 1 else None,
            "not_in_list": False, "needs_confirmation": bool(rx_meds),
            "expiry": {"status": "unknown", "date": "", "note": ""},
            "info": rx_meds[0]["info"] if len(rx_meds) == 1 else None,
            "same_composition": None,
            "prescription_medicines": rx_meds, "prescription_stats": rx_stats,
            "message": labels["printed_rx_msg"] if rx_meds else labels["printed_rx_empty"],
            "ocr_lines": full_meta["lines"], "guesses": [],
            "dose_note": labels["dose_text"], "disclaimer": labels["always_consult"],
        }

    guesses = image_model.guess_from_photo(image) if image_model.model_exists() else []   # photo model (fast, OOD-guarded)
    lines = read_text(image)                                                              # OCR on cropped/sharpened/rotated strip
    for l in full_meta["lines"]:
        if l not in lines:
            lines.append(l)
    text_match = match_name(lines)
    how, row, name, confidence = decide(text_match, guesses, ocr_lines=lines)
    show_guesses = how is not None or has_medicine_text_cues(lines, text_match)

    result = {"lang": lang, "scan_type": "strip", "found": how is not None, "confidence": confidence, "how": how,
              "medicine": None, "prescription_medicines": [],
              "not_in_list": False, "needs_confirmation": confidence == "medium",
              "expiry": find_expiry(lines), "info": None, "same_composition": None, "ocr_lines": lines,
              "guesses": [{"name": n, "percent": round(p * 100)} for n, p in guesses
                          if show_guesses and p >= 0.05 and n != name],
              # Requirement 6: we NEVER create a dose or timing, only this fixed sentence
              "dose_note": labels["dose_text"], "disclaimer": labels["always_consult"]}
    if how is not None:
        if row is None:                                   # recognised, but not in your CSV
            result["not_in_list"] = True
            result["medicine"] = {"brand": name, "composition": "", "manufacturer": "",
                                  "dosage_form": "", "therapeutic_class": ""}
            result["info"] = no_info()
            result["same_composition"] = {"matched": False, "unsure": True, "signature": None,
                                          "total_matches": 0, "matches": []}
        else:
            result["medicine"] = {k: row[k] for k in ("brand", "composition", "manufacturer",
                                                       "dosage_form", "therapeutic_class")}
            result["info"] = info_for(row, confidence, lang)
            if confidence == "high":
                result["same_composition"] = find_same_composition(result["medicine"])
            else:
                result["same_composition"] = {"matched": False, "unsure": True, "signature": None,
                                              "total_matches": 0, "matches": []}
    return result


# ===========================================================================
# 8. ACCURACY TEST on your photos (folder name = the correct medicine)
# ===========================================================================
def evaluate_folder(root, per_class=2, seed=0, only=None):
    """Runs analyse_image on some photos of every medicine folder.
    NOTE: if the image model was trained on these same photos, the result looks better than it really is -
    the honest accuracy on unseen photos is printed by train_model.py."""
    import random
    random.seed(seed)
    rows = []
    for folder in sorted(Path(root).iterdir()):
        if not folder.is_dir() or (only and folder.name not in only):
            continue
        photos = [p for p in folder.iterdir() if p.suffix.lower() in image_model.PHOTO_TYPES]
        for photo in random.sample(photos, min(per_class, len(photos))):
            r = analyse_image(photo)
            predicted = r["medicine"]["brand"] if r["medicine"] else ""
            rows.append({"true_medicine": folder.name, "file": photo.name, "predicted": predicted,
                         "how": r["how"], "confidence": r["confidence"],
                         "correct": bool(predicted) and same_medicine(predicted, folder.name),
                         "expiry_status": r["expiry"]["status"], "expiry_date": r["expiry"]["date"]})
    return pd.DataFrame(rows)
