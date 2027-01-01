# MediScan Plus — Medicine Safety Companion

Take a photo of a medicine strip to read the pack text (RapidOCR), match the medicine against your read-only CSV catalogue (with image-model fallback), check expiry status, inspect strict same-composition alternatives, and download a formatted report in **English**, **Hindi (हिन्दी)**, or **Marathi (मराठी)**.

**Privacy & read-only guarantees**
- Files inside `data/` are **read-only** — nothing in `data/` is created or modified.
- Uploaded photos are processed **in memory only** and are **never saved** to disk.
- Optional user details and LLM payloads are **never stored**.
- Generated PDF reports are rendered in a temporary directory that is immediately deleted after bytes are read into memory.

---

## Features Added in the Upgrade
1. **Strict same-composition search** (`mediscan.find_same_composition`)
   - Matches **all** active ingredients, normalized strengths, and dosage form from the CSV (order-independent).
   - If strength or dosage form is missing, incomplete, or generic (`other`), shows **no match**.
   - Loads `precautions_en/hi/mr` and `is_discontinued` from your CSVs (read-only).
2. **Optional grounded LLM report** (`llm_report.py`)
   - Enabled **only** for `high`-confidence or user-confirmed (`medium`) medicines.
   - Grounded strictly in retrieved database data (+ optional non-dose doctor notes).
   - API key, base URL, and model name come from `.env`.
   - Falls back cleanly to a non-LLM retrieved report if the API fails, times out, or returns empty text.
   - Clearly tells users **what is sent to the LLM**; uploaded photos and exact dose reminders are never sent.
3. **Downloadable Hindi & Marathi PDF report** (`pdf_report.py`)
   - Uses headless Microsoft Edge / Google Chrome (DirectWrite + HarfBuzz OpenType shaping) so Devanagari conjuncts, matras, and Marathi `ॲ` render accurately.
4. **Collapsed Optional Details (with Skip button)**
   - Scan and report work fully if every optional field is skipped.
   - Doctor summary for problem, duration, age, allergies, and other medicines.
   - Suggested-medicine check returns **only** `"Listed"` or `"Not listed"` against the scanned medicine's listed uses.
   - Dose reminder repeats **verbatim** what you type from your prescription or label.
5. **Fixed Safety Rules** (`safety.py`)
   - Urgent warning signs (`chest pain`, `trouble breathing`, `fainting`, `severe allergic reaction`) detected by fixed rules in English, Hindi, and Marathi and displayed **before everything else**.
   - LLM output containing dose, quantity-to-take, frequency, or timing instructions is **blocked** across all three languages.
   - Never diagnoses, chooses a medicine, or generates a dose or timing.

---

## Folder Layout
```
mediscan_plus/
  app.py                 Flask website & API endpoints
  mediscan.py            CSV loading, OCR, matching, strict same-composition search, expiry, info
  image_model.py         HSV + SIFT visual-words + LogisticRegression fallback classifier
  train_model.py         Trains image_model on data/ photos
  safety.py              Fixed urgent rules (en/hi/mr), dose blocker, Listed/Not listed check, optional helpers
  llm_report.py          Grounded LLM report service (.env config, gating, fallback)
  pdf_report.py          In-memory HTML->PDF renderer with Devanagari shaping
  texts.py               Hand-written UI & safety labels in en / hi / mr
  settings.py            Project paths (data/ read-only)
  templates/index.html   Accessible web UI (en/hi/mr, urgent banner, collapsed optional panel)
  tests/test_mediscan_plus.py   pytest test suite
  model/medicine_model.npz      Starter image model
  requirements.txt       Pinned Python dependencies
  .env.example           Template for LLM settings (copy to .env)
  .gitignore             Excludes venv/, .env, data/, caches, generated images & PDFs
  data/                  Read-only dataset & photos (not committed to git)
```

---

## Windows Setup (Python 3.10–3.12)
```powershell
cd "C:\Users\dgin\Downloads\mediscan_plus"
py -3.12 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Configure `.env` (for the optional LLM report)
Copy `.env.example` to `.env` and add your API key:
```powershell
copy .env.example .env
```
Edit `.env`:
```env
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=qwen/qwen4-35b-a3b
LLM_TIMEOUT_SECONDS=35
```
Never commit `.env` to Git (already listed in `.gitignore`).

### Requirements for Hindi/Marathi PDF export
Microsoft Edge (pre-installed on Windows) or Google Chrome must be installed. No GTK/Pango DLL setup is required.

---

## Run the Website
```powershell
.\venv\Scripts\activate
python app.py
```
Open http://127.0.0.1:5000 in your browser. The first start takes ~20–60 seconds while loading the CSV catalogue and OCR model.

## Run Tests
```powershell
.\venv\Scripts\activate
pytest -v
```

## Train the Image Model (Optional)
```powershell
.\venv\Scripts\activate
python train_model.py
```

---

## API Endpoints
| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web interface |
| `/api/labels/<lang>` | GET | Fixed labels (`en`, `hi`, `mr`) |
| `/api/scan` | POST | In-memory photo scan (`image`, `lang`) |
| `/api/info` | POST | Uses / side effects / precautions in chosen language |
| `/api/same-composition` | POST | Strict same-composition search (high or confirmed medium only) |
| `/api/report` | POST | Urgent check, doctor summary, `"Listed"`/`"Not listed"` check, exact dose reminder, same-composition, optional LLM report |
| `/api/pdf` | POST | In-memory downloadable PDF report (`mediscan_report_<lang>.pdf`) |
| `/api/symptoms` | POST | Fixed urgent symptom detection + safety message only |

---

## Honest Verification & Untested Items
- **Tested on this machine**:
  - `pytest` suite covering skipped optional fields, urgent symptoms (`en`/`hi`/`mr`), dose blocking (`en`/`hi`/`mr`), low confidence/medium confirmation gating, LLM failure fallbacks, exact `dose_reminder` pass-through and exclusion from LLM payload, strict same-composition matching, `"Listed"`/`"Not listed"` check, and `/api/pdf` in-memory PDF generation.
  - Real read-only CSV loading (`249,296` catalogue rows, `12,478` exact composition signatures, `11,266` parquet entries) and Marathi native uses/precautions retrieval.
  - Real Devanagari PDF generation (`en`, `hi`, `mr`) and visual inspection of the Marathi rendered preview (confirmed `ॲलर्जिक` / `ॲलर्जी` and conjuncts render cleanly with no dotted circles).
  - JavaScript syntax check (`node --check`) on `templates/index.html`.
- **Untested / noted limitations**:
  - NVIDIA NIM live `/v1/chat/completions` returned HTTP 200 on the model handshake (`qwen/qwen4-35b-a3b`), but timed out during full report generation (`ReadTimeout` at 35s), so live fallback behavior was verified while full LLM text generation was verified with mocked responses.
  - Interactive browser click-through of the updated live Flask UI (camera/upload, animations, voice synthesis) was not visually exercised in a browser window here.
  - Full image model retraining (`train_model.py`) was not re-run; existing `model/medicine_model.npz` was preserved.
  - Hindi and Marathi hand-written safety messages should be reviewed by a native speaker before clinical/public use.
