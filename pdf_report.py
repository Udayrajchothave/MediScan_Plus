"""
pdf_report.py - downloadable PDF report with proper Hindi and Marathi (Devanagari) shaping.

Uses headless Microsoft Edge / Google Chrome (DirectWrite + HarfBuzz OpenType shaping)
so Hindi and Marathi conjuncts, matras, and Marathi-specific glyphs (ळ, अॅ) render accurately.
All temporary files live inside a TemporaryDirectory that is immediately deleted after bytes
are read into memory — no generated PDFs are saved in the project folder.
"""
import datetime
import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import texts

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


def find_browser():
    """Return path to installed Edge/Chrome executable, or None."""
    for path in BROWSER_CANDIDATES:
        if os.path.isfile(path):
            return path
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _esc(val):
    s = str(val or "")
    # Fix decomposed Devanagari Chandra-A / Chandra-O (prevents dotted circle on Nirmala UI)
    s = s.replace("\u0905\u0945", "\u0972").replace("\u0905\u0949", "\u0911")
    return html.escape(s, quote=True)


def _render_list(items, bullet_class=""):
    if not items:
        return ""
    lis = "".join(f"<li>{_esc(item)}</li>" for item in items if str(item).strip())
    return f'<ul class="{bullet_class}">{lis}</ul>'


def build_report_html(payload):
    """Build a self-contained UTF-8 HTML document for printing to PDF."""
    lang = payload.get("lang", "en")
    if lang not in ("en", "hi", "mr"):
        lang = "en"
    lbl = texts.get_labels(lang)
    medicine = payload.get("medicine") or {}
    expiry = payload.get("expiry") or {"status": "unknown", "date": "", "note": ""}
    info = payload.get("info") or {}
    confidence = payload.get("confidence", "low")
    confirmed = bool(payload.get("confirmed", False))
    how = payload.get("how")
    not_in_list = bool(payload.get("not_in_list", False))
    same_comp = payload.get("same_composition") or {}
    urgent = payload.get("urgent") or {}
    doctor_summary = payload.get("doctor_summary") or {}
    use_check = payload.get("use_check") or {}
    dose_reminder = str(payload.get("dose_reminder_exact") or "")
    llm_res = payload.get("llm_report") or {}
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    sections = []

    # 1. URGENT WARNING MUST APPEAR BEFORE EVERYTHING ELSE
    if urgent.get("is_urgent"):
        cats = ", ".join(urgent.get("labels") or [])
        cats_html = f'<div class="urgent-cats">{_esc(cats)}</div>' if cats else ""
        sections.append(
            f'<div class="urgent-box">'
            f'<div class="urgent-title">⚠ {_esc(lbl["urgent_warning_title"])}</div>'
            f'{cats_html}'
            f'<div>{_esc(urgent.get("message") or lbl["urgent_warning_message"])}</div>'
            f'</div>'
        )

    # 2. Header
    lang_badge = {"en": "English", "hi": "हिन्दी (Hindi)", "mr": "मराठी (Marathi)"}[lang]
    sections.append(
        f'<header class="hdr">'
        f'<div><h1>{_esc(lbl["pdf_title"])}</h1>'
        f'<div class="sub">{_esc(lbl["pdf_generated_at"])}: {_esc(now_str)} &bull; {_esc(lang_badge)}</div></div>'
        f'</header>'
    )

    # 3. Medicine summary card
    brand = medicine.get("brand", "")
    if brand:
        rows = []
        if not not_in_list and medicine.get("composition"):
            rows.append((lbl["composition"], medicine["composition"]))
        if medicine.get("manufacturer"):
            rows.append((lbl["manufacturer"], medicine["manufacturer"]))
        if medicine.get("dosage_form"):
            rows.append((lbl["form"], medicine["dosage_form"]))
        conf_label = lbl.get(f"conf_{confidence}", confidence)
        if confidence == "medium" and confirmed:
            conf_label = f"{conf_label} ✓"
        rows.append((lbl["confidence"], conf_label))
        if how and lbl.get(f"how_{how}"):
            rows.append(("", lbl[f"how_{how}"]))

        rows_html = "".join(
            f'<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>' if k else f'<tr><td colspan="2" class="muted">{_esc(v)}</td></tr>'
            for k, v in rows
        )
        sections.append(
            f'<section class="box"><h2>{_esc(brand)}</h2>'
            f'<table class="facts">{rows_html}</table></section>'
        )
    else:
        sections.append(f'<section class="box warn">{_esc(lbl["not_identified"])}</section>')

    # 4. Expiry status
    exp_status = expiry.get("status", "unknown")
    exp_cls = exp_status if exp_status in ("valid", "expiring_soon", "expired", "unknown") else "unknown"
    exp_text = lbl.get(f"exp_{exp_status}", exp_status)
    exp_date = f' &mdash; <strong>{_esc(expiry["date"])}</strong>' if expiry.get("date") else ""
    exp_note = f'<div class="muted">{_esc(expiry["note"])}</div>' if expiry.get("note") else ""
    sections.append(
        f'<section class="expiry {exp_cls}">'
        f'<div class="exp-k">{_esc(lbl["expiry"])}</div>'
        f'<div class="exp-v">{_esc(exp_text)}{exp_date}</div>'
        f'{exp_note}</section>'
    )

    # 5. Retrieved uses / side effects / precautions (hidden for low confidence or unconfirmed medium)
    show_details = bool(brand) and not not_in_list and (confidence == "high" or (confidence == "medium" and confirmed))
    if show_details:
        if info.get("available"):
            if info.get("from_other_brand") and info.get("other_brand_name"):
                sections.append(
                    f'<div class="warn">{_esc(lbl["info_other_brand"])} {_esc(info["other_brand_name"])}</div>'
                )
            if info.get("uses"):
                sections.append(f'<section class="box"><h3>{_esc(lbl["uses"])}</h3>{_render_list(info["uses"])}</section>')
            if info.get("side_effects"):
                sections.append(f'<section class="box"><h3>{_esc(lbl["side_effects"])}</h3>{_render_list(info["side_effects"], "side")}</section>')
            if info.get("precautions"):
                sections.append(f'<section class="box"><h3>{_esc(lbl["precautions"])}</h3>{_render_list(info["precautions"], "side")}</section>')
            note_bits = [lbl["reviewed"] if info.get("reviewed") else lbl["not_reviewed"]]
            if info.get("source"):
                note_bits.append(f'{lbl["source_label"]}: {info["source"]}')
            if info.get("machine_translated"):
                note_bits.append(lbl["machine_translated"])
            if info.get("translation_failed"):
                note_bits.append(lbl["translation_failed"])
            sections.append('<div class="meta">' + " &bull; ".join(_esc(b) for b in note_bits) + '</div>')
        else:
            sections.append(f'<div class="warn">{_esc(lbl["no_info"])}</div>')
    elif brand and not_in_list:
        sections.append(f'<div class="warn">{_esc(lbl["not_in_csv"])}</div>')
    elif brand and confidence == "low":
        sections.append(f'<div class="warn">{_esc(lbl["info_hidden"])}</div>')
    elif brand and confidence == "medium" and not confirmed:
        sections.append(f'<div class="warn">{_esc(lbl["confirm_msg"])}</div>')

    # 6. Same-composition matches (strict exact match only)
    if show_details:
        matches = same_comp.get("matches") or []
        if matches:
            trs = "".join(
                f'<tr><td>{_esc(m.get("brand"))}{" (" + _esc(lbl["same_comp_discontinued"]) + ")" if m.get("is_discontinued") else ""}</td>'
                f'<td>{_esc(m.get("composition"))}</td>'
                f'<td>{_esc(m.get("dosage_form"))}</td>'
                f'<td>{_esc(m.get("manufacturer"))}</td></tr>'
                for m in matches
            )
            extra_count = ""
            total = int(same_comp.get("total_matches") or len(matches))
            if total > len(matches):
                extra_count = f' <span class="muted">({len(matches)} / {total})</span>'
            sections.append(
                f'<section class="box"><h3>{_esc(lbl["same_comp_title"])}{extra_count}</h3>'
                f'<div class="muted small">{_esc(lbl["same_comp_subtitle"])}</div>'
                f'<table class="grid"><thead><tr><th>{_esc(lbl["medicine_name"])}</th>'
                f'<th>{_esc(lbl["composition"])}</th><th>{_esc(lbl["form"])}</th>'
                f'<th>{_esc(lbl["manufacturer"])}</th></tr></thead><tbody>{trs}</tbody></table>'
                f'<div class="muted small" style="margin-top:4px">{_esc(lbl["same_comp_note"])}</div></section>'
            )
        else:
            sections.append(
                f'<section class="box"><h3>{_esc(lbl["same_comp_title"])}</h3>'
                f'<div class="muted">{_esc(lbl["same_comp_none"])}</div></section>'
            )

    # 7. Optional doctor summary
    if doctor_summary.get("provided") and doctor_summary.get("items"):
        rows_html = "".join(
            f'<tr><th>{_esc(it.get("label"))}</th><td>{_esc(it.get("value"))}</td></tr>'
            for it in doctor_summary["items"]
        )
        sections.append(
            f'<section class="box"><h3>{_esc(lbl["doctor_summary_title"])}</h3>'
            f'<table class="facts">{rows_html}</table></section>'
        )

    # 8. Suggested-medicine check (strictly Listed / Not listed)
    if use_check.get("checked") and show_details:
        st = use_check.get("status", "Not listed")
        st_cls = "badge-listed" if st == "Listed" else "badge-not-listed"
        sections.append(
            f'<section class="box"><h3>{_esc(lbl["use_check_title"])}</h3>'
            f'<span class="badge {st_cls}">{_esc(use_check.get("status_label") or st)}</span>'
            f'<div class="muted small" style="margin-top:4px">{_esc(use_check.get("note") or lbl["check_disclaimer"])}</div></section>'
        )

    # 9. Exact user dose reminder (verbatim)
    if dose_reminder.strip():
        sections.append(
            f'<section class="box reminder"><h3>{_esc(lbl["reminder_title"])}</h3>'
            f'<pre class="exact">{_esc(dose_reminder)}</pre>'
            f'<div class="muted small">{_esc(lbl["reminder_note"])}</div></section>'
        )

    # 10. Grounded LLM explanation (only if used and passed dose blocker)
    if llm_res:
        if llm_res.get("used_llm") and llm_res.get("text"):
            sections.append(
                f'<section class="box llm"><h3>{_esc(lbl["llm_report_title"])}</h3>'
                f'<div class="llm-body">{_esc(llm_res["text"])}</div></section>'
            )
        elif llm_res.get("blocked"):
            sections.append(f'<div class="warn">{_esc(lbl["llm_blocked"])}</div>')
        elif llm_res.get("error"):
            sections.append(f'<div class="meta">{_esc(lbl["llm_unavailable"])}</div>')

    # 11. Locked dose box + footer disclaimer
    sections.append(
        f'<section class="box locked"><h3>{_esc(lbl["dose_title"])}</h3>'
        f'<div>{_esc(lbl["dose_text"])}</div></section>'
        f'<footer class="ftr">{_esc(lbl["pdf_footer"])}</footer>'
    )

    body = "\n".join(sections)
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<title>{_esc(lbl["pdf_title"])}</title>
<style>
  @page {{ size: A4; margin: 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Nirmala UI", "Noto Sans Devanagari", "Segoe UI", Arial, sans-serif;
    font-size: 11pt; line-height: 1.5; color: #13294b; margin: 0; padding: 0;
  }}
  .hdr {{
    background: #0a5c64; color: #fff; padding: 14px 18px; border-radius: 10px; margin-bottom: 12px;
  }}
  .hdr h1 {{ margin: 0; font-size: 17pt; }}
  .hdr .sub {{ font-size: 9.5pt; opacity: .92; margin-top: 3px; }}
  .urgent-box {{
    background: #fdeceb; border: 2px solid #b3261e; border-radius: 10px; padding: 12px 14px;
    margin-bottom: 12px; color: #7a1410;
  }}
  .urgent-title {{ font-weight: 800; font-size: 12.5pt; color: #b3261e; margin-bottom: 4px; }}
  .urgent-cats {{ font-weight: 700; margin-bottom: 4px; }}
  .box {{
    border: 1px solid #d3e1e6; border-radius: 10px; padding: 10px 14px; margin-bottom: 10px;
    page-break-inside: avoid;
  }}
  .box h2 {{ margin: 0 0 6px; font-size: 15pt; color: #0a5c64; }}
  .box h3 {{ margin: 0 0 6px; font-size: 11.5pt; color: #0a5c64; }}
  .facts {{ width: 100%; border-collapse: collapse; }}
  .facts th {{ text-align: left; width: 30%; color: #53627a; padding: 3px 8px 3px 0; font-weight: 600; vertical-align: top; }}
  .facts td {{ padding: 3px 0; font-weight: 600; }}
  .grid {{ width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 9.5pt; }}
  .grid th, .grid td {{ border: 1px solid #d3e1e6; padding: 4px 6px; text-align: left; vertical-align: top; }}
  .grid th {{ background: #eef6f8; color: #0a5c64; }}
  ul {{ margin: 4px 0 0 18px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  .expiry {{
    border-radius: 10px; padding: 10px 14px; margin-bottom: 10px; border: 2px solid #5b6778;
    background: #eef1f5; page-break-inside: avoid;
  }}
  .expiry.valid {{ border-color: #1b7f3b; background: #e6f5ea; }}
  .expiry.expiring_soon {{ border-color: #a85a00; background: #fff4e2; }}
  .expiry.expired {{ border-color: #b3261e; background: #fdeceb; }}
  .exp-k {{ font-size: 9pt; color: #53627a; font-weight: 600; }}
  .exp-v {{ font-size: 11.5pt; font-weight: 700; }}
  .warn {{ border-left: 5px solid #a85a00; background: #fff4e2; padding: 8px 12px; border-radius: 6px; margin-bottom: 10px; font-size: 10pt; }}
  .locked {{ background: #eef1f5; border-style: dashed; }}
  .reminder {{ background: #f3f9fa; border-color: #0e7c86; }}
  .exact {{
    font-family: inherit; white-space: pre-wrap; word-break: break-word; background: #fff;
    border: 1px solid #d3e1e6; border-radius: 6px; padding: 8px 10px; margin: 4px 0;
  }}
  .llm-body {{ white-space: pre-wrap; word-break: break-word; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 10pt; }}
  .badge-listed {{ background: #e6f5ea; color: #1b7f3b; border: 1px solid #1b7f3b; }}
  .badge-not-listed {{ background: #eef1f5; color: #475569; border: 1px solid #94a3b8; }}
  .muted {{ color: #53627a; }}
  .small {{ font-size: 9pt; }}
  .meta {{ font-size: 9pt; color: #53627a; margin: 0 0 10px; }}
  .ftr {{ margin-top: 12px; padding-top: 8px; border-top: 1px solid #d3e1e6; font-size: 8.8pt; color: #53627a; text-align: center; }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def generate_pdf_bytes(payload):
    """Render report payload to PDF bytes in memory using headless Edge/Chrome.
    Raises RuntimeError if no Chromium browser is available or printing fails."""
    browser = find_browser()
    if not browser:
        raise RuntimeError("Microsoft Edge or Google Chrome is required to generate Devanagari PDFs.")

    html_doc = build_report_html(payload)
    with tempfile.TemporaryDirectory(prefix="mediscan_pdf_") as tmpdir:
        html_path = Path(tmpdir) / "report.html"
        pdf_path = Path(tmpdir) / "report.pdf"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise RuntimeError(f"PDF generation failed (code {proc.returncode}).")
        return pdf_path.read_bytes()
