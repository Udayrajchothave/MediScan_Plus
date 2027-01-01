"""
process_demo.py - draws a picture of every step for ONE photo (good for your report).

    python process_demo.py "data\\raw images-copy\\Ciplar 10\\some_photo.jpg"      ->  process_images/<name>.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # draw into a file, no window needed
import matplotlib.pyplot as plt

import image_model
import mediscan


def make_process_image(photo, save_to, lang="en"):
    image = image_model.load_image(photo)
    strip = image_model.crop_strip(image)                    # step 2: crop
    versions = mediscan.photo_versions(strip)                # step 3: normal + sharper copy
    boxed = versions["normal"].copy()
    for item in mediscan.ocr_boxes(versions["normal"]):      # step 4: OCR boxes
        cv2.polylines(boxed, [np.array(item["box"], np.int32)], True, (0, 200, 0), 3)
    result = mediscan.analyse_image(image, lang)             # steps 5-9: everything else

    fig = plt.figure(figsize=(17, 10))
    for i, (title, picture) in enumerate([("1  Photo", image), ("2  Strip cropped", strip),
                                          ("3  Sharper copy", versions["sharp"]),
                                          ("4  Text found (OCR)", boxed)]):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)); ax.set_title(title, fontsize=13, fontweight="bold"); ax.axis("off")

    ax = fig.add_subplot(2, 4, (5, 6)); ax.axis("off")
    guesses = [f"   {n}  {p:.0%}" for n, p in image_model.guess_from_photo(image)] if image_model.model_exists() else ["   (no image model yet)"]
    ax.text(0, 1, "\n".join(["5  TEXT READ (OCR)"] + ["   " + l[:46] for l in result["ocr_lines"][:8]]
                            + ["", "6  IMAGE MODEL GUESS"] + guesses), va="top", family="monospace", fontsize=11)

    ax = fig.add_subplot(2, 4, (7, 8)); ax.axis("off")
    out = ["7  RESULT"]
    if result["found"]:
        m = result["medicine"]
        out += [f"   Medicine   : {m['brand']}", f"   Composition: {m['composition'] or '-'}",
                f"   Confidence : {result['confidence']}   (from: {result['how']})"]
    else:
        out += ["   Not identified"]
    e = result["expiry"]
    out += ["", "8  EXPIRY DATE", f"   {e['status']}  {e['date']}", "", "9  USES (from your CSV files)"]
    info = result["info"]
    if result["not_in_list"]:
        out += ["   Recognised, but not in the medicine list"]
    elif info and info["available"] and not result["needs_confirmation"]:
        out += ["   " + "; ".join(info["uses"][:2])[:60]]
    elif result["needs_confirmation"]:
        out += ["   Shown after the user confirms the name"]
    else:
        out += ["   No information available"]
    out += ["", "   Dose and timing: only as prescribed by", "   your doctor or pharmacist"]
    ax.text(0, 1, "\n".join(out), va="top", family="monospace", fontsize=11)

    fig.suptitle("MediScan Plus - how one photo is processed", fontsize=17, fontweight="bold")
    fig.tight_layout()
    Path(save_to).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_to, dpi=75)
    plt.close(fig)
    return result


if __name__ == "__main__":
    photo = Path(sys.argv[1])
    make_process_image(photo, Path("process_images") / (photo.stem[:30] + ".png"))
    print("saved in process_images/")
