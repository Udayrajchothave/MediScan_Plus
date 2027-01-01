"""
train_model.py - teaches the image model with ALL your photos (raw + augmented, every medicine).

    python train_model.py

It prints the accuracy on photos it has NOT seen during training, then saves  model/medicine_model.npz
Takes about 5-10 minutes. Run it again whenever you add photos.
"""
import time

import image_model
import settings

raw, augmented = settings.find_image_folder("raw"), settings.find_image_folder("augmented")
photos = image_model.list_photos(raw, augmented)
print(f"Found {len(photos)} photos in {raw.name} + {augmented.name}")

start, extracted = time.time(), []
for number, (path, medicine, source) in enumerate(photos, 1):
    try:
        hist, descriptors = image_model.photo_numbers(path)
        extracted.append((hist, descriptors, medicine, source))
    except Exception as error:
        print("skipped", path.name, error)
    if number % 250 == 0:
        print(f"  {number}/{len(photos)} photos read ({time.time() - start:.0f} s)")

image_model.fit_and_save(extracted)
print(f"Done in {time.time() - start:.0f} s")
