"""
image_model.py - guesses the medicine from the PHOTO ITSELF (no text needed).

How it works:
  1. cut the strip out of the photo
  2. turn the photo into numbers:  colours (HSV histogram) + shapes/logos (SIFT "visual words")
  3. a classifier (logistic regression) learns from ALL your labelled photos which numbers belong to which medicine
  4. for a new photo it returns the most likely medicines with a probability

Train it once with:   python train_model.py
"""
import random
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent
MODEL_FILE = BASE / "model" / "medicine_model.npz"
PHOTO_TYPES = (".jpg", ".jpeg", ".png")
N_WORDS = 256                                  # size of the "visual vocabulary"


# ---------------------------------------------------------------------------
# photo helpers
# ---------------------------------------------------------------------------
def load_image(path_or_array):
    """File path or OpenCV image -> colour image (BGR)."""
    if isinstance(path_or_array, np.ndarray):
        return path_or_array
    data = np.fromfile(str(path_or_array), dtype=np.uint8)       # works with spaces in the path
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the image: " + str(path_or_array))
    return image


def crop_strip(image):
    """Cuts the strip out of the background so the text/pattern is bigger.
    If no clear object is found, the whole image is returned."""
    h, w = image.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask.mean() > 127:                        # the strip should be the smaller part of the photo
        mask = 255 - mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if bw * bh < 0.12 * w * h or bw * bh > 0.9 * w * h:
        return image
    m = int(0.04 * max(bw, bh))
    return image[max(0, y - m):min(h, y + bh + m), max(0, x - m):min(w, x + bw + m)]


# ---------------------------------------------------------------------------
# photo -> numbers
# ---------------------------------------------------------------------------
_sift = None


def photo_numbers(image, long_side=400):
    """Returns (colour_histogram, sift_descriptors) of one photo."""
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=250)
    image = crop_strip(load_image(image))
    scale = long_side / max(image.shape[:2])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-9)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, descriptors = _sift.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.zeros((0, 128), np.float32)
    return hist.astype(np.float32), descriptors.astype(np.float32)


def word_histogram(descriptors, centers):
    """Counts how often each 'visual word' appears in the photo."""
    counts = np.zeros(len(centers), np.float32)
    if len(descriptors):
        # distance of every descriptor to every visual word
        d = (descriptors ** 2).sum(1)[:, None] - 2 * descriptors @ centers.T + (centers ** 2).sum(1)[None, :]
        counts = np.bincount(d.argmin(1), minlength=len(centers)).astype(np.float32)
    counts = counts / (counts.sum() + 1e-9)
    return np.sqrt(counts)                      # sqrt makes the histogram work better with linear models


def make_vector(hist, descriptors, centers):
    return np.concatenate([np.sqrt(hist), word_histogram(descriptors, centers)])


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def source_name(file_name):
    """Roboflow names:  'IMG_1_jpg.rf.<hash>.jpg'.  The part before '.rf.' is the original photo.
    The augmented folder holds edited copies of the same original photos, so photos with the same
    source must stay together (otherwise the test would see copies of training photos)."""
    return file_name.split(".rf.")[0]


# Read-only data/ folder-name mismatches between augmented and raw folders for the same source photos.
# Normalizing them avoids splitting one medicine across two classes and prevents train/test leakage.
FOLDER_ALIASES = {
    "Amalong": "Amlong",
    "Melecobalamine": "Methycobal",
    "Metronidazole": "Metrogyl 200",
    "Mysopas": "Myospas",
}


def list_photos(*folders):
    """[(path, medicine_name, source), ...] for every photo in the given folders (one sub-folder per medicine)."""
    items = []
    for folder in folders:
        for medicine in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
            name = FOLDER_ALIASES.get(medicine.name, medicine.name)
            for photo in sorted(medicine.iterdir()):
                if photo.suffix.lower() in PHOTO_TYPES:
                    items.append((photo, name, name + "/" + source_name(photo.name)))
    return items


def fit_and_save(extracted, test_share=0.2, seed=0, log=print):
    """extracted = [(hist, descriptors, medicine_name, source), ...]
    1) trains on 80% of the ORIGINAL photos and tests on the other 20%  -> honest accuracy
    2) trains again on everything and saves the model"""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.linear_model import LogisticRegression

    names = sorted({e[2] for e in extracted})
    labels = np.array([names.index(e[2]) for e in extracted])
    sources = sorted({e[3] for e in extracted})
    random.Random(seed).shuffle(sources)
    test_sources = set(sources[:int(len(sources) * test_share)])
    is_test = np.array([e[3] in test_sources for e in extracted])
    log(f"{len(extracted)} photos, {len(names)} medicines | train {int((~is_test).sum())} / test {int(is_test.sum())}")

    def train(rows):
        pool = np.vstack([extracted[i][1] for i in rows if len(extracted[i][1])])
        pool = pool[np.random.RandomState(seed).permutation(len(pool))[:60000]]
        centers = MiniBatchKMeans(N_WORDS, random_state=seed, n_init=3, batch_size=2048).fit(pool).cluster_centers_
        X = np.array([make_vector(extracted[i][0], extracted[i][1], centers) for i in range(len(extracted))])
        mean = X[rows].mean(0)
        # Floor tiny std values (rare HSV color bins) so out-of-distribution colors cannot explode logits
        scale = np.maximum(X[rows].std(0), 0.02)
        Xs = (X - mean) / scale
        clf = LogisticRegression(C=0.5, max_iter=3000).fit(Xs[rows], labels[rows])
        return centers, mean, scale, clf, Xs

    # --- honest test ---
    rows = np.where(~is_test)[0]
    centers, mean, scale, clf, Xs = train(rows)
    test_rows = np.where(is_test)[0]
    probs = clf.predict_proba(Xs[test_rows])
    top1 = probs.argmax(1) == labels[test_rows]
    best = probs.max(1)
    top3 = np.array([labels[r] in np.argsort(p)[-3:] for r, p in zip(test_rows, probs)])
    log(f"TEST on unseen photos: top-1 {top1.mean():.0%} | top-3 {top3.mean():.0%}")
    for limit in (0.3, 0.5, 0.7):
        sure = best >= limit
        if sure.any():
            log(f"  when the model is >= {limit:.0%} sure: {sure.mean():.0%} of photos, {top1[sure].mean():.0%} correct")

    # --- final model: everything ---
    centers, mean, scale, clf, _ = train(np.arange(len(extracted)))
    MODEL_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(MODEL_FILE, names=np.array(names), centers=centers, mean=mean, scale=scale,
                        weights=clf.coef_.astype(np.float32), bias=clf.intercept_.astype(np.float32))
    log("Model saved:", MODEL_FILE)
    return top1.mean()


# ---------------------------------------------------------------------------
# using the model (with out-of-distribution rejection for non-medicine photos)
# ---------------------------------------------------------------------------
_model = None

# Calibrated against the 53-class medicine strip dataset (scale >= 0.02) vs non-medicine photos.
# Stops closed-set softmax overconfidence and tiny-std HSV bin blow-ups on nature/blank/random photos.
MIN_DESCRIPTORS = 40
MAX_HSV_NORM = 26.5
MAX_X_NORM = 31.5
MIN_LOGIT = 7.5
MAX_LOGIT = 28.0
MIN_COS_ALL = 0.45
MIN_COS_HSV = 0.34
MIN_COS_BOW = 0.42


def model_exists():
    return MODEL_FILE.exists()


def load_model():
    global _model
    if _model is None:
        _model = dict(np.load(MODEL_FILE, allow_pickle=False))
    return _model


def _cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float((a @ b) / (na * nb))


def is_in_distribution(vector, descriptors, model, x=None, scores=None):
    """Return (ok, reason) checking whether a photo looks like a medicine strip in the model's domain."""
    if len(descriptors) < MIN_DESCRIPTORS:
        return False, "too_few_features"

    mean, scale = model["mean"], model["scale"]
    if x is None:
        x = (vector - mean) / scale
    if not np.all(np.isfinite(x)):
        return False, "non_finite_features"

    hsv_norm = float(np.linalg.norm(x[:128]))
    x_norm = float(np.linalg.norm(x))
    if hsv_norm > MAX_HSV_NORM or x_norm > MAX_X_NORM:
        return False, "feature_outlier"

    cos_all = _cosine(vector, mean)
    cos_hsv = _cosine(vector[:128], mean[:128])
    cos_bow = _cosine(vector[128:], mean[128:])
    if cos_all < MIN_COS_ALL or cos_hsv < MIN_COS_HSV or cos_bow < MIN_COS_BOW:
        return False, "low_similarity"

    if scores is None:
        scores = model["weights"] @ x + model["bias"]
    if not np.all(np.isfinite(scores)):
        return False, "non_finite_scores"
    max_logit = float(np.max(scores))
    if max_logit > MAX_LOGIT or max_logit < MIN_LOGIT:
        return False, "logit_out_of_range"

    return True, "ok"


def guess_from_photo(image, top=3):
    """Returns [(medicine_name, probability), ...] - the most likely medicines, best first.
    Returns [] when the image looks out-of-distribution (e.g. nature, sky, blank, or random photo)."""
    model = load_model()
    hist, descriptors = photo_numbers(image)
    vector = make_vector(hist, descriptors, model["centers"])
    x = (vector - model["mean"]) / model["scale"]
    scores = model["weights"] @ x + model["bias"]
    ok, _ = is_in_distribution(vector, descriptors, model, x=x, scores=scores)
    if not ok:
        return []
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    best = np.argsort(probs)[::-1][:top]
    return [(str(model["names"][i]), float(probs[i])) for i in best]
