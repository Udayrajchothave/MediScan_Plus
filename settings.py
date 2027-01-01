"""
settings.py - where your files are.  Nothing to change if you keep the folder layout from the README.
"""
from pathlib import Path

BASE = Path(__file__).parent          # the project folder
DATA = BASE / "data"                  # your dataset files and photos live here (they are only READ)

# shown on screen under the medicine information
KB_SOURCE = "Indian Medicines dataset (Hugging Face: dmedhi/indian-medicines)"


def find_data_file(name):
    """Find one of your dataset files in data/ (or data/raw/)."""
    for folder in (DATA, DATA / "raw"):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"Please copy '{name}' into the folder: {DATA}")


def find_image_folder(kind="raw"):
    """Find your photo folder, e.g. 'raw images-copy' / 'raw'  (kind = 'raw') or 'augmented images-copy' (kind = 'augmented')."""
    for folder in sorted(DATA.iterdir()):
        if folder.is_dir() and folder.name.lower().startswith(kind) and any(p.is_dir() for p in folder.iterdir()):
            return folder
    raise FileNotFoundError(f"No '{kind}' photo folder found inside {DATA}")
