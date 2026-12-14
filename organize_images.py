"""Create the readable image folders (training_images / validation_images / testing_images / demo_images).

Run from the repository root AFTER notebook 00 (or data/download_data.py):  python data/organize_images.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import food_utils as fu  # noqa: E402

fu.organize_images()
