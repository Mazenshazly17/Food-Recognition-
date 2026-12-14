"""Download Food-101 and create the shared train/val/test split (data/splits.json).

Run from the repository root:  python data/download_data.py
(Equivalent to the first cells of notebooks/00_data_and_baselines.ipynb.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import food_utils as fu  # noqa: E402

fu.download_food101()
splits = fu.build_splits()
print({k: len(splits[k]) for k in ("train", "val", "test")}, "->", fu.SPLITS_FILE)
