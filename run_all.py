"""Run the full analysis from data/raw to outputs/."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "01_build_dataset.py",
    "02_main_models.py",
    "03_interaction.py",
    "04_sensitivity.py",
    "05_descriptives_validation.py",
    "06_ndvi_sensitivity.py",
    "07_figures.py",
]

for step in STEPS:
    t0 = time.time()
    print(f"== {step}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / step)], check=True, cwd=ROOT)
    print(f"   done in {time.time() - t0:.1f}s")
