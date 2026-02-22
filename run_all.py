"""
RUN ALL STEPS IN ORDER
======================
This file runs the complete Spotify Genre Segmentation project
from start to finish.

To run: python run_all.py
"""

import subprocess
import sys

steps = [
    ("Step 1: Load Data",            "step1_load_data.py"),
    ("Step 2: Pre-Processing",       "step2_preprocessing.py"),
    ("Step 3: Visualizations",       "step3_visualizations.py"),
    ("Step 4: Correlation Matrix",   "step4_correlation.py"),
    ("Step 5: Clustering",           "step5_clustering.py"),
    ("Step 6: Recommendation",       "step6_recommendation.py"),
]

print("=" * 60)
print("  SPOTIFY GENRE SEGMENTATION - FULL PROJECT RUN")
print("=" * 60)

for step_name, file in steps:
    print(f"\n>>> Running {step_name}...")
    print("-" * 40)
    result = subprocess.run([sys.executable, file], capture_output=False, text=True)
    if result.returncode != 0:
        print(f"ERROR in {file}! Stopping.")
        break
    print(f"<<< {step_name} Done!")

print("\n" + "=" * 60)
print("  ALL STEPS COMPLETE! Check outputs/ folder for graphs.")
print("=" * 60)
