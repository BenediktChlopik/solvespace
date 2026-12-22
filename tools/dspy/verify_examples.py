# SPDX-License-Identifier: Unlicense
"""Every example's reference answer must score 1.0 with the real solver. Run this after
changing examples or the C++ builder."""
import argparse
import sys

import metric as M
from dataset import load_examples
from sketch_program import DEFAULT_CLI

ap = argparse.ArgumentParser()
ap.add_argument("--cli", default=DEFAULT_CLI)
a = ap.parse_args()
sc = M.Scorer(a.cli)
bad = 0
for ex in load_examples():
    s, fb = sc.score(ex.current_sketch, ex.sketch_json, ex.expect)
    print(f"{ex.name:20s} {s:.2f}")
    if s < 0.999:
        bad += 1
        print("   ", fb)
sys.exit(1 if bad else 0)
