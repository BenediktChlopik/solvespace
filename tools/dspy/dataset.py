# SPDX-License-Identifier: Unlicense
import glob
import json
import os

import dspy

HERE = os.path.dirname(os.path.abspath(__file__))


def load_examples(directory: str = os.path.join(HERE, "examples")):
    out = []
    for p in sorted(glob.glob(os.path.join(directory, "*.json"))):
        with open(p) as f:
            d = json.load(f)
        ex = dspy.Example(
            name=d["name"], description=d["description"], current_sketch=d.get("current_sketch", "none"),
            sketch_json=d["sketch_json"], expect=d.get("expect"),
        ).with_inputs("description", "current_sketch")
        out.append(ex)
    return out


def split(examples, val_every: int = 4):
    """Every 4th example goes to validation, deterministic, so edit and new examples are in both."""
    train = [e for i, e in enumerate(examples) if i % val_every != val_every - 1]
    val = [e for i, e in enumerate(examples) if i % val_every == val_every - 1]
    return train, val
