# SPDX-License-Identifier: Unlicense
"""Scores an answer by actually building it with `solvespace-cli ai-sketch`.

score = 0                  JSON invalid / solver failed / contradictory
        0.3                builds, but is under- or over-constrained
        0.6                builds fully constrained
      + 0.4 * match        the solid has the expected bounding box and volume
The textual feedback (what the solver reported, expected vs. actual size) is what
GEPA's reflection step reads.
"""
import hashlib
import json
import os
import subprocess
import tempfile

import dspy

from sketch_program import DEFAULT_CLI, extract_json


class Scorer:
    def __init__(self, cli: str = DEFAULT_CLI, workdir: str | None = None):
        self.cli = cli
        self.dir = workdir or tempfile.mkdtemp(prefix="ssai_")
        self._bases: dict[str, str] = {}

    def _run(self, args):
        return subprocess.run([self.cli, "ai-sketch", *args], capture_output=True, text=True, timeout=120)

    def _base(self, current_sketch: str):
        """A .slvs file holding the current sketch, for edit examples (cached)."""
        key = hashlib.sha1(current_sketch.encode()).hexdigest()[:16]
        if key not in self._bases:
            js, out, rep = (os.path.join(self.dir, f"{key}.{e}") for e in ("json", "slvs", "rep"))
            with open(js, "w") as f:
                f.write(current_sketch)
            r = self._run(["--from-json", js, "-o", out, "--report-json", rep])
            if not os.path.exists(out):
                raise RuntimeError("cannot build the current_sketch of an example: " + r.stderr[-300:])
            self._bases[key] = out
        return self._bases[key]

    def build(self, sketch_json: str, current_sketch: str = "none") -> dict:
        key = hashlib.sha1((current_sketch + "\0" + sketch_json).encode()).hexdigest()[:16]
        js, out, rep = (os.path.join(self.dir, f"a{key}.{e}") for e in ("json", "slvs", "rep"))
        with open(js, "w") as f:
            f.write(extract_json(sketch_json))
        args = ["--from-json", js, "-o", out, "--report-json", rep]
        if current_sketch and current_sketch != "none":
            args += ["--edit", self._base(current_sketch)]
        r = self._run(args)
        try:
            with open(rep) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"status": "failed", "dof": -1, "solid": False, "bbox": [0, 0, 0], "volume": 0,
                    "report": (r.stderr or "no report")[-300:]}

    def score(self, current_sketch: str, sketch_json: str, expect: dict | None):
        rep = self.build(sketch_json, current_sketch)
        text = rep.get("report", "")
        if rep["status"] == "failed":
            return 0.0, f"The sketch was rejected: {text}"
        s = 0.6 if rep["status"] == "ok" and rep["dof"] == 0 else 0.3
        fb = text
        if expect:
            errs = []
            for got, want in zip(rep["bbox"], expect["bbox"]):
                errs.append(abs(got - want) / max(abs(want), 1e-9) if rep["solid"] else 1.0)
            if "volume" in expect:
                errs.append(abs(rep["volume"] - expect["volume"]) / expect["volume"] if rep["solid"] else 1.0)
            worst = max(errs)
            match = 1.0 if worst < 0.01 else max(0.0, 1.0 - worst)
            s += 0.4 * match
            if match < 1.0:
                fb += (f"\nSize mismatch: solid bounding box {rep['bbox']} mm, volume {rep['volume']:.1f} mm^3; "
                       f"expected {expect['bbox']} mm, volume {expect.get('volume', '?')}.")
        return s, fb


_default: Scorer | None = None


def _scorer():
    global _default
    if _default is None:
        _default = Scorer()
    return _default


def _gold(gold):
    return gold.get("current_sketch", "none"), gold.get("expect")


def metric_score(gold, pred, trace=None):
    """Plain float metric (for bootstrap / MIPRO)."""
    cur, expect = _gold(gold)
    return _scorer().score(cur, pred.sketch_json, expect)[0]


def metric_feedback(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """Score plus text, for GEPA."""
    cur, expect = _gold(gold)
    s, fb = _scorer().score(cur, pred.sketch_json, expect)
    return dspy.Prediction(score=s, feedback=fb)
