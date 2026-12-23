#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Builds every example of the built-in AI system prompt (src/ai.cpp) with solvespace-cli and
checks that it is fully constrained and has the expected size. Example 3 is an edit: it is applied
to the sketch given in its own "current_sketch:" line.

    python3 test/ai/check_prompt_examples.py path/to/solvespace-cli
"""
import json, os, re, subprocess, sys, tempfile

cli = sys.argv[1]
src = open(os.path.join(os.path.dirname(__file__), "..", "..", "src", "ai.cpp")).read()
prompts = re.findall(r'R"PROMPT\((.*?)\)PROMPT"', src, re.S)
prompts = [x for x in prompts if "\nEXAMPLE 1" in x]      # the micro prompt is checked by the test suite
assert len(prompts) == 2, "expected the full and the compact prompt"
examples = []
for prompt in prompts:
  examples += re.findall(r"^EXAMPLE \d\ndescription: [^\n]*\ncurrent_sketch: ([^\n]*)\nanswer:\n(\{.*?\})\n?(?=\n|\Z)",
                      prompt, re.S | re.M)
expected = [([80, 50, 5], 4), ([40, 10, 3], 3), ([60, 20, 5], 3), ([40, 30, 30], 0), None]   # bbox, depth (info only)
assert len(examples) == 5, f"found {len(examples)} examples"
td = tempfile.mkdtemp()
examples_bbox_of_plate = [80, 50, 5]   # filled below if the compact example differs
bad = 0

def build(js, name, base=None):
    jp, sp, rp = (os.path.join(td, f"{name}.{e}") for e in ("json", "slvs", "rep"))
    open(jp, "w").write(js)
    args = [cli, "ai-sketch", "--from-json", jp, "-o", sp, "--report-json", rp]
    if base:
        args += ["--edit", base]
    subprocess.run(args, capture_output=True)
    return json.load(open(rp)), sp

for i, (cur, ans) in enumerate(examples):
    json.loads(ans)                      # must be strict JSON (no comments)
    base = None
    if cur != "none":
        json.loads(cur)
        _, base = build(cur, f"cur{i}")
    rep, _ = build(ans, f"ex{i}", base)
    want = expected[i][0] if expected[i] else examples_bbox_of_plate
    ok = (rep["status"] == "ok" and rep["dof"] == 0 and rep["solid"]
          and all(abs(a - b) < 0.01 for a, b in zip(rep["bbox"], want)))
    print(f"example {i + 1}: {'ok' if ok else 'FAILED'}  {rep['bbox']} {rep['status']} dof={rep['dof']}")
    bad += not ok
sys.exit(1 if bad else 0)
