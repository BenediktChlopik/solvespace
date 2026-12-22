# SPDX-License-Identifier: Unlicense
"""Writes the prompt file that solvespace reads (Edit -> AI Assistant -> prompt file, or
`ai-sketch --prompt-file`): {"system": ..., "demos": [{description, current_sketch, sketch_json}]}.

    python export_prompt.py optimized.json prompt.json     # an optimized program (Sketcher.save)
    python export_prompt.py --baseline prompt.json          # built-in prompt, no demos
"""
import argparse
import json

from sketch_program import DEFAULT_CLI, Sketcher


def program_to_prompt(program: Sketcher) -> dict:
    pred = program.generate
    demos = []
    for d in pred.demos:
        d = dict(d) if not isinstance(d, dict) else d
        # only complete demos: DSPy renders incomplete ones with an extra explanatory sentence
        if not all(d.get(k) for k in ("description", "sketch_json")):
            continue
        demos.append({"description": d["description"], "current_sketch": d.get("current_sketch") or "none",
                      "sketch_json": d["sketch_json"]})
    return {"system": pred.signature.instructions.strip(), "demos": demos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    program = Sketcher(a.cli)
    if a.baseline:
        out = a.paths[0]
    else:
        program.load(a.paths[0])
        out = a.paths[1]
    prompt = program_to_prompt(program)
    with open(out, "w") as f:
        json.dump(prompt, f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: system prompt of {len(prompt['system'])} characters, {len(prompt['demos'])} demos")


if __name__ == "__main__":
    main()
