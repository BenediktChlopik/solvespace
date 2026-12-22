# SPDX-License-Identifier: Unlicense
"""Plumbing tests that need no real language model: a fake server plays the model.

    SOLVESPACE_CLI=/path/to/solvespace-cli python -m unittest discover -s tests -v

They show that the pieces fit together (prompt layout, scoring, optimizer, export, C++ reading
the exported prompt). They say nothing about how good a prompt is for a real model.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import dspy  # noqa: E402

import metric as M  # noqa: E402
from dataset import load_examples  # noqa: E402
from export_prompt import program_to_prompt  # noqa: E402
from fake_server import FakeLLM  # noqa: E402
from sketch_program import DEFAULT_CLI, Sketcher, extract_json  # noqa: E402

CLI = DEFAULT_CLI
EX = {e.name: e for e in load_examples()}


def lm_for(srv):
    return dspy.LM("openai/fake", model_type="chat", api_base=srv.base, api_key="k", temperature=0.0, cache=False, max_tokens=2000)


class TestMetric(unittest.TestCase):
    def setUp(self):
        self.sc = M.Scorer(CLI)

    def score(self, name, js):
        e = EX[name]
        return self.sc.score(e.current_sketch, js, e.expect)

    def test_reference_is_perfect(self):
        for name in ("plate_holes", "edit_wider"):
            self.assertAlmostEqual(self.score(name, EX[name].sketch_json)[0], 1.0, places=3)

    def test_garbage_is_zero(self):
        s, fb = self.score("block", "not json at all")
        self.assertEqual(s, 0.0)
        self.assertIn("JSON", fb)

    def test_fence_and_prose_are_tolerated(self):
        s, _ = self.score("block", "Sure!\n```json\n" + EX["block"].sketch_json + "\n```")
        self.assertAlmostEqual(s, 1.0, places=3)

    def test_under_constrained_is_partial(self):
        js = json.loads(EX["block"].sketch_json)
        js["constraints"] = js["constraints"][:1]          # no sizes
        s, fb = self.score("block", json.dumps(js))
        self.assertTrue(0.3 <= s < 0.6 + 0.4, s)
        self.assertLess(s, 0.9)
        self.assertIn("degree", fb)

    def test_wrong_size_loses_points_and_explains(self):
        js = json.loads(EX["block"].sketch_json)
        js["extrude"]["depth"] = 12                         # expected 10: 20 % too thick
        s, fb = self.score("block", json.dumps(js))
        self.assertTrue(0.6 < s < 0.95, s)
        self.assertIn("Size mismatch", fb)

    def test_edit_that_changes_nothing_scores_lower(self):
        s_same, _ = self.score("edit_wider", EX["edit_wider"].current_sketch)
        s_ref, _ = self.score("edit_wider", EX["edit_wider"].sketch_json)
        self.assertLess(s_same, s_ref)


class TestPromptLayout(unittest.TestCase):
    """DSPy and the C++ client must put the very same messages on the wire."""

    def test_extract_json_matches_cpp_rule(self):
        self.assertEqual(extract_json('x ```json\n{"a":{"b":1}}\n``` y'), '{"a":{"b":1}}')
        self.assertEqual(extract_json("no braces"), "no braces")

    def test_messages_equal_cpp(self):
        demo = EX["block"]
        target = EX["edit_wider"]
        prompt = {"system": "SYS PROMPT line1\nline2",
                  "demos": [{"description": demo.description, "current_sketch": "none", "sketch_json": demo.sketch_json}]}
        with tempfile.TemporaryDirectory() as td:
            pf = os.path.join(td, "p.json")
            Path(pf).write_text(json.dumps(prompt))
            base = os.path.join(td, "base.json"); Path(base).write_text(target.current_sketch)
            subprocess.run([CLI, "ai-sketch", "--from-json", base, "-o", os.path.join(td, "base.slvs")], capture_output=True, check=True)

            # C++ side
            srv = FakeLLM(lambda m: "{}")
            subprocess.run([CLI, "ai-sketch", "--edit", os.path.join(td, "base.slvs"), "-p", target.description,
                            "--api", "openai", "--endpoint", srv.base, "--model", "fake", "--prompt-file", pf,
                            "--retries", "0", "-o", os.path.join(td, "o.slvs")], capture_output=True)
            cpp = srv.requests[0]["messages"]
            srv.close()

            # DSPy side: same prompt content
            srv2 = FakeLLM(lambda m: "{}")
            p = Sketcher(CLI)
            p.generate.signature = p.generate.signature.with_instructions(prompt["system"])
            p.generate.demos = [dspy.Example(description=demo.description, current_sketch="none", sketch_json=demo.sketch_json)]
            with dspy.context(lm=lm_for(srv2)):
                p(description=target.description, current_sketch=target.current_sketch)
            py = srv2.requests[0]["messages"]
            srv2.close()

        norm = lambda ms: [(m["role"], m["content"] if isinstance(m["content"], str) else m["content"][0]["text"]) for m in ms]
        self.assertEqual(norm(py), norm(cpp))
        self.assertEqual([r for r, _ in norm(cpp)], ["system", "user", "assistant", "user"])

    def test_builtin_prompt_has_no_dspy_markers(self):
        srv = FakeLLM(lambda m: "{}")
        with dspy.context(lm=lm_for(srv)):
            Sketcher(CLI)(description="x", current_sketch="none")
        sysmsg = srv.requests[0]["messages"][0]["content"]
        srv.close()
        self.assertNotIn("[[ ##", sysmsg)
        self.assertIn("CAD assistant for SolveSpace", sysmsg)


class TestEndToEnd(unittest.TestCase):
    def oracle(self):
        """A 'model' that knows the reference answers. Optimizer proposals get a marker line."""
        by_desc = {e.description: e.sketch_json for e in EX.values()}

        def answer(messages):
            last = messages[-1]["content"]
            last = last if isinstance(last, str) else last[0]["text"]
            if last.startswith("description: "):
                return by_desc.get(last.split("\n")[0][len("description: "):], "{}")
            return "```\n" + "You are a CAD assistant for SolveSpace. (revised) Answer with one JSON object.\n" + "```"
        return answer

    def test_bootstrap_export_and_cpp_reads_prompt(self):
        srv = FakeLLM(self.oracle())
        try:
            M._default = M.Scorer(CLI)
            lm = lm_for(srv)
            ex = [EX[n] for n in ("block", "cylinder", "edit_thicker", "washer")]
            with dspy.context(lm=lm):
                opt = dspy.BootstrapFewShot(metric=M.metric_score, max_bootstrapped_demos=2, max_labeled_demos=2,
                                            metric_threshold=0.99)
                best = opt.compile(Sketcher(CLI), trainset=ex)
            prompt = program_to_prompt(best)
            self.assertGreaterEqual(len(prompt["demos"]), 1)
            for d in prompt["demos"]:
                self.assertTrue(d["sketch_json"].startswith("{"))

            with tempfile.TemporaryDirectory() as td:
                pf = os.path.join(td, "prompt.json")
                Path(pf).write_text(json.dumps(prompt))
                srv2 = FakeLLM(lambda m: EX["block"].sketch_json)
                r = subprocess.run([CLI, "ai-sketch", "-p", "a block", "--api", "openai", "--endpoint", srv2.base,
                                    "--model", "fake", "--prompt-file", pf, "--retries", "0", "-o", os.path.join(td, "o.slvs"),
                                    "--report-json", os.path.join(td, "r.json")], capture_output=True, text=True)
                msgs = srv2.requests[0]["messages"]
                srv2.close()
                self.assertEqual(len(msgs), 2 + 2 * len(prompt["demos"]), r.stderr[-300:])
                rep = json.loads(Path(td, "r.json").read_text())
                self.assertEqual(rep["status"], "ok")
        finally:
            srv.close()

    def test_gepa_runs_with_solver_feedback(self):
        srv = FakeLLM(self.oracle())
        try:
            M._default = M.Scorer(CLI)
            lm = lm_for(srv)
            train = [EX[n] for n in ("block", "cylinder")]
            val = [EX[n] for n in ("washer", "edit_thicker")]
            with dspy.context(lm=lm):
                dspy.configure(lm=lm)
                opt = dspy.GEPA(metric=M.metric_feedback, reflection_lm=lm, max_metric_calls=12, num_threads=1)
                best = opt.compile(Sketcher(CLI), trainset=train, valset=val)
            self.assertTrue(program_to_prompt(best)["system"])
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
