# SPDX-License-Identifier: Unlicense
"""The DSPy program that is optimized: description (+ current sketch) -> sketch JSON.

The adapter renders the conversation exactly like src/ai.cpp does (see AiInitialMessages),
so the prompt that DSPy optimizes is the prompt the C++ code sends:

    system:     <instructions>
    user:       description: <text>\\ncurrent_sketch: <json or "none">     } once per demo
    assistant:  <sketch json>                                              }
    user:       description: <text>\\ncurrent_sketch: <json or "none">
"""
import os
import subprocess

import dspy
from dspy.adapters import ChatAdapter

DEFAULT_CLI = os.environ.get("SOLVESPACE_CLI", "solvespace-cli")


def builtin_system_prompt(cli: str = DEFAULT_CLI) -> str:
    """The system prompt compiled into the C++ code, so that both never drift apart."""
    out = subprocess.run([cli, "ai-sketch", "--print-system-prompt"], capture_output=True, text=True, check=True)
    return out.stdout.rstrip("\n")


def extract_json(text: str) -> str:
    """Same rule as ExtractJson in src/ai.cpp: the outermost {...}, fences and prose dropped."""
    a, b = text.find("{"), text.rfind("}")
    return text[a : b + 1] if a != -1 and b != -1 and b >= a else text


class SolveSpaceAdapter(ChatAdapter):
    """Plain chat layout without DSPy's [[ ## field ## ]] markers (see module docstring).

    Only for signatures with a `sketch_json` output; anything else (e.g. the helper programs of
    MIPRO) is handled by the normal ChatAdapter.
    """

    @staticmethod
    def _ours(signature):
        return "sketch_json" in signature.output_fields

    def format_system_message(self, signature):
        if not self._ours(signature):
            return super().format_system_message(signature)
        return signature.instructions.strip()

    def format_user_message_content(self, signature, inputs, prefix="", suffix="", main_request=False):
        if not self._ours(signature):
            return super().format_user_message_content(signature, inputs, prefix, suffix, main_request)
        desc = inputs.get("description", "")
        cur = inputs.get("current_sketch") or "none"
        return f"{prefix}description: {desc}\ncurrent_sketch: {cur}{suffix}"

    def format_assistant_message_content(self, signature, outputs, missing_field_message=None):
        if not self._ours(signature):
            return super().format_assistant_message_content(signature, outputs, missing_field_message)
        v = outputs.get("sketch_json")
        return v if v is not None else (missing_field_message or "")

    def parse(self, signature, completion):
        if not self._ours(signature):
            return super().parse(signature, completion)
        return {"sketch_json": extract_json(completion).strip()}

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):
        if not self._ours(signature):
            return super().__call__(lm, lm_kwargs, signature, demos, inputs)
        # No JSON-adapter fallback: it would send a differently formatted prompt.
        return dspy.adapters.base.Adapter.__call__(self, lm, lm_kwargs, signature, demos, inputs)


def make_signature(cli: str = DEFAULT_CLI):
    class SketchFromText(dspy.Signature):
        description: str = dspy.InputField(desc="what the user wants")
        current_sketch: str = dspy.InputField(desc='JSON of the existing sketch, or "none"')
        sketch_json: str = dspy.OutputField(desc="the complete sketch JSON")

    return SketchFromText.with_instructions(builtin_system_prompt(cli))


class Sketcher(dspy.Module):
    def __init__(self, cli: str = DEFAULT_CLI):
        super().__init__()
        self.generate = dspy.Predict(make_signature(cli))

    def forward(self, description, current_sketch="none"):
        # The adapter applies to this program only, not to the helper programs of an optimizer.
        with dspy.context(adapter=SolveSpaceAdapter()):
            return self.generate(description=description, current_sketch=current_sketch)
