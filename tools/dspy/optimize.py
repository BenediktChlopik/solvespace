# SPDX-License-Identifier: Unlicense
"""Optimize the system prompt (and few-shot demos) against a local OpenAI-compatible model.

    python optimize.py --model qwen2.5-coder:7b --api-base http://127.0.0.1:11434/v1 \\
        --optimizer gepa --out optimized.json --prompt-out prompt.json

Optimizers: bootstrap (few-shot demos only), mipro (instructions + demos), gepa (reflective
instruction evolution using the solver feedback from metric.py).
"""
import argparse
import json

import dspy
from dspy.evaluate import Evaluate

import metric as M
from dataset import load_examples, split
from export_prompt import program_to_prompt
from sketch_program import DEFAULT_CLI, Sketcher


def make_lm(model, api_base, api_key, temperature, max_tokens=4096):
    # model_type="chat": local servers (Ollama, llama.cpp, LM Studio, vLLM) speak /v1/chat/completions,
    # while DSPy's "auto" would use the newer /v1/responses endpoint.
    return dspy.LM(f"openai/{model}", model_type="chat", api_base=api_base, api_key=api_key,
                   temperature=temperature, max_tokens=max_tokens, cache=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--reflection-model", help="stronger model for GEPA/MIPRO proposals (default: --model)")
    ap.add_argument("--reflection-api-base")
    ap.add_argument("--optimizer", choices=["bootstrap", "mipro", "gepa"], default="gepa")
    ap.add_argument("--budget", type=int, default=150, help="GEPA: max metric calls; MIPRO: trials")
    ap.add_argument("--max-demos", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1, help="1 is right for a single local GPU")
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--out", default="optimized.json")
    ap.add_argument("--prompt-out", default="prompt.json")
    a = ap.parse_args()

    M._default = M.Scorer(a.cli)
    lm = make_lm(a.model, a.api_base, a.api_key, 0.1)
    dspy.configure(lm=lm)
    train, val = split(load_examples())
    program = Sketcher(a.cli)

    def evaluate(p, label):
        r = Evaluate(devset=val, metric=M.metric_score, num_threads=a.threads, display_progress=False)(p)
        score = float(getattr(r, "score", r))
        print(f"{label}: validation score {score:.1f} / 100 on {len(val)} examples")
        return score

    before = evaluate(program, "built-in prompt")

    if a.optimizer == "bootstrap":
        opt = dspy.BootstrapFewShot(metric=M.metric_score, max_bootstrapped_demos=a.max_demos,
                                    max_labeled_demos=a.max_demos, metric_threshold=0.99)
        best = opt.compile(program, trainset=train)
    elif a.optimizer == "mipro":
        opt = dspy.MIPROv2(metric=M.metric_score, prompt_model=lm, task_model=lm, auto=None,
                           num_candidates=4, max_bootstrapped_demos=a.max_demos,
                           max_labeled_demos=a.max_demos, num_threads=a.threads)
        best = opt.compile(program, trainset=train, valset=val, num_trials=a.budget,
                           minibatch=False, requires_permission_to_run=False)
    else:
        rlm = make_lm(a.reflection_model or a.model, a.reflection_api_base or a.api_base, a.api_key, 1.0, 8192)
        opt = dspy.GEPA(metric=M.metric_feedback, reflection_lm=rlm, max_metric_calls=a.budget,
                        num_threads=a.threads, track_stats=False)
        best = opt.compile(program, trainset=train, valset=val)

    after = evaluate(best, "optimized prompt")
    best.save(a.out)
    with open(a.prompt_out, "w") as f:
        json.dump(program_to_prompt(best), f, indent=1, ensure_ascii=False)
    print(f"saved {a.out} and {a.prompt_out}")
    if after <= before:
        print("NOTE: the optimized prompt is not better on the validation set; keep the built-in prompt.")


if __name__ == "__main__":
    main()
