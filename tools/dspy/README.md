# Optimizing the AI assistant's system prompt with DSPy

The C++ client (`src/ai.cpp`) sends the model a system prompt, optional worked examples and the
request. [DSPy](https://dspy.ai) improves that prompt **offline** against a local model, using the
real SolveSpace solver as the metric. The result is a small JSON file that SolveSpace loads:

```
python optimize.py --model qwen2.5-coder:7b --api-base http://127.0.0.1:11434/v1 \
    --optimizer gepa --out optimized.json --prompt-out prompt.json
```

then either `solvespace-cli ai-sketch ... --prompt-file prompt.json` or *Edit -> AI Assistant ->
prompt file*. No Python is needed at run time, only for optimizing.

## What is optimized

* `sketch_program.py` - signature `description, current_sketch -> sketch_json`. Its instructions
  start as the prompt compiled into the C++ code (`solvespace-cli ai-sketch --print-system-prompt`),
  so both never drift apart.
* `SolveSpaceAdapter` renders DSPy's prompt exactly like the C++ client (system / demo user+assistant
  pairs / request, no `[[ ## field ## ]]` markers), so the prompt DSPy optimizes is the prompt the
  model sees later. `tests/test_plumbing.py` compares both byte for byte.
* `metric.py` builds every answer with `solvespace-cli ai-sketch --from-json ... --report-json` (and
  `--edit` for change requests): 0 for invalid/contradictory, 0.3 if not fully constrained, 0.6 if
  fully constrained, up to 1.0 when bounding box and volume match. For GEPA the solver's message and
  the size mismatch go along as text feedback.
* `examples/` - 14 examples (9 new parts, 5 change requests such as "make the plate 10 mm wider").
  Every reference answer is built by the solver; `python verify_examples.py` must print 1.00 for all.

## Optimizers

| `--optimizer` | changes | status in this repository |
|---|---|---|
| `bootstrap` | few-shot demos only | exercised against a fake model |
| `gepa` | instructions, from solver feedback | exercised against a fake model |
| `mipro` | instructions + demos | **not exercised**, may need fixes |

"Exercised against a fake model" means: the pipeline runs end to end (optimizer, scoring through the
solver, export, C++ reading the file). A fake model that returns the reference answers says nothing
about whether an optimized prompt is better for a real model. **No optimized prompt is shipped**; run
the optimizer against your own model and check the printed validation scores (the script warns if the
result is not better than the built-in prompt). With 14 examples the validation set has only 3 of
them, so treat small differences as noise and add examples for the parts you actually make.

Notes: use `--threads 1` for a single local GPU. `model_type="chat"` is set on purpose: local servers
speak `/v1/chat/completions`, DSPy's default would call `/v1/responses`. GEPA works best with a
stronger `--reflection-model`.

## Tests

```
SOLVESPACE_CLI=/path/to/solvespace-cli python -m unittest discover -s tests -v
```
