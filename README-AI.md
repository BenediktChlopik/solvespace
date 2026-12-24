# SolveSpace AI

(Fork notes. The upstream README is [README.md](README.md).)

An unofficial, AI-focused fork of [SolveSpace](https://solvespace.com), the
parametric 2d/3d CAD tool. It lets a **local language model** (Ollama, llama.cpp,
LM Studio, ...) create and change parts, while everything stays parametric.

> Not affiliated with or endorsed by the SolveSpace maintainers. Upstream:
> [solvespace/solvespace](https://github.com/solvespace/solvespace). Problems with the AI
> features belong in this fork's issue tracker. Packages, forum and IRC of upstream do not
> contain these features.

**Status: experimental.** The pipeline is tested with a scripted fake model, not with
real models. Always check the generated dimensions.

## How it works

The model never writes 3d geometry. It answers with JSON describing a **2d sketch**
(lines, circles, arcs, rectangles, constraints) on one of the three coordinate planes
(`XY`, `XZ`, `YZ`, optionally moved by an `offset`) and optionally an **extrusion**. A part
of several solids (table, bracket, frame) is a list of such `bodies`, which are united.
SolveSpace's own solver and extrude group build the solid, so the result is a normal
`.slvs` file you can keep editing by hand. If the sketch is under-constrained,
contradictory or open, the solver's report goes back to the model for a number of
correction rounds.

## Build

Needs `git`, CMake, a C++ compiler, zlib, libpng, cairo, freetype, Eigen (GUI: also
fontconfig, gtkmm 3.0).

```sh
git clone https://github.com/BenediktChlopik/solvespace
cd solvespace
git submodule update --init
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release            # add -DENABLE_GUI=OFF for the CLI only
make -j$(nproc)
```

Debian/Ubuntu dependencies:
`sudo apt install git build-essential cmake zlib1g-dev libpng-dev libcairo2-dev libfreetype6-dev libjson-c-dev libfontconfig1-dev libpangomm-1.4-dev libgl-dev libglu-dev libspnav-dev libgtkmm-3.0-dev libeigen3-dev`.
Other platforms: see upstream's
[build instructions](https://github.com/solvespace/solvespace#installation).
Binaries: `build/bin/solvespace` (GTK GUI), `build/bin/solvespace-cli`.

## Use

**GUI:** Edit -> AI Assistant... opens a chat: your messages and the model's answers are listed,
click "type a message", type, Enter sends. The first time (or under `[settings]`) set the endpoint
(e.g. `http://127.0.0.1:11434`), the API (Ollama or OpenAI-compatible) and pick a model from the
server's list. Requests run in the background; `[cancel]` stops them. In edit mode (default) the
current sketch is sent along, so "make it 10 mm wider" works, and your last two requests in the chat
as well; each change is one undo step (`[undo AI change]` or Edit -> Undo). After every build the model
looks at its result and corrects it until it is satisfied (setting "self-review rounds", default 2). Documents with content the JSON cannot
express (splines, other groups, ...) are refused, not damaged.

**CLI:**

```sh
solvespace-cli ai-sketch -p "plate 80x50x5 mm, 4 holes dia 4, 6 mm from the edges" -o plate.slvs
solvespace-cli ai-sketch --edit plate.slvs -p "make it 10 mm wider" -o plate2.slvs
solvespace-cli ai-sketch --from-json sketch.json -o plate.slvs     # no model needed
solvespace-cli ai-sketch --edit plate.slvs --print-sketch           # current sketch as JSON
```

| Option | Meaning |
|---|---|
| `--endpoint`, `--api ollama\|openai`, `--model`, `--api-key` | server; plain `http://` only |
| `--temperature`, `--retries <n>` | sampling; correction rounds |
| `--timeout`, `--http-retries <n>`, `--retry-delay <ms>` | HTTP error codes are retried forever by default |
| `--context <tokens>`, `--prompt-profile auto\|full\|compact\|micro` | small context windows (default 8192) |
| `--max-parallel <n>` | max requests in flight per endpoint across all processes |
| `--outline auto\|on\|off`, `--detail 0,2` | big parts: send a short outline, full JSON only of these bodies (and the selected ones) |
| `--samples <n>`, `--parallel <n>`, `--parallel-steps on\|off` | for servers that answer many requests at once: n answers at the same time (best one wins), at most `--parallel` (default 8) in flight, plan steps asked at once (default on) |
| `--review <n>`, `--vision on\|off` | the model looks at its result up to n times (default 0 in the CLI, 2 in the GUI); with `--vision on` it also gets a picture |
| `--plan` | split a big request into steps (see "Complex parts with small models") |
| `--schema on\|off` | force the answer into a JSON schema (Ollama `format`, OpenAI `json_schema`); GUI: "force JSON schema" |
| `--examples auto\|all` | with a small context, keep only the prompt examples that fit the request |
| `--prompt-file`, `--dump-json`, `--report-json <file>` | own prompt, raw reply, machine-readable result |

`--report-json` writes `{status: ok|incomplete|failed, dof, solid, bbox, volume, report}`,
also on LLM errors.

## 3D parts

| `plane` | sketch x / y | extrusion goes towards |
|---|---|---|
| `XY` (default) | X / Y | +Z |
| `XZ` | X / Z | +Y |
| `YZ` | Y / Z | +X |

`offset` (mm) moves the plane along that axis. One sketch: put `plane`, `offset`, `entities`,
`constraints`, `extrude` at the top level. Several solids: `{"bodies": [ {...}, {...} ]}`
(up to 48, each with its own ids, its own `ORIGIN` and a required `extrude`).
`test/ai/examples/desk_four_planes.json` is a desk (top, leg, shelf rail on XZ, side rail on YZ).
Changing a part later works for everything this assistant made: the whole part (all bodies,
planes and offsets) is sent to the model as JSON and rebuilt from its answer, as one undo step.
Documents with other groups or content the JSON cannot express are refused, not damaged.

## Complex parts with small models

The model never has to write a whole big part in one answer:

* **Parameters and expressions:** `{"params": {"W": 60, "T": "W/10"}, ...}`, then any number can be
  an expression: `"depth": "T*2"`, `"value": "W-10"` (`+ - * /`, parentheses, `pi`).
* **Repeats:** a body with `"repeat": {"count": 4, "x": 50, "y": 0, "offset": 0}` becomes 4 shifted
  copies (legs, holes, shelves). Not with `fix` constraints.
* **Cuts:** `"extrude": {"depth": 20, "mode": "cut"}` removes the body from everything before it
  (not allowed as first body). A cut that starts or ends exactly in a face of the part is refused
  (see the SolveSpace bug below).
* **Separate pieces:** a body that touches nothing is reported to the model as a floating piece
  (soft error, it is asked to fix it); `"allow_disconnected": true` allows loose pieces.
* **Patches:** `{"patch": [{"op": "add_body", "body": {...}}, {"op": "replace_body", "index": 2, "body": {...}},
  {"op": "remove_body", "index": 1}, {"op": "set", "index": 0, "path": "extrude.depth", "value": 12}]}`
  changes an existing part without rewriting it.
* **Outline:** when the part's JSON would take more than 30 % of the context window (or with
  `--outline on`) the request carries only a summary per body (plane, offset, extrude, world box) plus
  the full JSON of the selected bodies, and the model answers with a patch.
* **Planner (`--plan`, CLI):** one call splits the request into 2 to 12 self-contained steps with all
  sizes and positions; each step then runs as an ordinary edit of the part built so far, so one
  request never needs more context than one step. If step N fails, steps 1 to N-1 stay in the output file.
* **Looking at the result (`--review n`):** after a build the model gets a "review:" block: the size
  and volume of the solid, separate pieces, and three text views (top, front, side; `#` = material,
  scale given, smaller on small contexts), so any model can "see" the part. With `--vision on` (model
  must accept images) a rendered picture is sent as well, always the isometric view (CLI and GUI;
  the GUI renders it off-screen and leaves your own view alone). The model answers `{"satisfied": true}` or a correction (full JSON or patch).
  The loop ends when it is satisfied or after n rounds; a round that fails keeps the last good result.
* **Loop guard:** the usual loops end early instead of burning all rounds. The same rejected answer
  again (also with different spacing or key order) gets the hint "you sent this before", the
  temperature goes up by 0.2 and a repeat penalty is sent (`repeat_penalty` / `frequency_penalty`);
  the third identical answer stops the run ("loop detected"; an incomplete result found earlier is
  still kept). The same error with a different answer gets a "try another approach" hint. An answer
  that repeats one piece of text until it is cut off is recognised, not echoed back (saves the
  context) and answered with "send a much shorter answer". A review that goes back to an earlier
  result (A -> B -> A) or changes nothing stops. Identical samples are built once, duplicate plan
  steps are removed and a planner that sends the same plan again gives up. Works in the GUI too (the
  raised temperature only applies to that request, the setting stays).
* **Parallel connections (`--samples n`):** the same request goes out n times at once (the first at the
  normal temperature, the others a bit higher). Every answer is built; the best one wins (complete
  before incomplete before failed, then arrival order), so one bad sample costs nothing. In the
  review loop the samples vote: a majority of "satisfied" keeps the part, a good correction beats
  a minority. With `--plan` all steps are asked at once (each as a stand-alone body, the plan has the
  world coordinates), then built one after the other; a step whose answer does not build is asked
  again the normal way on the part built so far (`--parallel-steps off` asks one by one). `--max-parallel`
  is a different thing: it limits requests across processes for servers that cannot do this. The GUI
  has "parallel answers" in the settings (default 1).
* **Schema:** `--schema on` makes the server constrain the output to the JSON structure (keys, types,
  operation names). Servers that answer 400/422 are retried once without it.
* **Examples:** the built-in prompt keeps all examples as long as they fit; with less room only the ones that match the request.

Not done: fillets and chamfers, revolve, tilted planes and sketches on faces (not possible with the
current building blocks). The planner is not in the GUI yet.

## Benchmark

```sh
python3 test/ai/bench.py build/bin/solvespace-cli --selftest     # checks the tasks, no model needed
python3 test/ai/bench.py build/bin/solvespace-cli --endpoint http://127.0.0.1:11434 --model qwen2.5-coder:7b \
    --context 8192 --repeat 3 -j 2 [--plan] [--schema on] --json result.json
```

19 tasks (single sketches, edits, multi-body parts with repeat and cut) are scored by the size
and volume of the finished solid. No real model has been run against it yet, so there are no
published numbers.

## Behaviour with servers

* **Errors:** any HTTP error code is retried with growing pauses (1 s to 30 s, +-25 % jitter,
  `Retry-After` honoured). "Context too long" is the exception: the client switches to a
  smaller prompt instead.
* **Small contexts (context compaction):** the client estimates tokens and picks the richest prompt
  that fits: full (4 examples), full with the 2 matching examples, compact (~5k characters) and
  micro (~1.7k characters, about 450 tokens, for windows from ~1000 tokens). It reserves room for the
  answer (`max_tokens`, `num_predict`, `num_ctx`). When even that does not fit, the request is
  shrunk step by step: editor state left out, the review keeps only its size line (no views), the
  sketch is replaced by an outline of the bodies (answer: patch), then the extra detail bodies
  go; each step is tried with every prompt, and the status line says what was dropped
  (`compacted: ...`). Correction rounds keep only the newest rejected answer, shortened to what
  is left (the answer is not echoed when there is no room). A server that still rejects the
  request as too large gets the next smaller prompt (full -> compact -> micro). In the GUI chat
  the earlier requests go along only on windows of 3000+ tokens (one short entry below 8000).
  The planner (`--plan`) plans without the existing part when that does not fit. Only when
  nothing fits is the request refused locally.
* **Many agents:** `--max-parallel` uses file locks so many `solvespace-cli` processes do not
  overload one small model.
* **Custom prompt:** `--prompt-file` takes `{"system": "...", "demos": [...]}`.

## Tests

```sh
python3 test/ai/run_tests.py build/bin/solvespace-cli             # 160 tests, no model needed
python3 test/ai/check_prompt_examples.py build/bin/solvespace-cli # prompt examples really build
python3 test/ai/fake_llm.py --port 11500 --reply good.json        # fake model for the GUI
```

`fake_llm.py` speaks the OpenAI and Ollama protocols with scripted answers, delays, error
codes, API-key check and a simulated small context.

## Editor context

In the GUI the model also gets an `editor_state` line: what is selected (as ids of the sketch,
also for faces and edges of the solid), the view (`top`, `front`, ... and which world axes point
right/up on the screen), the plane being sketched on and the open degrees of freedom. "Make this
hole bigger" or "move it to the left" work on the selection. The AI window stays open while you
select (`home` leaves it). CLI: `--editor-state '<json object>'`.

## Staying in sync with upstream

The fork touches upstream files only with small hooks (`src/ui.h`, `src/textwin.cpp`,
`src/textscreens.cpp`, `src/graphicswin.cpp`, `src/platform/entrycli.cpp`, `src/CMakeLists.txt`);
the rest is new files (`src/ai*.{h,cpp}`, `test/ai/`, `.github/`, `README-AI.md`), and `README.md`
only has a banner on top. The workflow `.github/workflows/sync-upstream.yml` runs every night (and from the
Actions tab): it merges `solvespace/solvespace` master, builds the CLI, runs the AI tests and pushes
only if they pass. Conflicts or failing tests change nothing and open an issue (a failing merge is
kept on a `sync/upstream-<sha>` branch). Merges that change upstream workflow files need a
repository secret `SYNC_TOKEN` (personal access token with the `workflow` scope); without it the
job opens an issue instead. `ai-tests.yml` runs the same tests on every push and pull request.
Rehearse locally: `SYNC_DRY_RUN=1 bash .github/scripts/sync-upstream.sh`.

## Limits

Bodies are extruded sketches on the three coordinate planes, united (no revolve, boolean cuts, tilted planes or sketches on faces); sketches on faces and parts from other tools cannot be edited.
The HTTP client is not implemented on Windows (`--from-json` works). Nothing is sent to a
cloud service by this code.

## Known SolveSpace bug (upstream, not caused by this fork)

A boolean between a cylinder and a body whose face lies exactly in the plane where the cylinder starts or ends can abort SolveSpace's own geometry code: `Assertion failed: !(sb->Start()).Equals(sb->Finish())` ("Unexpected zero-length edge", `src/srf/surfinter.cpp`, `AddExactIntersectionCurve`). Seen here with a circle extruded as a union or a cut from a plane at offset 0 into a block whose face is also at 0. The code involved is unmodified upstream code, so the same input should crash the stock program; I reproduced it only with this fork's command line tool, not by hand in the GUI. The assistant avoids it for cuts: a cut that starts or ends exactly in a face of the part is rejected with a message ("start the cut outside the part"). Unions (`extrude.mode` "add") are not checked yet. A report upstream is still to be filed.

## License

New files (`src/ai.h`, `src/ai.cpp`, `src/aigui.cpp`, `test/ai/`) are under the
[Unlicense](UNLICENSE-ai.txt). The rest stays under SolveSpace's
[GPL-3.0-or-later](COPYING.txt).
