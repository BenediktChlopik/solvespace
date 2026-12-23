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

**GUI:** Edit -> AI Assistant... Set the endpoint (e.g. `http://127.0.0.1:11434`), the API
(Ollama or OpenAI-compatible), pick a model from the server's list, describe a part,
generate. Requests run in the background; `[cancel]` stops them. In edit mode (default) the
current sketch is sent along, so "make it 10 mm wider" works; the sketch is rewritten as one
undo step (`[undo AI change]` or Edit -> Undo). Documents with content the JSON cannot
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
| `--context <tokens>`, `--prompt-profile auto\|full\|compact` | small context windows (default 8192) |
| `--max-parallel <n>` | max requests in flight per endpoint across all processes |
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
(up to 16, each with its own ids, its own `ORIGIN` and a required `extrude`).
`test/ai/examples/desk_four_planes.json` is a desk (top, leg, shelf rail on XZ, side rail on YZ).
Changing a part later works for everything this assistant made: the whole part (all bodies,
planes and offsets) is sent to the model as JSON and rebuilt from its answer, as one undo step.
Documents with other groups or content the JSON cannot express are refused, not damaged.

## Behaviour with servers

* **Errors:** any HTTP error code is retried with growing pauses (1 s to 30 s, +-25 % jitter,
  `Retry-After` honoured). "Context too long" is the exception: the client switches once to
  the compact prompt instead.
* **Small contexts:** the client estimates tokens, picks the full prompt or a compact one
  (~3.5k characters), reserves room for the answer (`max_tokens`, `num_predict`, `num_ctx`),
  keeps only one correction round, and refuses locally when sketch and prompt cannot fit.
* **Many agents:** `--max-parallel` uses file locks so many `solvespace-cli` processes do not
  overload one small model.
* **Custom prompt:** `--prompt-file` takes `{"system": "...", "demos": [...]}`.

## Tests

```sh
python3 test/ai/run_tests.py build/bin/solvespace-cli             # 79 tests, no model needed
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
