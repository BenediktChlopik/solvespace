# SolveSpace

<img src="res/freedesktop/solvespace-scalable.svg" width="70" height="70" alt="SolveSpace Logo" align="left">

[![Build Status](https://github.com/solvespace/solvespace/workflows/CD/badge.svg)](https://github.com/solvespace/solvespace/actions)
[![solvespace](https://snapcraft.io/solvespace/badge.svg)](https://snapcraft.io/solvespace)
[![solvespace](https://snapcraft.io/solvespace/trending.svg?name=0)](https://snapcraft.io/solvespace)

This repository contains the source code of [SolveSpace][], a parametric
2d/3d CAD tool, plus experimental local-AI features (see
[About this fork](#about-this-fork-ai-assisted-solvespace)).

[solvespace]: https://solvespace.com

## About this fork: AI-assisted SolveSpace

> **This is an unofficial, AI-focused fork of SolveSpace.** It is not
> affiliated with or endorsed by the SolveSpace maintainers. The upstream
> project lives at [solvespace/solvespace](https://github.com/solvespace/solvespace).

The goal of this fork is to let a **local, offline language model** help with
CAD work, while keeping everything parametric and editable. The model never
writes 3d geometry directly: it only describes a **2d sketch** (lines, circles,
arcs, rectangles and constraints) and optionally an **extrusion**. SolveSpace's
own constraint solver and extrude group then turn that into the 3d solid, so
the result is a normal `.slvs` file you can keep editing by hand.

What is in the `ai-assistant` branch:

* **`solvespace-cli ai-sketch`**: build a sketch from a text prompt or from a
  JSON description, and save it as `.slvs`.

  ```
  solvespace-cli ai-sketch --prompt "plate 80x50x5 mm, 4 holes dia 4, 6 mm from the edges" -o plate.slvs
  solvespace-cli ai-sketch --from-json description.json -o plate.slvs   # no model needed
  ```
* **Edit -> AI Assistant...** in the GUI: configure a local OpenAI-compatible
  (or Ollama) server, pick a model from the list the server reports, describe a
  part and generate it. Network calls run in the background, so the UI stays
  responsive.
* **Change an existing sketch**: the GUI (default mode) sends the current
  sketch back to the model as JSON, so "make it 10 mm wider" works. The sketch is
  rewritten in place as a single undo step (`[undo AI change]` in the window, or
  Edit -> Undo). Documents with anything the JSON cannot express (splines, other
  groups, ...) are refused rather than damaged. From the command line:
  `solvespace-cli ai-sketch --edit part.slvs -p "make it 10 mm wider" -o part2.slvs`.
* **Patient with the server**: if the server answers with an HTTP error code
  (overloaded, still loading the model, ...), the request is repeated with
  growing pauses (1 s up to 30 s) until it works; `--http-retries <n>` limits
  that, and the window's `[cancel]` stops it. Pauses are jittered by +-25 % so
  many clients do not hit the server in lockstep, and a `Retry-After` header is
  honoured. A "context too long" answer is the one error that is not retried
  (waiting cannot help): the client switches to the compact prompt once.
* **Small context windows, many agents**: `--context <tokens>` (window setting
  "context window", default 8192) makes the client pick the full prompt, or a
  ~3.5k-character compact one (`--prompt-profile auto|full|compact`), reserve room
  for the answer (`max_tokens` / `num_predict`, Ollama `num_ctx` are sent), keep the
  correction history to one round, and refuse locally, without asking the server,
  when sketch plus prompt cannot fit. `--max-parallel <n>` limits requests in flight
  across all `solvespace-cli` processes on the machine for one endpoint (file locks),
  so many agents do not stampede a single small model. `--report-json` is also written
  on LLM and prompt errors, so agents can read the failure.
* **Custom prompt**: the built-in system prompt works for new parts and for
  changes; `--prompt-file` / the window's prompt-file setting replace it with
  your own `{"system": "...", "demos": [...]}` JSON file.
* **Solver feedback loop**: if the sketch is under-constrained, contradictory
  or has an open contour, the solver's report is sent back to the model for
  a configurable number of correction rounds.
* **Local only**: plain `http://` to a server on your machine (Ollama,
  llama.cpp, ...). Nothing is sent to a cloud service by this code.

Current limits: one sketch with one extrusion per request (no revolve, lathe,
boolean cuts or sketches on faces yet), and the HTTP client is not implemented on
Windows (`--from-json` still works there). It is experimental; expect rough edges
and always check the generated dimensions.

The new files (`src/ai.h`, `src/ai.cpp`, `src/aigui.cpp`) are released under the
[Unlicense](UNLICENSE-ai.txt); the rest of the program stays under SolveSpace's
GPL-3.0-or-later license (see `COPYING.txt`).

The sections below are upstream's documentation. The community links
(website, forum, IRC) belong to the upstream project, not to this fork. Please
report problems with the AI features in this fork's issue tracker, not upstream.

## Community

The official SolveSpace [website][sswebsite] has [tutorials][sstutorial],
[reference manual][ssref] and a [forum][ssforum]; there is also an official
IRC channel [#solvespace at web.libera.chat][ssirc].

[sswebsite]: http://solvespace.com/
[ssref]: http://solvespace.com/ref.pl
[sstutorial]: http://solvespace.com/tutorial.pl
[ssforum]: http://solvespace.com/forum.pl
[ssirc]: https://web.libera.chat/#solvespace

# Installation

### Via Official Packages

_Official_ release packages for macOS (>=10.6 64-bit) and Windows
(>=Vista 32-bit) are available via [GitHub releases][rel]. These packages are
automatically built by the SolveSpace maintainers for each stable release.

[rel]: https://github.com/solvespace/solvespace/releases

### Via Flathub

Official releases can be installed as a Flatpak from Flathub.

[Get SolveSpace from Flathub](https://flathub.org/apps/details/com.solvespace.SolveSpace)

These should work on any Linux distribution that supports Flatpak.

### Via Snap Store

Official releases can be installed from the `stable` channel.

Builds from master are automatically released to the `edge` channel in the Snap
Store. Those packages contain the latest improvements, but receive less testing
than release builds.

[![Get it from the Snap Store](https://snapcraft.io/static/images/badges/en/snap-store-black.svg)](https://snapcraft.io/solvespace)

Or install from a terminal:

```sh
# for the latest stable release:
snap install solvespace

# for the bleeding edge builds from master:
snap install solvespace --edge
```

### Via automated edge builds

> :warning: **Edge builds might be unstable or contain severe bugs!**
> They are intended for experienced users to test new features or verify bugfixes.

Cutting edge builds from the latest master commit are available as zip archives
from the following links:

- [macOS](https://nightly.link/solvespace/solvespace/workflows/cd/master/macos.zip)
- [Windows with OpenMP enabled 32bit](https://nightly.link/solvespace/solvespace/workflows/cd/master/windows_x86.zip)
- [Windows 32bit](https://nightly.link/solvespace/solvespace/workflows/cd/master/windows_single_core_x86.zip)
- [Windows with OpenMP enabled 64bit](https://nightly.link/solvespace/solvespace/workflows/cd/master/windows_x64.zip)
- [Windows 64bit](https://nightly.link/solvespace/solvespace/workflows/cd/master/windows_single_core_x64.zip)

**Please note that the 64bit Windows versions do *not* support 6DOF (SpeceMouse, SpaceNavigator) controllers.**

Extract the downloaded archive and install or execute the contained file as is
appropriate for your platform.

### Via source code

Irrespective of the OS used, before building, check out the project and the
necessary submodules:

```sh
git clone https://github.com/solvespace/solvespace
cd solvespace
git submodule update --init
```

You will need `git`. See the platform specific instructions below to install it.

## Building on Linux

### Building for Linux

You will need the usual build tools, CMake, zlib, libpng, cairo, freetype. To
build the GUI, you will need fontconfig, gtkmm 3.0 (version 3.16 or later) and
pangomm 1.4 for GTK, gtkmm 4.0 (version 4.12 or later) for the newer GTK 4
interface, or QT6 for the newer QT interface, OpenGL and OpenGL GLU, and
optionally, the Space Navigator client library.

On a Debian derivative (e.g. Ubuntu) these can be installed with:

```sh
sudo apt install git build-essential cmake zlib1g-dev libpng-dev \
            libcairo2-dev libfreetype6-dev libjson-c-dev \
            libfontconfig1-dev libpangomm-1.4-dev libgl-dev \
            libglu-dev libspnav-dev libgtkmm-3.0-dev libgtkmm-4.0-dev \
            qt6-base-dev
```

On a RedHat derivative (e.g. Fedora) the dependencies can be installed with:

```sh
sudo dnf install git gcc-c++ cmake zlib-devel libpng-devel \
            cairo-devel freetype-devel json-c-devel \
            fontconfig-devel pangomm-devel mesa-libGL-devel \
            mesa-libGLU-devel libspnav-devel gtkmm30-devel \
            gtkmm4.0-devel qt6-qtbase-devel
```
`gtkmm30-devel` is required to build the GTK version, `gtkmm4.0-devel` is required to build the GTK 4 version, and
`qt6-qtbase-devel` is required to build the QT version. Any of them may be omitted if that version is not needed.
Likewise with `libgtkmm-3.0-dev`, `libgtkmm-4.0-dev` and `qt6-base-dev` for Debuntu respectively.

Before building, [check out the project and the necessary submodules](#via-source-code).

After that, build SolveSpace as following:

```sh
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENMP=ON [-DENABLE_LTO=ON] [-DUSE_QT_GUI=ON | -DUSE_GTK4_GUI=ON] [-DENABLE_GUI=OFF]
make

# Optionally
sudo make install
```
Optional:
 - -DENABLE_LTO=ON: Enable Link Time Optimization at the expense of longer build time.
 - -DUSE_QT_GUI=ON: Build the newer QT GUI interface.
 - -DUSE_GTK4_GUI=ON: Build the newer GTK 4 GUI interface instead of GTK 3.
 - -DENABLE_GUI=OFF: Build only the command-line interface

The GTK graphical interface is built as `build/bin/solvespace`, and the command-line
interface is built as `build/bin/solvespace-cli`. The QT graphical interface is built as
`build/bin/solvespace-qt`.

### Building for Windows

Ubuntu will require 20.04 or above. Cross-compiling with WSL is also confirmed
to work.

You will need the usual build tools, CMake, and a Windows cross-compiler. On a
Debian derivative (e.g. Ubuntu) these can be installed with:

```sh
apt-get install git build-essential cmake mingw-w64
```

Before building, [check out the project and the necessary submodules](#via-source-code).

Build 64-bit SolveSpace with the following:

```sh
mkdir build
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=../cmake/Toolchain-mingw64.cmake \
            -DCMAKE_BUILD_TYPE=Release
make
```

The graphical interface is built as `build/bin/solvespace.exe`, and the
command-line interface is built as `build/bin/solvespace-cli.exe`.

Space Navigator support will not be available.

### Building for web (very experimental)

**Please note that this port contains many critical bugs and unimplemented core functions.**

You will need the usual build tools, cmake and [Emscripten][]. On a Debian derivative (e.g. Ubuntu) dependencies other than Emscripten can be installed with:

```sh
apt-get install git build-essential cmake
```

First, install and prepare `emsdk`:

```sh
git clone https://github.com/emscripten-core/emsdk
cd emsdk
./emsdk install latest
./emsdk activate latest
source ./emsdk_env.sh
cd ..
```

Before building, [check out the project and the necessary submodules](#via-source-code).

After that, build SolveSpace as following:

```sh
mkdir build
cd build
emcmake cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_LTO="ON" -DENABLE_TESTS="OFF" -DENABLE_CLI="OFF" -DENABLE_COVERAGE="OFF"
make
```

The graphical interface is built as multiple files in the `build/bin` directory with names
starting with `solvespace`. It can be run locally with `emrun build/bin/solvespace.html`.

The command-line interface is not available.

[emscripten]: https://emscripten.org/

## Building on macOS

You will need git, XCode tools, CMake and libomp. Git, CMake and libomp can be installed
via [Homebrew][]:

```sh
brew install git cmake libomp
```

XCode has to be installed via AppStore or [the Apple website][appledeveloper];
it requires a free Apple ID.

Before building, [check out the project and the necessary submodules](#via-source-code).

After that, build SolveSpace as following:

```sh
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENMP=ON
make
```

Link Time Optimization is supported by adding `-DENABLE_LTO=ON` to cmake at the
expense of longer build time.

Alternatively, generate an XCode project, open it, and build the "Release" scheme:

```sh
mkdir build
cd build
cmake .. -G Xcode
```

The application is built in `build/bin/SolveSpace.app`, the graphical interface executable
is `build/bin/SolveSpace.app/Contents/MacOS/SolveSpace`, and the command-line interface executable
is `build/bin/SolveSpace.app/Contents/MacOS/solvespace-cli`.

[homebrew]: https://brew.sh/
[appledeveloper]: https://developer.apple.com/download/

## Building on OpenBSD

You will need git, cmake, libexecinfo, libpng, gtk3mm and pangomm.
These can be installed from the ports tree:

```sh
pkg_add -U git cmake libexecinfo png json-c gtk3mm pangomm
```

Before building, [check out the project and the necessary submodules](#via-source-code).

After that, build SolveSpace as following:

```sh
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make
sudo make install
```

Unfortunately, on OpenBSD, the produced executables are not filesystem location independent
and must be installed before use. By default, the graphical interface is installed to
`/usr/local/bin/solvespace`, and the command-line interface is built as
`/usr/local/bin/solvespace-cli`. It is possible to build only the command-line interface
by passing the `-DENABLE_GUI=OFF` flag to the cmake invocation.

## Building on Windows

You will need [git][gitwin], [cmake][cmakewin] and a C++ compiler
(either Visual C++ or MinGW). If using Visual C++, Visual Studio 2015
or later is required.
If gawk is in your path be sure it is a proper Windows port that can handle CL LF line endings.
If not CMake may fail in libpng due to some awk scripts - issue #1228.

Before building, [check out the project and the necessary submodules](#via-source-code).

### Building with Visual Studio IDE

Create a directory `build` in
the source tree and point cmake-gui to the source tree and that directory.
Press "Configure" and "Generate", then open `build\solvespace.sln` with
Visual C++ and build it.

### Building with Visual Studio in a command prompt

First, ensure that `git` and `cl` (the Visual C++ compiler driver) are in your
`%PATH%`; the latter is usually done by invoking `vcvarsall.bat` from your
Visual Studio install. Then, run the following in cmd or PowerShell:

```bat
mkdir build
cd build
cmake .. -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
nmake
```

### Building with MinGW

It is also possible to build SolveSpace using [MinGW][mingw], though
Space Navigator support will be disabled.

The easiest way to build using MinGW is with [MSYS2][msys2]. If you're not using MSYS2, skip
the installation instructions and ensure that git, cmake, ninja, and gcc are in your `$PATH`.

With MSYS2, you can build either a 32-bit binary or a 64-bit one, depending on the compiler
used. The following instructions assume you're running the commands inside an `MSYS2 MINGW64`
terminal window and building a 64-bit version. If you want to build a 32-bit version, you'll
need to run the commands in an `MSYS2 MINGW32` terminal window and replace `x86_64`
with `i686` in the installation commands.

First, install Git, GCC, CMake, and Ninja:

```sh
pacman -Sy mingw-w64-x86_64-git mingw-w64-x86_64-gcc mingw-w64-x86_64-cmake mingw-w64-x86_64-ninja
```

Then, run the following in bash:

```sh
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -GNinja
ninja
```

[gitwin]: https://git-scm.com/download/win
[cmakewin]: https://www.cmake.org/download/#latest
[mingw]: http://www.mingw.org/
[msys2]: https://www.msys2.org/

## Contributing

See the [guide for contributors](CONTRIBUTING.md) for the best way to file issues, contribute code,
and debug SolveSpace.

## License

SolveSpace is distributed under the terms of the [GPL v3](COPYING.txt) or later.

### Testing the AI features without a model

`test/ai/fake_llm.py` is a scriptable stand-in for the language model (OpenAI and
Ollama protocols, scripted answers, delays, error codes, API key check), useful
for trying out the window as well as for tests:

```
python3 test/ai/fake_llm.py --port 11500 --reply bad.json --reply good.json
python3 test/ai/run_tests.py build/bin/solvespace-cli          # 53 tests, no model needed
python3 test/ai/check_prompt_examples.py build/bin/solvespace-cli
```
