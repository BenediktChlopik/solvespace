#!/usr/bin/env bash
# Builds the command line tool and runs the AI tests (no GPU, no model, no network needed
# beyond the submodules). Used by the CI workflow and by the upstream sync job.
#   ai-build-and-test.sh [build-dir]
set -euo pipefail
build="${1:-build-ai-ci}"

if [ "${AI_CI_INSTALL_DEPS:-0}" = "1" ]; then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends \
        cmake ninja-build build-essential pkg-config git python3 \
        zlib1g-dev libpng-dev libcairo2-dev libfreetype6-dev libjson-c-dev \
        libfontconfig1-dev libgl-dev libglu-dev libspnav-dev libeigen3-dev
fi

[ "${AI_CI_SKIP_SUBMODULES:-0}" = "1" ] || git submodule update --init --recursive || {
    # Some submodule hosts are occasionally unreachable; the tool only needs the ones below.
    git submodule update --init extlib/libdxfrw extlib/mimalloc extlib/libpng extlib/zlib extlib/cairo extlib/freetype extlib/pixman extlib/eigen
}

cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_GUI=OFF -DENABLE_TESTS=OFF
cmake --build "$build" --target solvespace-cli
python3 test/ai/run_tests.py "$build/bin/solvespace-cli"
python3 test/ai/check_prompt_examples.py "$build/bin/solvespace-cli"
