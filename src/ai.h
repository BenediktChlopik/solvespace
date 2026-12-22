//-----------------------------------------------------------------------------
// SPDX-License-Identifier: Unlicense
// This file is released into the public domain, see UNLICENSE-ai.txt.
//
// Experimental: build a sketch (+ extrusion) from a text prompt using a locally
// running LLM (Ollama or any OpenAI-compatible server such as llama.cpp).
//
// The LLM only emits a small JSON description of a 2d sketch (entities and
// constraints) and an optional extrusion. The 3d solid is made by SolveSpace's
// own extrude group, so the result stays fully parametric and editable.
//-----------------------------------------------------------------------------
#ifndef SOLVESPACE_AI_H
#define SOLVESPACE_AI_H

#include <string>
#include <vector>

namespace SolveSpace {

struct AiOptions {
    std::string endpoint = "http://127.0.0.1:11434"; // Ollama default
    std::string api      = "ollama";                 // "ollama" or "openai"
    std::string model    = "qwen2.5-coder:7b";
    std::string apiKey;                              // optional bearer token
    double      temperature = 0.1;
    int         retries     = 3;   // correction rounds after solver errors
    int         timeoutSec  = 300;
    std::string dumpJson;          // if set, write the accepted JSON here
};

// Facts about the last build, for tools that score or log results.
struct AiReport {
    std::string status;            // "ok", "incomplete" (usable but e.g. under-constrained), "failed"
    int         dof = -1;          // degrees of freedom left in the sketch
    bool        solid = false;     // an extrusion produced a solid
    double      bbox[3] = {0, 0, 0};   // size of the solid in mm
    double      volume = 0;        // mm^3
    std::string text;              // the message meant for the user / the model
};
const AiReport &AiLastReport();
std::string AiReportToJson(const AiReport &r);

// Builds the model described by `json` into a fresh SS/SK state. Returns true
// if the sketch solved without errors. `report` receives a human/LLM readable
// description of the problem (on failure) or a short summary (on success).
bool AiBuildFromJson(const std::string &json, std::string *report);

// Full pipeline: prompt -> LLM -> JSON -> model -> `outPath` (.slvs).
bool AiRun(const std::string &prompt, const AiOptions &opt, const std::string &outPath);

// Same, but with JSON supplied by the caller (no network). Used for replaying
// and for testing.
bool AiRunFromJsonFile(const std::string &jsonPath, const std::string &outPath);

// --- Building blocks for the GUI window (see aigui.cpp) --------------------

struct AiChatMessage { std::string role, content; };

std::vector<AiChatMessage> AiInitialMessages(const std::string &prompt);
void AiAddCorrection(std::vector<AiChatMessage> *msgs, const std::string &reply,
                     const std::string &report);

// Network only: touch no SolveSpace state, so they may run on a worker thread.
bool AiChat(const AiOptions &opt, const std::vector<AiChatMessage> &msgs, std::string *reply,
            std::string *err);
bool AiListModels(const AiOptions &opt, std::vector<std::string> *models, std::string *err);

// Main thread only. Replaces the current document (like File -> New) by the
// model built from `reply`. Returns 0 = ok, 1 = usable but incomplete (e.g.
// under-constrained), 2 = failed. `report` explains problems for the model.
int AiBuildDocument(const std::string &reply, std::string *report, std::string *json);

// Entry point for `solvespace-cli ai-sketch ...`
bool AiCommand(const std::vector<std::string> &args);

}

#endif
