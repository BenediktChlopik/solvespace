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

#include <atomic>
#include <functional>
#include <set>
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
    std::string promptFile;        // optional prompt override (see AiLoadPrompt)
    int         httpRetries  = -1; // retries after an HTTP error code from the server; -1 = forever
    int         retryDelayMs = 1000; // first pause; doubles up to 30 s (with jitter, or Retry-After)

    // Small models: the whole conversation (prompt + request + answer) must fit the context window.
    int         contextTokens = 8192;   // context window of the model (--context)
    std::string profile = "auto";       // built-in prompt: "auto" (largest that fits), "full", "compact" or "micro"
    int         maxOutputTokens = 0;    // 0 = leave to the server; set from the plan
    // Many clients, one server: at most this many requests in flight across all processes
    // that use the same endpoint (0 = no limit).
    int         maxParallel = 0;
    // One run itself may use many connections at once (a server that serves requests in parallel):
    int         samples = 1;           // ask n times at once and keep the best answer that builds
    int         parallel = 8;          // most simultaneous requests of one run
    std::string parallelSteps = "on";  // --plan: ask for all steps at once, then build them in order
    std::string prefetched;            // internal: reply to use as the first answer (parallel steps)
    double      repeatPenalty = 0;     // > 0: asks the server to avoid repeating itself (set by the loop guard)
    std::string editorState;   // JSON object, sent as an "editor_state:" line (empty: none)
    // Large parts: send a short outline of the bodies instead of the whole JSON ("auto" = when the
    // JSON would take a big part of the context window), and the full JSON of only some bodies.
    std::string outline = "auto";   // "auto", "on" or "off"
    std::vector<int> detail;        // bodies to send in full (besides the selected ones)
    // Ask the server to force the answer into a JSON schema (Ollama "format", OpenAI "json_schema").
    // Off by default: not every server supports it. On a 400/422 answer it is dropped once.
    std::string schema = "off";     // "off" or "on"
    std::string schemaJson;         // internal: schema override (planner)
    // Built-in full prompt: "auto" = only the examples that fit the request when the context is small.
    std::string examples = "auto";  // "auto" or "all"
    // Self review: after a build the model is shown what came out (size, three text views, and a
    // picture if vision is on) and either says {"satisfied":true} or answers a correction; at most
    // this many rounds.
    int review = 0;
    std::string vision = "off";           // "on": also send a rendered picture (model must accept images)
    bool reviewing = false;               // internal: this request is a review round
    std::string reviewText;               // internal: the "review:" line
    std::vector<std::string> reviewImages;   // internal: base64 PNGs for the last user message
};

// A replacement system prompt plus worked examples (--prompt-file), as JSON:
//   {"system": "...", "demos": [{"description", "current_sketch", "sketch_json"}]}
struct AiPrompt {
    struct Demo { std::string description, currentSketch, sketchJson; };
    std::string       system;
    std::vector<Demo> demos;
};
bool AiLoadPrompt(const std::string &path, AiPrompt *out, std::string *err);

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

// What the model gets to see after a build: size, bodies and three text views of the solid in the
// open document (and a picture of the current view, if opt.vision is "on" and a renderer is set).
bool AiInspect(const AiOptions &opt, std::string *text, std::vector<std::string> *imagesBase64,
               std::string *err);
// True if the reply is {"satisfied": true[, "note": "..."]}.
bool AiIsSatisfied(const std::string &reply, std::string *note);
// Renders the current view to a PNG file (set by the program that has a renderer).
void AiSetRenderHook(const std::function<bool(const std::string &pngPath, std::string *err)> &hook);

// Builds the model described by `json` into a fresh SS/SK state. Returns true
// if the sketch solved without errors. `report` receives a human/LLM readable
// description of the problem (on failure) or a short summary (on success).
bool AiBuildFromJson(const std::string &json, std::string *report);

// Full pipeline: prompt -> LLM -> JSON -> model -> `outPath` (.slvs).
bool AiRun(const std::string &prompt, const AiOptions &opt, const std::string &outPath,
           const std::string &editFile = "");

// Same, but with JSON supplied by the caller (no network). Used for replaying
// and for testing.
bool AiRunFromJsonFile(const std::string &jsonPath, const std::string &outPath,
                       const std::string &editFile = "");

// --- Building blocks for the GUI window (see aigui.cpp) --------------------

struct AiChatMessage { std::string role, content; };

// A conversation sized for the model's context window. See AiPlanMessages.
struct AiPlan {
    std::vector<AiChatMessage> msgs;
    std::string profile;        // "full", "compact", "micro" or "custom" (prompt file)
    int promptTokens = 0;       // estimate for everything sent
    int outputTokens = 0;       // room left for the answer, also sent to the server as the limit
    std::string note;           // one line for the user
};

// Rough token count (JSON and numbers are token-hungry: about 2.8 characters per token).
int AiEstimateTokens(const std::string &text);

// Picks the largest built-in prompt profile that leaves room for the answer in the context
// window, or explains (false + *err) why nothing fits. A prompt file is used as is.
bool AiPlanMessages(const AiOptions &opt, const std::string &description,
                    const std::string &currentSketch, const AiPrompt *prompt, AiPlan *out,
                    std::string *err);

// True if a server error says that the request was too big for the model's context.
bool AiLooksLikeContextOverflow(const std::string &err);

// Replaces any earlier correction round: the conversation never grows beyond
// [first `keep` messages] + the last answer + the correction, which keeps it small.
// Anti-loop help for the correction rounds and the review loop, shared by the command line and the
// GUI. It spots the usual loops: the same rejected answer again, the same error again, an answer
// that repeats itself until it is cut off, and a review that goes A -> B -> A or changes nothing.
class AiLoopGuard {
public:
    // The answer without spacing and key order differences; the key for "same answer".
    static std::string Canon(const std::string &answer);
    // The answer repeats one piece of text over and over (a degenerate generation).
    static bool LooksLooped(const std::string &answer);
    // A rejected answer: returns a hint to add to the rejection (empty when nothing is wrong) and
    // makes the next try different (higher temperature, repeat penalty in *opt).
    std::string OnRejected(const std::string &answer, const std::string &report, AiOptions *opt);
    // True when the sketch state was seen before in this run (also: "nothing changed"); remembers it.
    bool SeenState(const std::string &sketchJson);
    // Further rounds are pointless: the same answer came three times, or it looped twice.
    bool GiveUp() const { return repeats_ >= 2 || loops_ >= 2; }
    const std::string &Why() const { return why_; }
private:
    std::set<std::string> answers_, states_;
    std::string lastReport_, why_;
    int sameReport_ = 0, repeats_ = 0, loops_ = 0;
};

void AiAddCorrection(std::vector<AiChatMessage> *msgs, size_t keep, const std::string &reply,
                     const std::string &report, const AiOptions &opt);

// Network only: touch no SolveSpace state, so they may run on a worker thread.
// HTTP error codes from the server are retried (see AiOptions::httpRetries); set *cancel to stop
// waiting, and onRetry (called on the worker thread) tells what is going on.
bool AiChat(const AiOptions &opt, const std::vector<AiChatMessage> &msgs, std::string *reply,
            std::string *err, const std::atomic<bool> *cancel = nullptr,
            const std::function<void(const std::string &)> &onRetry = nullptr);
// The same request n times at once (opt.samples answers, at most opt.parallel in flight); the answers
// that failed stay empty. Returns how many came back. Network only, like AiChat.
int AiChatMany(const AiOptions &opt, const std::vector<AiChatMessage> &msgs, int n, std::vector<std::string> *replies,
               std::string *err, const std::atomic<bool> *cancel = nullptr,
               const std::function<void(const std::string &)> &onRetry = nullptr);
bool AiListModels(const AiOptions &opt, std::vector<std::string> *models, std::string *err);

// Main thread only. Replaces the current document (like File -> New) by the
// model built from `reply`. Returns 0 = ok, 1 = usable but incomplete (e.g.
// under-constrained), 2 = failed. `report` explains problems for the model.
int AiBuildDocument(const std::string &reply, std::string *report, std::string *json,
                    bool editInPlace = false);

// Describes the active sketch (and its extrusion) as the JSON the model understands.
// Returns false with an explanation if the document holds something that cannot be
// represented; *json is empty for a blank sketch.
// editorState (optional): a JSON object that describes what the user sees in the editor: selected
// items (as ids of the exported sketch), view direction, active plane, degrees of freedom.
bool AiExportSketch(std::string *json, std::string *why, std::string *editorState = nullptr);

// Entry point for `solvespace-cli ai-sketch ...`
bool AiCommand(const std::vector<std::string> &args);

}

#endif
