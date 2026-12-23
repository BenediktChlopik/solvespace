//-----------------------------------------------------------------------------
// SPDX-License-Identifier: Unlicense
// This file is released into the public domain, see UNLICENSE-ai.txt.
//
// "AI Assistant" screen of the text window (Edit -> AI Assistant...).
//
// Lets the user configure a local OpenAI-compatible (or Ollama) server, pick a
// model from the list the server reports, type a description, and replace the
// current sketch by the model's answer. The network calls run on a worker
// thread; everything that touches the sketch runs on the UI thread. See ai.h
// and ai.cpp for the JSON-to-sketch part.
//-----------------------------------------------------------------------------
#include "solvespace.h"
#include "ai.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>

namespace SolveSpace {

void AiGuiPoll();

namespace {

struct Job {
    enum Kind { MODELS, CHAT } kind = CHAT;
    std::atomic<bool> done{false};
    std::atomic<bool> cancel{false};
    std::mutex noteMutex;
    std::string note;                  // retry progress, written by the worker
    AiOptions opt;
    std::vector<AiChatMessage> msgs;
    bool ok = false;
    std::string reply, err;
    std::vector<std::string> models;
};

struct AiGuiState {
    bool loaded = false;
    AiOptions opt;
    std::string prompt;
    bool editMode = true;              // change the current sketch instead of starting a new one
    std::string promptFile;            // optional replacement prompt (JSON file)
    AiPrompt promptData;
    bool havePromptData = false;
    int undoCountAfter = -1;           // SS.undo.cnt right after the last AI edit; -1 = none
    std::string status = "idle";
    std::vector<std::string> models;

    std::shared_ptr<Job> job;
    std::vector<AiChatMessage> msgs;   // conversation of the running generation
    size_t keepMsgs = 0;               // the request part of msgs; corrections are re-added after it
    AiPlan plan;
    std::string current;               // sketch sent to the model (edit mode)
    int attempt = 0;
    Platform::TimerRef timer;
};

AiGuiState G;

const char *KEY_ENDPOINT = "AiEndpoint", *KEY_API = "AiApi", *KEY_MODEL = "AiModel",
           *KEY_KEY = "AiApiKey", *KEY_TEMP = "AiTemperature", *KEY_RETRIES = "AiRetries",
           *KEY_PROMPT = "AiPrompt", *KEY_EDITMODE = "AiEditMode",
           *KEY_PROMPTFILE = "AiPromptFile", *KEY_CONTEXT = "AiContext", *KEY_SCHEMA = "AiSchema";

void Load() {
    if(G.loaded) return;
    G.loaded = true;
    Platform::SettingsRef s = Platform::GetSettings();
    G.opt.endpoint    = s->ThawString(KEY_ENDPOINT, "http://127.0.0.1:11434");
    G.opt.api         = s->ThawString(KEY_API, "openai");
    G.opt.model       = s->ThawString(KEY_MODEL, "");
    G.opt.apiKey      = s->ThawString(KEY_KEY, "");
    G.opt.temperature = s->ThawFloat(KEY_TEMP, 0.1);
    G.opt.retries     = (int)s->ThawInt(KEY_RETRIES, 3);
    G.opt.timeoutSec  = 120;
    G.prompt          = s->ThawString(KEY_PROMPT, "");
    G.editMode        = s->ThawInt(KEY_EDITMODE, 1) != 0;
    G.promptFile      = s->ThawString(KEY_PROMPTFILE, "");
    G.opt.contextTokens = (int)s->ThawInt(KEY_CONTEXT, 8192);
    G.opt.schema = s->ThawInt(KEY_SCHEMA, 0) != 0 ? "on" : "off";
    if(G.opt.api != "ollama") G.opt.api = "openai";
}

void Save() {
    Platform::SettingsRef s = Platform::GetSettings();
    s->FreezeString(KEY_ENDPOINT, G.opt.endpoint);
    s->FreezeString(KEY_API, G.opt.api);
    s->FreezeString(KEY_MODEL, G.opt.model);
    s->FreezeString(KEY_KEY, G.opt.apiKey);
    s->FreezeFloat(KEY_TEMP, G.opt.temperature);
    s->FreezeInt(KEY_RETRIES, (uint32_t)G.opt.retries);
    s->FreezeString(KEY_PROMPT, G.prompt);
    s->FreezeInt(KEY_EDITMODE, G.editMode ? 1 : 0);
    s->FreezeString(KEY_PROMPTFILE, G.promptFile);
    s->FreezeInt(KEY_CONTEXT, (uint32_t)G.opt.contextTokens);
    s->FreezeInt(KEY_SCHEMA, G.opt.schema == "on" ? 1 : 0);
}

bool Busy() { return G.job != nullptr; }

void Refresh() {
    SS.TW.GoToScreen(TextWindow::Screen::AI_ASSISTANT);
    SS.ScheduleShowTW();
}

void StartJob(std::shared_ptr<Job> job) {
    G.job = job;
    std::thread([job]() {
        if(job->kind == Job::MODELS) job->ok = AiListModels(job->opt, &job->models, &job->err);
        else job->ok = AiChat(job->opt, job->msgs, &job->reply, &job->err, &job->cancel,
                              [job](const std::string &m) {
                                  std::lock_guard<std::mutex> l(job->noteMutex);
                                  job->note = m;
                              });
        job->done = true;
    }).detach();
    if(!G.timer) {
        G.timer = Platform::CreateTimer();
        G.timer->onTimeout = []() { AiGuiPoll(); };
    }
    G.timer->RunAfter(150);
}

void StartChat() {
    std::shared_ptr<Job> job = std::make_shared<Job>();
    job->kind = Job::CHAT;
    job->opt  = G.opt;
    job->opt.maxOutputTokens = G.plan.outputTokens;
    job->msgs = G.msgs;
    G.status  = ssprintf("asking %s (attempt %d/%d)... %s", G.opt.model.c_str(),
                         G.attempt + 1, G.opt.retries + 1, G.plan.note.c_str());
    StartJob(job);
}

} // namespace

// Runs on the UI thread from the timer.
void AiGuiPoll() {
    if(!G.job) return;
    if(!G.job->done) {
        std::string note;
        { std::lock_guard<std::mutex> l(G.job->noteMutex); note = G.job->note; G.job->note.clear(); }
        if(!note.empty()) { G.status = "server error, " + note; Refresh(); }
        G.timer->RunAfter(150);
        return;
    }
    std::shared_ptr<Job> job = G.job;
    G.job = nullptr;

    if(job->kind == Job::MODELS) {
        if(job->ok) {
            G.models = job->models;
            G.status = ssprintf("%d model(s) found", (int)G.models.size());
            if(G.opt.model.empty() && !G.models.empty()) { G.opt.model = G.models[0]; Save(); }
        } else {
            G.status = "model list failed: " + job->err;
        }
        Refresh();
        return;
    }

    if(!job->ok) {
        // The server found the request too large for the model: retry once with the compact prompt.
        if(AiLooksLikeContextOverflow(job->err) && G.plan.profile == "full" && !G.havePromptData) {
            AiOptions o = G.opt; o.profile = "compact";
            AiPlan p; std::string e;
            if(AiPlanMessages(o, G.prompt, G.current, nullptr, &p, &e)) {
                G.plan = p; G.msgs = p.msgs; G.keepMsgs = p.msgs.size();
                StartChat();
                Refresh();
                return;
            }
        }
        G.status = "failed: " + job->err;
        Refresh();
        return;
    }
    std::string report, json;
    // In edit mode the current sketch is rewritten in place as one undo step; a hard
    // failure restores the document by itself.
    int r = AiBuildDocument(job->reply, &report, &json, G.editMode);
    SS.GW.ClearSuper();
    if(G.editMode && r == 1 && G.attempt < G.opt.retries) {
        // Usable but incomplete, and another round is coming: take this attempt back.
        SS.UndoUndo();
        SS.UndoClearStack(&SS.redo);
        SS.UndoEnableMenus();
        SS.GW.ClearSuper();
    }
    if(r == 0 || (r == 1 && G.attempt >= G.opt.retries)) {
        G.status = report;
        if(G.editMode) G.undoCountAfter = SS.undo.cnt;
        else GraphicsWindow::MenuView(Command::ZOOM_TO_FIT);
        SS.unsaved = true;
    } else if(G.attempt < G.opt.retries) {
        G.attempt++;
        AiOptions o = G.opt; o.maxOutputTokens = G.plan.outputTokens;
        AiAddCorrection(&G.msgs, G.keepMsgs, job->reply, report, o);
        StartChat();
    } else {
        G.status = "rejected: " + report;
    }
    Refresh();
}

//-----------------------------------------------------------------------------
// Screen
//-----------------------------------------------------------------------------
namespace {

void Edit(TextWindow::Edit meaning, const std::string &current, int col = 10) {
    SS.TW.ShowEditControl(col, current);
    SS.TW.edit.meaning = meaning;
}

void ScreenEndpoint(int, uint32_t)    { Edit(TextWindow::Edit::AI_ENDPOINT, G.opt.endpoint); }
void ScreenApiKey(int, uint32_t)      { Edit(TextWindow::Edit::AI_API_KEY, G.opt.apiKey); }
void ScreenModel(int, uint32_t)       { Edit(TextWindow::Edit::AI_MODEL, G.opt.model); }
void ScreenTemperature(int, uint32_t) { Edit(TextWindow::Edit::AI_TEMPERATURE, ssprintf("%g", G.opt.temperature)); }
void ScreenContext(int, uint32_t)     { Edit(TextWindow::Edit::AI_CONTEXT, ssprintf("%d", G.opt.contextTokens)); }
void ScreenRetries(int, uint32_t)     { Edit(TextWindow::Edit::AI_RETRIES, ssprintf("%d", G.opt.retries)); }
void ScreenPrompt(int, uint32_t)      { Edit(TextWindow::Edit::AI_PROMPT, G.prompt, 3); }

void ScreenToggleSchema(int, uint32_t) {
    G.opt.schema = (G.opt.schema == "on") ? "off" : "on";
    Save();
}

void ScreenToggleApi(int, uint32_t) {
    G.opt.api = (G.opt.api == "openai") ? "ollama" : "openai";
    G.models.clear();
    Save();
}

void ScreenPickModel(int, uint32_t v) {
    if(v < G.models.size()) { G.opt.model = G.models[v]; Save(); }
}

void ScreenRefreshModels(int, uint32_t) {
    if(Busy()) return;
    std::shared_ptr<Job> job = std::make_shared<Job>();
    job->kind = Job::MODELS;
    job->opt  = G.opt;
    G.status  = "asking server for models...";
    StartJob(job);
}

void ScreenToggleMode(int, uint32_t) {
    G.editMode = !G.editMode;
    Save();
}

void ScreenPromptFile(int, uint32_t) { Edit(TextWindow::Edit::AI_PROMPT_FILE, G.promptFile); }

void ScreenUndoAi(int, uint32_t) {
    if(Busy() || G.undoCountAfter < 0 || SS.undo.cnt != G.undoCountAfter) return;
    G.undoCountAfter = -1;
    SS.GW.ClearSuper();
    SS.UndoUndo();
    SS.GW.EnsureValidActives();
    SS.GenerateAll(SolveSpaceUI::Generate::ALL);
    G.status = "AI change undone";
}

void ScreenGenerate(int, uint32_t) {
    if(Busy()) return;
    if(G.prompt.empty()) { G.status = "enter a description first"; return; }
    if(G.opt.model.empty()) { G.status = "select a model first"; return; }

    G.havePromptData = false;
    if(!G.promptFile.empty()) {
        std::string err;
        if(!AiLoadPrompt(G.promptFile, &G.promptData, &err)) { G.status = err; return; }
        G.havePromptData = true;
    }
    std::string current;
    if(G.editMode) {
        // Describe the current sketch to the model, so that "10 mm wider" can work.
        std::string why;
        G.opt.editorState.clear();
        if(!AiExportSketch(&current, &why, &G.opt.editorState)) { G.status = why; return; }
    } else {
        G.opt.editorState.clear();
        // The generated model replaces the current document, like File -> New.
        if(!SS.OkayToStartNewFile()) return;
        SS.saveFile.Clear();
    }
    G.undoCountAfter = -1;
    G.current = current;
    std::string perr;
    if(!AiPlanMessages(G.opt, G.prompt, current, G.havePromptData ? &G.promptData : nullptr,
                       &G.plan, &perr)) { G.status = perr; return; }
    G.msgs     = G.plan.msgs;
    G.keepMsgs = G.msgs.size();
    G.attempt  = 0;
    StartChat();
}

void ScreenCancel(int, uint32_t) {
    if(G.job) G.job->cancel = true;   // stops waiting between retries
    G.job = nullptr;   // the worker finishes in the background; its result is dropped
    G.status = "cancelled";
}

void PrintWrapped(const std::string &text, const char *prefix) {
    const size_t W = 42;
    size_t pos = 0;
    while(pos < text.size()) {
        size_t n = std::min(W, text.size() - pos);
        size_t nl = text.find('\n', pos);
        if(nl != std::string::npos && nl - pos < n) n = nl - pos;
        else if(pos + n < text.size()) {
            size_t sp = text.rfind(' ', pos + n);
            if(sp != std::string::npos && sp > pos) n = sp - pos;
        }
        std::string line = text.substr(pos, n);
        for(char &c : line) if(c == '%') c = ' ';   // Printf format character
        SS.TW.Printf(false, "%s%s", prefix, line.c_str());
        pos += n;
        while(pos < text.size() && (text[pos] == ' ' || text[pos] == '\n')) pos++;
    }
}

} // namespace

void TextWindow::ShowAiAssistant() {
    Load();
    Printf(true, "%Ft local LLM (OpenAI-compatible server)%E");

    Printf(false, "%Ft endpoint%E");
    Printf(false, "%Ba   %s %Fl%Ll%f[change]%E", G.opt.endpoint.c_str(), &ScreenEndpoint);
    Printf(false, "%Ft protocol%E");
    Printf(false, "%Bd   %s %Fl%Ll%f[switch]%E",
           G.opt.api == "openai" ? "OpenAI /v1/chat/completions" : "Ollama /api/chat",
           &ScreenToggleApi);
    Printf(false, "%Ft api key (optional)%E");
    Printf(false, "%Ba   %s %Fl%Ll%f[change]%E",
           G.opt.apiKey.empty() ? "(none)" : "(set)", &ScreenApiKey);

    Printf(false, "");
    Printf(false, "%Ft model%E");
    Printf(false, "%Ba   %s %Fl%Ll%f[change]%E",
           G.opt.model.empty() ? "(none selected)" : G.opt.model.c_str(), &ScreenModel);
    Printf(false, "%Bd   %Fl%Ll%f[ask server for available models]%E", &ScreenRefreshModels);
    for(size_t i = 0; i < G.models.size() && i < 8; i++) {
        bool cur = (G.models[i] == G.opt.model);
        std::string name = G.models[i].substr(0, 36);
        for(char &c : name) if(c == '%') c = ' ';
        Printf(false, "%Bp   %Fl%Ll%f%D%s%E%s", (i & 1) ? 'd' : 'a', &ScreenPickModel, (uint32_t)i,
               name.c_str(), cur ? "  <-" : "");
    }
    if(G.models.size() > 8) Printf(false, "   ... and %d more", (int)G.models.size() - 8);

    Printf(false, "");
    Printf(false, "%Ft temperature %Fd%s %Fl%Ll%f[change]%E",
           ssprintf("%g", G.opt.temperature).c_str(), &ScreenTemperature);
    Printf(false, "%Ft correction rounds %Fd%d %Fl%Ll%f[change]%E", G.opt.retries,
           &ScreenRetries);
    Printf(false, "%Ft context window %Fd%d tokens %Fl%Ll%f[change]%E", G.opt.contextTokens,
           &ScreenContext);

    Printf(false, "%Ft force JSON schema %Fd%s %Fl%Ll%f[switch]%E", G.opt.schema == "on" ? "on" : "off",
           &ScreenToggleSchema);
    Printf(false, "");
    Printf(false, "%Ft mode%E");
    Printf(false, "%Bd   %s %Fl%Ll%f[switch]%E",
           G.editMode ? "change the current sketch" : "start a new document", &ScreenToggleMode);
    Printf(false, "%Ft prompt file (optional)%E");
    Printf(false, "%Ba   %s %Fl%Ll%f[change]%E",
           G.promptFile.empty() ? "(built-in prompt)" : G.promptFile.c_str(), &ScreenPromptFile);

    if(G.editMode) {
        SS.GW.GroupSelection();
        int n = SS.GW.gs.n + SS.GW.gs.constraints;
        Printf(false, "");
        if(n > 0) Printf(false, "%Ft selection %Fd%d item(s), sent to the model%E", n);
        else      Printf(false, "%Ft selection %Fdnone (click to pick)%E");
    }

    Printf(false, "");
    Printf(false, "%Ft describe the part or the change%E");
    Printf(false, "%Ba   %s %Fl%Ll%f[change]%E",
           G.prompt.empty() ? "(empty)" : G.prompt.substr(0, 34).c_str(), &ScreenPrompt);
    if(Busy()) {
        Printf(false, "%Bd   %Fl%Ll%f[cancel]%E", &ScreenCancel);
    } else {
        Printf(false, "%Bd   %Fl%Ll%f%s%E", &ScreenGenerate,
               G.editMode ? "[apply to current sketch]" : "[generate (replaces document)]");
    }
    if(!Busy() && G.undoCountAfter >= 0 && SS.undo.cnt == G.undoCountAfter) {
        Printf(false, "%Ba   %Fl%Ll%f[undo AI change]%E", &ScreenUndoAi);
    }

    Printf(false, "");
    Printf(false, "%Ft status%E");
    PrintWrapped(G.status, "  ");
}

bool TextWindow::EditControlDoneForAi(const std::string &s) {
    Load();
    switch(edit.meaning) {
        case Edit::AI_ENDPOINT: {
            std::string v = s;
            while(!v.empty() && (v.back() == '/' || v.back() == ' ')) v.pop_back();
            if(v.compare(0, 7, "http://") != 0) {
                // No modal dialog here: it would re-enter EditControlDone.
                G.status = "endpoint must start with http:// (local server)";
                return true;
            }
            G.opt.endpoint = v;
            G.models.clear();
            break;
        }
        case Edit::AI_API_KEY:     G.opt.apiKey = s; break;
        case Edit::AI_MODEL:       G.opt.model = s; break;
        case Edit::AI_TEMPERATURE: G.opt.temperature = std::min(2.0, std::max(0.0, atof(s.c_str()))); break;
        case Edit::AI_CONTEXT:     G.opt.contextTokens = std::min(1000000, std::max(1024, atoi(s.c_str()))); break;
        case Edit::AI_RETRIES:     G.opt.retries = std::min(10, std::max(0, atoi(s.c_str()))); break;
        case Edit::AI_PROMPT:      G.prompt = s; break;
        case Edit::AI_PROMPT_FILE: G.promptFile = s; break;
        default: return false;
    }
    Save();
    return true;
}

} // namespace SolveSpace
