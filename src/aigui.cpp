//-----------------------------------------------------------------------------
// SPDX-License-Identifier: Unlicense
// This file is released into the public domain, see UNLICENSE-ai.txt.
//
// "AI Assistant" screen of the text window (Edit -> AI Assistant...).
//
// Lets the user configure a local OpenAI-compatible (or Ollama) server and pick
// a model from the list the server reports. The network call runs on a worker
// thread and is polled from a timer on the UI thread.
//-----------------------------------------------------------------------------
#include "solvespace.h"
#include "ai.h"

#include <atomic>
#include <memory>
#include <thread>

namespace SolveSpace {

void AiGuiPoll();

namespace {

struct Job {
    enum Kind { MODELS } kind = MODELS;
    std::atomic<bool> done{false};
    AiOptions opt;
    bool ok = false;
    std::string err;
    std::vector<std::string> models;
};

struct AiGuiState {
    bool loaded = false;
    AiOptions opt;
    std::string prompt;
    std::string status = "idle";
    std::vector<std::string> models;

    std::shared_ptr<Job> job;
    Platform::TimerRef timer;
};

AiGuiState G;

const char *KEY_ENDPOINT = "AiEndpoint", *KEY_API = "AiApi", *KEY_MODEL = "AiModel",
           *KEY_KEY = "AiApiKey";

void Load() {
    if(G.loaded) return;
    G.loaded = true;
    Platform::SettingsRef s = Platform::GetSettings();
    G.opt.endpoint    = s->ThawString(KEY_ENDPOINT, "http://127.0.0.1:11434");
    G.opt.api         = s->ThawString(KEY_API, "openai");
    G.opt.model       = s->ThawString(KEY_MODEL, "");
    G.opt.apiKey      = s->ThawString(KEY_KEY, "");
    G.opt.timeoutSec  = 120;
    if(G.opt.api != "ollama") G.opt.api = "openai";
}

void Save() {
    Platform::SettingsRef s = Platform::GetSettings();
    s->FreezeString(KEY_ENDPOINT, G.opt.endpoint);
    s->FreezeString(KEY_API, G.opt.api);
    s->FreezeString(KEY_MODEL, G.opt.model);
    s->FreezeString(KEY_KEY, G.opt.apiKey);
}

bool Busy() { return G.job != nullptr; }

void Refresh() {
    SS.TW.GoToScreen(TextWindow::Screen::AI_ASSISTANT);
    SS.ScheduleShowTW();
}

void StartJob(std::shared_ptr<Job> job) {
    G.job = job;
    std::thread([job]() {
        job->ok = AiListModels(job->opt, &job->models, &job->err);
        job->done = true;
    }).detach();
    if(!G.timer) {
        G.timer = Platform::CreateTimer();
        G.timer->onTimeout = []() { AiGuiPoll(); };
    }
    G.timer->RunAfter(150);
}

} // namespace

// Runs on the UI thread from the timer.
void AiGuiPoll() {
    if(!G.job) return;
    if(!G.job->done) { G.timer->RunAfter(150); return; }
    std::shared_ptr<Job> job = G.job;
    G.job = nullptr;

    if(job->ok) {
        G.models = job->models;
        G.status = ssprintf("%d model(s) found", (int)G.models.size());
        if(G.opt.model.empty() && !G.models.empty()) { G.opt.model = G.models[0]; Save(); }
    } else {
        G.status = "model list failed: " + job->err;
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
        default: return false;
    }
    Save();
    return true;
}

} // namespace SolveSpace
