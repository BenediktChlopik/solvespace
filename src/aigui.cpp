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
#include <thread>

namespace SolveSpace {

void AiGuiPoll();

namespace {

struct Job {
    enum Kind { MODELS, CHAT } kind = CHAT;
    std::atomic<bool> done{false};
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
    std::string status = "idle";
    std::vector<std::string> models;

    std::shared_ptr<Job> job;
    std::vector<AiChatMessage> msgs;   // conversation of the running generation
    int attempt = 0;
    Platform::TimerRef timer;
};

AiGuiState G;

const char *KEY_ENDPOINT = "AiEndpoint", *KEY_API = "AiApi", *KEY_MODEL = "AiModel",
           *KEY_KEY = "AiApiKey", *KEY_TEMP = "AiTemperature", *KEY_RETRIES = "AiRetries",
           *KEY_PROMPT = "AiPrompt";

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
        else                         job->ok = AiChat(job->opt, job->msgs, &job->reply, &job->err);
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
    job->msgs = G.msgs;
    G.status  = ssprintf("asking %s (attempt %d/%d)...", G.opt.model.c_str(),
                         G.attempt + 1, G.opt.retries + 1);
    StartJob(job);
}

} // namespace

// Runs on the UI thread from the timer.
void AiGuiPoll() {
    if(!G.job) return;
    if(!G.job->done) { G.timer->RunAfter(150); return; }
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
        G.status = "failed: " + job->err;
        Refresh();
        return;
    }
    std::string report, json;
    int r = AiBuildDocument(job->reply, &report, &json);   // replaces the document
    SS.GW.ClearSuper();
    if(r == 0 || (r == 1 && G.attempt >= G.opt.retries)) {
        G.status = report;
        GraphicsWindow::MenuView(Command::ZOOM_TO_FIT);
        SS.unsaved = true;
    } else if(G.attempt < G.opt.retries) {
        G.attempt++;
        AiAddCorrection(&G.msgs, job->reply, report);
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
void ScreenRetries(int, uint32_t)     { Edit(TextWindow::Edit::AI_RETRIES, ssprintf("%d", G.opt.retries)); }
void ScreenPrompt(int, uint32_t)      { Edit(TextWindow::Edit::AI_PROMPT, G.prompt, 3); }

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

void ScreenGenerate(int, uint32_t) {
    if(Busy()) return;
    if(G.prompt.empty()) { G.status = "enter a description first"; return; }
    if(G.opt.model.empty()) { G.status = "select a model first"; return; }
    // The generated model replaces the current document, like File -> New.
    if(!SS.OkayToStartNewFile()) return;
    SS.saveFile.Clear();
    G.msgs    = AiInitialMessages(G.prompt);
    G.attempt = 0;
    StartChat();
}

void ScreenCancel(int, uint32_t) {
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

    Printf(false, "");
    Printf(false, "%Ft describe the part%E");
    Printf(false, "%Ba   %s %Fl%Ll%f[change]%E",
           G.prompt.empty() ? "(empty)" : G.prompt.substr(0, 34).c_str(), &ScreenPrompt);
    if(Busy()) {
        Printf(false, "%Bd   %Fl%Ll%f[cancel]%E", &ScreenCancel);
    } else {
        Printf(false, "%Bd   %Fl%Ll%f[generate (replaces current sketch)]%E", &ScreenGenerate);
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
        case Edit::AI_RETRIES:     G.opt.retries = std::min(10, std::max(0, atoi(s.c_str()))); break;
        case Edit::AI_PROMPT:      G.prompt = s; break;
        default: return false;
    }
    Save();
    return true;
}

} // namespace SolveSpace
