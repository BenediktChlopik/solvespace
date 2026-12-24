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
    std::vector<std::string> replies;   // several answers at once (opt.samples > 1)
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

    // Chat view: the conversation so far (kept while the program runs).
    struct ChatEntry { bool user; bool ok; std::string text; };
    std::vector<ChatEntry> chat;
    bool showSettings = false;
    AiLoopGuard guard;                 // anti-loop help for the corrections and the review
    double runTemperature = -1;        // raised by the guard for this request only (the setting stays)
    double runRepeatPenalty = 0;
    int reviewRound = 0;               // the model looks at its result, up to opt.review times
    bool reviewing = false;            // the running request is such a look
    std::vector<std::string> reviewImages;
    std::string reviewText;
    std::string sent;                  // the description sent to the model (prompt + short chat history)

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
           *KEY_PROMPTFILE = "AiPromptFile", *KEY_CONTEXT = "AiContext", *KEY_SCHEMA = "AiSchema", *KEY_REVIEW = "AiReview", *KEY_VISION = "AiVision", *KEY_SAMPLES = "AiSamples";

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
    G.opt.review = (int)s->ThawInt(KEY_REVIEW, 2);
    G.opt.vision = s->ThawInt(KEY_VISION, 0) != 0 ? "on" : "off";
    G.opt.samples = (int)std::min<uint32_t>(16, std::max<uint32_t>(1, s->ThawInt(KEY_SAMPLES, 1)));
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
    s->FreezeInt(KEY_REVIEW, (uint32_t)G.opt.review);
    s->FreezeInt(KEY_VISION, G.opt.vision == "on" ? 1 : 0);
    s->FreezeInt(KEY_SAMPLES, (uint32_t)G.opt.samples);
}

bool Busy() { return G.job != nullptr; }

void ChatAdd(bool user, const std::string &text, bool ok = true) {
    G.chat.push_back({user, ok, text});
    if(G.chat.size() > 200) G.chat.erase(G.chat.begin(), G.chat.begin() + 50);
}

// The request as the model gets it: the message plus the user's last requests in this chat, so
// that "make it a bit bigger again" has something to refer to.
std::string WithHistory(const std::string &text) {
    std::vector<std::string> prev;
    for(size_t i = 0; i + 1 < G.chat.size() && true; i++)
        if(G.chat[i].user) prev.push_back(G.chat[i].text);
    // the entry just added is the current message
    if(!prev.empty()) prev.pop_back();
    if(prev.empty()) return text;
    // Context compaction: the smaller the window, the less of the chat goes along.
    const int ctx = G.opt.contextTokens;
    size_t keepN = 2, width = 80;
    if(ctx > 0 && ctx < 3000) return text;                  // no room for history
    if(ctx > 0 && ctx < 8000) { keepN = 1; width = 60; }
    std::string h;
    for(size_t i = prev.size() > keepN ? prev.size() - keepN : 0; i < prev.size(); i++) {
        std::string p = prev[i].substr(0, width);
        for(char &c : p) if(c == '\n') c = ' ';
        h += (h.empty() ? "" : "; ") + p;
    }
    return text + " [earlier requests in this chat: " + h + "]";
}

void Refresh() {
    SS.TW.GoToScreen(TextWindow::Screen::AI_ASSISTANT);
    SS.ScheduleShowTW();
}

void StartJob(std::shared_ptr<Job> job) {
    G.job = job;
    std::thread([job]() {
        if(job->kind == Job::MODELS) job->ok = AiListModels(job->opt, &job->models, &job->err);
        else {
            auto note = [job](const std::string &m) {
                std::lock_guard<std::mutex> l(job->noteMutex);
                job->note = m;
            };
            if(job->opt.samples > 1) {
                // A server that serves many connections at once: several answers, the best one is used.
                int got = AiChatMany(job->opt, job->msgs, job->opt.samples, &job->replies, &job->err, &job->cancel, note);
                job->ok = got > 0;
                if(job->ok) for(const std::string &r : job->replies) if(!r.empty()) { job->reply = r; break; }
            } else {
                job->ok = AiChat(job->opt, job->msgs, &job->reply, &job->err, &job->cancel, note);
                if(job->ok) job->replies = {job->reply};
            }
        }
        job->done = true;
    }).detach();
    if(!G.timer) {
        G.timer = Platform::CreateTimer();
        G.timer->onTimeout = []() { AiGuiPoll(); };
    }
    G.timer->RunAfter(150);
}

int Retries() { return G.reviewing ? std::min(G.opt.retries, 1) : G.opt.retries; }

void StartChat() {
    std::shared_ptr<Job> job = std::make_shared<Job>();
    job->kind = Job::CHAT;
    job->opt  = G.opt;
    job->opt.maxOutputTokens = G.plan.outputTokens;
    if(G.runTemperature >= 0) job->opt.temperature = G.runTemperature;
    job->opt.repeatPenalty = G.runRepeatPenalty;
    if(G.reviewing) { job->opt.reviewing = true; job->opt.reviewImages = G.reviewImages; }
    job->msgs = G.msgs;
    if(G.reviewing)
        G.status = ssprintf("looking at the result (round %d/%d), attempt %d/%d... %s", G.reviewRound, G.opt.review,
                            G.attempt + 1, Retries() + 1, G.plan.note.c_str());
    else
    G.status  = ssprintf("asking %s (attempt %d/%d)... %s", G.opt.model.c_str(),
                         G.attempt + 1, Retries() + 1, G.plan.note.c_str());
    StartJob(job);
}

// Shows the model what it built (size, text views, a picture of the view if "vision" is on) and
// asks whether it is satisfied. Returns false if that is not possible (nothing happens then).
bool StartReview() {
    AiOptions o = G.opt;
    o.reviewing = true; o.editorState.clear();
    std::string ierr, cur, why;
    o.reviewText.clear(); o.reviewImages.clear();
    if(!AiInspect(o, &o.reviewText, &o.reviewImages, &ierr)) return false;
    if(!AiExportSketch(&cur, &why)) return false;
    // A result that was seen before (the model went A -> B -> A, or changed nothing) ends the review.
    if(G.guard.SeenState(cur) && G.reviewRound > 0) {
        ChatAdd(false, "review stopped: the model went back to an earlier result or changed nothing");
        return false;
    }
    AiPlan p; std::string perr;
    if(!AiPlanMessages(o, G.sent, cur, nullptr, &p, &perr)) return false;
    G.reviewRound++;
    G.reviewing = true;
    G.reviewImages = o.reviewImages;
    G.reviewText = o.reviewText;
    G.current = cur;
    G.plan = p; G.msgs = p.msgs; G.keepMsgs = p.msgs.size();
    G.attempt = 0;
    StartChat();
    return true;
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
        if(AiLooksLikeContextOverflow(job->err) && !G.havePromptData && G.opt.profile == "auto" &&
           (G.plan.profile == "full" || G.plan.profile == "compact")) {
            AiOptions o = G.opt; o.profile = (G.plan.profile == "full") ? "compact" : "micro";
            if(G.reviewing) { o.reviewing = true; o.reviewText = G.reviewText; }
            AiPlan p; std::string e;
            if(AiPlanMessages(o, G.sent, G.current, nullptr, &p, &e)) {
                G.plan = p; G.msgs = p.msgs; G.keepMsgs = p.msgs.size();
                StartChat();
                Refresh();
                return;
            }
        }
        G.status = "failed: " + job->err;
        if(G.reviewing) G.status = "review stopped, the result stays as it is: " + job->err;
        G.reviewing = false;
        ChatAdd(false, G.status, false);
        Refresh();
        return;
    }
    // The answers (one, or several asked at once): in a review the majority may be satisfied;
    // otherwise they are tried in turn and the first one that builds completely wins.
    std::vector<std::string> answers;
    for(const std::string &x : job->replies) if(!x.empty()) answers.push_back(x);
    if(answers.empty()) answers.push_back(job->reply);
    if(G.reviewing) {
        int sat = 0; std::string note;
        for(const std::string &x : answers) { std::string n2; if(AiIsSatisfied(x, &n2)) { sat++; note = n2; } }
        if(sat * 2 > (int)answers.size() || (sat > 0 && sat == (int)answers.size())) {
            G.reviewing = false;
            G.status = "satisfied" + (note.empty() ? std::string() : ": " + note);
            if(answers.size() > 1) G.status += ssprintf(" (%d of %d answers)", sat, (int)answers.size());
            ChatAdd(false, "looked at the result: " + G.status);
            Refresh();
            return;
        }
    }
    std::string report, json;
    // The current sketch is rewritten in place as one undo step; a hard failure restores the
    // document by itself. A review round always changes the document that was just built.
    const bool inPlace = G.editMode || G.reviewing;
    int r = 2, best = -1, tried = 0, last = -1, lastR = 2;
    std::string bestReport, bestReply;
    for(size_t k = 0; k < answers.size(); k++) {
        if(G.reviewing) { std::string n2; if(AiIsSatisfied(answers[k], &n2)) continue; }
        std::string rep2, js2;
        int rk = AiBuildDocument(answers[k], &rep2, &js2, inPlace);
        SS.GW.ClearSuper();
        tried++; last = (int)k; lastR = rk;
        if(best < 0 || rk < r) { r = rk; best = (int)k; bestReport = rep2; bestReply = answers[k]; json = js2; }
        if(rk == 0) break;
        // Not complete: take it back and look at the next answer.
        if(inPlace && rk == 1 && (k + 1 < answers.size() || G.attempt < Retries())) {
            SS.UndoUndo();
            SS.UndoClearStack(&SS.redo);
            SS.UndoEnableMenus();
            SS.GW.ClearSuper();
        }
    }
    if(best < 0) {            // every answer was "satisfied" or empty: nothing to build
        G.reviewing = false; G.status = "satisfied"; ChatAdd(false, "looked at the result: satisfied"); Refresh(); return;
    }
    report = bestReport;
    if(answers.size() > 1) report = ssprintf("%d answers asked at once, answer %d used: ", (int)answers.size(), best + 1) + report;
    // The best answer was an incomplete one and no more rounds are left: build it again and keep it.
    if(r == 1 && G.attempt >= Retries() && best != last) {
        if(inPlace && lastR == 1) {          // the last (worse) answer is still in the document
            SS.UndoUndo();
            SS.UndoClearStack(&SS.redo);
            SS.UndoEnableMenus();
            SS.GW.ClearSuper();
        }
        std::string rep3, js3;
        AiBuildDocument(bestReply, &rep3, &js3, inPlace);
        SS.GW.ClearSuper();
    }
    job->reply = bestReply;
    if(r == 0 || (r == 1 && G.attempt >= Retries())) {
        G.status = report;
        ChatAdd(false, std::string(G.reviewing ? "changed after looking: " : "") + report, r == 0);
        if(G.editMode) G.undoCountAfter = SS.undo.cnt;
        else if(!G.reviewing) GraphicsWindow::MenuView(Command::ZOOM_TO_FIT);
        SS.unsaved = true;
        // Let the model look at what came out.
        if(G.opt.review > 0 && G.reviewRound < G.opt.review && StartReview()) { Refresh(); return; }
        G.reviewing = false;
    } else if(G.attempt < Retries()) {
        G.attempt++;
        AiOptions o = G.opt; o.maxOutputTokens = G.plan.outputTokens;
        if(G.runTemperature >= 0) o.temperature = G.runTemperature;
        o.repeatPenalty = G.runRepeatPenalty;
        std::string hint = G.guard.OnRejected(job->reply, report, &o);
        G.runTemperature = o.temperature; G.runRepeatPenalty = o.repeatPenalty;
        if(G.guard.GiveUp()) {
            G.status = (G.reviewing ? "review stopped, the result stays as it is: " : "stopped, ") +
                       G.guard.Why() + ": " + report;
            G.reviewing = false;
            ChatAdd(false, G.status, false);
            Refresh();
            return;
        }
        if(!hint.empty()) report += "\n" + hint;
        AiAddCorrection(&G.msgs, G.keepMsgs, job->reply, report, o);
        StartChat();
    } else {
        G.status = G.reviewing ? "review change rejected, the result stays as it is: " + report : "rejected: " + report;
        G.reviewing = false;
        ChatAdd(false, G.status, false);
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

void ScreenReview(int, uint32_t) { Edit(TextWindow::Edit::AI_REVIEW, ssprintf("%d", G.opt.review)); }
void ScreenSamples(int, uint32_t) { Edit(TextWindow::Edit::AI_SAMPLES, ssprintf("%d", G.opt.samples)); }
void ScreenToggleVision(int, uint32_t) {
    G.opt.vision = (G.opt.vision == "on") ? "off" : "on";
    Save();
}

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

bool g_fromEditControl = false;   // a modal dialog must not open from inside an edit handler

void ScreenGenerate(int, uint32_t) {
    if(Busy()) return;
    if(G.prompt.empty()) { G.status = "enter a description first"; return; }
    if(G.opt.model.empty()) { G.status = "select a model first"; return; }
    if(G.sent.empty()) G.sent = G.prompt;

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
        if(g_fromEditControl) {
            if(SS.unsaved) { G.status = "unsaved changes: save first, or switch to \"change the current sketch\" (settings)"; return; }
        } else if(!SS.OkayToStartNewFile()) {
            return;
        }
        SS.saveFile.Clear();
    }
    G.undoCountAfter = -1;
    G.current = current;
    std::string perr;
    if(!AiPlanMessages(G.opt, G.sent, current, G.havePromptData ? &G.promptData : nullptr,
                       &G.plan, &perr)) { G.status = perr; return; }
    G.msgs     = G.plan.msgs;
    G.keepMsgs = G.msgs.size();
    G.attempt  = 0;
    G.reviewRound = 0;
    G.reviewing = false;
    G.guard = AiLoopGuard();
    G.runTemperature = -1; G.runRepeatPenalty = 0;
    StartChat();
}

void ScreenCancel(int, uint32_t) {
    if(G.job) G.job->cancel = true;   // stops waiting between retries
    G.job = nullptr;   // the worker finishes in the background; its result is dropped
    G.status = "cancelled";
    G.reviewing = false;
    ChatAdd(false, "cancelled", false);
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


// Sends a message from the chat input.
void Send(const std::string &textIn) {
    std::string text = textIn;
    while(!text.empty() && (text.back() == ' ' || text.back() == '\n')) text.pop_back();
    size_t b = 0; while(b < text.size() && text[b] == ' ') b++;
    text = text.substr(b);
    if(text.empty() || Busy()) return;
    ChatAdd(true, text);
    G.prompt = text;
    G.sent = WithHistory(text);
    size_t before = G.chat.size();
    g_fromEditControl = true;
    ScreenGenerate(0, 0);
    g_fromEditControl = false;
    if(!Busy() && G.chat.size() == before) ChatAdd(false, G.status, false);   // refused before asking
}

void ScreenChatInput(int, uint32_t) { Edit(TextWindow::Edit::AI_CHAT, "", 3); }
void ScreenSettings(int, uint32_t)  { G.showSettings = true; }
void ScreenChatView(int, uint32_t)  { G.showSettings = false; }
void ScreenClearChat(int, uint32_t) { if(!Busy()) { G.chat.clear(); G.status = "idle"; } }

struct ChatLine { int kind; bool ok; std::string text; };   // kind 0 = label, 1 = text

void Wrap(const std::string &text, size_t W, std::vector<std::string> *out) {
    size_t pos = 0;
    if(text.empty()) out->push_back("");
    while(pos < text.size()) {
        size_t n = std::min(W, text.size() - pos);
        size_t nl = text.find('\n', pos);
        if(nl != std::string::npos && nl - pos < n) n = nl - pos;
        else if(pos + n < text.size()) {
            size_t sp = text.rfind(' ', pos + n);
            if(sp != std::string::npos && sp > pos) n = sp - pos;
        }
        std::string line = text.substr(pos, n);
        for(char &c : line) if(c == '%') c = ' ';
        out->push_back(line);
        pos += n;
        while(pos < text.size() && (text[pos] == ' ' || text[pos] == '\n')) pos++;
    }
}

} // namespace

#ifdef AI_HAVE_CAIRO
void AiGuiRegisterRender();
#endif

void TextWindow::ShowAiAssistant() {
    Load();
#ifdef AI_HAVE_CAIRO
    AiGuiRegisterRender();   // isometric picture for the review loop
#endif
    if(G.opt.model.empty() && G.chat.empty()) G.showSettings = true;   // first start: set up the server
    if(!G.showSettings) { ShowAiChat(); return; }
    Printf(false, "%Fd%Ll%f[< back to the chat]%E", &ScreenChatView);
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
    Printf(false, "%Ft self-review rounds %Fd%d %Fl%Ll%f[change]%E", G.opt.review, &ScreenReview);
    Printf(false, "%Ft parallel answers %Fd%d %Fl%Ll%f[change]%E", G.opt.samples, &ScreenSamples);
    Printf(false, "%Ft send picture to model %Fd%s %Fl%Ll%f[switch]%E", G.opt.vision == "on" ? "on" : "off",
           &ScreenToggleVision);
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

void TextWindow::ShowAiChat() {
    Printf(true, "%Ft AI chat  %Fl%Ll%f[settings]%E %Fl%Ll%f[clear]%E", &ScreenSettings, &ScreenClearChat);

    // all lines of the conversation, then only the last ones that fit the window
    std::vector<ChatLine> lines;
    for(const AiGuiState::ChatEntry &e : G.chat) {
        lines.push_back({0, e.ok, e.user ? "you" : "AI"});
        std::vector<std::string> w;
        Wrap(e.text, 40, &w);
        bool user = e.user;
        for(const std::string &l : w) lines.push_back({user ? 1 : 2, e.ok, l});
    }
    if(Busy()) {
        lines.push_back({0, true, "AI"});
        std::vector<std::string> w;
        Wrap(G.status, 40, &w);
        for(size_t i = 0; i < w.size() && i < 3; i++) lines.push_back({3, true, w[i]});
    }
    size_t avail = (size_t)std::max(6, halfRows / 2 - 9);
    size_t from = lines.size() > avail ? lines.size() - avail : 0;
    if(lines.empty()) {
        Printf(false, "%Fg  Describe a part or a change below.");
        Printf(false, "%Fg  e.g. \"a plate 80x50x5 mm with 4 holes\"");
        Printf(false, "%Fg  The sketch in the editor is sent along,");
        Printf(false, "%Fg  so \"make it 10 mm wider\" works.");
    }
    if(from > 0) Printf(false, "%Fg  ... %d earlier line(s)", (int)from);
    for(size_t i = from; i < lines.size(); i++) {
        const ChatLine &l = lines[i];
        if(l.kind == 0) {
            if(l.text == "you") Printf(false, "%Ft %s%E", l.text.c_str());
            else                Printf(false, "%Fi %s%E", l.text.c_str());
        }
        else if(l.kind == 1) Printf(false, "%Ba  %s", l.text.c_str());
        else if(l.kind == 3) Printf(false, "%Fg  %s", l.text.c_str());
        else if(l.ok) Printf(false, "%Fd  %s", l.text.c_str());
        else          Printf(false, "%Fx  %s", l.text.c_str());
    }

    Printf(false, "");
    if(Busy()) Printf(false, "%Bd %Fx%Ll%f[cancel]%E %Fg  working...%E", &ScreenCancel);
    else       Printf(false, "%Ba %Fl%Ll%f[type a message, Enter sends]%E", &ScreenChatInput);
    if(!Busy() && G.undoCountAfter >= 0 && SS.undo.cnt == G.undoCountAfter)
        Printf(false, "%Bd %Fl%Ll%f[undo AI change]%E", &ScreenUndoAi);
    if(G.editMode) {
        SS.GW.GroupSelection();
        int n = SS.GW.gs.n + SS.GW.gs.constraints;
        if(n > 0) Printf(false, "%Fg  selection: %d item(s), sent to the model", n);
    } else {
        Printf(false, "%Fg  mode: new document (see settings)");
    }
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
        case Edit::AI_REVIEW:      G.opt.review = std::min(8, std::max(0, atoi(s.c_str()))); break;
        case Edit::AI_SAMPLES:     G.opt.samples = std::min(16, std::max(1, atoi(s.c_str()))); break;
        case Edit::AI_PROMPT:      G.prompt = s; break;
        case Edit::AI_PROMPT_FILE: G.promptFile = s; break;
        case Edit::AI_CHAT:        Send(s); return true;
        default: return false;
    }
    Save();
    return true;
}

} // namespace SolveSpace
