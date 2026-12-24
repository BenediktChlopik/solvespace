//-----------------------------------------------------------------------------
// SPDX-License-Identifier: Unlicense
// This file is released into the public domain, see UNLICENSE-ai.txt.
//
// Experimental local-LLM front end: text prompt -> JSON sketch description ->
// SolveSpace sketch (+ optional extrusion) -> .slvs file.
//
// See ai.h. Only a 2d sketch (lines, circles, arcs, rectangles + constraints)
// and one extrude group are supported; that is enough for plates with holes,
// brackets, spacers, profiles, etc.
//-----------------------------------------------------------------------------
#include "solvespace.h"
#include "ai.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <functional>
#include <map>
#include <tuple>
#include <sstream>
#include <thread>

#ifndef _WIN32
#   include <fcntl.h>
#   include <sys/file.h>
#   include <netdb.h>
#   include <sys/socket.h>
#   include <sys/time.h>
#   include <sys/types.h>
#   include <unistd.h>
#endif

namespace SolveSpace {

//-----------------------------------------------------------------------------
// Minimal JSON reader/writer helpers
//-----------------------------------------------------------------------------
namespace {

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::string> keys;
    std::vector<Json> vals;

    const Json *Get(const std::string &k) const {
        if(t != OBJ) return nullptr;
        for(size_t i = 0; i < keys.size(); i++) if(keys[i] == k) return &vals[i];
        return nullptr;
    }
    bool IsNum() const { return t == NUM && std::isfinite(n); }
};

class JsonParser {
public:
    JsonParser(const std::string &text) : p(text.c_str()), end(text.c_str() + text.size()) {}

    bool Parse(Json *out, std::string *err) {
        if(!Value(out, 0)) { *err = error; return false; }
        Ws();
        if(p != end) { *err = "trailing characters after JSON value"; return false; }
        return true;
    }

private:
    const char *p, *end;
    std::string error;

    bool Fail(const char *m) { if(error.empty()) error = m; return false; }
    void Ws() { while(p < end && (*p==' '||*p=='\t'||*p=='\n'||*p=='\r')) p++; }

    bool Value(Json *j, int depth) {
        if(depth > 32) return Fail("JSON nested too deeply");
        Ws();
        if(p >= end) return Fail("unexpected end of JSON");
        if(*p == '{') {
            p++; j->t = Json::OBJ; Ws();
            if(p < end && *p == '}') { p++; return true; }
            for(;;) {
                Ws();
                Json k; if(p >= end || *p != '"' || !Str(&k.s)) return Fail("expected object key");
                Ws(); if(p >= end || *p != ':') return Fail("expected ':'"); p++;
                Json v; if(!Value(&v, depth + 1)) return false;
                j->keys.push_back(k.s); j->vals.push_back(std::move(v));
                Ws();
                if(p < end && *p == ',') { p++; continue; }
                if(p < end && *p == '}') { p++; return true; }
                return Fail("expected ',' or '}'");
            }
        }
        if(*p == '[') {
            p++; j->t = Json::ARR; Ws();
            if(p < end && *p == ']') { p++; return true; }
            for(;;) {
                Json v; if(!Value(&v, depth + 1)) return false;
                j->a.push_back(std::move(v));
                Ws();
                if(p < end && *p == ',') { p++; continue; }
                if(p < end && *p == ']') { p++; return true; }
                return Fail("expected ',' or ']'");
            }
        }
        if(*p == '"') { j->t = Json::STR; return Str(&j->s); }
        if(end - p >= 4 && !strncmp(p, "true", 4))  { p += 4; j->t = Json::BOOL; j->b = true;  return true; }
        if(end - p >= 5 && !strncmp(p, "false", 5)) { p += 5; j->t = Json::BOOL; j->b = false; return true; }
        if(end - p >= 4 && !strncmp(p, "null", 4))  { p += 4; j->t = Json::NUL; return true; }
        char *e = nullptr;
        double v = strtod(p, &e);
        if(e == p) return Fail("invalid JSON value");
        p = e; j->t = Json::NUM; j->n = v;
        return true;
    }

    bool Str(std::string *out) {
        p++; // opening quote
        while(p < end && *p != '"') {
            if(*p == '\\') {
                p++; if(p >= end) break;
                switch(*p) {
                    case 'n': out->push_back('\n'); break;
                    case 't': out->push_back('\t'); break;
                    case 'r': out->push_back('\r'); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'u': {
                        if(end - p < 5) return Fail("bad \\u escape");
                        unsigned cp = (unsigned)strtoul(std::string(p + 1, 4).c_str(), nullptr, 16);
                        p += 4;
                        if(cp < 0x80) out->push_back((char)cp);
                        else if(cp < 0x800) {
                            out->push_back((char)(0xC0 | (cp >> 6)));
                            out->push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out->push_back((char)(0xE0 | (cp >> 12)));
                            out->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out->push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out->push_back(*p); break;
                }
                p++;
            } else {
                out->push_back(*p++);
            }
        }
        if(p >= end) return Fail("unterminated string");
        p++; // closing quote
        return true;
    }
};

std::string JsonEscape(const std::string &s) {
    std::string r = "\"";
    for(unsigned char c : s) {
        switch(c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n";  break;
            case '\r': r += "\\r";  break;
            case '\t': r += "\\t";  break;
            default:
                if(c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); r += b; }
                else r.push_back((char)c);
        }
    }
    return r + "\"";
}

// LLMs like to wrap JSON in ```json fences or add prose; take the outermost {...}.
std::string ExtractJson(const std::string &text) {
    size_t a = text.find('{'), b = text.rfind('}');
    if(a == std::string::npos || b == std::string::npos || b < a) return text;
    return text.substr(a, b - a + 1);
}

//-----------------------------------------------------------------------------
// Tiny HTTP/1.1 client (plain http only: the LLM server is local)
//-----------------------------------------------------------------------------
// Seconds from the Retry-After header of the last response on this thread (0 = none).
thread_local int g_retryAfterSec = 0;

#ifndef _WIN32
bool HttpRequest(const char *method, const std::string &apiKey,
                 const std::string &endpoint, std::string path, const std::string &body,
                 int timeoutSec, std::string *respBody, std::string *err) {
    std::string url = endpoint;
    if(url.compare(0, 7, "http://") == 0) url = url.substr(7);
    else if(url.compare(0, 8, "https://") == 0) {
        *err = "https endpoints are not supported (use a local http server)";
        return false;
    }
    std::string prefix;
    size_t slash = url.find('/');
    if(slash != std::string::npos) { prefix = url.substr(slash); url = url.substr(0, slash); }
    while(!prefix.empty() && prefix.back() == '/') prefix.pop_back();
    // Accept an OpenAI-style base URL such as http://host:8080/v1 as well.
    if(prefix.size() >= 3 && prefix.compare(prefix.size() - 3, 3, "/v1") == 0 &&
       path.compare(0, 4, "/v1/") == 0) {
        prefix.resize(prefix.size() - 3);
    }
    std::string host = url, port = "80";
    size_t colon = url.rfind(':');
    if(colon != std::string::npos) { host = url.substr(0, colon); port = url.substr(colon + 1); }

    struct addrinfo hints = {}, *res = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    if(getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        *err = "cannot resolve " + host;
        return false;
    }
    int fd = -1;
    for(struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if(fd < 0) continue;
        if(connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    freeaddrinfo(res);
    if(fd < 0) { *err = "cannot connect to " + endpoint + " (is the LLM server running?)"; return false; }

    struct timeval tv = {};
    tv.tv_sec = timeoutSec;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

    std::ostringstream rq;
    rq << method << " " << prefix << path << " HTTP/1.1\r\n"
       << "Host: " << host << ":" << port << "\r\n"
       << "Accept: application/json\r\n";
    if(!apiKey.empty()) rq << "Authorization: Bearer " << apiKey << "\r\n";
    if(body.empty() && !strcmp(method, "GET")) {
        rq << "Connection: close\r\n\r\n";
    } else {
        rq << "Content-Type: application/json\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n" << body;
    }
    std::string out = rq.str();
    for(size_t sent = 0; sent < out.size();) {
        ssize_t n = send(fd, out.data() + sent, out.size() - sent, 0);
        if(n <= 0) { close(fd); *err = "send failed"; return false; }
        sent += (size_t)n;
    }

    std::string raw;
    char buf[8192];
    for(;;) {
        ssize_t n = recv(fd, buf, sizeof buf, 0);
        if(n < 0) { close(fd); *err = "timeout/receive error while waiting for the LLM"; return false; }
        if(n == 0) break;
        raw.append(buf, (size_t)n);
    }
    close(fd);

    size_t hdrEnd = raw.find("\r\n\r\n");
    if(hdrEnd == std::string::npos) { *err = "malformed HTTP response"; return false; }
    std::string head = raw.substr(0, hdrEnd), data = raw.substr(hdrEnd + 4);
    int status = 0;
    sscanf(head.c_str(), "HTTP/%*s %d", &status);

    std::string lhead = head;
    for(char &c : lhead) c = (char)tolower((unsigned char)c);
    g_retryAfterSec = 0;
    size_t ra = lhead.find("retry-after:");
    if(ra != std::string::npos) {
        g_retryAfterSec = std::max(0, std::min(600, atoi(lhead.c_str() + ra + 12)));
    }
    if(lhead.find("transfer-encoding: chunked") != std::string::npos) {
        std::string dec;
        size_t pos = 0;
        while(pos < data.size()) {
            size_t eol = data.find("\r\n", pos);
            if(eol == std::string::npos) break;
            size_t len = strtoul(data.substr(pos, eol - pos).c_str(), nullptr, 16);
            if(len == 0) break;
            pos = eol + 2;
            if(pos + len > data.size()) len = data.size() - pos;
            dec.append(data, pos, len);
            pos += len + 2;
        }
        data = dec;
    }
    if(status != 200) {
        *err = "LLM server returned HTTP " + std::to_string(status) + ": " + data.substr(0, 300);
        return false;
    }
    *respBody = data;
    return true;
}
#else
bool HttpRequest(const char *, const std::string &, const std::string &, std::string,
                 const std::string &, int, std::string *, std::string *err) {
    *err = "the LLM HTTP client is not implemented on Windows in this patch; "
           "use --from-json instead";
    return false;
}
#endif

struct ChatMsg { std::string role, content; };

// At most opt.maxParallel requests in flight for one endpoint, across all processes on this
// machine (many agents sharing one small local model): a slot is a lock on one of N files.
class Slot {
public:
    Slot(const AiOptions &opt, const std::atomic<bool> *cancel) {
#ifndef _WIN32
        if(opt.maxParallel <= 0) return;
        const char *tmp = getenv("TMPDIR");
        std::string base = std::string(tmp && *tmp ? tmp : "/tmp") + "/solvespace-ai-" +
                           std::to_string(std::hash<std::string>()(opt.endpoint) % 1000000) + ".slot";
        for(;;) {
            for(int i = 0; i < opt.maxParallel; i++) {
                int f = open((base + std::to_string(i)).c_str(), O_CREAT | O_RDWR, 0600);
                if(f < 0) continue;
                if(flock(f, LOCK_EX | LOCK_NB) == 0) { fd = f; return; }
                close(f);
            }
            if(cancel && *cancel) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
#else
        (void)opt; (void)cancel;
#endif
    }
    ~Slot() {
#ifndef _WIN32
        if(fd >= 0) { flock(fd, LOCK_UN); close(fd); }
#endif
    }
    Slot(const Slot &) = delete;
    Slot &operator=(const Slot &) = delete;
private:
    int fd = -1;
};

// JSON schema for answers (--schema on). Deliberately loose: it fixes the shape (keys, types and
// the operation names) so that a small model cannot produce broken structure, and leaves the
// geometry rules to the builder.
static std::string BodySchema() {
    const char *num = "{\"anyOf\":[{\"type\":\"number\"},{\"type\":\"string\"}]}";
    const char *pt = "{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"number\"},{\"type\":\"string\"}]},\"minItems\":2,\"maxItems\":2}";
    std::string s = "{\"type\":\"object\",\"properties\":{";
    s += "\"plane\":{\"type\":\"string\",\"enum\":[\"XY\",\"XZ\",\"YZ\"]},";
    s += std::string("\"offset\":") + num + ",";
    s += "\"repeat\":{\"type\":\"object\",\"properties\":{\"count\":{\"type\":\"integer\"},\"x\":" + std::string(num) +
         ",\"y\":" + num + ",\"offset\":" + num + "}},";
    s += "\"entities\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"},"
         "\"type\":{\"type\":\"string\",\"enum\":[\"line\",\"circle\",\"arc\",\"rectangle\"]},\"p1\":" + std::string(pt) +
         ",\"p2\":" + pt + ",\"p3\":" + pt + ",\"p4\":" + pt + ",\"center\":" + pt + ",\"r\":" + num +
         "},\"required\":[\"id\",\"type\"]}},";
    s += "\"constraints\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"type\":{\"type\":\"string\"},"
         "\"a\":{\"type\":\"string\"},\"b\":{\"type\":\"string\"},\"c\":{\"type\":\"string\"},\"value\":" + std::string(num) +
         "},\"required\":[\"type\"]}},";
    s += "\"extrude\":{\"type\":\"object\",\"properties\":{\"depth\":" + std::string(num) +
         ",\"symmetric\":{\"type\":\"boolean\"},\"mode\":{\"type\":\"string\",\"enum\":[\"add\",\"cut\"]}}}";
    s += "}}";
    return s;
}

static std::string PartSchema() {
    std::string body = BodySchema();
    // a part: one body's keys, or bodies, or a patch
    std::string s = body.substr(0, body.size() - 2);   // without the closing "}}"
    s += ",\"params\":{\"type\":\"object\"},\"allow_disconnected\":{\"type\":\"boolean\"},";
    s += "\"bodies\":{\"type\":\"array\",\"items\":" + body + "},";
    s += "\"patch\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"op\":{\"type\":\"string\","
         "\"enum\":[\"add_body\",\"replace_body\",\"remove_body\",\"set\"]},\"index\":{\"type\":\"integer\"},"
         "\"path\":{\"type\":\"string\"},\"value\":{},\"body\":" + body + "},\"required\":[\"op\"]}}";
    s += "}}";
    return s;
}

static const char *STEPS_SCHEMA =
    "{\"type\":\"object\",\"properties\":{\"steps\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},"
    "\"minItems\":1,\"maxItems\":12}},\"required\":[\"steps\"]}";

bool LlmChatOnce(const AiOptions &opt, const std::vector<ChatMsg> &msgs, std::string *content,
                 std::string *err, const std::atomic<bool> *cancel = nullptr) {
    std::ostringstream b;
    b << "{\"model\":" << JsonEscape(opt.model) << ",\"stream\":false,\"messages\":[";
    bool ollama = (opt.api != "openai");
    size_t lastUser = msgs.size();
    for(size_t i = 0; i < msgs.size(); i++) if(msgs[i].role == "user") lastUser = i;
    const bool pics = !opt.reviewImages.empty() && opt.vision == "on" && lastUser < msgs.size();
    for(size_t i = 0; i < msgs.size(); i++) {
        if(i) b << ",";
        if(pics && i == lastUser) {
            if(ollama) {
                b << "{\"role\":\"user\",\"content\":" << JsonEscape(msgs[i].content) << ",\"images\":[";
                for(size_t k = 0; k < opt.reviewImages.size(); k++) b << (k ? "," : "") << JsonEscape(opt.reviewImages[k]);
                b << "]}";
            } else {
                b << "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":" << JsonEscape(msgs[i].content) << "}";
                for(const std::string &im : opt.reviewImages)
                    b << ",{\"type\":\"image_url\",\"image_url\":{\"url\":" << JsonEscape("data:image/png;base64," + im) << "}}";
                b << "]}";
            }
            continue;
        }
        b << "{\"role\":" << JsonEscape(msgs[i].role) << ",\"content\":"
          << JsonEscape(msgs[i].content) << "}";
    }
    b << "]";
    if(ollama) {
        // Without num_ctx Ollama silently cuts the prompt to its own default window.
        if(opt.schema == "on") b << ",\"format\":" << (opt.schemaJson.empty() ? PartSchema() : opt.schemaJson);
        else b << ",\"format\":\"json\"";
        b << ",\"options\":{\"temperature\":" << opt.temperature;
        if(opt.repeatPenalty > 0) b << ",\"repeat_penalty\":" << opt.repeatPenalty;
        if(opt.contextTokens > 0) b << ",\"num_ctx\":" << opt.contextTokens;
        if(opt.maxOutputTokens > 0) b << ",\"num_predict\":" << opt.maxOutputTokens;
        b << "}";
    } else {
        b << ",\"temperature\":" << opt.temperature;
        if(opt.repeatPenalty > 0) b << ",\"frequency_penalty\":" << std::min(2.0, (opt.repeatPenalty - 1.0) * 2.5);
        if(opt.schema == "on")
            b << ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"cad_part\",\"schema\":"
              << (opt.schemaJson.empty() ? PartSchema() : opt.schemaJson) << "}}";
        else b << ",\"response_format\":{\"type\":\"json_object\"}";
        if(opt.maxOutputTokens > 0) b << ",\"max_tokens\":" << opt.maxOutputTokens;
    }
    b << "}";

    std::string resp;
    {
        Slot slot(opt, cancel);
        if(!HttpRequest("POST", opt.apiKey, opt.endpoint,
                        ollama ? "/api/chat" : "/v1/chat/completions", b.str(),
                        opt.timeoutSec, &resp, err)) return false;
    }

    Json j; std::string perr;
    if(!JsonParser(resp).Parse(&j, &perr)) { *err = "bad LLM response: " + perr; return false; }
    const Json *m = nullptr;
    const Json *fin = nullptr;
    if(ollama) { m = j.Get("message"); fin = j.Get("done_reason"); }
    else if(const Json *ch = j.Get("choices")) {
        if(ch->t == Json::ARR && !ch->a.empty()) { m = ch->a[0].Get("message"); fin = ch->a[0].Get("finish_reason"); }
    }
    if(fin && fin->t == Json::STR && fin->s == "length") {
        *err = "the answer was cut off after the output allowance"
               + (opt.maxOutputTokens > 0 ? " (" + std::to_string(opt.maxOutputTokens) + " tokens)" : std::string())
               + ": raise --context (GUI: context setting) or ask for a simpler part";
        return false;
    }
    const Json *c = m ? m->Get("content") : nullptr;
    if(!c || c->t != Json::STR) { *err = "LLM response has no message content"; return false; }
    *content = c->s;
    return true;
}

// An HTTP error code from the provider (overloaded, still loading a model, restarting, ...) is
// retried with growing pauses (1 s, 2 s, 4 s ... at most 30 s), without a limit unless
// opt.httpRetries says otherwise. Other errors (no connection, timeout, bad answer) are final.
bool LooksLikeContextOverflow(const std::string &err) {
    std::string l = err;
    for(char &c : l) c = (char)tolower((unsigned char)c);
    for(const char *k : {"context length", "context window", "context size", "maximum context",
                         "too many tokens", "token limit", "too long", "n_ctx", "num_ctx",
                         "exceeds the", "prompt is too"}) {
        if(l.find(k) != std::string::npos) return true;
    }
    return false;
}

bool LlmChat(const AiOptions &opt, const std::vector<ChatMsg> &msgs, std::string *content,
             std::string *err, const std::atomic<bool> *cancel = nullptr,
             const std::function<void(const std::string &)> &onRetry = nullptr) {
    static thread_local std::mt19937 rng{std::random_device{}()};
    int delayMs = std::max(1, opt.retryDelayMs);
    for(int attempt = 0;; attempt++) {
        if(cancel && *cancel) { *err = "cancelled"; return false; }
        if(LlmChatOnce(opt, msgs, content, err, cancel)) return true;
        bool httpError = err->rfind("LLM server returned HTTP", 0) == 0;
        // A request that is too big for the model will not get smaller by waiting.
        if(!httpError || LooksLikeContextOverflow(*err) ||
           (opt.httpRetries >= 0 && attempt >= opt.httpRetries)) return false;
        // Many clients hitting the same overloaded server must not retry in lockstep:
        // +-25 % jitter, and the server's own Retry-After if it gives one.
        int wait = (int)(delayMs * std::uniform_real_distribution<double>(0.75, 1.25)(rng));
        if(g_retryAfterSec > 0) wait = std::max(wait, g_retryAfterSec * 1000);
        std::string why = err->substr(0, 80);
        if(onRetry) onRetry("retry " + std::to_string(attempt + 1) + " in " +
                            std::to_string((wait + 999) / 1000) + " s after: " + why);
        for(int waited = 0; waited < wait; waited += 50) {
            if(cancel && *cancel) { *err = "cancelled"; return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        delayMs = std::min(delayMs * 2, std::max(30000, opt.retryDelayMs));
    }
}

// Several requests at once, for servers that answer many connections in parallel. `jobs` holds one
// message list per request; at most opt.parallel run at the same time. Answers that fail stay empty.
// The first sample uses the normal temperature, the others a higher one so they differ.
static int LlmChatMany(const AiOptions &opt, const std::vector<std::vector<ChatMsg>> &jobs, bool varyTemperature,
                       std::vector<std::string> *replies, std::string *firstErr, const std::atomic<bool> *cancel,
                       const std::function<void(const std::string &)> &note) {
    const int n = (int)jobs.size();
    replies->assign(n, std::string());
    std::vector<std::string> errs(n);
    std::atomic<int> next(0);
    auto worker = [&]() {
        for(;;) {
            int i = next++;
            if(i >= n) return;
            AiOptions o = opt;
            if(varyTemperature && i > 0) o.temperature = std::min(1.0, std::max(opt.temperature, 0.6) + 0.05 * (i - 1));
            std::string r, e;
            if(LlmChat(o, jobs[i], &r, &e, cancel, note)) (*replies)[i] = r;
            else errs[i] = e;
        }
    };
    int threads = std::max(1, std::min(n, opt.parallel));
    std::vector<std::thread> pool;
    for(int t = 1; t < threads; t++) pool.emplace_back(worker);
    worker();
    for(std::thread &t : pool) t.join();
    int got = 0;
    for(int i = 0; i < n; i++) {
        if(!(*replies)[i].empty()) got++;
        else if(firstErr->empty()) *firstErr = errs[i];
    }
    return got;
}

// Built-in system prompt. Every JSON example in it is checked in test/ai (see ai-sketch --from-json).
const char *SYSTEM_PROMPT = R"PROMPT(You are the CAD assistant inside SolveSpace, a parametric CAD program. You turn a request into a 2D sketch on one of the coordinate planes (XY, XZ or YZ) and, optionally, an extrusion of it; parts made of several solids are a list of such bodies. SolveSpace's constraint solver computes the real geometry from your constraints; you never calculate the final shape yourself.

OUTPUT
Reply with one JSON object and nothing else: no explanation, no ``` fences, no comments. Units are millimetres and degrees. A point is [x, y]. ORIGIN is the point [0,0].

REQUEST
Each request has two lines:
description: what the user wants
current_sketch: "none", or the JSON of the existing sketch
With "none", create a new sketch. Otherwise change the existing sketch as asked (see CHANGING A SKETCH).

SCHEMA (text after // is explanation only and must never appear in your answer)
{
  "entities": [
    {"id":"R1","type":"rectangle","p1":[x,y],"p2":[x,y]},          // p1 lower-left corner, p2 upper-right corner
    {"id":"L1","type":"line","p1":[x,y],"p2":[x,y]},
    {"id":"C1","type":"circle","center":[x,y],"r":number},
    {"id":"A1","type":"arc","center":[x,y],"p1":[x,y],"p2":[x,y]},  // runs counter-clockwise from p1 to p2
    any entity may also have "construction": true                    // helper geometry, ignored by the extrusion
  ],
  "constraints": [
    {"type":"coincident","a":POINT,"b":POINT},                      // or a = point, b = line/circle/arc: point lies on it
    {"type":"horizontal","a":"L1"}, {"type":"vertical","a":"L1"},   // or with a and b = two points
    {"type":"parallel","a":"L1","b":"L2"}, {"type":"perpendicular","a":"L1","b":"L2"},
    {"type":"equal","a":"L1","b":"L2"},                             // equal length (lines) or equal radius (circles, arcs)
    {"type":"distance","a":POINT,"b":POINT,"value":n},              // straight distance, n > 0; "a":"L1" alone = length of the line
    {"type":"distance_x","a":POINT,"b":POINT,"value":n},            // b.x - a.x = n, signed
    {"type":"distance_y","a":POINT,"b":POINT,"value":n},            // b.y - a.y = n, signed
    {"type":"diameter","a":"C1","value":n}, {"type":"radius","a":"C1","value":n},
    {"type":"angle","a":"L1","b":"L2","value":degrees},
    {"type":"midpoint","a":POINT,"b":"L1"},
    {"type":"fix","a":POINT}                                        // freeze a point where it currently is
  ],
  "extrude": {"depth": n, "symmetric": false},                      // optional; leave out for a pure 2D sketch
  "plane": "XY" | "XZ" | "YZ", "offset": n                          // optional, see 3D PARTS
}
or, for a part of several solids: {"bodies": [ {the object above, with "extrude"}, ... ]}

REFERENCES
An entity is named by its id ("L1"). Points: "L1.p1" "L1.p2" (line ends), "C1.c" (circle or arc centre), "A1.p1" "A1.p2" (arc ends), "ORIGIN". Rectangle corners: "R1.p1" lower-left, "R1.p2" lower-right, "R1.p3" upper-right, "R1.p4" upper-left; rectangle sides (lines): "R1.bottom" "R1.right" "R1.top" "R1.left". Ids are unique and contain no ".".

HOW TO BUILD A GOOD SKETCH
1. Give every entity starting coordinates close to the intended size. The solver starts from them, and the constraints decide the final values, so the numbers in the constraints must be right.
2. Closed contours: consecutive lines and arcs must meet, so join their end points with "coincident". A rectangle is already closed.
3. Anchor the sketch: make one point coincident with ORIGIN (or "fix" it). Otherwise it can slide around.
4. Constrain every degree of freedom exactly once. A rectangle needs 4 (anchor x and y, width, height). A circle needs 3 (centre x, centre y, diameter). A line needs 4 and an arc 5. Add nothing twice and nothing contradictory.
5. Position circles with distance_x and distance_y from a known point such as a rectangle corner, then size them with "diameter" or "radius". Measure from the nearest corner and mind the sign: from the right or top side the value is negative.
6. A circle completely inside the outer contour becomes a hole. Contours must not cross, touch or overlap.
7. To end an arc cleanly on a straight edge, constrain its end points with "vertical" or "horizontal" relative to its centre; the lines then connect the arcs.
8. Extrusion: "depth" is the thickness. "symmetric": true extrudes half to each side of the sketch plane. Add "extrude" only if the request has a solid, thickness, height or depth; otherwise answer with the 2D sketch.
9. Use a rectangle for rectangular outlines and lines and arcs for everything else. Pick sensible values for dimensions the request leaves open and keep to every number it gives.

3D PARTS: PLANES AND BODIES
- A sketch lies on a plane: "plane":"XY" (default: sketch x = X, y = Y, the extrusion goes towards +Z), "XZ" (x = X, y = Z, goes towards +Y) or "YZ" (x = Y, y = Z, goes towards +X). "offset" (mm, default 0) moves the plane along its extrusion axis, so an XY body with offset 40 and depth 5 fills Z = 40..45. ORIGIN is the point of the plane at that offset.
- One extruded sketch is one body: put plane, offset, entities, constraints and extrude at the top level, as before.
- A part made of several solids (a table, a bracket, a frame) is {"bodies":[ BODY, BODY, ... ]}, at most 48, each BODY exactly like the single sketch above (plane, offset, entities, constraints, extrude). Every body needs its "extrude". Each body has its own ids and its own ORIGIN. The bodies are united into one solid. Let touching bodies overlap by a little so that they join. A body that touches nothing is reported as a separate piece; add "allow_disconnected":true at the top level only if loose pieces are wanted.
- Work out the world position of every body first (which axis it extends along, from where to where), then choose plane, offset, sketch coordinates and depth.
- Cut: "extrude":{"depth":d,"mode":"cut"} removes the body from everything before it (never the first body). Let a cut start about 1 mm outside the part and reach past the far side; a cut that starts or ends exactly in a face of the part is refused.
- Parameters: {"params":{"W":60,"T":"W/10"}, ...} and then any number may be a string expression with + - * / ( ) and names (for example "depth":"T*2", "value":"W-10"). One name, one place to change.
- Repeats: a BODY with "repeat":{"count":4,"x":50,"y":0,"offset":0} becomes 4 copies, each shifted by x/y (sketch directions) and offset (along the extrusion axis) per copy. Its constraints may pin points to ORIGIN with coincident, distance_x or distance_y; do not use "fix". Use it for legs, holes, ribs, stacked layers.


SMALL ANSWERS FOR BIG PARTS
- When current_sketch is {"outline":true,"bodies":[...],"detail":[...]}, the part is too large to send in full. Each outline entry has the body number "i", its plane, offset, extrude, a count of entities, and "box" = its world bounding box [[x0,y0,z0],[x1,y1,z1]]. "detail" holds the full JSON of the selected bodies.
- Answer with a patch, not the whole part: {"patch":[OP,...]}. OPs: {"op":"add_body","body":BODY} (optional "index" = position), {"op":"replace_body","index":i,"body":BODY}, {"op":"remove_body","index":i}, {"op":"set","index":i,"path":"extrude.depth","value":12} (path like "extrude.depth", "offset", "constraints[3].value", "entities[0].p2"). Body numbers are the outline's "i" and refer to the part before the patch; operations run in order, so remove higher numbers first. The patch may also be used with a full current_sketch of several bodies. A patch only works on an existing part.

LOOKING AT YOUR RESULT (optional "review:" lines)
- A "review:" block means you are checking your own earlier result. It tells the size of the solid and shows three views as text: '#' = material, '.' = empty; top view = x right, y up; front view = x right, z up; side view = y right, z up (the scale is given). Compare it with the request: sizes, missing or extra parts, holes, floating pieces.
- If it is right, answer exactly {"satisfied":true}. If something is wrong, answer the corrected part (complete JSON or a patch) as always. Fix real differences from the request only; do not redesign what is fine.

THE EDITOR (optional "editor_state" line after current_sketch)
- It tells what the user sees: "selected" = ids from current_sketch that are selected right now ("L2", "C1", "L1.p1"; a face or edge of the solid is given as the sketch item it comes from, counted in "selected_on_solid"; "selected_other" / "selected_constraints" = counts of items that have no id); "view" = what the screen shows (name top/front/right/..., screen_right / screen_up = the world axes that point right and up on the screen); "drawing_on" = plane, offset and body the user is sketching on; "free_dof" = degrees of freedom still open there.
- Requests like "this hole", "the selected line", "make it taller", "move it to the left" refer to it: act on the selected ids, and take left/right/up/down from the view. With nothing selected, "this" means the whole part. Never output editor_state; it is not part of the answer.

CHANGING A SKETCH
- Answer with the COMPLETE changed JSON, never only the difference.
- Keep all ids, entities and constraints that the change does not touch.
- Change the matching constraint values (for example the "distance" value), not just the coordinates. Update the coordinates as well when you can.
- Add new entities with new unique ids, and constrain them completely.
- Keep the existing "extrude" unless the request changes it; leaving it out also keeps it.
- A current_sketch with "bodies" is a part of several solids: answer with all bodies (changed or not), in the same order unless the request adds or removes a body.

EXAMPLE 1
description: plate 80x50 mm, 5 mm thick, 4 holes of 4 mm diameter, 6 mm from the edges
current_sketch: none
answer:
{"entities":[
 {"id":"R1","type":"rectangle","p1":[0,0],"p2":[80,50]},
 {"id":"H1","type":"circle","center":[6,6],"r":2},
 {"id":"H2","type":"circle","center":[74,6],"r":2},
 {"id":"H3","type":"circle","center":[74,44],"r":2},
 {"id":"H4","type":"circle","center":[6,44],"r":2}],
"constraints":[
 {"type":"coincident","a":"R1.p1","b":"ORIGIN"},
 {"type":"distance","a":"R1.p1","b":"R1.p2","value":80},
 {"type":"distance","a":"R1.p2","b":"R1.p3","value":50},
 {"type":"distance_x","a":"R1.p1","b":"H1.c","value":6},
 {"type":"distance_y","a":"R1.p1","b":"H1.c","value":6},
 {"type":"diameter","a":"H1","value":4},
 {"type":"distance_x","a":"R1.p2","b":"H2.c","value":-6},
 {"type":"distance_y","a":"R1.p2","b":"H2.c","value":6},
 {"type":"diameter","a":"H2","value":4},
 {"type":"distance_x","a":"R1.p3","b":"H3.c","value":-6},
 {"type":"distance_y","a":"R1.p3","b":"H3.c","value":-6},
 {"type":"diameter","a":"H3","value":4},
 {"type":"distance_x","a":"R1.p4","b":"H4.c","value":6},
 {"type":"distance_y","a":"R1.p4","b":"H4.c","value":-6},
 {"type":"diameter","a":"H4","value":4}],
"extrude":{"depth":5}}

EXAMPLE 2
description: slot 40 mm long and 10 mm wide with round ends, 3 mm thick
current_sketch: none
answer:
{"entities":[
 {"id":"L1","type":"line","p1":[5,0],"p2":[35,0]},
 {"id":"L2","type":"line","p1":[35,10],"p2":[5,10]},
 {"id":"A1","type":"arc","center":[35,5],"p1":[35,0],"p2":[35,10]},
 {"id":"A2","type":"arc","center":[5,5],"p1":[5,10],"p2":[5,0]}],
"constraints":[
 {"type":"coincident","a":"A1.p1","b":"L1.p2"},
 {"type":"coincident","a":"A1.p2","b":"L2.p1"},
 {"type":"coincident","a":"A2.p1","b":"L2.p2"},
 {"type":"coincident","a":"A2.p2","b":"L1.p1"},
 {"type":"horizontal","a":"L1"},
 {"type":"horizontal","a":"L2"},
 {"type":"coincident","a":"A2.c","b":"ORIGIN"},
 {"type":"horizontal","a":"A2.c","b":"A1.c"},
 {"type":"distance","a":"A2.c","b":"A1.c","value":30},
 {"type":"diameter","a":"A1","value":10},
 {"type":"equal","a":"A1","b":"A2"},
 {"type":"vertical","a":"A1.c","b":"A1.p1"},
 {"type":"vertical","a":"A1.c","b":"A1.p2"}],
"extrude":{"depth":3}}

EXAMPLE 3
description: make it 60 mm long and 5 mm thick
current_sketch: {"entities":[{"id":"L1","type":"line","p1":[0,0],"p2":[40,0]},{"id":"L2","type":"line","p1":[40,0],"p2":[40,20]},{"id":"L3","type":"line","p1":[40,20],"p2":[0,20]},{"id":"L4","type":"line","p1":[0,20],"p2":[0,0]}],"constraints":[{"type":"coincident","a":"L1.p2","b":"L2.p1"},{"type":"horizontal","a":"L1"},{"type":"coincident","a":"L2.p2","b":"L3.p1"},{"type":"vertical","a":"L2"},{"type":"coincident","a":"L3.p2","b":"L4.p1"},{"type":"horizontal","a":"L3"},{"type":"coincident","a":"L4.p2","b":"L1.p1"},{"type":"vertical","a":"L4"},{"type":"coincident","a":"L1.p1","b":"ORIGIN"},{"type":"distance","a":"L1.p1","b":"L2.p1","value":40},{"type":"distance","a":"L2.p1","b":"L3.p1","value":20}],"extrude":{"depth":10}}
answer:
{"entities":[
 {"id":"L1","type":"line","p1":[0,0],"p2":[40,0]},
 {"id":"L2","type":"line","p1":[40,0],"p2":[40,20]},
 {"id":"L3","type":"line","p1":[40,20],"p2":[0,20]},
 {"id":"L4","type":"line","p1":[0,20],"p2":[0,0]}],
"constraints":[
 {"type":"coincident","a":"L1.p2","b":"L2.p1"},
 {"type":"horizontal","a":"L1"},
 {"type":"coincident","a":"L2.p2","b":"L3.p1"},
 {"type":"vertical","a":"L2"},
 {"type":"coincident","a":"L3.p2","b":"L4.p1"},
 {"type":"horizontal","a":"L3"},
 {"type":"coincident","a":"L4.p2","b":"L1.p1"},
 {"type":"vertical","a":"L4"},
 {"type":"coincident","a":"L1.p1","b":"ORIGIN"},
 {"type":"distance","a":"L1.p1","b":"L2.p1","value":60},
 {"type":"distance","a":"L2.p1","b":"L3.p1","value":20}],
"extrude":{"depth":5}}


EXAMPLE 4
description: L bracket: a 40x30 base plate, 4 mm thick, lying on the floor, and an upright plate 40 wide, 30 high and 4 thick that stands on the back edge of the base
current_sketch: none
answer:
{"bodies":[{"plane":"XY","entities":[{"id":"B","type":"rectangle","p1":[0,0],"p2":[40,30]}],"constraints":[{"type":"coincident","a":"B.p1","b":"ORIGIN"},{"type":"distance","a":"B.p1","b":"B.p2","value":40},{"type":"distance","a":"B.p2","b":"B.p3","value":30}],"extrude":{"depth":4}},{"plane":"XZ","offset":26,"entities":[{"id":"U","type":"rectangle","p1":[0,0],"p2":[40,30]}],"constraints":[{"type":"coincident","a":"U.p1","b":"ORIGIN"},{"type":"distance","a":"U.p1","b":"U.p2","value":40},{"type":"distance","a":"U.p2","b":"U.p3","value":30}],"extrude":{"depth":4}}]})PROMPT";

// Short version for small context windows (about a third of the size).
// Smallest built-in prompt (about 450 tokens) for context windows of 1k-2k tokens: the format,
// the constraint names and one worked example, nothing else.
const char *SYSTEM_PROMPT_MICRO = R"PROMPT(CAD assistant. Answer with ONE JSON object only, no prose, no fences. mm, degrees. Points [x,y], ORIGIN=[0,0].
{"entities":[ENT,..],"constraints":[{"type":T,"a":REF,"b":REF,"value":n}],"extrude":{"depth":n}}
ENT: {"id":"R1","type":"rectangle","p1":[x,y],"p2":[x,y]} | circle "center","r" | line "p1","p2" | arc "center","p1","p2" (counter-clockwise).
T: coincident horizontal vertical parallel perpendicular equal distance distance_x distance_y diameter radius angle midpoint fix; only distance*, diameter, radius, angle have "value".
REF: "L1" "L1.p1" "C1.c" "ORIGIN"; rectangle "R1.p1" lower-left "R1.p2" lower-right "R1.p3" upper-right "R1.p4" upper-left.
"plane":"XY"|"XZ"|"YZ", "offset":mm. Several solids: {"bodies":[BODY,..]}, BODY = plane, offset, entities, constraints, extrude; overlap them 1 mm. "extrude":{"depth":d,"mode":"cut"} cuts.
Input "description: ..", "current_sketch: none" or JSON: answer the COMPLETE changed JSON; for {"outline":true,..} answer {"patch":[{"op":"set","index":0,"path":"extrude.depth","value":12}]} (ops add_body replace_body remove_body set). "review:" = your result: fine -> {"satisfied":true}, else corrected JSON.
Example: plate 80x50x5, hole dia 4 at 10,10:
{"entities":[{"id":"R1","type":"rectangle","p1":[0,0],"p2":[80,50]},{"id":"H1","type":"circle","center":[10,10],"r":2}],"constraints":[{"type":"coincident","a":"R1.p1","b":"ORIGIN"},{"type":"distance","a":"R1.p1","b":"R1.p2","value":80},{"type":"distance","a":"R1.p2","b":"R1.p3","value":50},{"type":"distance_x","a":"R1.p1","b":"H1.c","value":10},{"type":"distance_y","a":"R1.p1","b":"H1.c","value":10},{"type":"diameter","a":"H1","value":4}],"extrude":{"depth":5}})PROMPT";

const char *SYSTEM_PROMPT_COMPACT = R"PROMPT(You are the CAD assistant in SolveSpace. Turn the request into a 2D sketch on a coordinate plane plus an optional extrusion; a part of several solids is a list of such bodies. Reply with one JSON object only: no prose, no ``` fences, no comments. Units: mm and degrees. Points are [x,y]. ORIGIN is [0,0].

Request: "description: ..." and "current_sketch: none" (new sketch) or the JSON of the existing sketch. To change a sketch, answer with the COMPLETE changed JSON: keep all ids and everything the change does not touch, change the constraint values (not only coordinates). A missing "extrude" keeps the existing one.

Schema (text after // is not part of the answer):
{"entities":[
 {"id":"R1","type":"rectangle","p1":[x,y],"p2":[x,y]},  // lower-left, upper-right
 {"id":"L1","type":"line","p1":[x,y],"p2":[x,y]},
 {"id":"C1","type":"circle","center":[x,y],"r":n},
 {"id":"A1","type":"arc","center":[x,y],"p1":[x,y],"p2":[x,y]},  // counter-clockwise p1 to p2
 ...  any entity may have "construction":true ],
 "constraints":[{"type":T,"a":REF,"b":REF,"value":n}, ...],
 "extrude":{"depth":n,"symmetric":false}}  // optional
Constraint types: coincident(a,b: two points, or point on line/circle) horizontal(a) vertical(a) (or a,b two points) parallel(a,b) perpendicular(a,b) equal(a,b: length or radius) distance(a,b points; or a = line: its length; value>0) distance_x / distance_y (a,b: b-a, signed) diameter(a) radius(a) angle(a,b lines) midpoint(a point,b line) fix(a point). Only distance, distance_x, distance_y, diameter, radius and angle have "value".
REF: id "L1"; points "L1.p1" "L1.p2" "C1.c" "A1.p1" "A1.p2" "ORIGIN"; rectangle corners "R1.p1" lower-left, "R1.p2" lower-right, "R1.p3" upper-right, "R1.p4" upper-left; sides "R1.bottom" "R1.right" "R1.top" "R1.left".

Rules:
- Coordinates are only starting values; the constraints decide. Constrain every size and position exactly once.
- Anchor a point to ORIGIN. A rectangle needs 4 constraints (x, y, width, height), a circle 3 (x, y, diameter), a line 4, an arc 5.
- Close contours with coincident. A circle inside the outer contour is a hole.
- Position circles with distance_x and distance_y from a corner (negative from the right or top side), then give the diameter.
- Add "extrude" only when a thickness or height is asked; symmetric:true goes half to each side.
- Planes: "plane":"XY" (default; sketch x=X, y=Y, extrudes towards +Z), "XZ" (x=X, y=Z, towards +Y), "YZ" (x=Y, y=Z, towards +X); "offset" moves the plane along that axis (mm). ORIGIN is the plane's origin.
- Several solids (table, bracket, frame): {"bodies":[BODY,...]} up to 48, each BODY = plane, offset, entities, constraints, extrude (required), own ids and ORIGIN; they are united (loose pieces are reported; "allow_disconnected":true allows them). Work out each body's world position first; let touching bodies overlap slightly.
- Cut: "extrude":{"depth":d,"mode":"cut"} removes the body from the bodies before it (not allowed first); start it ~1 mm outside the part and reach past the far side, never exactly in a face.
- "params":{"W":60} lets numbers be expressions: "depth":"W/10". "repeat":{"count":4,"x":50,"y":0,"offset":0} on a BODY makes shifted copies (no "fix" constraints).
- Current_sketch {"outline":true,...} = big part, only a summary (i, plane, offset, extrude, box) plus "detail" bodies: answer {"patch":[{"op":"add_body","body":B},{"op":"replace_body","index":i,"body":B},{"op":"remove_body","index":i},{"op":"set","index":i,"path":"extrude.depth","value":12}]}; indices = outline "i", ops run in order.
- A "review:" block = your own result as size + text views ('#' material). Right: answer exactly {"satisfied":true}. Wrong: answer the corrected part (full JSON or patch).
- Optional "editor_state" line: "selected" = ids selected in the editor ("this"/"the selected" means them), "view" = screen_right / screen_up world axes (for left/right/up/down), "drawing_on" = plane/offset/body being sketched. Never output it.

EXAMPLE 1
description: plate 80x50 mm, 5 mm thick, 4 holes of 4 mm diameter, 6 mm from the edges
current_sketch: none
answer:
{"entities":[{"id":"R1","type":"rectangle","p1":[0,0],"p2":[80,50]},{"id":"H1","type":"circle","center":[6,6],"r":2},{"id":"H2","type":"circle","center":[74,6],"r":2},{"id":"H3","type":"circle","center":[74,44],"r":2},{"id":"H4","type":"circle","center":[6,44],"r":2}],"constraints":[{"type":"coincident","a":"R1.p1","b":"ORIGIN"},{"type":"distance","a":"R1.p1","b":"R1.p2","value":80},{"type":"distance","a":"R1.p2","b":"R1.p3","value":50},{"type":"distance_x","a":"R1.p1","b":"H1.c","value":6},{"type":"distance_y","a":"R1.p1","b":"H1.c","value":6},{"type":"diameter","a":"H1","value":4},{"type":"distance_x","a":"R1.p2","b":"H2.c","value":-6},{"type":"distance_y","a":"R1.p2","b":"H2.c","value":6},{"type":"diameter","a":"H2","value":4},{"type":"distance_x","a":"R1.p3","b":"H3.c","value":-6},{"type":"distance_y","a":"R1.p3","b":"H3.c","value":-6},{"type":"diameter","a":"H3","value":4},{"type":"distance_x","a":"R1.p4","b":"H4.c","value":6},{"type":"distance_y","a":"R1.p4","b":"H4.c","value":-6},{"type":"diameter","a":"H4","value":4}],"extrude":{"depth":5}})PROMPT";

//-----------------------------------------------------------------------------
// JSON -> SolveSpace model
//-----------------------------------------------------------------------------
enum class Status { OK, SOFT, HARD };

struct Obj {
    char kind;                 // 'L' line, 'C' circle, 'A' arc, 'R' rectangle
    hRequest req;              // for L/C/A
    hRequest side[4];          // for R: bottom, right, top, left
};

struct Ref {
    bool ok = false;
    bool point = false;
    char kind = 0;             // for non-points: 'L','C','A'
    hEntity h;
    Ref() { h.v = 0; }
};

const int MAX_ENTITIES = 200, MAX_CONSTRAINTS = 400;
const double MAX_COORD = 1e5;

class Builder {
public:
    std::string report;
    // Facts about the result, for AiReport.
    int dof = -1;
    bool solid = false;
    double bbox[3] = {0, 0, 0};
    double volume = 0;
    // inPlace: rewrite the active sketch (and its extrusion) of the open document instead
    // of starting a new one. One undo step is recorded (when running in the GUI); on a hard
    // failure the document is restored.
    Status Build(const Json &root, bool inPlace = false);

private:
    Status BuildImpl(const Json &root, bool inPlace);
    std::map<std::string, Obj> objs;
    std::map<uint32_t, int> constraintIndex;   // hConstraint.v -> index in JSON
    std::vector<std::string> problems;
    hEntity axisLine[2];
    bool haveAxis[2] = {false, false};
    hEntity origin;                      // origin point of the plane that is being drawn on

    Status BuildBody(const Json &body, int bi, bool multi, bool useTarget, hGroup targetSketch,
                     bool targetHasExtrude, hGroup targetExtrude, std::string *msg);
    hGroup NewPlaneGroup(int axis, double offset);
    // Sketch coordinates [x,y] -> world point on the plane that is drawn on.
    Vector ToWorld(Vector local) {
        Entity *wp = SK.GetEntity(SS.GW.ActiveWorkplane());
        EntityBase *nm = wp->Normal();
        return wp->WorkplaneGetOffset().Plus(nm->NormalU().ScaledBy(local.x))
                                       .Plus(nm->NormalV().ScaledBy(local.y));
    }
    static bool ParsePlane(const Json &body, int *axis, double *offset, std::string *why);

    hEntity Axis(int i);
    void Problem(const std::string &s) { problems.push_back(s); }

    bool Num(const Json *j, double *out, double lo, double hi) {
        if(!j || !j->IsNum() || j->n < lo || j->n > hi) return false;
        *out = j->n; return true;
    }
    bool Pt(const Json *j, Vector *out) {
        if(!j || j->t != Json::ARR || j->a.size() != 2) return false;
        double x, y;
        if(!Num(&j->a[0], &x, -MAX_COORD, MAX_COORD) || !Num(&j->a[1], &y, -MAX_COORD, MAX_COORD))
            return false;
        *out = Vector::From(x, y, 0);
        return true;
    }

    Ref Resolve(const std::string &ref);
    void AddEntity(const Json &e, int idx);
    void AddConstraint(const Json &c, int idx);
    void Add(int idx, Constraint::Type t, double v, hEntity ptA, hEntity ptB,
             hEntity eA, hEntity eB, bool other = false);
};

Ref Builder::Resolve(const std::string &ref) {
    Ref r;
    if(ref == "ORIGIN") {
        r.ok = r.point = true;
        r.h = origin;
        return r;
    }
    std::string id = ref, sub;
    size_t dot = ref.find('.');
    if(dot != std::string::npos) { id = ref.substr(0, dot); sub = ref.substr(dot + 1); }
    auto it = objs.find(id);
    if(it == objs.end()) return r;
    const Obj &o = it->second;

    if(o.kind == 'R') {
        static const char *sides[4] = {"bottom", "right", "top", "left"};
        for(int i = 0; i < 4; i++) {
            if(sub == sides[i]) { r.ok = true; r.kind = 'L'; r.h = o.side[i].entity(0); return r; }
        }
        if(sub.size() == 2 && sub[0] == 'p' && sub[1] >= '1' && sub[1] <= '4') {
            r.ok = r.point = true;
            r.h = o.side[sub[1] - '1'].entity(1);  // start point of side N
        }
        return r;
    }
    if(sub.empty()) { r.ok = true; r.kind = o.kind; r.h = o.req.entity(0); return r; }
    if(o.kind == 'L' && (sub == "p1" || sub == "p2")) {
        r.ok = r.point = true; r.h = o.req.entity(sub == "p1" ? 1 : 2);
    } else if((o.kind == 'C' || o.kind == 'A') && sub == "c") {
        r.ok = r.point = true; r.h = o.req.entity(1);
    } else if(o.kind == 'A' && (sub == "p1" || sub == "p2")) {
        r.ok = r.point = true; r.h = o.req.entity(sub == "p1" ? 2 : 3);
    }
    return r;
}

void Builder::AddEntity(const Json &e, int idx) {
    std::string where = "entities[" + std::to_string(idx) + "]";
    const Json *jid = e.Get("id"), *jt = e.Get("type");
    if(!jid || jid->t != Json::STR || jid->s.empty() || jid->s.find('.') != std::string::npos ||
       jid->s == "ORIGIN") {
        Problem(where + ": needs a string \"id\" without '.'"); return;
    }
    if(objs.count(jid->s)) { Problem(where + ": duplicate id " + jid->s); return; }
    if(!jt || jt->t != Json::STR) { Problem(where + ": missing \"type\""); return; }
    bool construction = false;
    if(const Json *c = e.Get("construction")) construction = (c->t == Json::BOOL && c->b);

    auto mk = [&](Request::Type t) -> hRequest {
        hRequest hr = SS.GW.AddRequest(t, /*rememberForUndo=*/false);
        if(construction) SK.GetRequest(hr)->construction = true;
        return hr;
    };
    Obj o = {};
    Vector a, b, c;
    const std::string &t = jt->s;
    if(t == "line") {
        if(!Pt(e.Get("p1"), &a) || !Pt(e.Get("p2"), &b) || a.Equals(b)) {
            Problem(where + ": line needs distinct p1 and p2 as [x,y]"); return;
        }
        o.kind = 'L'; o.req = mk(Request::Type::LINE_SEGMENT);
        SK.GetEntity(o.req.entity(1))->PointForceTo(ToWorld(a));
        SK.GetEntity(o.req.entity(2))->PointForceTo(ToWorld(b));
    } else if(t == "circle") {
        double r;
        if(!Pt(e.Get("center"), &a) || !Num(e.Get("r"), &r, 1e-6, MAX_COORD)) {
            Problem(where + ": circle needs center [x,y] and r > 0"); return;
        }
        o.kind = 'C'; o.req = mk(Request::Type::CIRCLE);
        SK.GetEntity(o.req.entity(1))->PointForceTo(ToWorld(a));
        SK.GetEntity(o.req.entity(64))->DistanceForceTo(r);
    } else if(t == "arc") {
        if(!Pt(e.Get("center"), &c) || !Pt(e.Get("p1"), &a) || !Pt(e.Get("p2"), &b) ||
           a.Equals(c) || b.Equals(c)) {
            Problem(where + ": arc needs center, p1, p2 as [x,y] (p1,p2 different from center)"); return;
        }
        o.kind = 'A'; o.req = mk(Request::Type::ARC_OF_CIRCLE);
        SK.GetEntity(o.req.entity(1))->PointForceTo(ToWorld(c));
        SK.GetEntity(o.req.entity(2))->PointForceTo(ToWorld(a));
        SK.GetEntity(o.req.entity(3))->PointForceTo(ToWorld(b));
    } else if(t == "rectangle") {
        if(!Pt(e.Get("p1"), &a) || !Pt(e.Get("p2"), &b) || a.x == b.x || a.y == b.y) {
            Problem(where + ": rectangle needs p1 and p2 with different x and y"); return;
        }
        double x0 = std::min(a.x, b.x), x1 = std::max(a.x, b.x);
        double y0 = std::min(a.y, b.y), y1 = std::max(a.y, b.y);
        Vector P[5] = {Vector::From(x0, y0, 0), Vector::From(x1, y0, 0),
                       Vector::From(x1, y1, 0), Vector::From(x0, y1, 0), Vector::From(x0, y0, 0)};
        o.kind = 'R';
        for(int i = 0; i < 4; i++) {
            o.side[i] = mk(Request::Type::LINE_SEGMENT);
            SK.GetEntity(o.side[i].entity(1))->PointForceTo(ToWorld(P[i]));
            SK.GetEntity(o.side[i].entity(2))->PointForceTo(ToWorld(P[i + 1]));
        }
        for(int i = 0; i < 4; i++) {
            Constraint::ConstrainCoincident(o.side[i].entity(2), o.side[(i + 1) % 4].entity(1));
            Constraint::Constrain((i % 2 == 0) ? Constraint::Type::HORIZONTAL
                                               : Constraint::Type::VERTICAL,
                                  Entity::NO_ENTITY, Entity::NO_ENTITY, o.side[i].entity(0));
        }
    } else {
        Problem(where + ": unknown entity type \"" + t + "\""); return;
    }
    objs[jid->s] = o;
}

void Builder::Add(int idx, Constraint::Type t, double v, hEntity ptA, hEntity ptB,
                  hEntity eA, hEntity eB, bool other) {
    Constraint c = {};
    c.group     = SS.GW.activeGroup;
    c.workplane = SS.GW.ActiveWorkplane();
    c.type      = t;
    c.valA      = v;
    c.ptA = ptA; c.ptB = ptB; c.entityA = eA; c.entityB = eB;
    c.other = other;
    hConstraint hc = Constraint::AddConstraint(&c, /*rememberForUndo=*/false);
    if(idx >= 0) constraintIndex[hc.v] = idx;
}

// Hidden construction line from the origin along +x (i=0) or +y (i=1), fully
// constrained, used as the direction for signed x/y distances.
hEntity Builder::Axis(int i) {
    if(haveAxis[i]) return axisLine[i];
    hRequest hr = SS.GW.AddRequest(Request::Type::LINE_SEGMENT, /*rememberForUndo=*/false);
    SK.GetRequest(hr)->construction = true;
    SK.GetEntity(hr.entity(1))->PointForceTo(ToWorld(Vector::From(0, 0, 0)));
    SK.GetEntity(hr.entity(2))->PointForceTo(ToWorld(Vector::From(i == 0 ? 1 : 0, i == 0 ? 0 : 1, 0)));
    Constraint::ConstrainCoincident(hr.entity(1), origin);
    Constraint::Constrain(i == 0 ? Constraint::Type::HORIZONTAL : Constraint::Type::VERTICAL,
                          Entity::NO_ENTITY, Entity::NO_ENTITY, hr.entity(0));
    Add(-1, Constraint::Type::PT_PT_DISTANCE, 1, hr.entity(1), hr.entity(2),
        Entity::NO_ENTITY, Entity::NO_ENTITY);
    haveAxis[i] = true;
    axisLine[i] = hr.entity(0);
    return axisLine[i];
}

void Builder::AddConstraint(const Json &c, int idx) {
    std::string where = "constraints[" + std::to_string(idx) + "]";
    const Json *jt = c.Get("type"), *ja = c.Get("a"), *jb = c.Get("b");
    if(!jt || jt->t != Json::STR) { Problem(where + ": missing \"type\""); return; }
    const std::string &t = jt->s;
    static const char *known[] = {"coincident", "horizontal", "vertical", "parallel",
        "perpendicular", "equal", "distance", "distance_x", "distance_y", "diameter",
        "radius", "angle", "midpoint", "fix"};
    bool isKnown = false;
    for(const char *k : known) if(t == k) isKnown = true;
    if(!isKnown) { Problem(where + ": unknown constraint type \"" + t + "\""); return; }
    Ref a, b;
    if(ja && ja->t == Json::STR) {
        a = Resolve(ja->s);
        if(!a.ok) { Problem(where + " (" + t + "): unknown reference \"" + ja->s + "\""); return; }
    } else { Problem(where + " (" + t + "): missing \"a\""); return; }
    bool needsB = !(t == "fix" || t == "diameter" || t == "radius" || t == "horizontal" ||
                    t == "vertical");
    if(jb && jb->t == Json::STR) {
        b = Resolve(jb->s);
        if(!b.ok) { Problem(where + " (" + t + "): unknown reference \"" + jb->s + "\""); return; }
    } else if(needsB && !(t == "distance" && !a.point)) {
        Problem(where + " (" + t + "): missing \"b\""); return;
    }
    double v = 0;
    bool signedV = (t == "distance_x" || t == "distance_y");
    bool needsV = (t == "distance" || t == "diameter" || t == "radius" || t == "angle" || signedV);
    if(needsV) {
        double lo = (t == "angle") ? -360 : signedV ? -MAX_COORD : 1e-9;
        double hi = (t == "angle") ? 360 : MAX_COORD;
        if(!Num(c.Get("value"), &v, lo, hi)) {
            Problem(where + " (" + t + "): needs a numeric \"value\"" +
                    (t == "angle" || signedV ? "" : " > 0")); return;
        }
    }
    const hEntity N = Entity::NO_ENTITY;
    using CT = Constraint::Type;
    auto bad = [&](const char *need) { Problem(where + " (" + t + "): " + need); };

    if(t == "coincident") {
        if(a.point && b.point)       Add(idx, CT::POINTS_COINCIDENT, 0, a.h, b.h, N, N);
        else if(a.point && b.kind == 'L') Add(idx, CT::PT_ON_LINE, 0, a.h, N, b.h, N);
        else if(a.point && (b.kind == 'C' || b.kind == 'A')) Add(idx, CT::PT_ON_CIRCLE, 0, a.h, N, b.h, N);
        else bad("needs two points, or a point and a line/circle/arc (point first)");
    } else if(t == "horizontal" || t == "vertical") {
        CT ct = (t == "horizontal") ? CT::HORIZONTAL : CT::VERTICAL;
        if(!a.point && a.kind == 'L')    Add(idx, ct, 0, N, N, a.h, N);
        else if(a.point && b.point)      Add(idx, ct, 0, a.h, b.h, N, N);
        else bad("needs a line, or two points");
    } else if(t == "parallel" || t == "perpendicular") {
        if(!a.point && a.kind == 'L' && !b.point && b.kind == 'L')
            Add(idx, t == "parallel" ? CT::PARALLEL : CT::PERPENDICULAR, 0, N, N, a.h, b.h);
        else bad("needs two lines");
    } else if(t == "equal") {
        if(!a.point && !b.point && a.kind == 'L' && b.kind == 'L')
            Add(idx, CT::EQUAL_LENGTH_LINES, 0, N, N, a.h, b.h);
        else if(!a.point && !b.point && a.kind != 'L' && b.kind != 'L')
            Add(idx, CT::EQUAL_RADIUS, 0, N, N, a.h, b.h);
        else bad("needs two lines, or two circles/arcs");
    } else if(t == "distance") {
        if(a.point && b.point && a.h != b.h) Add(idx, CT::PT_PT_DISTANCE, v, a.h, b.h, N, N);
        else if(!a.point && a.kind == 'L' && !jb) Add(idx, CT::PT_PT_DISTANCE, v,
                                               SK.GetEntity(a.h)->point[0],
                                               SK.GetEntity(a.h)->point[1], N, N);
        else if(a.point && !b.point && b.kind == 'L') {
            // SolveSpace's point-line distance is signed (which side of the line). The model
            // gives a plain distance, so take the side the point starts on.
            Entity *ln = SK.GetEntity(b.h);
            Vector la = SK.GetEntity(ln->point[0])->PointGetNum(),
                   lb = SK.GetEntity(ln->point[1])->PointGetNum(),
                   p  = SK.GetEntity(a.h)->PointGetNum();
            // same expression as PointLineDistance() in constrainteq.cpp (without the division)
            double signedDist = (la.y - lb.y) * (la.x - p.x) - (la.x - lb.x) * (la.y - p.y);
            Add(idx, CT::PT_LINE_DISTANCE, signedDist < 0 ? -v : v, a.h, N, b.h, N);
        }
        else bad("needs two different points, or a line (its length), or a point and a line");
    } else if(signedV) {
        if(a.point && b.point && a.h != b.h)
            // SolveSpace treats a line as the vector p0 - p1, hence b/a are swapped to get b - a.
            Add(idx, CT::PROJ_PT_DISTANCE, v, b.h, a.h, Axis(t == "distance_x" ? 0 : 1), N);
        else bad("needs two different points (a, then b)");
    } else if(t == "diameter" || t == "radius") {
        if(!a.point && (a.kind == 'C' || a.kind == 'A'))
            Add(idx, CT::DIAMETER, t == "radius" ? 2 * v : v, N, N, a.h, N);
        else bad("needs a circle or arc");
    } else if(t == "angle") {
        if(!a.point && a.kind == 'L' && !b.point && b.kind == 'L')
            Add(idx, CT::ANGLE, v, N, N, a.h, b.h);
        else bad("needs two lines");
    } else if(t == "midpoint") {
        if(a.point && !b.point && b.kind == 'L') Add(idx, CT::AT_MIDPOINT, 0, a.h, N, b.h, N);
        else bad("needs a point (a) and a line (b)");
    } else if(t == "fix") {
        if(a.point) Add(idx, CT::WHERE_DRAGGED, 0, a.h, N, N, N);
        else bad("needs a point");
    } else {
        Problem(where + ": unknown constraint type \"" + t + "\"");
    }
}

// Which sketch group (and extrusion) an in-place edit applies to. Refuses documents
// with anything else in them, because those parts could depend on what gets rewritten.
struct EditTarget {
    hGroup sketch, extrude;
    bool haveExtrude = false;
};

bool FindEditTarget(EditTarget *t, std::string *why) {
    hGroup active = SS.GW.activeGroup;
    Group *ag = SK.group.FindByIdNoOops(active);
    if(!ag) { *why = "no active group"; return false; }
    hGroup sk = active;
    if(ag->type == Group::Type::EXTRUDE) sk = ag->opA;
    Group *g = SK.group.FindByIdNoOops(sk);
    if(!g || g->type != Group::Type::DRAWING_WORKPLANE ||
       g->subtype != Group::Subtype::WORKPLANE_BY_POINT_ORTHO ||
       g->predef.origin != Request::HREQUEST_REFERENCE_XY.entity(1) ||
       std::fabs(g->predef.q.w - 1) > 1e-9 || std::fabs(g->predef.q.vx) > 1e-9 ||
       std::fabs(g->predef.q.vy) > 1e-9 || std::fabs(g->predef.q.vz) > 1e-9) {
        *why = "the active group is not a sketch in the XY plane";
        return false;
    }
    t->sketch = sk;
    for(Group &o : SK.group) {
        if(o.h == Group::HGROUP_REFERENCES || o.h == sk) continue;
        if(o.type == Group::Type::EXTRUDE && o.opA == sk && !t->haveExtrude &&
           o.meshCombine == Group::CombineAs::UNION) {
            t->extrude = o.h; t->haveExtrude = true;
            continue;
        }
        *why = "the document contains other groups (\"" + o.name +
               "\"); only a single sketch with at most one extrusion can be edited";
        return false;
    }
    return true;
}

// One body of a part made by this assistant: a sketch group on a coordinate plane (XY, XZ or YZ,
// the origin either the world origin or a datum point on the plane's axis) and its extrusion.
struct BodyInfo {
    hGroup sketch, extrude;
    bool haveExtrude = false;
    bool cut = false;
    int axis = 0;                // 0 XY, 1 XZ, 2 YZ
    double offset = 0;
};

static bool QuatIs(const Quaternion &q, double w, double x, double y, double z) {
    return std::fabs(q.w - w) < 1e-9 && std::fabs(q.vx - x) < 1e-9 &&
           std::fabs(q.vy - y) < 1e-9 && std::fabs(q.vz - z) < 1e-9;
}

// Recognizes documents that the builder itself produces (so they can be exported and rebuilt).
// Anything else is refused with a reason.
bool FindBodies(std::vector<BodyInfo> *out, std::string *why) {
    out->clear();
    for(Request &r : SK.request) {
        if(r.group == Group::HGROUP_REFERENCES && r.type != Request::Type::WORKPLANE &&
           r.type != Request::Type::DATUM_POINT) {
            *why = "the reference group contains extra items";
            return false;
        }
    }
    for(hGroup hg : SK.groupOrder) {
        Group *g = SK.GetGroup(hg);
        if(g->h == Group::HGROUP_REFERENCES) continue;
        if(g->type == Group::Type::DRAWING_WORKPLANE) {
            BodyInfo b;
            b.sketch = g->h;
            if(g->subtype != Group::Subtype::WORKPLANE_BY_POINT_ORTHO) {
                *why = "a sketch group is not on a coordinate plane";
                return false;
            }
            const Quaternion &q = g->predef.q;
            if(QuatIs(q, 1, 0, 0, 0)) b.axis = 0;
            else if(QuatIs(q, Quaternion::From(Vector::From(1, 0, 0), Vector::From(0, 0, 1)).w,
                           Quaternion::From(Vector::From(1, 0, 0), Vector::From(0, 0, 1)).vx,
                           Quaternion::From(Vector::From(1, 0, 0), Vector::From(0, 0, 1)).vy,
                           Quaternion::From(Vector::From(1, 0, 0), Vector::From(0, 0, 1)).vz)) b.axis = 1;
            else if(QuatIs(q, 0.5, 0.5, 0.5, 0.5)) b.axis = 2;
            else { *why = "a sketch group is not on the XY, XZ or YZ plane"; return false; }
            if(g->predef.origin == Request::HREQUEST_REFERENCE_XY.entity(1)) {
                b.offset = 0;
            } else {
                Request *rq = g->predef.origin.isFromRequest()
                                  ? SK.request.FindByIdNoOops(g->predef.origin.request()) : nullptr;
                if(!rq || rq->group != Group::HGROUP_REFERENCES || rq->type != Request::Type::DATUM_POINT) {
                    *why = "a sketch plane is not at an offset on its axis";
                    return false;
                }
                Vector p = SK.GetEntity(g->predef.origin)->PointGetNum();
                double c[3] = {p.z, p.y, p.x};        // component along the plane's normal axis
                double other = std::fabs(p.x) + std::fabs(p.y) + std::fabs(p.z) - std::fabs(c[b.axis]);
                if(other > 1e-6) { *why = "a sketch plane is not at an offset on its axis"; return false; }
                b.offset = c[b.axis];
            }
            out->push_back(b);
        } else if(g->type == Group::Type::EXTRUDE) {
            if(out->empty() || out->back().haveExtrude || g->opA != out->back().sketch ||
               (g->meshCombine != Group::CombineAs::UNION && g->meshCombine != Group::CombineAs::DIFFERENCE)) {
                *why = "the extrusion \"" + g->name + "\" is not a plain union or cut with the sketch before it";
                return false;
            }
            BodyInfo &b = out->back();
            Vector axisv = b.axis == 0 ? Vector::From(0, 0, 1) : b.axis == 1 ? Vector::From(0, 1, 0)
                                                                              : Vector::From(1, 0, 0);
            Vector v = g->ExtrusionGetVector();
            if(v.Dot(axisv) <= 0 || v.Minus(axisv.ScaledBy(v.Dot(axisv))).Magnitude() > 1e-6) {
                *why = "an extrusion does not go along the +axis of its plane";
                return false;
            }
            b.extrude = g->h; b.haveExtrude = true;
            b.cut = g->meshCombine == Group::CombineAs::DIFFERENCE;
        } else {
            *why = "the document contains a group (\"" + g->name + "\") that this assistant did not make";
            return false;
        }
    }
    return true;
}

//-----------------------------------------------------------------------------
// Parameters, expressions and repeat patterns: expanded into plain bodies before building
//-----------------------------------------------------------------------------
std::string Num9(double v);
static Json JNum(double v) { Json j; j.t = Json::NUM; j.n = v; return j; }
static Json JStr(const std::string &v) { Json j; j.t = Json::STR; j.s = v; return j; }

static std::string JsonDump(const Json &j) {
    switch(j.t) {
        case Json::NUL:  return "null";
        case Json::BOOL: return j.b ? "true" : "false";
        case Json::NUM:  return Num9(j.n);
        case Json::STR:  return JsonEscape(j.s);
        case Json::ARR: {
            std::string r = "[";
            for(size_t i = 0; i < j.a.size(); i++) r += (i ? "," : "") + JsonDump(j.a[i]);
            return r + "]";
        }
        case Json::OBJ: {
            std::string r = "{";
            for(size_t i = 0; i < j.keys.size(); i++)
                r += (i ? "," : "") + JsonEscape(j.keys[i]) + ":" + JsonDump(j.vals[i]);
            return r + "}";
        }
    }
    return "null";
}

static void JSet(Json *o, const std::string &k, const Json &v) {
    for(size_t i = 0; i < o->keys.size(); i++) if(o->keys[i] == k) { o->vals[i] = v; return; }
    o->keys.push_back(k); o->vals.push_back(v);
}

// + - * / ( ) numbers, parameter names and the constant pi.
class ExprEval {
public:
    ExprEval(const std::map<std::string, double> &v) : vars(v) {}
    bool Eval(const std::string &text, double *out, std::string *err) {
        p = text.c_str(); e.clear();
        double v = Sum();
        Ws();
        if(e.empty() && *p) e = std::string("unexpected '") + *p + "'";
        if(!e.empty()) { *err = "bad expression \"" + text + "\": " + e; return false; }
        if(!std::isfinite(v)) { *err = "expression \"" + text + "\" is not a finite number"; return false; }
        *out = v;
        return true;
    }
private:
    const std::map<std::string, double> &vars;
    const char *p = nullptr;
    std::string e;
    void Ws() { while(*p == ' ' || *p == '\t') p++; }
    double Sum() {
        double v = Prod();
        for(;;) {
            Ws();
            if(*p == '+') { p++; v += Prod(); }
            else if(*p == '-') { p++; v -= Prod(); }
            else return v;
        }
    }
    double Prod() {
        double v = Unary();
        for(;;) {
            Ws();
            if(*p == '*') { p++; v *= Unary(); }
            else if(*p == '/') {
                p++; double d = Unary();
                if(d == 0 && e.empty()) e = "division by zero";
                v = d == 0 ? 0 : v / d;
            } else return v;
        }
    }
    double Unary() {
        Ws();
        if(*p == '-') { p++; return -Unary(); }
        if(*p == '+') { p++; return Unary(); }
        if(*p == '(') {
            p++; double v = Sum(); Ws();
            if(*p != ')') { if(e.empty()) e = "missing ')'"; return 0; }
            p++; return v;
        }
        if(isdigit((unsigned char)*p) || *p == '.') {
            char *endp = nullptr; double v = strtod(p, &endp);
            if(endp == p) { if(e.empty()) e = "bad number"; return 0; }
            p = endp; return v;
        }
        if(isalpha((unsigned char)*p) || *p == '_') {
            std::string n;
            while(isalnum((unsigned char)*p) || *p == '_') n += *p++;
            if(n == "pi") return 3.14159265358979323846;
            auto it = vars.find(n);
            if(it == vars.end()) { if(e.empty()) e = "unknown name '" + n + "'"; return 0; }
            return it->second;
        }
        if(e.empty()) e = *p ? std::string("unexpected '") + *p + "'" : std::string("unexpected end");
        return 0;
    }
};

static bool NumericKey(const std::string &k) {
    static const char *keys[] = {"value", "r", "depth", "offset", "x", "y", "count", "p1", "p2", "p3", "p4",
                                 "center", "at"};
    for(const char *c : keys) if(k == c) return true;
    return false;
}

// Replaces strings in numeric places by their value.
static bool EvalNumbers(Json *j, const std::string &key, bool inNumeric, ExprEval &ev,
                        const std::string &path, std::string *err) {
    if(j->t == Json::STR && inNumeric) {
        double v; std::string e;
        if(!ev.Eval(j->s, &v, &e)) { *err = path + ": " + e; return false; }
        *j = JNum(v);
    } else if(j->t == Json::ARR) {
        for(size_t i = 0; i < j->a.size(); i++)
            if(!EvalNumbers(&j->a[i], key, inNumeric, ev, path + "[" + std::to_string(i) + "]", err)) return false;
    } else if(j->t == Json::OBJ) {
        for(size_t i = 0; i < j->keys.size(); i++) {
            const std::string &k = j->keys[i];
            if(k == "params" || k == "id" || k == "name" || k == "type" || k == "plane" || k == "a" || k == "b" ||
               k == "mode") continue;
            if(!EvalNumbers(&j->vals[i], k, NumericKey(k), ev, path + "." + k, err)) return false;
        }
    }
    return true;
}

static bool IsOriginRef(const Json *v) { return v && v->t == Json::STR && v->s == "ORIGIN"; }

// Copy i of a repeated body: everything shifted by (dx, dy) in the sketch plane.
static bool ShiftBody(Json *b, double dx, double dy, std::string *err) {
    Json *ents = nullptr, *cons = nullptr;
    for(size_t i = 0; i < b->keys.size(); i++) {
        if(b->keys[i] == "entities") ents = &b->vals[i];
        if(b->keys[i] == "constraints") cons = &b->vals[i];
    }
    if(dx == 0 && dy == 0) return true;
    if(ents && ents->t == Json::ARR) {
        for(Json &e : ents->a) {
            for(size_t i = 0; i < e.keys.size(); i++) {
                const std::string &k = e.keys[i];
                if((k == "p1" || k == "p2" || k == "p3" || k == "p4" || k == "center") && e.vals[i].t == Json::ARR &&
                   e.vals[i].a.size() == 2) {
                    e.vals[i].a[0].n += dx; e.vals[i].a[1].n += dy;
                }
            }
        }
    }
    if(cons && cons->t == Json::ARR) {
        std::vector<Json> out;
        for(Json &c : cons->a) {
            const Json *t = c.Get("type"), *a = c.Get("a"), *bb = c.Get("b");
            std::string type = t && t->t == Json::STR ? t->s : "";
            if(type == "fix") { *err = "\"repeat\" cannot be combined with \"fix\" constraints (use distance_x / distance_y)"; return false; }
            bool aO = IsOriginRef(a), bO = IsOriginRef(bb);
            if((type == "distance_x" || type == "distance_y") && (aO != bO)) {
                double d = type == "distance_x" ? dx : dy;
                const Json *v = c.Get("value");
                if(v && v->t == Json::NUM) JSet(&c, "value", JNum(v->n + (aO ? d : -d)));
                out.push_back(c);
            } else if(type == "coincident" && (aO != bO)) {
                // a point pinned to the plane origin becomes a distance from it
                const Json *pt = aO ? bb : a;
                if(!pt || pt->t != Json::STR || pt->s.find('.') == std::string::npos) { out.push_back(c); continue; }
                for(int ax = 0; ax < 2; ax++) {
                    Json d; d.t = Json::OBJ;
                    JSet(&d, "type", JStr(ax == 0 ? "distance_x" : "distance_y"));
                    JSet(&d, "a", JStr("ORIGIN")); JSet(&d, "b", *pt);
                    JSet(&d, "value", JNum(ax == 0 ? dx : dy));
                    out.push_back(d);
                }
            } else {
                out.push_back(c);
            }
        }
        cons->a = out;
    }
    return true;
}

static const size_t MAX_BODIES = 48;

static bool ExpandModel(const Json &root, Json *out, std::string *err) {
    *out = root;
    if(out->t != Json::OBJ) return true;
    // parameters, evaluated in order; they may refer to earlier ones
    std::map<std::string, double> vars;
    ExprEval ev(vars);
    if(const Json *ps = out->Get("params")) {
        if(ps->t != Json::OBJ) { *err = "\"params\" must be an object of name: number or expression."; return false; }
        for(size_t i = 0; i < ps->keys.size(); i++) {
            const std::string &n = ps->keys[i];
            bool okName = !n.empty() && (isalpha((unsigned char)n[0]) || n[0] == '_');
            for(char c : n) if(!isalnum((unsigned char)c) && c != '_') okName = false;
            if(!okName || n == "pi" || n == "ORIGIN") { *err = "bad parameter name \"" + n + "\"."; return false; }
            double v;
            if(ps->vals[i].t == Json::NUM) v = ps->vals[i].n;
            else if(ps->vals[i].t == Json::STR) { std::string e; if(!ev.Eval(ps->vals[i].s, &v, &e)) { *err = "params." + n + ": " + e; return false; } }
            else { *err = "params." + n + " must be a number or an expression."; return false; }
            vars[n] = v;
        }
    }
    if(!EvalNumbers(out, "", false, ev, "", err)) { if(!err->empty() && (*err)[0] == '.') err->erase(0, 1); return false; }
    // drop the parameters from the model
    for(size_t i = 0; i < out->keys.size(); i++)
        if(out->keys[i] == "params") { out->keys.erase(out->keys.begin() + i); out->vals.erase(out->vals.begin() + i); break; }

    // repeat patterns
    auto expandBody = [&](const Json &b, std::vector<Json> *dst, const std::string &where) -> bool {
        const Json *rp = b.Get("repeat");
        if(!rp) { dst->push_back(b); return true; }
        if(rp->t != Json::OBJ) { *err = where + ".repeat must be an object {count, x, y, offset}."; return false; }
        const Json *c = rp->Get("count");
        if(!c || !c->IsNum() || c->n < 1 || c->n > (double)MAX_BODIES || c->n != std::floor(c->n)) {
            *err = where + ".repeat.count must be a whole number from 1 to " + std::to_string(MAX_BODIES) + ".";
            return false;
        }
        double sx = 0, sy = 0, so = 0;
        for(auto kv : {std::make_pair("x", &sx), std::make_pair("y", &sy), std::make_pair("offset", &so)}) {
            const Json *v = rp->Get(kv.first);
            if(v) { if(!v->IsNum()) { *err = where + ".repeat." + kv.first + " must be a number."; return false; } *kv.second = v->n; }
        }
        for(int i = 0; i < (int)c->n; i++) {
            Json copy = b;
            for(size_t k = 0; k < copy.keys.size(); k++)
                if(copy.keys[k] == "repeat") { copy.keys.erase(copy.keys.begin() + k); copy.vals.erase(copy.vals.begin() + k); break; }
            std::string e;
            if(!ShiftBody(&copy, i * sx, i * sy, &e)) { *err = where + ": " + e; return false; }
            if(so != 0) {
                const Json *o = copy.Get("offset");
                JSet(&copy, "offset", JNum((o && o->IsNum() ? o->n : 0) + i * so));
            }
            dst->push_back(copy);
        }
        return true;
    };
    if(const Json *bj = out->Get("bodies")) {
        if(bj->t == Json::ARR) {
            std::vector<Json> list;
            for(size_t i = 0; i < bj->a.size(); i++) {
                if(bj->a[i].t != Json::OBJ) { list.push_back(bj->a[i]); continue; }
                if(!expandBody(bj->a[i], &list, "bodies[" + std::to_string(i) + "]")) return false;
                if(list.size() > MAX_BODIES) { *err = "the part has more than " + std::to_string(MAX_BODIES) + " bodies."; return false; }
            }
            Json arr; arr.t = Json::ARR; arr.a = list;
            JSet(out, "bodies", arr);
        }
    } else if(out->Get("repeat")) {
        std::vector<Json> list;
        if(!expandBody(*out, &list, "")) return false;
        if(list.size() > 1) {
            Json arr; arr.t = Json::ARR; arr.a = list;
            Json o; o.t = Json::OBJ; JSet(&o, "bodies", arr);
            if(const Json *ad = out->Get("allow_disconnected")) JSet(&o, "allow_disconnected", *ad);
            *out = o;
        } else {
            *out = list[0];
        }
    }
    return true;
}

//-----------------------------------------------------------------------------
// Patch answers: {"patch":[{"op":"add_body"|"replace_body"|"remove_body"|"set", ...}]}
// applied to the part as it is now, so a model with a small context window need not
// write the whole part again.
//-----------------------------------------------------------------------------
static bool SplitPath(const std::string &path, std::vector<std::string> *keys, std::vector<int> *idx) {
    size_t i = 0;
    while(i < path.size()) {
        std::string k; int ix = -1;
        while(i < path.size() && path[i] != '.' && path[i] != '[') k += path[i++];
        if(i < path.size() && path[i] == '[') {
            size_t e = path.find(']', i);
            if(e == std::string::npos || e == i + 1) return false;
            for(size_t q = i + 1; q < e; q++) if(!isdigit((unsigned char)path[q])) return false;
            ix = atoi(path.substr(i + 1, e - i - 1).c_str());
            i = e + 1;
        }
        if(i < path.size() && path[i] == '.') i++;
        else if(i < path.size()) return false;
        if(k.empty()) return false;
        keys->push_back(k); idx->push_back(ix);
    }
    return !keys->empty();
}

static bool PatchSet(Json *body, const std::string &path, const Json &val, std::string *err) {
    std::vector<std::string> keys; std::vector<int> idx;
    if(!SplitPath(path, &keys, &idx)) { *err = "bad path \"" + path + "\" (use e.g. extrude.depth or constraints[2].value)"; return false; }
    Json *cur = body;
    for(size_t i = 0; i < keys.size(); i++) {
        if(cur->t != Json::OBJ) { *err = "path \"" + path + "\": \"" + keys[i] + "\" is not inside an object"; return false; }
        bool last = i + 1 == keys.size() && idx[i] < 0;
        Json *next = nullptr;
        for(size_t k = 0; k < cur->keys.size(); k++) if(cur->keys[k] == keys[i]) next = &cur->vals[k];
        if(last) { JSet(cur, keys[i], val); return true; }
        if(!next) { *err = "path \"" + path + "\": there is no \"" + keys[i] + "\""; return false; }
        if(idx[i] >= 0) {
            if(next->t != Json::ARR || idx[i] >= (int)next->a.size()) {
                *err = "path \"" + path + "\": \"" + keys[i] + "\" has no item " + std::to_string(idx[i]);
                return false;
            }
            next = &next->a[idx[i]];
            if(i + 1 == keys.size()) { *next = val; return true; }
        }
        cur = next;
    }
    return true;
}

static bool ApplyPatch(const Json &root, std::vector<Json> *bodies, std::string *err) {
    const Json *ops = root.Get("patch");
    if(!ops || ops->t != Json::ARR || ops->a.empty()) { *err = "\"patch\" must be a non-empty array of operations."; return false; }
    for(size_t n = 0; n < ops->a.size(); n++) {
        const Json &op = ops->a[n];
        std::string w = "patch[" + std::to_string(n) + "]: ";
        const Json *o = op.Get("op");
        if(op.t != Json::OBJ || !o || o->t != Json::STR) { *err = w + "needs an \"op\"."; return false; }
        const std::string &name = o->s;
        auto index = [&](int *out, int limit) -> bool {
            const Json *ix = op.Get("index");
            if(!ix || !ix->IsNum() || ix->n != std::floor(ix->n) || ix->n < 0 || ix->n >= limit) {
                *err = w + "\"index\" must be a body number from 0 to " + std::to_string(limit - 1) +
                       " (the part has " + std::to_string(bodies->size()) + " bodies).";
                return false;
            }
            *out = (int)ix->n; return true;
        };
        int i = 0;
        if(name == "add_body") {
            const Json *b = op.Get("body");
            if(!b || b->t != Json::OBJ) { *err = w + "add_body needs a \"body\" object."; return false; }
            int at = (int)bodies->size();
            if(op.Get("index") && !index(&at, (int)bodies->size() + 1)) return false;
            bodies->insert(bodies->begin() + at, *b);
        } else if(name == "replace_body") {
            const Json *b = op.Get("body");
            if(!b || b->t != Json::OBJ) { *err = w + "replace_body needs a \"body\" object."; return false; }
            if(!index(&i, (int)bodies->size())) return false;
            (*bodies)[i] = *b;
        } else if(name == "remove_body") {
            if(!index(&i, (int)bodies->size())) return false;
            bodies->erase(bodies->begin() + i);
        } else if(name == "set") {
            const Json *p = op.Get("path"), *v = op.Get("value");
            if(!p || p->t != Json::STR || !v) { *err = w + "set needs \"index\", \"path\" and \"value\"."; return false; }
            if(!index(&i, (int)bodies->size())) return false;
            std::string e;
            if(!PatchSet(&(*bodies)[i], p->s, *v, &e)) { *err = w + e; return false; }
        } else {
            *err = w + "unknown op \"" + name + "\" (use add_body, replace_body, remove_body or set).";
            return false;
        }
        if(bodies->size() > MAX_BODIES) { *err = w + "the part would have more than " + std::to_string(MAX_BODIES) + " bodies."; return false; }
    }
    if(bodies->empty()) { *err = "the patch removes every body."; return false; }
    return true;
}

// Current part as a list of bodies (empty for a blank document).
static bool CurrentBodies(std::vector<Json> *bodies, std::string *err) {
    std::string cur, why;
    if(!AiExportSketch(&cur, &why)) { *err = why; return false; }
    if(cur.empty()) return true;
    Json j; std::string pe;
    if(!JsonParser(cur).Parse(&j, &pe)) { *err = "internal: cannot read the current part: " + pe; return false; }
    if(const Json *b = j.Get("bodies")) bodies->assign(b->a.begin(), b->a.end());
    else bodies->push_back(j);
    return true;
}

// Separate pieces of the finished solid (a body that touches nothing floats in the air).
// Returns one "x0..x1 x y0..y1 x z0..z1" text per piece.
static std::vector<std::string> SolidPieces() {
    std::vector<std::string> res;
    Group *last = nullptr;
    for(hGroup hg : SK.groupOrder) {
        Group *g = SK.GetGroup(hg);
        if(g->type == Group::Type::EXTRUDE) last = g;
    }
    if(!last) return res;
    SMesh mesh = {};
    last->runningShell.TriangulateInto(&mesh);
    std::map<std::tuple<long, long, long>, int> ids;
    std::vector<int> parent;
    std::vector<Vector> pos;
    auto id = [&](const Vector &v) {
        auto key = std::make_tuple(lround(v.x * 1e3), lround(v.y * 1e3), lround(v.z * 1e3));
        auto it = ids.find(key);
        if(it != ids.end()) return it->second;
        int n = (int)parent.size();
        ids[key] = n; parent.push_back(n); pos.push_back(v);
        return n;
    };
    std::function<int(int)> find = [&](int x) { while(parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for(const STriangle &t : mesh.l) {
        int a = id(t.a), b = id(t.b), c = id(t.c);
        parent[find(a)] = find(b); parent[find(b)] = find(c);
    }
    std::map<int, std::pair<Vector, Vector>> box;
    for(size_t i = 0; i < parent.size(); i++) {
        int r = find((int)i);
        auto it = box.find(r);
        if(it == box.end()) box[r] = {pos[i], pos[i]};
        else {
            Vector &lo = it->second.first, &hi = it->second.second;
            lo.x = std::min(lo.x, pos[i].x); lo.y = std::min(lo.y, pos[i].y); lo.z = std::min(lo.z, pos[i].z);
            hi.x = std::max(hi.x, pos[i].x); hi.y = std::max(hi.y, pos[i].y); hi.z = std::max(hi.z, pos[i].z);
        }
    }
    mesh.Clear();
    char b[200];
    for(auto &kv : box) {
        snprintf(b, sizeof b, "x %s..%s, y %s..%s, z %s..%s", Num9(kv.second.first.x).c_str(), Num9(kv.second.second.x).c_str(),
                 Num9(kv.second.first.y).c_str(), Num9(kv.second.second.y).c_str(),
                 Num9(kv.second.first.z).c_str(), Num9(kv.second.second.z).c_str());
        res.push_back(b);
    }
    return res;
}

//-----------------------------------------------------------------------------
// Looking at the result: text views of the solid (for any model) and a picture (vision models)
//-----------------------------------------------------------------------------
static std::function<bool(const std::string &, std::string *)> g_render;
static void SetRenderHookImpl(const std::function<bool(const std::string &, std::string *)> &hook) { g_render = hook; }

static std::string Base64(const std::string &in) {
    static const char *t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for(; i + 2 < in.size(); i += 3) {
        unsigned v = ((unsigned char)in[i] << 16) | ((unsigned char)in[i + 1] << 8) | (unsigned char)in[i + 2];
        out += t[v >> 18]; out += t[(v >> 12) & 63]; out += t[(v >> 6) & 63]; out += t[v & 63];
    }
    if(i + 1 == in.size()) {
        unsigned v = (unsigned char)in[i] << 16;
        out += t[v >> 18]; out += t[(v >> 12) & 63]; out += "==";
    } else if(i + 2 == in.size()) {
        unsigned v = ((unsigned char)in[i] << 16) | ((unsigned char)in[i + 1] << 8);
        out += t[v >> 18]; out += t[(v >> 12) & 63]; out += t[(v >> 6) & 63]; out += "=";
    }
    return out;
}

// One view of the solid as text: '#' where there is material, '.' where there is none.
// u, v = the two world axes that go right and up; one column is s mm wide and one line 2*s mm tall.
static std::string AsciiView(const SMesh &mesh, int u, int v, const char *title, int maxCols, int maxRows,
                             const double lo[3], const double hi[3]) {
    double eu = hi[u] - lo[u], ev = hi[v] - lo[v];
    if(eu <= 0 || ev <= 0) return std::string(title) + ": (flat)\n";
    double sc = std::max(eu / maxCols, ev / (2.0 * maxRows));
    int W = std::max(1, std::min(maxCols, (int)std::ceil(eu / sc - 1e-9)));
    int H = std::max(1, std::min(maxRows, (int)std::ceil(ev / (2 * sc) - 1e-9)));
    std::vector<char> g((size_t)W * H, 0);
    auto proj = [&](const Vector &p, double *x, double *y) {
        double c[3] = {p.x, p.y, p.z};
        *x = (c[u] - lo[u]) / sc;                 // column units
        *y = (c[v] - lo[v]) / (2 * sc);           // line units, upwards
    };
    for(const STriangle &t : mesh.l) {
        double x[3], y[3];
        proj(t.a, &x[0], &y[0]); proj(t.b, &x[1], &y[1]); proj(t.c, &x[2], &y[2]);
        double det = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]);
        if(std::fabs(det) < 1e-12) continue;
        int c0 = std::max(0, (int)std::floor(std::min({x[0], x[1], x[2]}))), c1 = std::min(W - 1, (int)std::floor(std::max({x[0], x[1], x[2]})));
        int r0 = std::max(0, (int)std::floor(std::min({y[0], y[1], y[2]}))), r1 = std::min(H - 1, (int)std::floor(std::max({y[0], y[1], y[2]})));
        for(int r = r0; r <= r1; r++) for(int c = c0; c <= c1; c++) {
            double px = c + 0.5, py = r + 0.5;
            double a = ((y[1] - y[2]) * (px - x[2]) + (x[2] - x[1]) * (py - y[2])) / det;
            double b = ((y[2] - y[0]) * (px - x[2]) + (x[0] - x[2]) * (py - y[2])) / det;
            if(a >= -1e-9 && b >= -1e-9 && 1 - a - b >= -1e-9) g[(size_t)r * W + c] = 1;
        }
    }
    static const char *ax = "xyz";
    std::string out = ssprintf("%s (right = %c, up = %c; 1 column = %s mm, 1 line = %s mm)\n", title, ax[u], ax[v],
                               Num9(std::round(sc * 100) / 100).c_str(), Num9(std::round(2 * sc * 100) / 100).c_str());
    for(int r = H - 1; r >= 0; r--) {
        std::string line;
        for(int c = 0; c < W; c++) line += g[(size_t)r * W + c] ? '#' : '.';
        out += line + "\n";
    }
    return out;
}

static bool InspectImpl(const AiOptions &opt, std::string *text, std::vector<std::string> *images, std::string *err) {
    std::string cur, why;
    if(!AiExportSketch(&cur, &why)) { *err = why; return false; }
    Group *last = nullptr;
    for(hGroup hg : SK.groupOrder) {
        Group *g = SK.GetGroup(hg);
        if(g->type == Group::Type::EXTRUDE) last = g;
    }
    if(!last || last->runningShell.IsEmpty()) {
        *text = "You are checking your own earlier result against the request. It has no solid (a flat sketch only).";
        return true;
    }
    SMesh mesh = {};
    last->runningShell.TriangulateInto(&mesh);
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30}, vol6 = 0;
    for(const STriangle &t : mesh.l) {
        for(Vector p : {t.a, t.b, t.c}) {
            double c[3] = {p.x, p.y, p.z};
            for(int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], c[k]); hi[k] = std::max(hi[k], c[k]); }
        }
        vol6 += t.a.Dot(t.b.Cross(t.c));
    }
    std::string o = ssprintf("solid: x %s..%s, y %s..%s, z %s..%s mm, volume %s mm3.\n",
                             Num9(lo[0]).c_str(), Num9(hi[0]).c_str(), Num9(lo[1]).c_str(), Num9(hi[1]).c_str(),
                             Num9(lo[2]).c_str(), Num9(hi[2]).c_str(), Num9(std::round(std::fabs(vol6) / 6.0)).c_str());
    std::vector<std::string> pieces = SolidPieces();
    if(pieces.size() > 1) o += std::to_string(pieces.size()) + " separate pieces.\n";
    // size of the text views follows the room in the context window
    int cols = 40, rows = 14;
    if(opt.contextTokens > 0 && opt.contextTokens < 6000) { cols = 28; rows = 9; }
    if(opt.contextTokens > 0 && opt.contextTokens < 3000) { cols = 20; rows = 6; }
    if(opt.contextTokens > 0 && opt.contextTokens < 1600) { cols = 14; rows = 4; }
    o += AsciiView(mesh, 0, 1, "top view", cols, rows, lo, hi);
    o += AsciiView(mesh, 0, 2, "front view", cols, rows, lo, hi);
    o += AsciiView(mesh, 1, 2, "side view", cols, rows, lo, hi);
    mesh.Clear();
    *text = "You are checking your own earlier result against the request. This is what it looks like now:\n" + o;
    if(opt.vision == "on" && g_render && images) {
        const char *tmp = getenv("TMPDIR");
        if(!tmp) tmp = getenv("TEMP");
        std::string path = std::string(tmp ? tmp : "/tmp") + "/ai-view-" +
                           std::to_string((long long)std::chrono::steady_clock::now().time_since_epoch().count()) + ".png";
        std::string e2;
        if(g_render(path, &e2)) {
            std::ifstream f(path, std::ios::binary);
            std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::remove(path.c_str());
            if(!data.empty()) images->push_back(Base64(data));
        }
    }
    return true;
}

static bool IsSatisfiedImpl(const std::string &reply, std::string *note) {
    Json j; std::string pe;
    if(!JsonParser(ExtractJson(reply)).Parse(&j, &pe) || j.t != Json::OBJ) return false;
    const Json *s = j.Get("satisfied");
    if(!s || s->t != Json::BOOL || !s->b) return false;
    for(const std::string &k : j.keys)
        if(k == "entities" || k == "bodies" || k == "patch") return false;   // it also gave a change: apply that
    const Json *n = j.Get("note");
    if(note && n && n->t == Json::STR) *note = n->s.substr(0, 300);
    return true;
}

Status Builder::Build(const Json &root, bool inPlace) {
    Json expanded;
    if(root.t == Json::OBJ && root.Get("patch")) {
        if(!inPlace) { report = "A \"patch\" changes an existing part; there is none, so answer with the complete part instead."; return Status::HARD; }
        for(size_t k = 0; k < root.keys.size(); k++)
            if(root.keys[k] != "patch" && root.keys[k] != "params" && root.keys[k] != "allow_disconnected") {
                report = "A patch answer may only contain \"patch\" (and \"params\", \"allow_disconnected\"), not \"" + root.keys[k] + "\".";
                return Status::HARD;
            }
        std::vector<Json> bodies;
        if(!CurrentBodies(&bodies, &report) || !ApplyPatch(root, &bodies, &report)) return Status::HARD;
        Json model; model.t = Json::OBJ;
        if(const Json *ps = root.Get("params")) JSet(&model, "params", *ps);
        if(const Json *ad = root.Get("allow_disconnected")) JSet(&model, "allow_disconnected", *ad);
        Json arr; arr.t = Json::ARR; arr.a = bodies;
        JSet(&model, "bodies", arr);
        if(!ExpandModel(model, &expanded, &report)) return Status::HARD;
    } else if(!ExpandModel(root, &expanded, &report)) return Status::HARD;
    bool canUndo = inPlace && SS.GW.undoMenuItem;   // false in the command line tool
    if(canUndo) SS.UndoRemember();
    Status st = BuildImpl(expanded, inPlace);
    if(st == Status::HARD && canUndo) {
        // Put the document back the way it was, without leaving a redo entry behind.
        SS.UndoUndo();
        SS.UndoClearStack(&SS.redo);
        SS.UndoEnableMenus();
    }
    return st;
}

bool Builder::ParsePlane(const Json &body, int *axis, double *offset, std::string *why) {
    *axis = 0; *offset = 0;
    if(const Json *p = body.Get("plane")) {
        std::string v = p->t == Json::STR ? p->s : "";
        for(char &c : v) c = (char)toupper((unsigned char)c);
        if(v == "XY") *axis = 0; else if(v == "XZ") *axis = 1; else if(v == "YZ") *axis = 2;
        else { *why = "\"plane\" must be \"XY\", \"XZ\" or \"YZ\"."; return false; }
    }
    if(const Json *o = body.Get("offset")) {
        if(!o->IsNum() || std::fabs(o->n) > MAX_COORD) {
            *why = "\"offset\" must be a number (distance of the plane from the origin).";
            return false;
        }
        *offset = o->n;
    }
    return true;
}

// A new sketch group on one of the coordinate planes, moved along its normal by "offset".
// axis: 0 = XY (normal +Z), 1 = XZ (sketch x = X, sketch y = Z), 2 = YZ (sketch x = Y, y = Z).
hGroup Builder::NewPlaneGroup(int axis, double offset) {
    hEntity org = Request::HREQUEST_REFERENCE_XY.entity(1);
    if(offset != 0) {
        Request r = {};
        r.type      = Request::Type::DATUM_POINT;
        r.group     = Group::HGROUP_REFERENCES;
        r.workplane = Entity::FREE_IN_3D;
        SK.request.AddAndAssignId(&r);
        SS.GenerateAll();
        Vector p = Vector::From(axis == 2 ? offset : 0, axis == 1 ? offset : 0, axis == 0 ? offset : 0);
        SK.GetEntity(r.h.entity(0))->PointForceTo(p);
        org = r.h.entity(0);
    }
    Group g = {};
    g.visible = true;
    g.scale   = 1;
    g.name    = C_("group-name", "sketch-in-plane");
    g.type    = Group::Type::DRAWING_WORKPLANE;
    g.subtype = Group::Subtype::WORKPLANE_BY_POINT_ORTHO;
    g.predef.q = axis == 0 ? Quaternion::From(1, 0, 0, 0)
               : axis == 1 ? Quaternion::From(Vector::From(1, 0, 0), Vector::From(0, 0, 1))
                           : Quaternion::From(0.5, 0.5, 0.5, 0.5);   // u = Y, v = Z (the reference YZ plane)
    g.predef.origin = org;
    int order = 0;
    for(hGroup hg : SK.groupOrder) order = std::max(order, SK.GetGroup(hg)->order);
    g.order = order + 1;
    SK.group.AddAndAssignId(&g);
    SK.GetGroup(g.h)->activeWorkplane = g.h.entity(0);
    SS.GW.activeGroup = g.h;
    SS.GenerateAll();
    return g.h;
}

Status Builder::BuildBody(const Json &body, int bi, bool multi, bool useTarget,
                          hGroup targetSketch, bool targetHasExtrude, hGroup targetExtrude,
                          std::string *msg) {
    (void)bi; (void)multi;
    int axis; double planeOffset; std::string why;
    if(!ParsePlane(body, &axis, &planeOffset, &why)) { *msg = why; return Status::HARD; }
    hGroup sketchGroup;
    if(useTarget) {
        sketchGroup = targetSketch;
        SS.GW.activeGroup = sketchGroup;
        origin = Request::HREQUEST_REFERENCE_XY.entity(1);
    } else {
        sketchGroup = NewPlaneGroup(axis, planeOffset);
        origin = sketchGroup.entity(2);
    }
    objs.clear(); constraintIndex.clear(); problems.clear();
    haveAxis[0] = haveAxis[1] = false;

    const Json *ents = body.Get("entities"), *cons = body.Get("constraints");
    if(body.t != Json::OBJ || !ents || ents->t != Json::ARR || ents->a.empty()) {
        *msg = "The JSON must be an object with a non-empty \"entities\" array.";
        return Status::HARD;
    }
    if((int)ents->a.size() > MAX_ENTITIES || (cons && (int)cons->a.size() > MAX_CONSTRAINTS)) {
        *msg = "Too many entities or constraints.";
        return Status::HARD;
    }
    for(size_t i = 0; i < ents->a.size(); i++) AddEntity(ents->a[i], (int)i);
    if(cons && cons->t == Json::ARR) {
        for(size_t i = 0; i < cons->a.size(); i++) AddConstraint(cons->a[i], (int)i);
    }
    if(!problems.empty()) {
        *msg = "Validation errors:";
        for(auto &p : problems) *msg += "\n- " + p;
        return Status::HARD;
    }

    SS.GenerateAll(SolveSpaceUI::Generate::ALL, /*andFindFree=*/true);
    Group *sk = SK.GetGroup(sketchGroup);
    SolveResult how = sk->solved.how;
    dof += sk->solved.dof;
    int bodyDof = sk->solved.dof;

    std::string badList;
    for(hConstraint hc : sk->solved.remove) {
        auto it = constraintIndex.find(hc.v);
        if(it != constraintIndex.end()) badList += " constraints[" + std::to_string(it->second) + "]";
    }

    Status st = Status::OK;
    if(how == SolveResult::DIDNT_CONVERGE || how == SolveResult::REDUNDANT_DIDNT_CONVERGE) {
        *msg = "The solver did not converge: the constraints are contradictory or the starting "
                 "coordinates are too far from a valid solution. Suspect:" +
                 (badList.empty() ? std::string(" (unknown)") : badList) +
                 ". Fix the constraints and/or give better starting coordinates.";
        return Status::HARD;
    } else if(how == SolveResult::REDUNDANT_OKAY) {
        *msg = "Some constraints are redundant (over-constrained). Remove one of:" + badList + ".";
        st = Status::SOFT;
    } else if(how != SolveResult::OKAY) {
        *msg = "The solver failed (code " + std::to_string((int)how) + ").";
        return Status::HARD;
    } else if(bodyDof != 0) {
        *msg = "The sketch is not fully constrained: " + std::to_string(bodyDof) +
                 " degree(s) of freedom remain. Add constraints for the missing positions/sizes "
                 "(anchor the sketch to ORIGIN, constrain every circle position and size).";
        st = Status::SOFT;
    }

    // Optional extrusion, using SolveSpace's own extrude group. When editing, an existing
    // extrusion is reused (and kept if the answer has no "extrude").
    std::string summary = "sketch ok";
    const Json *ex = body.Get("extrude");
    double depth = 0;
    bool symmetric = false, cut = false;
    if(ex) {
        if(ex->t != Json::OBJ || !Num(ex->Get("depth"), &depth, 1e-6, MAX_COORD)) {
            *msg = "\"extrude\" needs {\"depth\": number > 0}.";
            return Status::HARD;
        }
        const Json *sym = ex->Get("symmetric");
        symmetric = sym && sym->t == Json::BOOL && sym->b;
        if(const Json *md = ex->Get("mode")) {
            if(md->t == Json::STR && md->s == "cut") cut = true;
            else if(!(md->t == Json::STR && md->s == "add")) {
                *msg = "\"extrude.mode\" must be \"add\" or \"cut\".";
                return Status::HARD;
            }
        }
        if(cut && (bi == 0 || !multi)) {
            *msg = "A \"cut\" removes material from the bodies before it, so it cannot be the first body. "
                   "Put the body to cut from first and the cut after it.";
            return Status::HARD;
        }
    }
    if(cut && ex) {
        // Cylinders that start or end exactly in a face of the part make SolveSpace's boolean
        // code abort. Refuse that here so the model can shift the cut instead.
        Group *prev = nullptr;
        for(hGroup hg : SK.groupOrder) {
            Group *gi = SK.GetGroup(hg);
            if(gi->h == sketchGroup) break;
            if(gi->type == Group::Type::EXTRUDE) prev = gi;
        }
        if(prev) {
            double c[3] = {0, 0, 0};
            double lo = symmetric ? planeOffset - depth / 2 : planeOffset;
            double hi = symmetric ? planeOffset + depth / 2 : planeOffset + depth;
            (void)c;
            SMesh pm = {};
            prev->runningShell.TriangulateInto(&pm);
            for(const STriangle &tr : pm.l) {
                double a[3][3] = {{tr.a.x, tr.a.y, tr.a.z}, {tr.b.x, tr.b.y, tr.b.z}, {tr.c.x, tr.c.y, tr.c.z}};
                int ax = axis == 0 ? 2 : axis == 1 ? 1 : 0;
                if(std::fabs(a[0][ax] - a[1][ax]) < 1e-6 && std::fabs(a[0][ax] - a[2][ax]) < 1e-6) {
                    double pl = a[0][ax];
                    if(std::fabs(pl - lo) < 1e-6 || std::fabs(pl - hi) < 1e-6) {
                        pm.Clear();
                        *msg = "The cut starts or ends exactly in a face of the part (at " + Num9(pl) +
                               " along its axis), which SolveSpace cannot compute. Start the cut "
                               "outside the part and let it reach past the far side (or end "
                               "inside it), e.g. offset 1 mm lower and 2 mm deeper.";
                        return Status::HARD;
                    }
                }
            }
            pm.Clear();
        }
    }
    if(ex || targetHasExtrude) {
        hGroup eg;
        Vector n = SK.GetEntity(SK.GetGroup(sketchGroup)->activeWorkplane)->Normal()->NormalN();
        if(!useTarget) {
            // The extrusion always goes towards +Z (XY), +Y (XZ) or +X (YZ).
            Vector wa = axis == 0 ? Vector::From(0, 0, 1) : axis == 1 ? Vector::From(0, 1, 0)
                                                                      : Vector::From(1, 0, 0);
            if(n.Dot(wa) < 0) n = n.ScaledBy(-1);
        }
        if(targetHasExtrude) {
            eg = targetExtrude;
            if(ex) {
                SK.GetGroup(eg)->subtype = symmetric ? Group::Subtype::TWO_SIDED
                                                     : Group::Subtype::ONE_SIDED;
                SK.GetGroup(eg)->meshCombine = cut ? Group::CombineAs::DIFFERENCE : Group::CombineAs::UNION;
            }
        } else {
            Group g = {};
            g.visible = true;
            g.color   = RGBi(100, 100, 100);
            g.scale   = 1;
            g.type    = Group::Type::EXTRUDE;
            g.opA     = sketchGroup;
            g.predef.entityB = SK.GetGroup(sketchGroup)->activeWorkplane;
            g.subtype = symmetric ? Group::Subtype::TWO_SIDED : Group::Subtype::ONE_SIDED;
            g.name    = C_("group-name", cut ? "cut" : "extrude");
            g.meshCombine = cut ? Group::CombineAs::DIFFERENCE : Group::CombineAs::UNION;

            bool afterActive = false;
            for(hGroup hg : SK.groupOrder) {
                Group *gi = SK.GetGroup(hg);
                if(afterActive) gi->order += 1;
                if(gi->h == sketchGroup) { g.order = gi->order + 1; afterActive = true; }
            }
            SK.group.AddAndAssignId(&g);
            eg = g.h;
        }
        SS.GW.activeGroup = eg;
        SS.GenerateAll();
        Group *gg = SK.GetGroup(eg);
        // The group spans 2x its vector (0..2 one-sided, -1..1 two-sided).
        if(ex) gg->ExtrusionForceVectorTo(n.ScaledBy(depth / 2));
        SS.MarkGroupDirty(gg->h);
        SS.GenerateAll();
        gg = SK.GetGroup(eg);

        // Verify that a solid came out, and report its size.
        if(gg->thisShell.IsEmpty()) {
            *msg = "Extrusion produced no solid. The sketch must contain at least one closed, "
                     "non-self-intersecting contour (all endpoints coincident).";
            return Status::HARD;
        }
        SMesh mesh = {};
        gg->runningShell.TriangulateInto(&mesh);   // the union of all bodies so far
        Vector lo = Vector::From(1e30, 1e30, 1e30), hi = Vector::From(-1e30, -1e30, -1e30);
        for(const STriangle &tr : mesh.l) {
            for(Vector v : {tr.a, tr.b, tr.c}) {
                lo.x = std::min(lo.x, v.x); lo.y = std::min(lo.y, v.y); lo.z = std::min(lo.z, v.z);
                hi.x = std::max(hi.x, v.x); hi.y = std::max(hi.y, v.y); hi.z = std::max(hi.z, v.z);
            }
        }
        double vol6 = 0;
        for(const STriangle &tr : mesh.l) vol6 += tr.a.Dot(tr.b.Cross(tr.c));
        solid = true;
        bbox[0] = hi.x - lo.x; bbox[1] = hi.y - lo.y; bbox[2] = hi.z - lo.z;
        volume = std::fabs(vol6) / 6.0;
        mesh.Clear();
        char buf[200];
        snprintf(buf, sizeof buf, "solid ok, bounding box %.3f x %.3f x %.3f mm",
                 hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
        summary = buf;
    }
    if(st == Status::OK) *msg = summary + " (0 degrees of freedom)";
    else *msg += "\n(" + summary + ")";
    return st;
}


Status Builder::BuildImpl(const Json &root, bool inPlace) {
    if(root.t != Json::OBJ) {
        report = "The JSON must be an object with a non-empty \"entities\" array.";
        return Status::HARD;
    }
    // One body (the keys of the root object) or several ("bodies": [...]), each on its own plane.
    std::vector<const Json *> bodies;
    const Json *bj = root.Get("bodies");
    bool multi = false;
    if(bj) {
        if(bj->t != Json::ARR || bj->a.empty() || bj->a.size() > MAX_BODIES) {
            report = "\"bodies\" must be an array of 1 to " + std::to_string(MAX_BODIES) + " objects.";
            return Status::HARD;
        }
        for(const Json &b : bj->a) {
            if(b.t != Json::OBJ) { report = "Every entry of \"bodies\" must be an object."; return Status::HARD; }
            bodies.push_back(&b);
        }
        for(const char *k : {"entities", "constraints", "extrude", "plane", "offset"}) {
            if(root.Get(k)) {
                report = std::string("\"") + k + "\" is next to \"bodies\": put it inside the bodies instead "
                         "(a part is either one sketch or a list of bodies).";
                return Status::HARD;
            }
        }
        multi = true;
    } else {
        bodies.push_back(&root);
    }
    bool allowDisconnected = false;
    if(const Json *ad = root.Get("allow_disconnected")) allowDisconnected = ad->t == Json::BOOL && ad->b;
    bool needsFresh = multi;
    for(const Json *b : bodies) {
        int ax; double off; std::string why;
        if(!ParsePlane(*b, &ax, &off, &why)) { report = why; return Status::HARD; }
        if(ax != 0 || off != 0) needsFresh = true;
    }
    if(multi) {
        for(size_t i = 0; i < bodies.size(); i++) {
            if(bodies.size() > 1 && !bodies[i]->Get("extrude")) {
                report = "bodies[" + std::to_string(i) + "]: every body of a multi-body part needs its own \"extrude\".";
                return Status::HARD;
            }
        }
    }

    EditTarget target;
    bool useTarget0 = false;       // body 0 draws in the existing sketch group
    bool rewriteAll = false;       // the whole part is rebuilt (several bodies, or other planes)
    if(inPlace) {
        std::string why;
        bool simple = FindEditTarget(&target, &why);
        if(simple && !needsFresh) {
            SK.request.ClearTags();
            SK.constraint.ClearTags();
            for(Request &r : SK.request) if(r.group == target.sketch) r.tag = 1;
            for(Constraint &c : SK.constraint) if(c.group == target.sketch) c.tag = 1;
            SK.constraint.RemoveTagged();
            SK.request.RemoveTagged();
            SS.GW.activeGroup = target.sketch;
            SS.GenerateAll(SolveSpaceUI::Generate::ALL);
            useTarget0 = true;
        } else {
            // Rebuild everything: the document must be one this assistant could have made.
            std::vector<BodyInfo> infos; std::string why2;
            if(!FindBodies(&infos, &why2)) {
                report = "Cannot edit the current document: " + why2 + ".";
                return Status::HARD;
            }
            rewriteAll = true;
            std::vector<hGroup> gone;
            for(hGroup hg : SK.groupOrder) if(hg != Group::HGROUP_REFERENCES) gone.push_back(hg);
            SK.request.ClearTags();
            SK.constraint.ClearTags();
            for(Request &r : SK.request)
                if(r.group != Group::HGROUP_REFERENCES || r.type == Request::Type::DATUM_POINT) r.tag = 1;
            for(Constraint &c : SK.constraint) if(c.group != Group::HGROUP_REFERENCES) c.tag = 1;
            SK.constraint.RemoveTagged();
            SK.request.RemoveTagged();
            SS.GW.activeGroup = Group::HGROUP_REFERENCES;
            for(hGroup hg : gone) SK.group.RemoveById(hg);
            target = EditTarget();
            target.sketch = SS.CreateDefaultDrawingGroup();
            SS.GW.activeGroup = target.sketch;
            SS.GenerateAll(SolveSpaceUI::Generate::ALL);
            int ax; double off; std::string w;
            ParsePlane(*bodies[0], &ax, &off, &w);
            useTarget0 = (ax == 0 && off == 0);
        }
    } else {
        SS.NewFile();
        SS.AfterNewFile();
        int ax; double off; std::string w;
        ParsePlane(*bodies[0], &ax, &off, &w);
        useTarget0 = (ax == 0 && off == 0);
        target.sketch = SS.GW.activeGroup;
    }
    (void)rewriteAll;

    dof = 0;
    Status st = Status::OK;
    std::string soft, lastOk;
    for(size_t i = 0; i < bodies.size(); i++) {
        std::string msg;
        bool useT = (i == 0) && useTarget0;
        bool editExtrude = useT && inPlace && !needsFresh && target.haveExtrude;
        Status bs = BuildBody(*bodies[i], (int)i, multi, useT, target.sketch, editExtrude,
                              target.extrude, &msg);
        std::string prefix = multi ? "bodies[" + std::to_string(i) + "]: " : "";
        if(bs == Status::HARD) {
            // keep the lines of the message readable: prefix the first line only
            report = prefix + msg;
            return Status::HARD;
        }
        if(bs == Status::SOFT) { st = Status::SOFT; soft += (soft.empty() ? "" : "\n") + prefix + msg; }
        else lastOk = msg;
    }
    if(multi && st == Status::OK && !allowDisconnected) {
        std::vector<std::string> pieces = SolidPieces();
        if(pieces.size() > 1) {
            std::string m = "The part falls apart into " + std::to_string(pieces.size()) +
                            " separate pieces (a body floats in the air or only touches along an edge):";
            for(size_t k = 0; k < pieces.size() && k < 6; k++) m += "\n- piece " + std::to_string(k + 1) + ": " + pieces[k];
            m += "\nMove the bodies so that they overlap (by about 1 mm), or put \"allow_disconnected\":true at the top level "
                 "if separate pieces are wanted.";
            report = m;
            return Status::SOFT;
        }
    }
    if(st == Status::OK) {
        report = multi ? std::to_string(bodies.size()) + " bodies, " + lastOk : lastOk;
    } else {
        report = soft;
    }
    return st;
}

//-----------------------------------------------------------------------------
// SolveSpace model -> JSON (so the model can be asked to change an existing sketch)
//-----------------------------------------------------------------------------
std::string Num9(double v) {
    char b[40];
    snprintf(b, sizeof b, "%.7g", std::fabs(v) < 1e-7 ? 0.0 : v);
    return b;
}

class Exporter {
public:
    std::string json, why, state;
    bool Export();

private:
    std::map<uint32_t, std::string> ids;      // hRequest.v -> "L1"
    std::map<uint32_t, char> kinds;
    std::map<uint32_t, int> helperAxis;       // hRequest.v of hidden axis helpers -> 0 (x) / 1 (y)
    hGroup sketch;
    hEntity originPt, originPt2;              // the plane origin of the body being exported (two names for it)
    bool IsOrigin(hEntity e) const { return e == originPt || e == originPt2; }
    int nl = 0, nc = 0, na = 0;               // id counters, shared by all bodies so ids stay unique
    bool ExportBody(const BodyInfo &b, std::string *out);
public:
    std::string EditorState(const std::vector<BodyInfo> &used);
private:

    bool Unsupported(const std::string &s) { if(why.empty()) why = s; return false; }
    bool Point(hEntity e, std::string *out);
    bool Whole(hEntity e, std::string *out);
    void FindHelpers();
    bool ExportConstraint(const Constraint &c, std::string *out);
    // [x,y] of a point in the sketch plane of the body that is being exported.
    std::string Pt(hEntity e) {
        Vector p = SK.GetEntity(e)->PointGetNum();
        Entity *wp = SK.GetEntity(SK.GetGroup(sketch)->activeWorkplane);
        EntityBase *nm = wp->Normal();
        p = p.Minus(wp->WorkplaneGetOffset());
        double x = p.Dot(nm->NormalU()), y = p.Dot(nm->NormalV());
        if(std::fabs(x) < 1e-9) x = 0;
        if(std::fabs(y) < 1e-9) y = 0;
        return "[" + Num9(x) + "," + Num9(y) + "]";
    }
};

bool Exporter::Point(hEntity e, std::string *out) {
    if(IsOrigin(e)) { *out = "ORIGIN"; return true; }
    auto it = ids.find(e.request().v);
    if(it == ids.end() || !e.isFromRequest()) return false;
    int idx = (int)(e.v & 0xffff);
    char k = kinds[e.request().v];
    const char *sub = nullptr;
    if(k == 'L') sub = (idx == 1) ? "p1" : (idx == 2) ? "p2" : nullptr;
    else if(k == 'C') sub = (idx == 1) ? "c" : nullptr;
    else if(k == 'A') sub = (idx == 1) ? "c" : (idx == 2) ? "p1" : (idx == 3) ? "p2" : nullptr;
    if(!sub) return false;
    *out = it->second + "." + sub;
    return true;
}

bool Exporter::Whole(hEntity e, std::string *out) {
    auto it = ids.find(e.request().v);
    if(!e.v || it == ids.end() || (e.v & 0xffff) != 0) return false;
    *out = it->second;
    return true;
}

// The builder creates a hidden, fully constrained construction line along x or y to
// measure signed distances against. Recognize those so they are not exported as geometry.
void Exporter::FindHelpers() {
    for(Request &r : SK.request) {
        if(r.group != sketch || r.type != Request::Type::LINE_SEGMENT || !r.construction) continue;
        bool origin = false, dist1 = false, hv = false, other = false;
        int dir = -1;
        for(Constraint &c : SK.constraint) {
            if(c.group != sketch) continue;
            hEntity refs[4] = {c.ptA, c.ptB, c.entityA, c.entityB};
            bool touches = false;
            for(hEntity e : refs) if(e.v && e.isFromRequest() && e.request() == r.h) touches = true;
            if(!touches) continue;
            if(c.type == Constraint::Type::POINTS_COINCIDENT &&
               ((c.ptA == r.h.entity(1) && IsOrigin(c.ptB)) ||
                (c.ptB == r.h.entity(1) && IsOrigin(c.ptA)))) origin = true;
            else if((c.type == Constraint::Type::HORIZONTAL || c.type == Constraint::Type::VERTICAL) &&
                    c.entityA == r.h.entity(0)) { hv = true; dir = (c.type == Constraint::Type::HORIZONTAL) ? 0 : 1; }
            else if(c.type == Constraint::Type::PT_PT_DISTANCE && std::fabs(c.valA - 1) < 1e-9 &&
                    c.ptA == r.h.entity(1) && c.ptB == r.h.entity(2)) dist1 = true;
            else if(c.type == Constraint::Type::PROJ_PT_DISTANCE && c.entityA == r.h.entity(0)) { /* use */ }
            else other = true;
        }
        if(origin && hv && dist1 && !other) helperAxis[r.h.v] = dir;
    }
}

bool Exporter::ExportConstraint(const Constraint &c, std::string *out) {
    using CT = Constraint::Type;
    std::string a, b, t;
    auto fin = [&](const std::string &type, const std::string &x, const std::string &y,
                   bool hasV, double v) {
        std::string o = "{\"type\":\"" + type + "\",\"a\":\"" + x + "\"";
        if(!y.empty()) o += ",\"b\":\"" + y + "\"";
        if(hasV) o += ",\"value\":" + Num9(v);
        *out = o + "}";
        return true;
    };
    if(c.reference) return Unsupported("it has a reference dimension");
    if(c.workplane != SK.GetGroup(sketch)->activeWorkplane)
        return Unsupported("a constraint lies in another workplane");
    switch(c.type) {
        case CT::POINTS_COINCIDENT:
            if(Point(c.ptA, &a) && Point(c.ptB, &b)) return fin("coincident", a, b, false, 0);
            break;
        case CT::PT_ON_LINE: case CT::PT_ON_CIRCLE:
            if(Point(c.ptA, &a) && Whole(c.entityA, &b)) return fin("coincident", a, b, false, 0);
            break;
        case CT::HORIZONTAL: case CT::VERTICAL: {
            const char *n = (c.type == CT::HORIZONTAL) ? "horizontal" : "vertical";
            if(c.entityA.v && Whole(c.entityA, &a)) return fin(n, a, "", false, 0);
            if(Point(c.ptA, &a) && Point(c.ptB, &b)) return fin(n, a, b, false, 0);
            break;
        }
        case CT::PARALLEL: case CT::PERPENDICULAR:
            if(Whole(c.entityA, &a) && Whole(c.entityB, &b))
                return fin(c.type == CT::PARALLEL ? "parallel" : "perpendicular", a, b, false, 0);
            break;
        case CT::EQUAL_LENGTH_LINES: case CT::EQUAL_RADIUS:
            if(Whole(c.entityA, &a) && Whole(c.entityB, &b)) return fin("equal", a, b, false, 0);
            break;
        case CT::PT_PT_DISTANCE:
            if(c.valA > 0 && Point(c.ptA, &a) && Point(c.ptB, &b)) return fin("distance", a, b, true, c.valA);
            break;
        case CT::PT_LINE_DISTANCE:
            // signed in SolveSpace; the side is taken from the solved geometry on re-import
            if(std::fabs(c.valA) > 0 && Point(c.ptA, &a) && Whole(c.entityA, &b))
                return fin("distance", a, b, true, std::fabs(c.valA));
            break;
        case CT::PROJ_PT_DISTANCE: {
            auto h = helperAxis.find(c.entityA.request().v);
            // the builder stores (b, a) to get b - a, so swap back
            if(c.entityA.v && h != helperAxis.end() && Point(c.ptB, &a) && Point(c.ptA, &b))
                return fin(h->second == 0 ? "distance_x" : "distance_y", a, b, true, c.valA);
            break;
        }
        case CT::DIAMETER:
            if(c.valA > 0 && Whole(c.entityA, &a)) return fin("diameter", a, "", true, c.valA);
            break;
        case CT::ANGLE:
            if(!c.other && Whole(c.entityA, &a) && Whole(c.entityB, &b)) return fin("angle", a, b, true, c.valA);
            break;
        case CT::AT_MIDPOINT:
            if(Point(c.ptA, &a) && Whole(c.entityA, &b)) return fin("midpoint", a, b, false, 0);
            break;
        case CT::WHERE_DRAGGED:
            if(Point(c.ptA, &a)) return fin("fix", a, "", false, 0);
            break;
        default: break;
    }
    return Unsupported("it uses a constraint that the assistant cannot represent (type " +
                       std::to_string((int)c.type) + ")");
}

bool Exporter::ExportBody(const BodyInfo &t, std::string *out) {
    sketch = t.sketch;
    originPt  = sketch.entity(2);
    originPt2 = (t.axis == 0 && t.offset == 0) ? Request::HREQUEST_REFERENCE_XY.entity(1) : originPt;
    FindHelpers();

    std::string ents, cons;
    for(Request &r : SK.request) {
        if(r.group != sketch || helperAxis.count(r.h.v)) continue;
        std::string id, o;
        if(r.workplane != SK.GetGroup(sketch)->activeWorkplane) { Unsupported("an entity lies in another workplane"); break; }
        if(r.type == Request::Type::LINE_SEGMENT) {
            id = "L" + std::to_string(++nl); kinds[r.h.v] = 'L';
            o = "{\"id\":\"" + id + "\",\"type\":\"line\",\"p1\":" + Pt(r.h.entity(1)) + ",\"p2\":" + Pt(r.h.entity(2));
        } else if(r.type == Request::Type::CIRCLE) {
            id = "C" + std::to_string(++nc); kinds[r.h.v] = 'C';
            o = "{\"id\":\"" + id + "\",\"type\":\"circle\",\"center\":" + Pt(r.h.entity(1)) +
                ",\"r\":" + Num9(SK.GetEntity(r.h.entity(64))->DistanceGetNum());
        } else if(r.type == Request::Type::ARC_OF_CIRCLE) {
            id = "A" + std::to_string(++na); kinds[r.h.v] = 'A';
            o = "{\"id\":\"" + id + "\",\"type\":\"arc\",\"center\":" + Pt(r.h.entity(1)) + ",\"p1\":" +
                Pt(r.h.entity(2)) + ",\"p2\":" + Pt(r.h.entity(3));
        } else {
            Unsupported("it contains an entity type the assistant cannot represent (request type " +
                        std::to_string((int)r.type) + ")");
            break;
        }
        if(r.construction) o += ",\"construction\":true";
        ids[r.h.v] = id;
        ents += (ents.empty() ? "" : ",") + o + "}";
    }
    if(why.empty()) {
        for(Constraint &c : SK.constraint) {
            if(c.group != sketch) continue;
            // constraints that only serve a hidden axis helper
            hEntity refs[4] = {c.ptA, c.ptB, c.entityA, c.entityB};
            bool onHelper = false;
            for(hEntity e : refs)
                if(e.v && e.isFromRequest() && helperAxis.count(e.request().v) &&
                   c.type != Constraint::Type::PROJ_PT_DISTANCE) onHelper = true;
            if(onHelper) continue;
            std::string o;
            if(!ExportConstraint(c, &o)) break;
            cons += (cons.empty() ? "" : ",") + o;
        }
    }
    if(!why.empty()) return false;

    static const char *planes[3] = {"XY", "XZ", "YZ"};
    std::string j = "{";
    if(t.axis != 0 || t.offset != 0) {
        j += std::string("\"plane\":\"") + planes[t.axis] + "\",";
        if(t.offset != 0) j += "\"offset\":" + Num9(t.offset) + ",";
    }
    j += "\"entities\":[" + ents + "],\"constraints\":[" + cons + "]";
    if(t.haveExtrude) {
        Group *eg = SK.GetGroup(t.extrude);
        double depth = eg->ExtrusionGetVector().Magnitude() * 2;
        j += ",\"extrude\":{\"depth\":" + Num9(depth);
        if(eg->subtype == Group::Subtype::TWO_SIDED) j += ",\"symmetric\":true";
        if(eg->meshCombine == Group::CombineAs::DIFFERENCE) j += ",\"mode\":\"cut\"";
        j += "}";
    }
    *out = j + "}";
    return true;
}

static std::string AxisName(const Vector &v) {
    struct A { const char *n; Vector d; } as[6] = {
        {"+X", Vector::From(1, 0, 0)}, {"-X", Vector::From(-1, 0, 0)}, {"+Y", Vector::From(0, 1, 0)},
        {"-Y", Vector::From(0, -1, 0)}, {"+Z", Vector::From(0, 0, 1)}, {"-Z", Vector::From(0, 0, -1)}};
    for(const A &a : as) if(v.Dot(a.d) > 0.9995) return a.n;
    return "";
}

// What the user sees and has selected, in the vocabulary of the exported JSON.
std::string Exporter::EditorState(const std::vector<BodyInfo> &used) {
    std::string sel;
    int other = 0, nConstraints = 0, solid = 0;
    std::set<std::string> seen;
    for(GraphicsWindow::Selection &s : SS.GW.selection) {
        if(s.constraint.v) { nConstraints++; continue; }
        if(!s.entity.v) continue;
        std::string name;
        bool found = Whole(s.entity, &name) || Point(s.entity, &name);
        if(!found) {
            // A face, edge or point of the extruded solid: report the sketch item it comes from.
            Group *g = SK.GetGroup(s.entity.group());
            if(g && g->type == Group::Type::EXTRUDE) {
                for(auto &kv : g->remap) {
                    if(g->h.entity(kv.second.v) != s.entity) continue;
                    if(Whole(kv.first.input, &name) || Point(kv.first.input, &name)) { found = true; solid++; }
                    break;
                }
            }
        }
        if(!found) { other++; continue; }
        if(seen.insert(name).second) sel += (sel.empty() ? "" : ",") + JsonEscape(name);
    }
    Vector right = SS.GW.projRight, up = SS.GW.projUp, toViewer = right.Cross(up);
    std::string r = AxisName(right), u = AxisName(up), t = AxisName(toViewer), vname = "free";
    if(!t.empty()) {
        vname = t == "+Z" ? "top" : t == "-Z" ? "bottom" : t == "-Y" ? "front" : t == "+Y" ? "back"
              : t == "+X" ? "right" : "left";
    }
    auto vec = [](const Vector &v) {
        return "[" + Num9(std::round(v.x * 100) / 100) + "," + Num9(std::round(v.y * 100) / 100) + "," +
               Num9(std::round(v.z * 100) / 100) + "]";
    };
    std::string j = "{\"selected\":[" + sel + "]";
    if(solid) j += ",\"selected_on_solid\":" + std::to_string(solid);
    if(other) j += ",\"selected_other\":" + std::to_string(other);
    if(nConstraints) j += ",\"selected_constraints\":" + std::to_string(nConstraints);
    j += ",\"view\":{\"name\":\"" + vname + "\",\"screen_right\":" +
         (r.empty() ? vec(right) : "\"" + r + "\"") + ",\"screen_up\":" +
         (u.empty() ? vec(up) : "\"" + u + "\"") + "}";
    Group *ag = SK.GetGroup(SS.GW.activeGroup);
    if(ag && ag->type == Group::Type::DRAWING_WORKPLANE) {
        for(size_t i = 0; i < used.size(); i++) {
            if(used[i].sketch == ag->h) {
                static const char *planes[3] = {"XY", "XZ", "YZ"};
                j += std::string(",\"drawing_on\":{\"plane\":\"") + planes[used[i].axis] + "\",\"offset\":" +
                     Num9(used[i].offset) + ",\"body\":" + std::to_string(i) + "}";
            }
        }
        j += ",\"free_dof\":" + std::to_string(ag->solved.dof);
    }
    return j + "}";
}

bool Exporter::Export() {
    std::vector<BodyInfo> bodies;
    if(!FindBodies(&bodies, &why)) { why = "Cannot edit the current document: " + why + "."; return false; }
    SS.GenerateAll(SolveSpaceUI::Generate::ALL);

    // Empty sketch groups (the untouched default one) are not bodies; a blank document is one empty body.
    std::vector<BodyInfo> used;
    for(const BodyInfo &b : bodies) {
        bool empty = !b.haveExtrude;
        for(Request &r : SK.request) if(r.group == b.sketch) empty = false;
        if(!empty) used.push_back(b);
    }
    if(used.empty()) used.push_back(bodies.empty() ? BodyInfo() : bodies[0]);
    if(bodies.empty()) { why = "Cannot edit the current document: no sketch group."; return false; }

    std::vector<std::string> parts;
    for(const BodyInfo &b : used) {
        std::string p;
        if(!ExportBody(b, &p)) { why = "Cannot edit the current sketch: " + why + "."; return false; }
        parts.push_back(p);
    }
    state = EditorState(used);
    if(parts.size() == 1) { json = parts[0]; return true; }
    json = "{";
    if(SolidPieces().size() > 1) json += "\"allow_disconnected\":true,";   // keeps a rebuild free of warnings
    json += "\"bodies\":[";
    for(size_t i = 0; i < parts.size(); i++) json += (i ? "," : "") + parts[i];
    json += "]}";
    return true;
}

bool ReadTextFile(const std::string &path, std::string *out) {
    std::ifstream f(path, std::ios::binary);
    if(!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    *out = ss.str();
    return true;
}

AiReport gLastReport;

void SetReport(Status st, const std::string &text, const Builder *b) {
    AiReport r;
    r.status = (st == Status::OK) ? "ok" : (st == Status::SOFT) ? "incomplete" : "failed";
    r.text = text;
    if(b) {
        r.dof = b->dof; r.solid = b->solid; r.volume = b->volume;
        for(int i = 0; i < 3; i++) r.bbox[i] = b->bbox[i];
    }
    gLastReport = r;
}

Status BuildFromText(const std::string &jsonText, std::string *report, bool inPlace = false) {
    Json root; std::string perr;
    if(!JsonParser(jsonText).Parse(&root, &perr)) {
        *report = "Invalid JSON: " + perr + ". Answer with one valid JSON object only.";
        SetReport(Status::HARD, *report, nullptr);
        return Status::HARD;
    }
    Builder b;
    Status st = b.Build(root, inPlace);
    *report = b.report;
    SetReport(st, *report, &b);
    return st;
}

bool Save(const std::string &outPath) {
    Platform::Path out = Platform::Path::From(outPath).Expand(/*fromCurrentDirectory=*/true);
    SS.exportMode = true;
    return SS.SaveToFile(out);
}

} // namespace

//-----------------------------------------------------------------------------
// Public API
//-----------------------------------------------------------------------------
bool AiExportSketch(std::string *json, std::string *why, std::string *editorState) {
    Exporter e;
    if(!e.Export()) { *why = e.why; return false; }
    if(editorState) *editorState = e.state;
    if(e.json.find("\"entities\":[]") != std::string::npos) *json = "";   // blank document
    else *json = e.json;
    return true;
}

const AiReport &AiLastReport() { return gLastReport; }

std::string AiReportToJson(const AiReport &r) {
    char num[64];
    std::string j = "{\"status\":" + JsonEscape(r.status);
    j += ",\"dof\":" + std::to_string(r.dof);
    j += std::string(",\"solid\":") + (r.solid ? "true" : "false");
    snprintf(num, sizeof num, "%.9g,%.9g,%.9g", r.bbox[0], r.bbox[1], r.bbox[2]);
    j += std::string(",\"bbox\":[") + num + "]";
    snprintf(num, sizeof num, "%.9g", r.volume);
    j += std::string(",\"volume\":") + num;
    j += ",\"report\":" + JsonEscape(r.text) + "}";
    return j;
}

namespace {
// Loads an existing document for editing and describes it. Done again for every attempt,
// because a failed in-place rebuild leaves the command line tool's document half changed.
bool LoadForEdit(const std::string &path, std::string *currentJson) {
    SS.Init();
    Platform::Path p = Platform::Path::From(path).Expand(/*fromCurrentDirectory=*/true);
    if(!SS.LoadFromFile(p)) { fprintf(stderr, "Cannot load '%s'\n", path.c_str()); return false; }
    SS.AfterNewFile();
    std::string why;
    if(!AiExportSketch(currentJson, &why)) {
        fprintf(stderr, "%s\n", why.c_str());
        SetReport(Status::HARD, why, nullptr);
        return false;
    }
    return true;
}
} // namespace

bool AiBuildFromJson(const std::string &json, std::string *report) {
    return BuildFromText(json, report) == Status::OK;
}

bool AiRunFromJsonFile(const std::string &jsonPath, const std::string &outPath,
                       const std::string &editFile) {
    std::string text, report;
    if(!ReadTextFile(jsonPath, &text)) {
        fprintf(stderr, "Cannot read '%s'\n", jsonPath.c_str());
        SetReport(Status::HARD, "cannot read " + jsonPath, nullptr);
        return false;
    }
    if(editFile.empty()) SS.Init();
    else { std::string cur; if(!LoadForEdit(editFile, &cur)) return false; }
    Status st = BuildFromText(ExtractJson(text), &report, !editFile.empty());
    fprintf(stderr, "%s\n", report.c_str());
    if(st == Status::HARD) return false;
    return Save(outPath);
}

static bool g_reviewSatisfied = false;
static std::string g_reviewNote;

// An answer to a "build only this step" request is a whole sketch or a list of bodies. To add it
// to an existing part it becomes a patch ("add_body" for every body).
static std::string WrapAsPatch(const std::string &json) {
    Json j; std::string e;
    if(!JsonParser(json).Parse(&j, &e) || j.t != Json::OBJ || j.Get("patch")) return json;
    Json ops; ops.t = Json::ARR;
    auto addOp = [&](const Json &body) {
        Json op; op.t = Json::OBJ;
        JSet(&op, "op", JStr("add_body"));
        JSet(&op, "body", body);
        ops.a.push_back(op);
    };
    const Json *bodies = j.Get("bodies");
    if(bodies && bodies->t == Json::ARR) { for(const Json &b : bodies->a) addOp(b); }
    else if(j.Get("entities")) addOp(j);
    else return json;
    Json out; out.t = Json::OBJ;
    JSet(&out, "patch", ops);
    return JsonDump(out);
}

bool AiRun(const std::string &prompt, const AiOptions &optIn, const std::string &outPath,
           const std::string &editFile) {
    AiOptions opt = optIn;
    auto fail = [&](const std::string &why) {
        fprintf(stderr, "[ai] %s\n", why.c_str());
        SetReport(Status::HARD, why, nullptr);   // agents read this from --report-json
        return false;
    };
    AiPrompt pr;
    if(!opt.promptFile.empty()) {
        std::string perr;
        if(!AiLoadPrompt(opt.promptFile, &pr, &perr)) return fail(perr);
    }
    const bool editing = !editFile.empty();
    std::string current;
    if(editing) { if(!LoadForEdit(editFile, &current)) return false; }
    else SS.Init();
    if(opt.reviewing) {
        std::string ierr;
        opt.reviewText.clear(); opt.reviewImages.clear();
        if(!InspectImpl(opt, &opt.reviewText, &opt.reviewImages, &ierr)) return fail("cannot inspect the result: " + ierr);
    }

    AiPlan plan;
    std::string perr;
    if(!AiPlanMessages(opt, prompt, current, opt.promptFile.empty() ? nullptr : &pr, &plan, &perr))
        return fail(perr);
    fprintf(stderr, "[ai] %s\n", plan.note.c_str());
    opt.maxOutputTokens = plan.outputTokens;
    std::vector<AiChatMessage> msgs = plan.msgs;
    const size_t keep = msgs.size();      // the request itself; corrections are re-added after it
    std::string softJson;
    AiLoopGuard guard;

    for(int attempt = 0; attempt <= opt.retries; attempt++) {
        std::string err;
        auto note = [](const std::string &m) { fprintf(stderr, "[ai] %s\n", m.c_str()); };
        std::vector<ChatMsg> cm;
        for(const AiChatMessage &m : msgs) cm.push_back({m.role, m.content});

        // Ask once, or many times at once (--samples): the answers are tried in turn.
        std::vector<std::string> replies;
        bool fromPrefetch = false;
        if(attempt == 0 && !opt.prefetched.empty()) {
            replies.push_back(opt.prefetched);
            fromPrefetch = true;
            fprintf(stderr, "[ai] using the answer that was asked for in parallel\n");
        } else if(opt.samples > 1) {
            fprintf(stderr, "[ai] asking %s (%s) %d times at once, attempt %d/%d ...\n", opt.model.c_str(),
                    opt.endpoint.c_str(), opt.samples, attempt + 1, opt.retries + 1);
            std::vector<std::vector<ChatMsg>> jobs(opt.samples, cm);
            int got = LlmChatMany(opt, jobs, true, &replies, &err, nullptr, note);
            fprintf(stderr, "[ai] %d of %d answers came back\n", got, opt.samples);
            if(got == 0) replies.clear();
        } else {
            fprintf(stderr, "[ai] asking %s (%s), attempt %d/%d ...\n", opt.model.c_str(),
                    opt.endpoint.c_str(), attempt + 1, opt.retries + 1);
            std::string reply;
            if(LlmChat(opt, cm, &reply, &err, nullptr, note)) replies.push_back(reply);
        }
        if(replies.empty()) {
            // The server says the request does not fit: switch to a smaller prompt.
            if(AiLooksLikeContextOverflow(err) && opt.promptFile.empty() && optIn.profile == "auto" &&
               (plan.profile == "full" || plan.profile == "compact")) {
                const char *next = plan.profile == "full" ? "compact" : "micro";
                fprintf(stderr, "[ai] the server rejected the request as too large; using the %s prompt\n", next);
                opt.profile = next;
                AiPlan p2; std::string e2;
                if(!AiPlanMessages(opt, prompt, current, nullptr, &p2, &e2)) return fail(e2);
                plan = p2; opt.maxOutputTokens = plan.outputTokens;
                msgs = plan.msgs; attempt--;
                continue;
            }
            if(opt.schema == "on" && (err.find("HTTP 400") != std::string::npos || err.find("HTTP 422") != std::string::npos)) {
                fprintf(stderr, "[ai] the server does not accept a JSON schema; going on without --schema\n");
                opt.schema = "off"; attempt--;
                continue;
            }
            return fail("LLM error: " + err);
        }

        // Review round: the samples vote ("satisfied" against corrections). A clear majority needs
        // no building at all.
        int satisfied = 0; std::string satNote;
        const AiReport reportBefore = gLastReport;
        if(opt.reviewing) {
            for(const std::string &r : replies) { std::string nn; if(IsSatisfiedImpl(r, &nn)) { satisfied++; satNote = nn; } }
            if(satisfied * 2 > (int)replies.size()) {
                g_reviewSatisfied = true; g_reviewNote = satNote;
                fprintf(stderr, "[ai] review: satisfied (%d of %d)%s%s\n", satisfied, (int)replies.size(), satNote.empty() ? "" : " - ", satNote.c_str());
                return true;
            }
            satisfied = 0;
        }
        // Every usable answer is built; the best one wins (OK before incomplete before failed, then
        // the order of arrival). The document ends up holding the last one built, so the winner is
        // built again when it was not the last.
        struct Cand { std::string reply, json, report; Status st = Status::HARD; bool built = false; };
        std::vector<Cand> cands;
        std::set<std::string> sameAsker;                 // identical samples are built once
        int builtCount = 0, lastBuilt = -1;
        for(const std::string &r : replies) {
            if(opt.reviewing && IsSatisfiedImpl(r, &satNote)) { satisfied++; continue; }
            if(replies.size() > 1 && !sameAsker.insert(AiLoopGuard::Canon(r)).second) continue;
            Cand c; c.reply = r; c.json = ExtractJson(r);
            if(editing && fromPrefetch) c.json = WrapAsPatch(c.json);
            std::string unused;
            if(editing && (attempt > 0 || builtCount > 0) && !LoadForEdit(editFile, &unused)) return false;
            c.st = BuildFromText(c.json, &c.report, editing);
            c.built = true; lastBuilt = (int)cands.size(); builtCount++;
            if(replies.size() > 1) fprintf(stderr, "[ai] answer %d: %s\n", (int)cands.size() + 1, c.report.substr(0, 160).c_str());
            cands.push_back(c);
            if(c.st == Status::OK && !opt.reviewing && replies.size() == 1) break;
        }
        int best = -1, okCount = 0;
        for(int i = 0; i < (int)cands.size(); i++) {
            if(cands[i].st == Status::OK) okCount++;
            if(best < 0 || (int)cands[i].st < (int)cands[best].st) best = i;   // Status: OK < SOFT < HARD
        }
        if(opt.reviewing && satisfied > 0 && satisfied > okCount) {
            gLastReport = reportBefore;          // the corrections that were tried are not kept
            g_reviewSatisfied = true; g_reviewNote = satNote;
            fprintf(stderr, "[ai] review: satisfied%s%s\n", satNote.empty() ? "" : " - ", satNote.c_str());
            return true;
        }
        if(best < 0) {      // nothing usable at all (e.g. all answers failed to parse as anything)
            AiAddCorrection(&msgs, keep, replies[0], "the answer has no JSON object", opt);
            continue;
        }
        if(replies.size() > 1)
            fprintf(stderr, "[ai] %d answers built ok; using answer %d\n", okCount, best + 1);
        const Cand &win = cands[best];
        Status st = win.st;
        std::string report = win.report;
        if(best != lastBuilt && st != Status::HARD) {      // the document holds another answer: build the winner again
            std::string unused2, r2;
            if(editing && !LoadForEdit(editFile, &unused2)) return false;
            BuildFromText(win.json, &r2, editing);
        }
        if(replies.size() == 1) fprintf(stderr, "[ai] %s\n", report.c_str());

        if(st == Status::OK || (st == Status::SOFT && attempt == opt.retries)) {
            if(!opt.dumpJson.empty()) { std::ofstream(opt.dumpJson) << win.json << "\n"; }
            return Save(outPath);
        }
        if(st == Status::SOFT) softJson = win.json;
        std::string hint = guard.OnRejected(win.reply, report, &opt);
        if(guard.GiveUp()) {
            fprintf(stderr, "[ai] loop detected: %s; no more rounds.\n", guard.Why().c_str());
            break;
        }
        if(!hint.empty()) { fprintf(stderr, "[ai] loop guard: %s\n", hint.c_str()); report += "\n" + hint; }
        AiAddCorrection(&msgs, keep, win.reply, report, opt);
    }
    if(!softJson.empty()) {
        std::string report, unused;
        fprintf(stderr, "[ai] giving up on a perfect result; saving the last usable attempt.\n");
        if(editing && !LoadForEdit(editFile, &unused)) return false;
        BuildFromText(softJson, &report, editing);
        if(!opt.dumpJson.empty()) { std::ofstream(opt.dumpJson) << softJson << "\n"; }
        return Save(outPath);
    }
    fprintf(stderr, "[ai] no valid model after %d attempts; nothing written.\n", opt.retries + 1);
    return false;
}

//-----------------------------------------------------------------------------
// Planner: a big request is split into small steps; every step is one normal request
// that edits the part built so far (so a small context window only ever holds one step).
//-----------------------------------------------------------------------------
static std::string BuildOutline(const std::string &currentJson, const AiOptions &opt);
static int MessageTokens(const std::vector<AiChatMessage> &m);

static const char *PLANNER_PROMPT = R"PLAN(You split a request for a 3D part into short building steps. The part is built from boxes and extruded 2D shapes on the planes XY, XZ and YZ (rectangles, circles, slots, plates, bars, holes cut through). Another model builds each step later, seeing only the part so far and that one step.

Answer with JSON only: {"steps":["...","..."]}. 2 to 12 steps.
- Every step is one sentence that is complete by itself: it names the shape, all sizes in mm and its exact place in world coordinates (x, y, z ranges), for example "Add a tabletop: box from x=0..1200, y=0..600, z=700..730".
- Decide all sizes and positions yourself and keep them consistent between steps; parts that join must overlap by 1 mm.
- Make the first step the biggest main body, then add features (legs, ribs, holes, cuts) one kind per step. Identical copies in a row (4 legs, 6 holes) are ONE step.
- No explanations, no code fences.)PLAN";

static bool ParseSteps(const std::string &reply, int maxSteps, std::vector<std::string> *steps, std::string *err) {
    Json j; std::string pe;
    if(!JsonParser(ExtractJson(reply)).Parse(&j, &pe) || j.t != Json::OBJ) { *err = "the plan is not a JSON object"; return false; }
    const Json *st = j.Get("steps");
    if(!st || st->t != Json::ARR || st->a.empty()) { *err = "the plan needs a non-empty \"steps\" array"; return false; }
    if((int)st->a.size() > maxSteps) { *err = "the plan has more than " + std::to_string(maxSteps) + " steps; make fewer, bigger steps"; return false; }
    for(const Json &x : st->a) {
        if(x.t != Json::STR || x.s.empty() || x.s.size() > 600) { *err = "every step must be a text of 1 to 600 characters"; return false; }
        steps->push_back(x.s);
    }
    return true;
}

bool AiRunPlanned(const std::string &prompt, const AiOptions &optIn, const std::string &outPath,
                  const std::string &editFile) {
    AiOptions opt = optIn;
    auto fail = [&](const std::string &why) {
        fprintf(stderr, "[ai] %s\n", why.c_str());
        SetReport(Status::HARD, why, nullptr);
        return false;
    };
    std::string existing;
    if(!editFile.empty()) {
        std::string cur;
        if(!LoadForEdit(editFile, &cur)) return false;
        AiOptions o2 = opt; o2.editorState.clear();
        if(!cur.empty()) existing = BuildOutline(cur, o2);
    }
    std::vector<AiChatMessage> msgs = {
        {"system", PLANNER_PROMPT},
        {"user", "request: " + prompt + "\nexisting_part: " + (existing.empty() ? std::string("none") : existing)}};
    const int planOut = opt.contextTokens > 0 ? std::max(256, std::min(1200, opt.contextTokens / 3)) : 1200;
    int need = MessageTokens(msgs) + planOut;
    if(opt.contextTokens > 0 && need > opt.contextTokens && !existing.empty()) {
        // Compaction: plan without a look at the existing part.
        msgs[1].content = "request: " + prompt + "\nexisting_part: (left out, it does not fit)";
        fprintf(stderr, "[ai] the planner request is too big; planning without the existing part\n");
        need = MessageTokens(msgs) + planOut;
    }
    if(opt.contextTokens > 0 && need > opt.contextTokens)
        return fail(ssprintf("The planner request needs about %d tokens but the context window is %d (--context).", need, opt.contextTokens));
    std::vector<std::string> steps;
    AiOptions po = opt; po.maxOutputTokens = planOut; po.schemaJson = STEPS_SCHEMA;
    std::string lastErr;
    AiLoopGuard planGuard;
    for(int attempt = 0; attempt <= opt.retries && steps.empty(); attempt++) {
        std::string reply, err;
        fprintf(stderr, "[ai] planning (attempt %d/%d) ...\n", attempt + 1, opt.retries + 1);
        std::vector<ChatMsg> cm;
        for(const AiChatMessage &m : msgs) cm.push_back({m.role, m.content});
        if(!LlmChat(po, cm, &reply, &err, nullptr, [](const std::string &m) { fprintf(stderr, "[ai] %s\n", m.c_str()); }))
        {
            if(po.schema == "on" && (err.find("HTTP 400") != std::string::npos || err.find("HTTP 422") != std::string::npos)) {
                fprintf(stderr, "[ai] the server does not accept a JSON schema; going on without --schema\n");
                po.schema = "off"; opt.schema = "off"; attempt--;
                continue;
            }
            return fail("LLM error while planning: " + err);
        }
        std::string e2;
        if(!ParseSteps(reply, 12, &steps, &e2)) {
            lastErr = e2; steps.clear();
            msgs.resize(2);
            msgs.push_back({"assistant", reply.size() < 1500 ? reply : std::string("(too long)")});
            std::string hint = planGuard.OnRejected(reply, e2, &po);
            if(planGuard.GiveUp()) { lastErr = e2 + " (" + planGuard.Why() + ")"; break; }
            msgs.push_back({"user", "The plan was rejected: " + e2 + ". " + hint + " Answer with the corrected JSON only."});
        }
    }
    if(steps.empty()) return fail("The planner gave no usable plan: " + lastErr);
    {   // the same step twice would build the same body twice
        std::vector<std::string> uniq; std::set<std::string> seen;
        for(const std::string &st : steps) {
            std::string k;
            for(char c : st) if(!isspace((unsigned char)c)) k += (char)tolower((unsigned char)c);
            if(seen.insert(k).second) uniq.push_back(st);
        }
        if(uniq.size() != steps.size()) fprintf(stderr, "[ai] plan: %d duplicate step(s) removed\n", (int)(steps.size() - uniq.size()));
        steps = uniq;
    }
    fprintf(stderr, "[ai] plan: %d steps\n", (int)steps.size());
    for(size_t i = 0; i < steps.size(); i++) fprintf(stderr, "[ai]   %d. %s\n", (int)i + 1, steps[i].c_str());

    // A server that serves many connections at once: ask for every step now (each as a stand-alone
    // body, the plan has all positions in world coordinates), then build them one after the other.
    // A step whose answer does not build is asked again the normal way, on the part built so far.
    std::vector<std::string> pre(steps.size());
    if(opt.parallelSteps == "on" && steps.size() > 1 && opt.promptFile.empty() && opt.parallel > 1) {
        std::vector<std::vector<ChatMsg>> jobs; std::vector<size_t> which;
        std::string whole;
        if(opt.contextTokens <= 0 || opt.contextTokens >= 6000)
            for(size_t k = 0; k < steps.size(); k++) whole += "\n" + std::to_string(k + 1) + ". " + steps[k];
        int outTokens = 0;
        for(size_t i = 0; i < steps.size(); i++) {
            std::string d = "Build ONLY this one step of a bigger part. The other steps are built separately and added "
                            "later, so do not draw them. Use exactly the positions and sizes given.\nStep: " + steps[i];
            if(!whole.empty()) d += "\nThe whole part, for orientation only:" + whole;
            AiOptions so = opt; so.editorState.clear();
            AiPlan p; std::string e;
            if(!AiPlanMessages(so, d, "", nullptr, &p, &e)) continue;
            std::vector<ChatMsg> cm;
            for(const AiChatMessage &m : p.msgs) cm.push_back({m.role, m.content});
            jobs.push_back(cm); which.push_back(i);
            outTokens = std::max(outTokens, p.outputTokens);
        }
        if(jobs.size() > 1) {
            fprintf(stderr, "[ai] asking for %d steps at once (up to %d in parallel) ...\n", (int)jobs.size(), opt.parallel);
            AiOptions po2 = opt; po2.maxOutputTokens = outTokens;
            std::vector<std::string> got; std::string e1;
            LlmChatMany(po2, jobs, false, &got, &e1, nullptr, [](const std::string &m) { fprintf(stderr, "[ai] %s\n", m.c_str()); });
            for(size_t k = 0; k < which.size(); k++) pre[which[k]] = got[k];
        }
    }

    std::string from = editFile;
    for(size_t i = 0; i < steps.size(); i++) {
        fprintf(stderr, "[ai] step %d/%d\n", (int)i + 1, (int)steps.size());
        AiOptions so = opt;
        so.prefetched = pre[i];
        if(i > 0) so.editorState.clear();
        std::string sp = steps[i];
        bool ok = AiRun(sp, so, outPath, from);
        if(!ok) {
            AiReport r = AiLastReport();
            return fail(ssprintf("step %d of %d failed (\"%s\"): %s", (int)i + 1, (int)steps.size(), steps[i].c_str(), r.text.c_str()) +
                        (i > 0 ? ssprintf(" The first %d steps are saved in the output file.", (int)i) : std::string()));
        }
        from = outPath;
    }
    return true;
}

bool AiRunPlanned(const std::string &prompt, const AiOptions &optIn, const std::string &outPath,
                  const std::string &editFile);

// A run followed by up to opt.review rounds in which the model looks at the result and either
// is satisfied or corrects it. A failed round keeps the last good result.
static bool AiRunReviewed(const std::string &prompt, const AiOptions &opt, const std::string &outPath,
                          const std::string &editFile, bool planned) {
    bool ok = planned ? AiRunPlanned(prompt, opt, outPath, editFile) : AiRun(prompt, opt, outPath, editFile);
    if(!ok || opt.review <= 0) return ok;
    AiLoopGuard loops;                         // a review that goes back to an earlier result is a loop
    { std::string st, why; if(AiExportSketch(&st, &why)) loops.SeenState(st); }
    for(int i = 1; i <= opt.review; i++) {
        AiOptions o = opt;
        o.reviewing = true; o.editorState.clear();
        o.retries = std::min(o.retries, 1);
        AiReport before = gLastReport;
        g_reviewSatisfied = false;
        fprintf(stderr, "[ai] review round %d/%d\n", i, opt.review);
        if(!AiRun(prompt, o, outPath, outPath)) {
            fprintf(stderr, "[ai] review round %d failed; the result of the round before is kept.\n", i);
            gLastReport = before;
            return true;
        }
        if(g_reviewSatisfied) return true;
        std::string st, why;
        if(AiExportSketch(&st, &why) && loops.SeenState(st)) {
            fprintf(stderr, "[ai] loop detected: the review went back to an earlier result (or changed nothing); stopping.\n");
            return true;
        }
    }
    fprintf(stderr, "[ai] review: no more rounds; keeping the latest result.\n");
    return true;
}

bool AiCommand(const std::vector<std::string> &args) {
    AiOptions opt;
    std::string prompt, out, fromJson, reportJson, editFile;
    bool printSketch = false, planned = false;
    auto need = [&](size_t &i) -> const std::string & {
        static const std::string empty;
        if(i + 1 >= args.size()) { fprintf(stderr, "Missing value for %s\n", args[i].c_str()); return empty; }
        return args[++i];
    };
    for(size_t i = 2; i < args.size(); i++) {
        const std::string &a = args[i];
        if(a == "--prompt" || a == "-p") prompt = need(i);
        else if(a == "--output" || a == "-o") out = need(i);
        else if(a == "--model") opt.model = need(i);
        else if(a == "--endpoint") opt.endpoint = need(i);
        else if(a == "--api-key") opt.apiKey = need(i);
        else if(a == "--api") opt.api = need(i);
        else if(a == "--temperature") opt.temperature = atof(need(i).c_str());
        else if(a == "--retries") opt.retries = atoi(need(i).c_str());
        else if(a == "--timeout") opt.timeoutSec = atoi(need(i).c_str());
        else if(a == "--dump-json") opt.dumpJson = need(i);
        else if(a == "--from-json") fromJson = need(i);
        else if(a == "--report-json") reportJson = need(i);
        else if(a == "--prompt-file") opt.promptFile = need(i);
        else if(a == "--http-retries") opt.httpRetries = atoi(need(i).c_str());
        else if(a == "--context") opt.contextTokens = std::max(0, atoi(need(i).c_str()));
        else if(a == "--prompt-profile") opt.profile = need(i);
        else if(a == "--editor-state") opt.editorState = need(i);
        else if(a == "--outline") {
            opt.outline = need(i);
            if(opt.outline != "auto" && opt.outline != "on" && opt.outline != "off") { fprintf(stderr, "--outline: auto, on or off.\n"); return false; }
        }
        else if(a == "--detail") {
            std::string v = need(i); size_t p = 0;
            while(p < v.size()) {
                size_t q = v.find(',', p); if(q == std::string::npos) q = v.size();
                opt.detail.push_back(atoi(v.substr(p, q - p).c_str())); p = q + 1;
            }
        }
        else if(a == "--max-parallel") opt.maxParallel = std::max(0, atoi(need(i).c_str()));
        else if(a == "--samples") opt.samples = std::max(1, std::min(16, atoi(need(i).c_str())));
        else if(a == "--parallel") opt.parallel = std::max(1, std::min(32, atoi(need(i).c_str())));
        else if(a == "--parallel-steps") {
            opt.parallelSteps = need(i);
            if(opt.parallelSteps != "on" && opt.parallelSteps != "off") { fprintf(stderr, "--parallel-steps: on or off.\n"); return false; }
        }
        else if(a == "--retry-delay") opt.retryDelayMs = std::max(1, atoi(need(i).c_str()));
        else if(a == "--edit") editFile = need(i);
        else if(a == "--print-sketch") printSketch = true;
        else if(a == "--plan") planned = true;
        else if(a == "--review") opt.review = std::min(8, std::max(0, atoi(need(i).c_str())));
        else if(a == "--vision") {
            opt.vision = need(i);
            if(opt.vision != "on" && opt.vision != "off") { fprintf(stderr, "--vision: on or off.\n"); return false; }
        }
        else if(a == "--schema") {
            opt.schema = need(i);
            if(opt.schema != "on" && opt.schema != "off") { fprintf(stderr, "--schema: on or off.\n"); return false; }
        }
        else if(a == "--examples") {
            opt.examples = need(i);
            if(opt.examples != "auto" && opt.examples != "all") { fprintf(stderr, "--examples: auto or all.\n"); return false; }
        }
        else { fprintf(stderr, "Unrecognized option '%s'.\n", a.c_str()); return false; }
    }
    if(printSketch) {
        std::string cur;
        if(editFile.empty()) { fprintf(stderr, "ai-sketch: --print-sketch needs --edit <file.slvs>.\n"); return false; }
        if(!LoadForEdit(editFile, &cur)) return false;
        printf("%s\n", cur.empty() ? "none" : cur.c_str());
        return true;
    }
    if(out.empty()) { fprintf(stderr, "ai-sketch: --output <file.slvs> is required.\n"); return false; }
    auto finish = [&](bool ok) {
        // Machine-readable summary of the last build, e.g. for scoring prompts.
        if(!reportJson.empty()) std::ofstream(reportJson) << AiReportToJson(AiLastReport()) << "\n";
        return ok;
    };
    if(!fromJson.empty()) return finish(AiRunFromJsonFile(fromJson, out, editFile));
    if(prompt.empty()) { fprintf(stderr, "ai-sketch: --prompt \"<description>\" is required.\n"); return false; }
    if(opt.profile != "auto" && opt.profile != "full" && opt.profile != "compact" && opt.profile != "micro") {
        fprintf(stderr, "ai-sketch: --prompt-profile must be auto, full, compact or micro.\n"); return false;
    }
    if(opt.api != "ollama" && opt.api != "openai") {
        fprintf(stderr, "ai-sketch: --api must be 'ollama' or 'openai'.\n"); return false;
    }
    if(opt.retries < 0 || opt.retries > 10) opt.retries = 3;
    if(!opt.editorState.empty()) {
        Json es; std::string perr;
        if(opt.editorState.size() > 4000 || !JsonParser(opt.editorState).Parse(&es, &perr) || es.t != Json::OBJ) {
            fprintf(stderr, "ai-sketch: --editor-state must be a JSON object of at most 4000 characters.\n");
            return false;
        }
    }
    return finish(AiRunReviewed(prompt, opt, out, editFile, planned));
}

//-----------------------------------------------------------------------------
// Helpers for the GUI (aigui.cpp)
//-----------------------------------------------------------------------------
// One user turn: the layout that the built-in prompt and any prompt file describe.
static std::string UserTurn(const std::string &description, const std::string &currentSketch,
                            const std::string &editorState = "", const std::string &review = "") {
    return "description: " + description + "\ncurrent_sketch: " +
           (currentSketch.empty() ? std::string("none") : currentSketch) +
           (editorState.empty() ? std::string() : "\neditor_state: " + editorState) +
           (review.empty() ? std::string() : "\nreview:\n" + review);
}

//-----------------------------------------------------------------------------
// Outline of a large part (replaces the full JSON in the request)
//-----------------------------------------------------------------------------
static std::string BuildOutline(const std::string &currentJson, const AiOptions &opt) {
    Json j; std::string pe;
    if(!JsonParser(currentJson).Parse(&j, &pe) || j.t != Json::OBJ) return "";
    std::vector<const Json *> bodies;
    if(const Json *b = j.Get("bodies")) for(const Json &x : b->a) bodies.push_back(&x);
    else bodies.push_back(&j);
    // bodies that the selection points into, plus the ones asked for
    std::set<int> detail(opt.detail.begin(), opt.detail.end());
    Json st; std::string e2;
    if(!opt.editorState.empty() && JsonParser(opt.editorState).Parse(&st, &e2)) {
        if(const Json *sel = st.Get("selected")) {
            for(const Json &id : sel->a) {
                std::string want = id.s.substr(0, id.s.find('.'));
                for(size_t i = 0; i < bodies.size(); i++) {
                    const Json *es = bodies[i]->Get("entities");
                    if(es) for(const Json &en : es->a) {
                        const Json *eid = en.Get("id");
                        if(eid && eid->s == want) detail.insert((int)i);
                    }
                }
            }
        }
    }
    std::string out = "{\"outline\":true,\"bodies\":[";
    for(size_t i = 0; i < bodies.size(); i++) {
        const Json &b = *bodies[i];
        const Json *pl = b.Get("plane"), *of = b.Get("offset"), *ex = b.Get("extrude"), *es = b.Get("entities"),
                   *cs = b.Get("constraints");
        std::string plane = pl && pl->t == Json::STR ? pl->s : "XY";
        double off = of && of->IsNum() ? of->n : 0;
        int nl = 0, nc = 0, na = 0, nr = 0;
        double lo[2] = {1e30, 1e30}, hi[2] = {-1e30, -1e30};
        auto pt = [&](const Json *p, double r) {
            if(!p || p->t != Json::ARR || p->a.size() != 2) return;
            for(int k = 0; k < 2; k++) { lo[k] = std::min(lo[k], p->a[k].n - r); hi[k] = std::max(hi[k], p->a[k].n + r); }
        };
        if(es) for(const Json &en : es->a) {
            const Json *t = en.Get("type"); std::string ty = t ? t->s : "";
            if(ty == "line") { nl++; pt(en.Get("p1"), 0); pt(en.Get("p2"), 0); }
            else if(ty == "circle") { nc++; const Json *r = en.Get("r"); pt(en.Get("center"), r && r->IsNum() ? r->n : 0); }
            else if(ty == "arc") { na++; pt(en.Get("p1"), 0); pt(en.Get("p2"), 0); }
            else if(ty == "rectangle") { nr++; pt(en.Get("p1"), 0); pt(en.Get("p2"), 0); }
        }
        std::string o = "{\"i\":" + std::to_string(i) + ",\"plane\":\"" + plane + "\"";
        if(off != 0) o += ",\"offset\":" + Num9(off);
        double depth = 0; bool sym = false, cut = false;
        if(ex && ex->t == Json::OBJ) {
            const Json *d = ex->Get("depth"), *sy = ex->Get("symmetric"), *md = ex->Get("mode");
            if(d && d->IsNum()) depth = d->n;
            sym = sy && sy->b; cut = md && md->s == "cut";
            o += ",\"extrude\":{\"depth\":" + Num9(depth) + (sym ? ",\"symmetric\":true" : "") + (cut ? ",\"mode\":\"cut\"" : "") + "}";
        }
        std::string cnt;
        auto add = [&](int n, const char *nm) { if(n) cnt += (cnt.empty() ? "" : ", ") + std::to_string(n) + " " + nm; };
        add(nl, "lines"); add(nr, "rectangles"); add(nc, "circles"); add(na, "arcs");
        o += ",\"entities\":\"" + cnt + "\",\"constraints\":" + std::to_string(cs ? cs->a.size() : 0);
        if(lo[0] < 1e29) {
            // world box: XY -> (x, y, off..off+d); XZ -> (x, off..off+d, y); YZ -> (off..off+d, x, y)
            double a0 = sym ? off - depth / 2 : off, a1 = sym ? off + depth / 2 : off + depth;
            double w0[3], w1[3];
            if(plane == "XZ") { w0[0] = lo[0]; w1[0] = hi[0]; w0[1] = a0; w1[1] = a1; w0[2] = lo[1]; w1[2] = hi[1]; }
            else if(plane == "YZ") { w0[0] = a0; w1[0] = a1; w0[1] = lo[0]; w1[1] = hi[0]; w0[2] = lo[1]; w1[2] = hi[1]; }
            else { w0[0] = lo[0]; w1[0] = hi[0]; w0[1] = lo[1]; w1[1] = hi[1]; w0[2] = a0; w1[2] = a1; }
            o += ",\"box\":[[" + Num9(w0[0]) + "," + Num9(w0[1]) + "," + Num9(w0[2]) + "],[" + Num9(w1[0]) + "," +
                 Num9(w1[1]) + "," + Num9(w1[2]) + "]]";
        }
        out += (i ? "," : "") + o + "}";
    }
    out += "]";
    if(!detail.empty()) {
        out += ",\"detail\":[";
        bool first = true;
        for(int i : detail) {
            if(i < 0 || i >= (int)bodies.size()) continue;
            out += (first ? "" : ",") + std::string("{\"i\":") + std::to_string(i) + ",\"body\":" + JsonDump(*bodies[i]) + "}";
            first = false;
        }
        out += "]";
    }
    return out + "}";
}

int AiEstimateTokens(const std::string &text) { return (int)(text.size() / 2.8) + 1; }

bool AiLooksLikeContextOverflow(const std::string &err) { return LooksLikeContextOverflow(err); }

static std::vector<AiChatMessage> BuildMessages(const std::string &system, const AiPrompt *prompt,
                                                const std::string &description,
                                                const std::string &currentSketch,
                                                const std::string &editorState,
                                                const std::string &review) {
    std::vector<AiChatMessage> m;
    m.push_back({"system", system});
    if(prompt) {
        for(const AiPrompt::Demo &d : prompt->demos) {
            m.push_back({"user", UserTurn(d.description, d.currentSketch)});
            m.push_back({"assistant", d.sketchJson});
        }
    }
    m.push_back({"user", UserTurn(description, currentSketch, editorState, review)});
    return m;
}

static int MessageTokens(const std::vector<AiChatMessage> &m) {
    int t = 0;
    for(const AiChatMessage &x : m) t += AiEstimateTokens(x.content) + 6;   // + role/template overhead
    return t;
}

// Room to keep for the answer: a changed sketch is returned in full, so it is as large as the
// sketch that was sent (plus what the change adds).
static int OutputReserve(const AiOptions &opt, const std::string &currentSketch) {
    int ctx = std::max(opt.contextTokens, 512);
    int r = std::max(256, std::min(6000, ctx / 3));
    if(!currentSketch.empty()) r = std::max(r, (int)(AiEstimateTokens(currentSketch) * 1.3) + 256);
    return r;
}

// The built-in full prompt carries four worked examples (about 40 % of its size). With a small
// context window only the ones that fit the request are kept.
static std::string SelectExamples(const std::string &system, const std::string &description, bool editing, int keep) {
    std::vector<size_t> pos;
    for(size_t p = system.find("\nEXAMPLE "); p != std::string::npos; p = system.find("\nEXAMPLE ", p + 1)) pos.push_back(p);
    if(pos.size() < 2) return system;
    std::string low = description;
    for(char &c : low) c = (char)tolower((unsigned char)c);
    auto score = [&](std::initializer_list<const char *> words) {
        int n = 0;
        for(const char *w : words) if(low.find(w) != std::string::npos) n++;
        return n;
    };
    // example 1: plate with holes, 2: slot with arcs, 3: edit, 4: L bracket (planes, bodies)
    int sc[4] = {
        score({"hole", "bohr", "plate", "platte", "rectangle", "rechteck", "circle", "kreis", "drill", "flange"}),
        score({"slot", "arc", "round", "rund", "langloch", "bogen", "fillet", "oval", "curve"}),
        editing ? 100 : 0,
        score({"bracket", "winkel", "table", "tisch", "leg", "bein", "frame", "rahmen", "shelf", "regal", "stand",
               "desk", "box", "3d", "plane", "xz", "yz", "bodies", "several", "wall", "pipe", "stack", "cut"}) };
    if(!editing && sc[0] == 0 && sc[1] == 0 && sc[3] == 0) { sc[0] = 1; sc[3] = 1; }
    std::vector<int> order = {0, 1, 2, 3};
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    std::set<int> chosen;
    for(int i : order) if((int)chosen.size() < keep && (sc[i] > 0)) chosen.insert(i);
    if(chosen.empty()) chosen.insert(0);
    std::string out = system.substr(0, pos[0]);
    for(size_t k = 0; k < pos.size() && k < 4; k++) {
        size_t end = k + 1 < pos.size() ? pos[k + 1] : system.size();
        if(chosen.count((int)k)) out += system.substr(pos[k], end - pos[k]);
    }
    if(out.empty() || out.back() != '\n') out += "\n";
    return out;
}

// Review text without the ASCII views (size and volume only), for very small context windows.
static std::string ShortReview(const std::string &r) {
    size_t p = r.find("top view");
    if(p == std::string::npos) return r;
    std::string h = r.substr(0, p);
    while(!h.empty() && (h.back() == '\n' || h.back() == ' ')) h.pop_back();
    return h + "\n(the views are left out: small context window)";
}

bool AiPlanMessages(const AiOptions &opt, const std::string &description,
                    const std::string &currentSketch, const AiPrompt *prompt, AiPlan *out,
                    std::string *err) {
    struct Cand { const char *name; std::string system; };
    std::vector<Cand> cands;
    if(prompt && !prompt->system.empty()) {
        cands.push_back({"custom", prompt->system});
    } else if(opt.profile == "micro") {
        cands.push_back({"micro", SYSTEM_PROMPT_MICRO});
    } else {
        if(opt.profile != "compact") {
            // All examples first; only when they do not fit, keep the ones that match the request.
            cands.push_back({"full", std::string(SYSTEM_PROMPT)});
            if(opt.examples == "auto" && opt.contextTokens > 0)
                cands.push_back({"full", SelectExamples(SYSTEM_PROMPT, description, !currentSketch.empty(), 2)});
        }
        if(opt.profile != "full")    cands.push_back({"compact", SYSTEM_PROMPT_COMPACT});
        if(opt.profile == "auto")    cands.push_back({"micro", SYSTEM_PROMPT_MICRO});
    }
    const int ctx = opt.contextTokens;

    // Context compaction: when nothing fits, the request is made smaller step by step. Less important
    // things go first: the editor state, then the views of the review, then the full sketch (replaced
    // by an outline of the bodies), then the extra detail bodies. Each level is tried with every
    // prompt, from the richest to the smallest.
    struct Level { bool state, shortReview, outline, noDetail; const char *what; };
    const bool canOutline = !currentSketch.empty() && opt.outline != "off";
    const int outlineShare = (ctx > 0 && ctx < 3000) ? 15 : 30;      // percent of the window
    const bool autoOutline = canOutline &&
        (opt.outline == "on" || (ctx > 0 && AiEstimateTokens(currentSketch) * 100 > ctx * outlineShare));
    std::vector<Level> levels = {{true, false, autoOutline, false, ""}};
    if(!opt.editorState.empty())
        levels.push_back({false, false, autoOutline, false, "editor state left out"});
    if(!opt.reviewText.empty())
        levels.push_back({false, true, autoOutline, false, "review views left out"});
    if(canOutline && !autoOutline)
        levels.push_back({false, !opt.reviewText.empty(), true, false, "outline instead of the full sketch"});
    if(canOutline && !opt.detail.empty())
        levels.push_back({false, !opt.reviewText.empty(), true, true, "no detail bodies"});

    int smallest = 1 << 30;
    for(const Level &lv : levels) {
        std::string sketchSent = currentSketch;
        bool outlined = false;
        if(lv.outline) {
            AiOptions o2 = opt;
            if(lv.noDetail) { o2.detail.clear(); o2.editorState.clear(); }
            else if(!lv.state) o2.editorState.clear();
            std::string o = BuildOutline(currentSketch, o2);
            if(!o.empty()) { sketchSent = o; outlined = true; }
        }
        const int reserve = OutputReserve(opt, outlined ? std::string() : currentSketch);
        const std::string state = lv.state ? opt.editorState : std::string();
        const std::string review = lv.shortReview ? ShortReview(opt.reviewText) : opt.reviewText;
        for(const Cand &c : cands) {
            std::vector<AiChatMessage> m = BuildMessages(c.system, prompt, description, sketchSent, state, review);
            int tok = MessageTokens(m);
            smallest = std::min(smallest, tok + reserve);
            if(ctx <= 0 || tok + reserve <= ctx) {
                out->msgs = m;
                out->profile = c.name;
                out->promptTokens = tok;
                out->outputTokens = reserve;
                std::string how;
                if(lv.what[0]) how = std::string(", compacted: ") + lv.what;
                else if(outlined) how = ", outline of the part sent";
                out->note = ssprintf("prompt '%s': about %d tokens, up to %d for the answer (context %d)%s",
                                     c.name, tok, reserve, ctx, how.c_str());
                return true;
            }
        }
    }
    *err = ssprintf("The request needs about %d tokens (prompt, %s and room for the answer) but the "
                    "context window is %d. Use a model/setting with a larger context (--context), "
                    "a shorter description%s.", smallest,
                    currentSketch.empty() ? "description" : "the current sketch", ctx,
                    currentSketch.empty() ? "" : ", or a smaller sketch");
    return false;
}

std::string AiLoopGuard::Canon(const std::string &answer) {
    std::string t = ExtractJson(answer);
    Json j; std::string e;
    if(JsonParser(t).Parse(&j, &e)) return JsonDump(j);
    std::string r;
    for(char c : t) if(!isspace((unsigned char)c)) r += c;
    return r;
}

bool AiLoopGuard::LooksLooped(const std::string &a) {
    const size_t n = a.size();
    if(n < 400) return false;
    // The end of the answer is one piece of 6..200 characters written at least 5 times in a row.
    for(size_t L = 6; L <= 200; L++) {
        if(n < L * 5) break;
        bool same = true;
        for(size_t k = 1; k < 5 && same; k++)
            same = a.compare(n - L * (k + 1), L, a, n - L, L) == 0;
        if(same) return true;
    }
    return false;
}

std::string AiLoopGuard::OnRejected(const std::string &answer, const std::string &report, AiOptions *opt) {
    std::string hint;
    bool again = !answers_.insert(Canon(answer)).second;
    bool looped = LooksLooped(answer);
    bool sameErr = !lastReport_.empty() && lastReport_ == report;
    lastReport_ = report;
    if(looped) {
        loops_++;
        hint = "Your answer repeated itself and was cut off. Send a much shorter answer without repeating anything.";
        why_ = "the model's answer repeats itself";
    } else if(again) {
        repeats_++;
        hint = "You sent exactly this answer before and it was rejected for the same reason. Do not send it again: "
               "change what the message points to, or take another approach (simpler sketch, fewer constraints).";
        why_ = "the model keeps sending the same rejected answer";
    } else if(sameErr) {
        hint = "The same problem came up again. Try a different approach this time.";
    }
    if(!hint.empty()) {
        // The next try must differ: a bit more randomness and a penalty for repeating.
        opt->temperature = std::min(1.0, opt->temperature + 0.2);
        opt->repeatPenalty = 1.15;
    }
    return hint;
}

bool AiLoopGuard::SeenState(const std::string &sketchJson) {
    return !states_.insert(Canon(sketchJson)).second;
}

void AiAddCorrection(std::vector<AiChatMessage> *msgs, size_t keep, const std::string &reply,
                     const std::string &report, const AiOptions &opt) {
    // Only the newest rejected answer is kept (older rounds are dropped), and it is shrunk to what
    // the context window leaves: the report first, then the echo of the answer itself.
    if(msgs->size() > keep) msgs->resize(keep);
    const int ctx = opt.contextTokens;
    size_t cap = 900;
    if(ctx > 0) cap = std::min<size_t>(900, std::max<size_t>(160, (size_t)ctx / 5));
    std::string rep = report.size() > cap ? report.substr(0, cap) + " ..." : report;
    const int outRoom = std::max(256, opt.maxOutputTokens);
    int used = MessageTokens(*msgs) + AiEstimateTokens(rep) + 40;
    int room = ctx - used - outRoom;
    bool echo = (ctx <= 0 || AiEstimateTokens(reply) < room) && !AiLoopGuard::LooksLooped(reply);
    msgs->push_back({"assistant", echo ? reply : std::string("(previous answer omitted, it was too long or repeated itself)")});
    msgs->push_back({"user", "The previous answer was rejected:\n" + rep +
                             "\nReturn the corrected JSON answer only."});
    // Still too big (tiny window): shorten the report once more, to the first line.
    if(ctx > 0 && MessageTokens(*msgs) + outRoom > ctx) {
        size_t nl = rep.find('\n');
        std::string one = (nl == std::string::npos ? rep : rep.substr(0, nl));
        if(one.size() > 120) one = one.substr(0, 120) + " ...";
        msgs->back().content = "The previous answer was rejected:\n" + one + "\nReturn the corrected JSON answer only.";
    }
}

bool AiLoadPrompt(const std::string &path, AiPrompt *out, std::string *err) {
    std::string text;
    if(!ReadTextFile(path, &text)) { *err = "Cannot read prompt file '" + path + "'"; return false; }
    Json j; std::string perr;
    if(!JsonParser(text).Parse(&j, &perr) || j.t != Json::OBJ) {
        *err = "Prompt file '" + path + "' is not a JSON object" + (perr.empty() ? "" : ": " + perr);
        return false;
    }
    AiPrompt p;
    const Json *sys = j.Get("system");
    if(!sys || sys->t != Json::STR || sys->s.empty()) {
        *err = "Prompt file needs a non-empty \"system\" string."; return false;
    }
    p.system = sys->s;
    if(const Json *demos = j.Get("demos")) {
        if(demos->t != Json::ARR) { *err = "\"demos\" must be an array."; return false; }
        for(const Json &d : demos->a) {
            const Json *de = d.Get("description"), *cs = d.Get("current_sketch"), *sj = d.Get("sketch_json");
            if(d.t != Json::OBJ || !de || de->t != Json::STR || !sj || sj->t != Json::STR) {
                *err = "Each demo needs \"description\" and \"sketch_json\" strings."; return false;
            }
            p.demos.push_back({de->s, (cs && cs->t == Json::STR && cs->s != "none") ? cs->s : "", sj->s});
        }
    }
    *out = p;
    return true;
}

bool AiChat(const AiOptions &opt, const std::vector<AiChatMessage> &msgs, std::string *reply,
            std::string *err, const std::atomic<bool> *cancel,
            const std::function<void(const std::string &)> &onRetry) {
    std::vector<ChatMsg> m;
    for(const AiChatMessage &x : msgs) m.push_back({x.role, x.content});
    return LlmChat(opt, m, reply, err, cancel, onRetry);
}

int AiChatMany(const AiOptions &opt, const std::vector<AiChatMessage> &msgs, int n, std::vector<std::string> *replies,
               std::string *err, const std::atomic<bool> *cancel,
               const std::function<void(const std::string &)> &onRetry) {
    std::vector<ChatMsg> m;
    for(const AiChatMessage &x : msgs) m.push_back({x.role, x.content});
    std::vector<std::vector<ChatMsg>> jobs(std::max(1, n), m);
    return LlmChatMany(opt, jobs, true, replies, err, cancel, onRetry ? onRetry : [](const std::string &) {});
}

bool AiInspect(const AiOptions &opt, std::string *text, std::vector<std::string> *images, std::string *err) {
    return InspectImpl(opt, text, images, err);
}
bool AiIsSatisfied(const std::string &reply, std::string *note) { return IsSatisfiedImpl(reply, note); }
void AiSetRenderHook(const std::function<bool(const std::string &, std::string *)> &hook) { SetRenderHookImpl(hook); }

bool AiListModels(const AiOptions &opt, std::vector<std::string> *models, std::string *err) {
    bool ollama = (opt.api != "openai");
    std::string resp;
    if(!HttpRequest("GET", opt.apiKey, opt.endpoint, ollama ? "/api/tags" : "/v1/models", "",
                    std::min(opt.timeoutSec, 15), &resp, err)) return false;
    Json j; std::string perr;
    if(!JsonParser(resp).Parse(&j, &perr)) { *err = "bad model list: " + perr; return false; }
    const Json *list = j.Get(ollama ? "models" : "data");
    if(!list || list->t != Json::ARR) { *err = "unexpected model list format"; return false; }
    models->clear();
    for(const Json &m : list->a) {
        const Json *n = m.Get(ollama ? "name" : "id");
        if(n && n->t == Json::STR && !n->s.empty()) models->push_back(n->s);
    }
    return true;
}

// Main thread only: replaces the current document by the model's answer.
int AiBuildDocument(const std::string &reply, std::string *report, std::string *json,
                    bool editInPlace) {
    *json = ExtractJson(reply);
    return (int)BuildFromText(*json, report, editInPlace);
}

} // namespace SolveSpace
