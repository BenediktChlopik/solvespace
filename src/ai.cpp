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

bool LlmChatOnce(const AiOptions &opt, const std::vector<ChatMsg> &msgs, std::string *content,
                 std::string *err, const std::atomic<bool> *cancel = nullptr) {
    std::ostringstream b;
    b << "{\"model\":" << JsonEscape(opt.model) << ",\"stream\":false,\"messages\":[";
    for(size_t i = 0; i < msgs.size(); i++) {
        if(i) b << ",";
        b << "{\"role\":" << JsonEscape(msgs[i].role) << ",\"content\":"
          << JsonEscape(msgs[i].content) << "}";
    }
    b << "]";
    bool ollama = (opt.api != "openai");
    if(ollama) {
        // Without num_ctx Ollama silently cuts the prompt to its own default window.
        b << ",\"format\":\"json\",\"options\":{\"temperature\":" << opt.temperature;
        if(opt.contextTokens > 0) b << ",\"num_ctx\":" << opt.contextTokens;
        if(opt.maxOutputTokens > 0) b << ",\"num_predict\":" << opt.maxOutputTokens;
        b << "}";
    } else {
        b << ",\"temperature\":" << opt.temperature
          << ",\"response_format\":{\"type\":\"json_object\"}";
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
- A part made of several solids (a table, a bracket, a frame) is {"bodies":[ BODY, BODY, ... ]}, at most 16, each BODY exactly like the single sketch above (plane, offset, entities, constraints, extrude). Every body needs its "extrude". Each body has its own ids and its own ORIGIN. The bodies are united into one solid. Let touching bodies overlap by a little so that they join.
- Work out the world position of every body first (which axis it extends along, from where to where), then choose plane, offset, sketch coordinates and depth.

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
- Several solids (table, bracket, frame): {"bodies":[BODY,...]} up to 16, each BODY = plane, offset, entities, constraints, extrude (required), own ids and ORIGIN; they are united. Work out each body's world position first; let touching bodies overlap slightly.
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
        if(o.type == Group::Type::EXTRUDE && o.opA == sk && !t->haveExtrude) {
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
               g->meshCombine != Group::CombineAs::UNION) {
                *why = "the extrusion \"" + g->name + "\" is not a plain union with the sketch before it";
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
        } else {
            *why = "the document contains a group (\"" + g->name + "\") that this assistant did not make";
            return false;
        }
    }
    return true;
}

Status Builder::Build(const Json &root, bool inPlace) {
    bool canUndo = inPlace && SS.GW.undoMenuItem;   // false in the command line tool
    if(canUndo) SS.UndoRemember();
    Status st = BuildImpl(root, inPlace);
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
    bool symmetric = false;
    if(ex) {
        if(ex->t != Json::OBJ || !Num(ex->Get("depth"), &depth, 1e-6, MAX_COORD)) {
            *msg = "\"extrude\" needs {\"depth\": number > 0}.";
            return Status::HARD;
        }
        const Json *sym = ex->Get("symmetric");
        symmetric = sym && sym->t == Json::BOOL && sym->b;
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
            if(ex) SK.GetGroup(eg)->subtype = symmetric ? Group::Subtype::TWO_SIDED
                                                        : Group::Subtype::ONE_SIDED;
        } else {
            Group g = {};
            g.visible = true;
            g.color   = RGBi(100, 100, 100);
            g.scale   = 1;
            g.type    = Group::Type::EXTRUDE;
            g.opA     = sketchGroup;
            g.predef.entityB = SK.GetGroup(sketchGroup)->activeWorkplane;
            g.subtype = symmetric ? Group::Subtype::TWO_SIDED : Group::Subtype::ONE_SIDED;
            g.name    = C_("group-name", "extrude");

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
        if(bj->t != Json::ARR || bj->a.empty() || bj->a.size() > 16) {
            report = "\"bodies\" must be an array of 1 to 16 objects.";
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
    json = "{\"bodies\":[";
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

    AiPlan plan;
    std::string perr;
    if(!AiPlanMessages(opt, prompt, current, opt.promptFile.empty() ? nullptr : &pr, &plan, &perr))
        return fail(perr);
    fprintf(stderr, "[ai] %s\n", plan.note.c_str());
    opt.maxOutputTokens = plan.outputTokens;
    std::vector<AiChatMessage> msgs = plan.msgs;
    const size_t keep = msgs.size();      // the request itself; corrections are re-added after it
    std::string softJson;

    for(int attempt = 0; attempt <= opt.retries; attempt++) {
        std::string reply, err, report;
        fprintf(stderr, "[ai] asking %s (%s), attempt %d/%d ...\n", opt.model.c_str(),
                opt.endpoint.c_str(), attempt + 1, opt.retries + 1);
        auto note = [](const std::string &m) { fprintf(stderr, "[ai] %s\n", m.c_str()); };
        std::vector<ChatMsg> cm;
        for(const AiChatMessage &m : msgs) cm.push_back({m.role, m.content});
        if(!LlmChat(opt, cm, &reply, &err, nullptr, note)) {
            // The server says the request does not fit: switch to the compact prompt once.
            if(AiLooksLikeContextOverflow(err) && opt.promptFile.empty() && plan.profile == "full" &&
               opt.profile == "auto") {
                fprintf(stderr, "[ai] the server rejected the request as too large; using the compact prompt\n");
                opt.profile = "compact";
                AiPlan p2; std::string e2;
                if(!AiPlanMessages(opt, prompt, current, nullptr, &p2, &e2)) return fail(e2);
                plan = p2; opt.maxOutputTokens = plan.outputTokens;
                msgs = plan.msgs; attempt--;
                continue;
            }
            return fail("LLM error: " + err);
        }
        std::string json = ExtractJson(reply);
        std::string unused;
        if(editing && attempt > 0 && !LoadForEdit(editFile, &unused)) return false;
        Status st = BuildFromText(json, &report, editing);
        fprintf(stderr, "[ai] %s\n", report.c_str());

        if(st == Status::OK || (st == Status::SOFT && attempt == opt.retries)) {
            if(!opt.dumpJson.empty()) { std::ofstream(opt.dumpJson) << json << "\n"; }
            return Save(outPath);
        }
        if(st == Status::SOFT) softJson = json;
        AiAddCorrection(&msgs, keep, reply, report, opt);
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

bool AiCommand(const std::vector<std::string> &args) {
    AiOptions opt;
    std::string prompt, out, fromJson, reportJson, editFile;
    bool printSketch = false;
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
        else if(a == "--max-parallel") opt.maxParallel = std::max(0, atoi(need(i).c_str()));
        else if(a == "--retry-delay") opt.retryDelayMs = std::max(1, atoi(need(i).c_str()));
        else if(a == "--edit") editFile = need(i);
        else if(a == "--print-sketch") printSketch = true;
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
    if(opt.profile != "auto" && opt.profile != "full" && opt.profile != "compact") {
        fprintf(stderr, "ai-sketch: --prompt-profile must be auto, full or compact.\n"); return false;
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
    return finish(AiRun(prompt, opt, out, editFile));
}

//-----------------------------------------------------------------------------
// Helpers for the GUI (aigui.cpp)
//-----------------------------------------------------------------------------
// One user turn: the layout that the built-in prompt and any prompt file describe.
static std::string UserTurn(const std::string &description, const std::string &currentSketch,
                            const std::string &editorState = "") {
    return "description: " + description + "\ncurrent_sketch: " +
           (currentSketch.empty() ? std::string("none") : currentSketch) +
           (editorState.empty() ? std::string() : "\neditor_state: " + editorState);
}

int AiEstimateTokens(const std::string &text) { return (int)(text.size() / 2.8) + 1; }

bool AiLooksLikeContextOverflow(const std::string &err) { return LooksLikeContextOverflow(err); }

static std::vector<AiChatMessage> BuildMessages(const std::string &system, const AiPrompt *prompt,
                                                const std::string &description,
                                                const std::string &currentSketch,
                                                const std::string &editorState) {
    std::vector<AiChatMessage> m;
    m.push_back({"system", system});
    if(prompt) {
        for(const AiPrompt::Demo &d : prompt->demos) {
            m.push_back({"user", UserTurn(d.description, d.currentSketch)});
            m.push_back({"assistant", d.sketchJson});
        }
    }
    m.push_back({"user", UserTurn(description, currentSketch, editorState)});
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
    int r = std::max(512, std::min(6000, ctx / 3));
    if(!currentSketch.empty()) r = std::max(r, (int)(AiEstimateTokens(currentSketch) * 1.3) + 256);
    return r;
}

bool AiPlanMessages(const AiOptions &opt, const std::string &description,
                    const std::string &currentSketch, const AiPrompt *prompt, AiPlan *out,
                    std::string *err) {
    struct Cand { const char *name; std::string system; };
    std::vector<Cand> cands;
    if(prompt && !prompt->system.empty()) {
        cands.push_back({"custom", prompt->system});
    } else {
        if(opt.profile != "compact") cands.push_back({"full", SYSTEM_PROMPT});
        if(opt.profile != "full")    cands.push_back({"compact", SYSTEM_PROMPT_COMPACT});
    }
    int ctx = opt.contextTokens, reserve = OutputReserve(opt, currentSketch), needed = 0;
    for(const Cand &c : cands) {
        std::vector<AiChatMessage> m = BuildMessages(c.system, prompt, description, currentSketch, opt.editorState);
        int tok = MessageTokens(m);
        needed = std::max(needed, tok + reserve);
        if(ctx <= 0 || tok + reserve <= ctx) {
            out->msgs = m;
            out->profile = c.name;
            out->promptTokens = tok;
            out->outputTokens = reserve;
            out->note = ssprintf("prompt '%s': about %d tokens, up to %d for the answer (context %d)",
                                 c.name, tok, reserve, ctx);
            return true;
        }
    }
    // Report the smallest requirement, not the largest.
    int smallest = 1 << 30;
    for(const Cand &c : cands)
        smallest = std::min(smallest, MessageTokens(BuildMessages(c.system, prompt, description,
                                                                  currentSketch, opt.editorState)) + reserve);
    *err = ssprintf("The request needs about %d tokens (prompt, %s and room for the answer) but the "
                    "context window is %d. Use a model/setting with a larger context (--context), "
                    "a shorter description%s.", smallest,
                    currentSketch.empty() ? "description" : "the current sketch", ctx,
                    currentSketch.empty() ? "" : ", or a smaller sketch");
    (void)needed;
    return false;
}

void AiAddCorrection(std::vector<AiChatMessage> *msgs, size_t keep, const std::string &reply,
                     const std::string &report, const AiOptions &opt) {
    if(msgs->size() > keep) msgs->resize(keep);
    std::string rep = report.size() > 900 ? report.substr(0, 900) + " ..." : report;
    // Echo the rejected answer only if it still fits next to the answer that is asked for.
    int used = MessageTokens(*msgs) + AiEstimateTokens(rep) + 40;
    int room = opt.contextTokens - used - std::max(512, opt.maxOutputTokens);
    bool echo = opt.contextTokens <= 0 || AiEstimateTokens(reply) < room;
    msgs->push_back({"assistant", echo ? reply : std::string("(previous answer omitted, it was too long)")});
    msgs->push_back({"user", "The previous answer was rejected:\n" + rep +
                             "\nReturn the full corrected JSON object only."});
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
