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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#ifndef _WIN32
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

bool LlmChat(const AiOptions &opt, const std::vector<ChatMsg> &msgs, std::string *content,
             std::string *err) {
    std::ostringstream b;
    b << "{\"model\":" << JsonEscape(opt.model) << ",\"stream\":false,\"messages\":[";
    for(size_t i = 0; i < msgs.size(); i++) {
        if(i) b << ",";
        b << "{\"role\":" << JsonEscape(msgs[i].role) << ",\"content\":"
          << JsonEscape(msgs[i].content) << "}";
    }
    b << "]";
    bool ollama = (opt.api != "openai");
    if(ollama) b << ",\"format\":\"json\",\"options\":{\"temperature\":" << opt.temperature << "}";
    else       b << ",\"temperature\":" << opt.temperature
                 << ",\"response_format\":{\"type\":\"json_object\"}";
    b << "}";

    std::string resp;
    if(!HttpRequest("POST", opt.apiKey, opt.endpoint,
                    ollama ? "/api/chat" : "/v1/chat/completions", b.str(),
                    opt.timeoutSec, &resp, err)) return false;

    Json j; std::string perr;
    if(!JsonParser(resp).Parse(&j, &perr)) { *err = "bad LLM response: " + perr; return false; }
    const Json *m = nullptr;
    if(ollama) m = j.Get("message");
    else if(const Json *ch = j.Get("choices")) { if(ch->t == Json::ARR && !ch->a.empty()) m = ch->a[0].Get("message"); }
    const Json *c = m ? m->Get("content") : nullptr;
    if(!c || c->t != Json::STR) { *err = "LLM response has no message content"; return false; }
    *content = c->s;
    return true;
}

const char *SYSTEM_PROMPT = R"(You are a CAD assistant for SolveSpace. You describe ONE 2D sketch on the XY plane and optionally ONE extrusion of it. Answer with a single JSON object and nothing else.

Units: millimetres, degrees. Coordinates are [x, y]. ORIGIN is the point [0,0].

Schema:
{
  "entities": [
    {"id":"R1","type":"rectangle","p1":[x,y],"p2":[x,y]},       // corners p1=lower-left, p2=upper-right
    {"id":"L1","type":"line","p1":[x,y],"p2":[x,y]},
    {"id":"C1","type":"circle","center":[x,y],"r":number},
    {"id":"A1","type":"arc","center":[x,y],"p1":[x,y],"p2":[x,y]}, // counter-clockwise from p1 to p2
    any entity may have "construction": true
  ],
  "constraints": [
    {"type":"coincident","a":REF,"b":REF},          // two points, or point + line/circle/arc
    {"type":"horizontal","a":"L1"}, {"type":"vertical","a":"L1"},   // or with a and b = two points
    {"type":"parallel","a":"L1","b":"L2"}, {"type":"perpendicular","a":"L1","b":"L2"},
    {"type":"equal","a":"L1","b":"L2"},             // equal length (lines) or equal radius (circles/arcs)
    {"type":"distance","a":POINT,"b":POINT,"value":n},  // straight-line distance; or a = a line (its length)
    {"type":"distance_x","a":POINT,"b":POINT,"value":n}, // b.x - a.x = n (signed, may be negative)
    {"type":"distance_y","a":POINT,"b":POINT,"value":n}, // b.y - a.y = n (signed, may be negative)
    {"type":"diameter","a":"C1","value":n}, {"type":"radius","a":"C1","value":n},
    {"type":"angle","a":"L1","b":"L2","value":degrees},
    {"type":"midpoint","a":POINT,"b":"L1"},
    {"type":"fix","a":POINT}
  ],
  "extrude": {"depth": n, "symmetric": false}      // optional; omit for a pure 2D sketch
}

References (REF): an entity id ("L1"), or a point: "L1.p1" "L1.p2" (line ends), "C1.c" (circle/arc center), "A1.p1" "A1.p2" (arc ends),
"R1.p1" (lower-left), "R1.p2" (lower-right), "R1.p3" (upper-right), "R1.p4" (upper-left), "ORIGIN".
Rectangle sides are "R1.bottom", "R1.right", "R1.top", "R1.left" (lines).

Rules:
- The coordinates you give are only starting values; the constraints define the real geometry. Every dimension MUST be given as a constraint.
- Fully constrain the sketch: position it (e.g. coincident R1.p1 with ORIGIN, or fix a point), then give every size and position.
- A rectangle already contains its 4 coincident, horizontal and vertical constraints. Give its width/height with "distance" on R1.p1/R1.p2 and R1.p2/R1.p3.
- Circles lying inside a closed outer contour become holes when extruded. Contours must not overlap or cross.
- Position every circle/arc center with "distance_x" and "distance_y" from a known point (e.g. a rectangle corner), then size it with "diameter" or "radius".

Example for "plate 80x50 mm, 5 mm thick, 4 holes dia 4 mm, 6 mm from the edges":
{"entities":[{"id":"R1","type":"rectangle","p1":[0,0],"p2":[80,50]},
 {"id":"H1","type":"circle","center":[6,6],"r":2},{"id":"H2","type":"circle","center":[74,6],"r":2},
 {"id":"H3","type":"circle","center":[74,44],"r":2},{"id":"H4","type":"circle","center":[6,44],"r":2}],
 "constraints":[
 {"type":"coincident","a":"R1.p1","b":"ORIGIN"},
 {"type":"distance","a":"R1.p1","b":"R1.p2","value":80},
 {"type":"distance","a":"R1.p2","b":"R1.p3","value":50},
 {"type":"distance_x","a":"R1.p1","b":"H1.c","value":6},{"type":"distance_y","a":"R1.p1","b":"H1.c","value":6},{"type":"diameter","a":"H1","value":4},
 {"type":"distance_x","a":"R1.p2","b":"H2.c","value":-6},{"type":"distance_y","a":"R1.p2","b":"H2.c","value":6},{"type":"diameter","a":"H2","value":4},
 {"type":"distance_x","a":"R1.p3","b":"H3.c","value":-6},{"type":"distance_y","a":"R1.p3","b":"H3.c","value":-6},{"type":"diameter","a":"H3","value":4},
 {"type":"distance_x","a":"R1.p4","b":"H4.c","value":6},{"type":"distance_y","a":"R1.p4","b":"H4.c","value":-6},{"type":"diameter","a":"H4","value":4}],
 "extrude":{"depth":5}}
)";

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
    Status Build(const Json &root);

private:
    std::map<std::string, Obj> objs;
    std::map<uint32_t, int> constraintIndex;   // hConstraint.v -> index in JSON
    std::vector<std::string> problems;
    hEntity axisLine[2];
    bool haveAxis[2] = {false, false};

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
        r.h = Request::HREQUEST_REFERENCE_XY.entity(1);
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
        SK.GetEntity(o.req.entity(1))->PointForceTo(a);
        SK.GetEntity(o.req.entity(2))->PointForceTo(b);
    } else if(t == "circle") {
        double r;
        if(!Pt(e.Get("center"), &a) || !Num(e.Get("r"), &r, 1e-6, MAX_COORD)) {
            Problem(where + ": circle needs center [x,y] and r > 0"); return;
        }
        o.kind = 'C'; o.req = mk(Request::Type::CIRCLE);
        SK.GetEntity(o.req.entity(1))->PointForceTo(a);
        SK.GetEntity(o.req.entity(64))->DistanceForceTo(r);
    } else if(t == "arc") {
        if(!Pt(e.Get("center"), &c) || !Pt(e.Get("p1"), &a) || !Pt(e.Get("p2"), &b) ||
           a.Equals(c) || b.Equals(c)) {
            Problem(where + ": arc needs center, p1, p2 as [x,y] (p1,p2 different from center)"); return;
        }
        o.kind = 'A'; o.req = mk(Request::Type::ARC_OF_CIRCLE);
        SK.GetEntity(o.req.entity(1))->PointForceTo(c);
        SK.GetEntity(o.req.entity(2))->PointForceTo(a);
        SK.GetEntity(o.req.entity(3))->PointForceTo(b);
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
            SK.GetEntity(o.side[i].entity(1))->PointForceTo(P[i]);
            SK.GetEntity(o.side[i].entity(2))->PointForceTo(P[i + 1]);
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
    SK.GetEntity(hr.entity(1))->PointForceTo(Vector::From(0, 0, 0));
    SK.GetEntity(hr.entity(2))->PointForceTo(Vector::From(i == 0 ? 1 : 0, i == 0 ? 0 : 1, 0));
    Constraint::ConstrainCoincident(hr.entity(1), Request::HREQUEST_REFERENCE_XY.entity(1));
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
        else if(a.point && !b.point && b.kind == 'L') Add(idx, CT::PT_LINE_DISTANCE, v, a.h, N, b.h, N);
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

Status Builder::Build(const Json &root) {
    SS.NewFile();
    SS.AfterNewFile();
    objs.clear(); constraintIndex.clear(); problems.clear();
    haveAxis[0] = haveAxis[1] = false;

    const Json *ents = root.Get("entities"), *cons = root.Get("constraints");
    if(root.t != Json::OBJ || !ents || ents->t != Json::ARR || ents->a.empty()) {
        report = "The JSON must be an object with a non-empty \"entities\" array.";
        return Status::HARD;
    }
    if((int)ents->a.size() > MAX_ENTITIES || (cons && (int)cons->a.size() > MAX_CONSTRAINTS)) {
        report = "Too many entities or constraints.";
        return Status::HARD;
    }
    // Everything is drawn in the default XY workplane of the default group.
    for(size_t i = 0; i < ents->a.size(); i++) AddEntity(ents->a[i], (int)i);
    if(cons && cons->t == Json::ARR) {
        for(size_t i = 0; i < cons->a.size(); i++) AddConstraint(cons->a[i], (int)i);
    }
    if(!problems.empty()) {
        report = "Validation errors:";
        for(auto &p : problems) report += "\n- " + p;
        return Status::HARD;
    }

    SS.GenerateAll(SolveSpaceUI::Generate::ALL, /*andFindFree=*/true);
    Group *sk = SK.GetGroup(SS.GW.activeGroup);
    SolveResult how = sk->solved.how;
    dof = sk->solved.dof;

    std::string badList;
    for(hConstraint hc : sk->solved.remove) {
        auto it = constraintIndex.find(hc.v);
        if(it != constraintIndex.end()) badList += " constraints[" + std::to_string(it->second) + "]";
    }

    Status st = Status::OK;
    if(how == SolveResult::DIDNT_CONVERGE || how == SolveResult::REDUNDANT_DIDNT_CONVERGE) {
        report = "The solver did not converge: the constraints are contradictory or the starting "
                 "coordinates are too far from a valid solution. Suspect:" +
                 (badList.empty() ? std::string(" (unknown)") : badList) +
                 ". Fix the constraints and/or give better starting coordinates.";
        return Status::HARD;
    } else if(how == SolveResult::REDUNDANT_OKAY) {
        report = "Some constraints are redundant (over-constrained). Remove one of:" + badList + ".";
        st = Status::SOFT;
    } else if(how != SolveResult::OKAY) {
        report = "The solver failed (code " + std::to_string((int)how) + ").";
        return Status::HARD;
    } else if(dof != 0) {
        report = "The sketch is not fully constrained: " + std::to_string(dof) +
                 " degree(s) of freedom remain. Add constraints for the missing positions/sizes "
                 "(anchor the sketch to ORIGIN, constrain every circle position and size).";
        st = Status::SOFT;
    }

    // Optional extrusion, using SolveSpace's own extrude group.
    std::string summary = "sketch ok";
    if(const Json *ex = root.Get("extrude")) {
        double depth = 0;
        if(ex->t != Json::OBJ || !Num(ex->Get("depth"), &depth, 1e-6, MAX_COORD)) {
            report = "\"extrude\" needs {\"depth\": number > 0}.";
            return Status::HARD;
        }
        const Json *sym = ex->Get("symmetric");
        bool symmetric = sym && sym->t == Json::BOOL && sym->b;

        Vector n = SK.GetEntity(SS.GW.ActiveWorkplane())->Normal()->NormalN();
        Group g = {};
        g.visible = true;
        g.color   = RGBi(100, 100, 100);
        g.scale   = 1;
        g.type    = Group::Type::EXTRUDE;
        g.opA     = SS.GW.activeGroup;
        g.predef.entityB = SS.GW.ActiveWorkplane();
        g.subtype = symmetric ? Group::Subtype::TWO_SIDED : Group::Subtype::ONE_SIDED;
        g.name    = C_("group-name", "extrude");

        bool afterActive = false;
        for(hGroup hg : SK.groupOrder) {
            Group *gi = SK.GetGroup(hg);
            if(afterActive) gi->order += 1;
            if(gi->h == SS.GW.activeGroup) { g.order = gi->order + 1; afterActive = true; }
        }
        SK.group.AddAndAssignId(&g);
        SS.GW.activeGroup = g.h;
        SS.GenerateAll();
        Group *gg = SK.GetGroup(g.h);
        // The group spans 2x its vector (0..2 one-sided, -1..1 two-sided).
        gg->ExtrusionForceVectorTo(n.ScaledBy(depth / 2));
        SS.MarkGroupDirty(gg->h);
        SS.GenerateAll();
        gg = SK.GetGroup(g.h);

        // Verify that a solid came out, and report its size.
        if(gg->thisShell.IsEmpty()) {
            report = "Extrusion produced no solid. The sketch must contain at least one closed, "
                     "non-self-intersecting contour (all endpoints coincident).";
            return Status::HARD;
        }
        SMesh mesh = {};
        gg->thisShell.TriangulateInto(&mesh);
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
    if(st == Status::OK) report = summary + " (0 degrees of freedom)";
    else report += "\n(" + summary + ")";
    return st;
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

Status BuildFromText(const std::string &jsonText, std::string *report) {
    Json root; std::string perr;
    if(!JsonParser(jsonText).Parse(&root, &perr)) {
        *report = "Invalid JSON: " + perr + ". Answer with one valid JSON object only.";
        SetReport(Status::HARD, *report, nullptr);
        return Status::HARD;
    }
    Builder b;
    Status st = b.Build(root);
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

bool AiBuildFromJson(const std::string &json, std::string *report) {
    return BuildFromText(json, report) == Status::OK;
}

bool AiRunFromJsonFile(const std::string &jsonPath, const std::string &outPath) {
    std::string text, report;
    if(!ReadTextFile(jsonPath, &text)) {
        fprintf(stderr, "Cannot read '%s'\n", jsonPath.c_str());
        SetReport(Status::HARD, "cannot read " + jsonPath, nullptr);
        return false;
    }
    SS.Init();
    Status st = BuildFromText(ExtractJson(text), &report);
    fprintf(stderr, "%s\n", report.c_str());
    if(st == Status::HARD) return false;
    return Save(outPath);
}

bool AiRun(const std::string &prompt, const AiOptions &opt, const std::string &outPath) {
    AiPrompt pr;
    if(!opt.promptFile.empty()) {
        std::string perr;
        if(!AiLoadPrompt(opt.promptFile, &pr, &perr)) {
            fprintf(stderr, "[ai] %s\n", perr.c_str());
            return false;
        }
    }
    std::vector<ChatMsg> msgs;
    for(const AiChatMessage &m : AiInitialMessages(prompt, "", &pr)) msgs.push_back({m.role, m.content});
    std::string softJson;
    SS.Init();

    for(int attempt = 0; attempt <= opt.retries; attempt++) {
        std::string reply, err, report;
        fprintf(stderr, "[ai] asking %s (%s), attempt %d/%d ...\n", opt.model.c_str(),
                opt.endpoint.c_str(), attempt + 1, opt.retries + 1);
        if(!LlmChat(opt, msgs, &reply, &err)) {
            fprintf(stderr, "[ai] error: %s\n", err.c_str());
            return false;
        }
        std::string json = ExtractJson(reply);
        Status st = BuildFromText(json, &report);
        fprintf(stderr, "[ai] %s\n", report.c_str());

        if(st == Status::OK || (st == Status::SOFT && attempt == opt.retries)) {
            if(!opt.dumpJson.empty()) { std::ofstream(opt.dumpJson) << json << "\n"; }
            return Save(outPath);
        }
        if(st == Status::SOFT) softJson = json;
        msgs.push_back({"assistant", reply});
        msgs.push_back({"user", "The previous answer was rejected:\n" + report +
                                "\nReturn the full corrected JSON object only."});
    }
    if(!softJson.empty()) {
        std::string report;
        fprintf(stderr, "[ai] giving up on a perfect result; saving the last usable attempt.\n");
        BuildFromText(softJson, &report);
        if(!opt.dumpJson.empty()) { std::ofstream(opt.dumpJson) << softJson << "\n"; }
        return Save(outPath);
    }
    fprintf(stderr, "[ai] no valid model after %d attempts; nothing written.\n", opt.retries + 1);
    return false;
}

bool AiCommand(const std::vector<std::string> &args) {
    AiOptions opt;
    std::string prompt, out, fromJson, reportJson;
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
        else { fprintf(stderr, "Unrecognized option '%s'.\n", a.c_str()); return false; }
    }
    if(out.empty()) { fprintf(stderr, "ai-sketch: --output <file.slvs> is required.\n"); return false; }
    auto finish = [&](bool ok) {
        // Machine-readable summary of the last build, e.g. for scoring prompts.
        if(!reportJson.empty()) std::ofstream(reportJson) << AiReportToJson(AiLastReport()) << "\n";
        return ok;
    };
    if(!fromJson.empty()) return finish(AiRunFromJsonFile(fromJson, out));
    if(prompt.empty()) { fprintf(stderr, "ai-sketch: --prompt \"<description>\" is required.\n"); return false; }
    if(opt.api != "ollama" && opt.api != "openai") {
        fprintf(stderr, "ai-sketch: --api must be 'ollama' or 'openai'.\n"); return false;
    }
    if(opt.retries < 0 || opt.retries > 10) opt.retries = 3;
    return finish(AiRun(prompt, opt, out));
}

//-----------------------------------------------------------------------------
// Helpers for the GUI (aigui.cpp)
//-----------------------------------------------------------------------------
// One user turn. The same layout is used by tools/dspy, so that a prompt optimized
// there is seen by the model exactly as it was during optimization.
static std::string UserTurn(const std::string &description, const std::string &currentSketch) {
    return "description: " + description + "\ncurrent_sketch: " +
           (currentSketch.empty() ? std::string("none") : currentSketch);
}

std::vector<AiChatMessage> AiInitialMessages(const std::string &description,
                                             const std::string &currentSketch,
                                             const AiPrompt *prompt) {
    std::vector<AiChatMessage> m;
    m.push_back({"system", (prompt && !prompt->system.empty()) ? prompt->system
                                                               : std::string(SYSTEM_PROMPT)});
    if(prompt) {
        for(const AiPrompt::Demo &d : prompt->demos) {
            m.push_back({"user", UserTurn(d.description, d.currentSketch)});
            m.push_back({"assistant", d.sketchJson});
        }
    }
    m.push_back({"user", UserTurn(description, currentSketch)});
    return m;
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

void AiAddCorrection(std::vector<AiChatMessage> *msgs, const std::string &reply,
                     const std::string &report) {
    msgs->push_back({"assistant", reply});
    msgs->push_back({"user", "The previous answer was rejected:\n" + report +
                             "\nReturn the full corrected JSON object only."});
}

bool AiChat(const AiOptions &opt, const std::vector<AiChatMessage> &msgs, std::string *reply,
            std::string *err) {
    std::vector<ChatMsg> m;
    for(const AiChatMessage &x : msgs) m.push_back({x.role, x.content});
    return LlmChat(opt, m, reply, err);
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
int AiBuildDocument(const std::string &reply, std::string *report, std::string *json) {
    *json = ExtractJson(reply);
    return (int)BuildFromText(*json, report);
}

} // namespace SolveSpace
