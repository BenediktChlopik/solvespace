#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""A scriptable fake language-model server for trying out and testing the AI assistant
without a real model. It speaks both protocols the assistant supports:

  OpenAI-compatible   GET /v1/models      POST /v1/chat/completions
  Ollama              GET /api/tags       POST /api/chat

Replies are taken in order from --reply files (the last one repeats), so a correction round can
be scripted: first an under-constrained answer, then a good one.

    fake_llm.py --port 11500 --reply bad.json --reply good.json
    fake_llm.py --port 11500 --reply good.json --delay 5          # slow model, for timeouts
    fake_llm.py --port 11500 --reply good.json --status 500       # broken server
    fake_llm.py --reply good.json --status 503 --fail-first 3     # fails 3 times, then works
    fake_llm.py --reply good.json --max-context 4096              # small model: too big -> HTTP 400
    fake_llm.py --reply good.json --status 429 --retry-after 2    # tells clients how long to wait
    fake_llm.py --port 11500 --reply good.json --key sk-secret    # 401 unless the key matches
    fake_llm.py --reply good.json --log requests.jsonl            # every request, one JSON per line

Use "--reply -" for a reply that is not JSON ("sorry, I cannot do that"). Use it from Python:

    from fake_llm import FakeLLM
    srv = FakeLLM(["{...}", "{...}"]); srv.base  # http://127.0.0.1:<port>
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLLM:
    def __init__(self, replies, port=0, delay=0.0, status=200, key=None, models=("fake-model", "other-model"),
                 log=None, fail_first=None, max_context=None, retry_after=None, finish_reason="stop"):
        self.replies = list(replies) or ["{}"]
        self.delay, self.status, self.key, self.models, self.log = delay, status, key, list(models), log
        self.finish_reason = finish_reason  # "length" simulates an answer cut off by max_tokens
        self.max_context = max_context  # simulate a small model: bigger requests are answered with HTTP 400
        self.retry_after = retry_after  # seconds, sent as Retry-After with error answers
        self.inflight = 0               # requests being answered right now
        self.max_inflight = 0           # highest number of requests answered at the same time
        self.fail_first = fail_first   # only the first N POSTs get the error status (None = all)
        self.requests = []          # every POST body (dict) plus "_path" and "_auth"
        self.gets = []              # (path, auth) of every GET
        self._n = 0
        self._lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                if code >= 400 and outer.retry_after:
                    self.send_header("Retry-After", str(outer.retry_after))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self):
                return outer.key is None or self.headers.get("Authorization") == f"Bearer {outer.key}"

            def do_GET(self):
                outer.gets.append((self.path, self.headers.get("Authorization")))
                if not self._authorized():
                    return self._send(401, {"error": "invalid api key"})
                if outer.status != 200:
                    return self._send(outer.status, {"error": "fake server failure"})
                if self.path.rstrip("/") == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": m} for m in outer.models]})
                if self.path.rstrip("/") == "/api/tags":
                    return self._send(200, {"models": [{"name": m} for m in outer.models]})
                self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                body["_path"], body["_auth"] = self.path, self.headers.get("Authorization")
                with outer._lock:
                    outer.requests.append(body)
                    i = min(outer._n, len(outer.replies) - 1)
                    outer._n += 1
                if outer.log:
                    with open(outer.log, "a") as f:
                        f.write(json.dumps(body) + "\n")
                with outer._lock:
                    outer.inflight += 1
                    outer.max_inflight = max(outer.max_inflight, outer.inflight)
                try:
                    time.sleep(outer.delay)
                    self._answer(body, i)
                finally:
                    with outer._lock:
                        outer.inflight -= 1

            def _answer(self, body, i):
                if outer.max_context:
                    tokens = sum(len(m["content"]) for m in body.get("messages", [])) / 3.0
                    if tokens > outer.max_context:
                        return self._send(400, {"error": {"message": (
                            f"This model's maximum context length is {outer.max_context} tokens. "
                            f"However, you requested about {int(tokens)} tokens in the messages.")}})
                if not self._authorized():
                    return self._send(401, {"error": "invalid api key"})
                if outer.status != 200 and (outer.fail_first is None or outer._n <= outer.fail_first):
                    return self._send(outer.status, {"error": "fake server failure"})
                text = outer.replies[i]
                if callable(text):          # a reply may depend on the request (parallel tests)
                    text = text(body)
                path = self.path.rstrip("/")
                if path == "/v1/chat/completions":
                    return self._send(200, {"id": "fake", "object": "chat.completion", "choices": [
                        {"index": 0, "finish_reason": outer.finish_reason, "message": {"role": "assistant", "content": text}}]})
                if path == "/api/chat":
                    return self._send(200, {"model": body.get("model"), "done": True,
                                            "message": {"role": "assistant", "content": text}})
                self._send(404, {"error": "not found"})

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _load(p):
    return "Sorry, I cannot do that." if p == "-" else open(p).read()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--reply", action="append", default=[], help="file with the answer; repeat for several rounds")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait before answering")
    ap.add_argument("--status", type=int, default=200, help="HTTP status to answer with")
    ap.add_argument("--fail-first", type=int, help="answer only the first N requests with --status")
    ap.add_argument("--max-context", type=int, help="reject requests above about N tokens (HTTP 400, like a real server)")
    ap.add_argument("--retry-after", type=int, help="send this Retry-After (seconds) with error answers")
    ap.add_argument("--key", help="require this bearer token")
    ap.add_argument("--model", action="append", help="model name to list (repeatable)")
    ap.add_argument("--log", help="append every request to this file (JSON lines)")
    a = ap.parse_args()
    srv = FakeLLM([_load(p) for p in a.reply], a.port, a.delay, a.status, a.key,
                  a.model or ("fake-model", "other-model"), a.log, a.fail_first, a.max_context, a.retry_after)
    print(f"fake LLM on {srv.base}  (OpenAI: {srv.base}/v1  Ollama: {srv.base})  Ctrl+C to stop", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
