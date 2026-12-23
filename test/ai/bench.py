#!/usr/bin/env python3
"""Benchmark: how well does a model drive the AI assistant?

Every task is a request plus the size the finished solid must have (bounding box, volume).
The model builds it through `solvespace-cli ai-sketch`; the result is read back from the
--report-json file, so the score does not depend on how the answer looked, only on the solid.

Real model (any Ollama / OpenAI compatible server):
    bench.py build/bin/solvespace-cli --endpoint http://127.0.0.1:11434 --model qwen2.5-coder:7b \
        --context 8192 --repeat 3 -j 2 [--plan] [--schema on] [--only plate,table] [--json out.json]
Extra options after "--" go to ai-sketch unchanged.

Self test (checks the tasks and the scoring with a fake server that answers with the references):
    bench.py build/bin/solvespace-cli --selftest

Tasks: test/ai/examples/*.json (single sketches, edits) and test/ai/bench_tasks.json
(multi-body parts: planes, repeat, cut).
"""
import argparse, concurrent.futures, glob, json, os, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_tasks():
    tasks = []
    for p in sorted(glob.glob(str(HERE / "examples" / "[!_]*.json"))):
        d = json.load(open(p))
        if "description" not in d or "expect" not in d:
            continue
        ref = d["sketch_json"]
        ref = json.loads(ref) if isinstance(ref, str) else ref
        cur = d.get("current_sketch")
        if isinstance(cur, str):
            cur = None if cur in ("", "none") else json.loads(cur)
        tasks.append({"name": d.get("name", Path(p).stem), "description": d["description"], "expect": d["expect"],
                      "reference": ref, "base": cur})
    for t in json.load(open(HERE / "bench_tasks.json")):
        t.setdefault("base", None)
        tasks.append(t)
    return tasks


def judge(rep, expect):
    """Returns (ok, why)."""
    if rep is None:
        return False, "no report"
    if rep.get("status") not in ("ok",):
        return False, "status %s: %s" % (rep.get("status"), (rep.get("report") or "").strip().splitlines()[0:1])
    if not rep.get("solid"):
        return False, "no solid"
    for got, want, axis in zip(rep["bbox"], expect["bbox"], "xyz"):
        if abs(got - want) > max(0.5, 0.02 * want):
            return False, "size %s is %.1f, wanted %.1f" % (axis, got, want)
    if "volume" in expect and abs(rep["volume"] - expect["volume"]) > 0.03 * expect["volume"]:
        return False, "volume %.0f, wanted %.0f" % (rep["volume"], expect["volume"])
    return True, ""


def run_task(cli, task, args, extra, endpoint, tmp):
    d = Path(tmp) / task["name"]
    d.mkdir(parents=True, exist_ok=True)
    cmd = [cli, "ai-sketch", "-p", task["description"], "-o", str(d / "out.slvs"), "--report-json", str(d / "rep.json"),
           "--api", args.api, "--endpoint", endpoint, "--model", args.model, "--context", str(args.context),
           "--retries", str(args.retries), "--http-retries", "3", "--timeout", str(args.timeout)]
    if args.plan:
        cmd.append("--plan")
    if args.schema:
        cmd += ["--schema", args.schema]
    if task.get("base"):
        # the part to edit is made from the task's own "current sketch"
        (d / "base.json").write_text(json.dumps(task["base"]))
        r = subprocess.run([cli, "ai-sketch", "--from-json", str(d / "base.json"), "-o", str(d / "base.slvs")],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return {"name": task["name"], "ok": False, "why": "bad base: " + r.stderr[-200:], "secs": 0}
        cmd += ["--edit", str(d / "base.slvs")]
    cmd += extra
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout * (args.retries + 2) * 2 + 600)
        err = r.stderr
    except subprocess.TimeoutExpired:
        err = "timeout"
    secs = time.time() - t0
    rep = None
    if (d / "rep.json").exists():
        try:
            rep = json.loads((d / "rep.json").read_text())
        except ValueError:
            pass
    ok, why = judge(rep, task["expect"])
    attempts = err.count("] asking ")
    return {"name": task["name"], "ok": ok, "why": why, "secs": round(secs, 1), "attempts": attempts}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cli")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11434")
    ap.add_argument("--api", default="ollama")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--repeat", type=int, default=1, help="runs per task (models are random)")
    ap.add_argument("-j", type=int, default=1, help="tasks in parallel")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--schema", choices=["on", "off"])
    ap.add_argument("--only", help="comma separated task names or name parts")
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--selftest", action="store_true")
    args, extra = ap.parse_known_args()
    extra = [e for e in extra if e != "--"]

    tasks = load_tasks()
    if args.only:
        keys = args.only.split(",")
        tasks = [t for t in tasks if any(k in t["name"] for k in keys)]
    if not tasks:
        sys.exit("no tasks selected")

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        servers = []
        if args.selftest:
            from fake_llm import FakeLLM
            args.api, args.model, args.retries = "openai", "fake", 0
        with concurrent.futures.ThreadPoolExecutor(max(1, args.j)) as ex:
            for t in tasks:
                for rep in range(args.repeat):
                    endpoint = args.endpoint
                    tt = dict(t, name=t["name"] + ("" if args.repeat == 1 else "#%d" % (rep + 1)))
                    if args.selftest:
                        srv = FakeLLM([json.dumps(t["reference"])])
                        servers.append(srv)
                        endpoint = srv.base + "/v1"
                    jobs.append(ex.submit(run_task, args.cli, tt, args, extra, endpoint, tmp))
            results = [j.result() for j in jobs]
        for s in servers:
            try:
                s.close()
            except Exception:
                pass

    width = max(len(r["name"]) for r in results)
    for r in results:
        print("%-*s  %s  %6.1fs  %s" % (width, r["name"], "PASS" if r["ok"] else "FAIL", r["secs"], r["why"]))
    passed = sum(r["ok"] for r in results)
    print("\n%d of %d passed (%.0f %%)" % (passed, len(results), 100.0 * passed / len(results)))
    if args.json:
        json.dump({"model": args.model, "context": args.context, "plan": args.plan, "schema": args.schema,
                   "passed": passed, "total": len(results), "results": results}, open(args.json, "w"), indent=1)
    sys.exit(0 if (passed == len(results) or not args.selftest) else 1)


if __name__ == "__main__":
    main()
