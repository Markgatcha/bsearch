#!/usr/bin/env python3
"""Run the bsearch and Meilisearch benchmarks and report medians.

Usage:
  python bench/run_all.py [--runs 5] [--limit 10] [--engines bsearch,bsearch-http,meilisearch]
                          [--json-out bench/results.json] [--port 7711]

Prerequisites (run from the repo root):
  blood build bsearch.bench.main --release --lto full -o bench/bsearch_bench.exe
  blood build bsearch.main --release --lto full -o bsearch.exe
  python bench/make_corpus.py          # downloads enwik8, writes bench/out/corpus.jsonl + queries.json
  # Meilisearch (optional): put meilisearch.exe in bench/out/ (Windows) or on PATH

Engines:
  bsearch       in-process benchmark driver (bench/bsearch_bench.exe): index time,
                index size, query latency p50/p95 and RSS around the library itself
  bsearch-http  bsearch.exe serve: all documents added in one HTTP request,
                queries over HTTP (keep-alive), same protocol as Meilisearch
  meilisearch   meilisearch.exe on a free port (default 7711), same bulk request and queries
"""
import argparse
import ctypes
import datetime
import http.client
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
CORPUS = os.path.join(OUT, "corpus.jsonl")
QUERIES = os.path.join(OUT, "queries.json")
BENCH_BIN = os.path.join(HERE, "bsearch_bench.exe" if os.name == "nt" else "bsearch_bench")
BSEARCH_BIN = os.path.join(ROOT, "bsearch.exe" if os.name == "nt" else "bsearch")
MEILI_BIN = os.path.join(OUT, "meilisearch.exe" if os.name == "nt" else "meilisearch")
BATCH = 1_000_000  # one bulk request for every engine


def dir_size(path):
    total = 0
    for base, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return total


def proc_mem(pid):
    """Return (rss_bytes, peak_rss_bytes) for pid, or (0, 0)."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        try:
            h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
            if not h:
                return 0, 0
            pmc = PMC()
            pmc.cb = ctypes.sizeof(pmc)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
            ctypes.windll.kernel32.CloseHandle(h)
            if not ok:
                return 0, 0
            return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)
        except Exception:
            return 0, 0
    try:
        rss = peak = 0
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    peak = int(line.split()[1]) * 1024
        return rss, peak
    except OSError:
        return 0, 0


def wait_health(port, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.05)
    return False


def http_json(conn, method, path, body=None):
    headers = {"Content-Type": "application/json"}
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception:
        parsed = {"raw": raw.decode("utf-8", "replace")}
    return resp.status, parsed


def load_corpus():
    docs = []
    with open(CORPUS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(line)
    return docs


def load_queries():
    with open(QUERIES, "r", encoding="utf-8") as f:
        return json.load(f)


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, (len(sorted_vals) * p) // 100)
    return sorted_vals[idx]


def summarize_latencies(lat_us):
    lat = sorted(lat_us)
    n = len(lat)
    return {
        "queries": n,
        "p50Us": percentile(lat, 50),
        "p95Us": percentile(lat, 95),
        "meanUs": round(sum(lat) / n, 1) if n else 0,
        "maxUs": lat[-1] if n else 0,
    }


def run_bsearch(runs, limit):
    rows = []
    for r in range(runs):
        idx_dir = os.path.join(OUT, "idx_bsearch")
        shutil.rmtree(idx_dir, ignore_errors=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [BENCH_BIN, CORPUS, QUERIES, idx_dir, str(limit)],
            capture_output=True, text=True, cwd=ROOT,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            print(f"bsearch_bench failed ({proc.returncode}): {proc.stderr[-800:]}", file=sys.stderr)
            sys.exit(1)
        line = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")][-1]
        row = json.loads(line)
        row["wallMs"] = round(wall_ms, 1)
        rows.append(row)
        print(f"  bsearch run {r + 1}/{runs}: index {row['indexMs']:.0f} ms, p50 {row['p50Us']} us, p95 {row['p95Us']} us, peak RSS {row['peakRssBytes'] / 1e6:.0f} MB", file=sys.stderr)
    return rows


def run_http_engine(name, cmd, port, docs, queries, limit, db_dir, is_meili):
    shutil.rmtree(db_dir, ignore_errors=True)
    os.makedirs(db_dir, exist_ok=True)
    log_path = os.path.join(OUT, f"{name}.log")
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        if not wait_health(port):
            raise RuntimeError(f"{name} did not become healthy on port {port}")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        # index
        t0 = time.perf_counter()
        batches = 0
        for i in range(0, len(docs), BATCH):
            batch = "[" + ",".join(docs[i : i + BATCH]) + "]"
            conn.request("POST", "/indexes/wiki/documents", body=batch.encode("utf-8"), headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            if r.status not in (200, 202):
                raise RuntimeError(f"{name} add failed: {r.status} {raw[:300]!r}")
            if is_meili:
                task_uid = json.loads(raw.decode("utf-8"))["taskUid"]
                while True:
                    st, task = http_json(conn, "GET", f"/tasks/{task_uid}")
                    if task.get("status") == "succeeded":
                        break
                    if task.get("status") == "failed":
                        raise RuntimeError(f"{name} task failed: {task}")
                    time.sleep(0.01)
            batches += 1
        index_ms = (time.perf_counter() - t0) * 1000.0
        index_bytes = dir_size(db_dir)
        # warmup
        for q in queries[:20]:
            http_json(conn, "POST", "/indexes/wiki/search", {"q": q, "limit": limit})
        # queries
        lat = []
        hits = 0
        for q in queries:
            tq = time.perf_counter_ns()
            status, resp = http_json(conn, "POST", "/indexes/wiki/search", {"q": q, "limit": limit})
            dt = (time.perf_counter_ns() - tq) / 1000.0
            if status != 200:
                raise RuntimeError(f"{name} search failed: {status} {resp}")
            lat.append(dt)
            hits += int(resp.get("estimatedTotalHits", len(resp.get("hits", []))))
        rss, peak = proc_mem(proc.pid)
        row = {"engine": name, "docs": len(docs), "batches": batches, "indexMs": round(index_ms, 1), "indexBytes": index_bytes}
        row.update(summarize_latencies(lat))
        row["rssBytes"] = rss
        row["peakRssBytes"] = peak
        row["hits"] = hits
        conn.close()
        return row
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log.close()


def run_meilisearch(runs, limit, port, docs, queries):
    rows = []
    for r in range(runs):
        db_dir = os.path.join(OUT, "meili_db")
        cmd = [
            MEILI_BIN, "--http-addr", f"127.0.0.1:{port}", "--db-path", db_dir,
            "--dump-dir", os.path.join(OUT, "meili_dumps"), "--snapshot-dir", os.path.join(OUT, "meili_snapshots"),
            "--no-analytics", "--env", "development", "--log-level", "ERROR",
        ]
        row = run_http_engine("meilisearch", cmd, port, docs, queries, limit, db_dir, True)
        rows.append(row)
        print(f"  meilisearch run {r + 1}/{runs}: index {row['indexMs']:.0f} ms, p50 {row['p50Us']:.0f} us, p95 {row['p95Us']:.0f} us, peak RSS {row['peakRssBytes'] / 1e6:.0f} MB", file=sys.stderr)
    return rows


def run_bsearch_http(runs, limit, port, docs, queries):
    rows = []
    for r in range(runs):
        db_dir = os.path.join(OUT, "bsearch_http_db")
        cmd = [BSEARCH_BIN, "serve", db_dir, "--port", str(port)]
        row = run_http_engine("bsearch-http", cmd, port, docs, queries, limit, db_dir, False)
        rows.append(row)
        print(f"  bsearch-http run {r + 1}/{runs}: index {row['indexMs']:.0f} ms, p50 {row['p50Us']:.0f} us, p95 {row['p95Us']:.0f} us, peak RSS {row['peakRssBytes'] / 1e6:.0f} MB", file=sys.stderr)
    return rows


METRICS = ["indexMs", "indexBytes", "openMs", "p50Us", "p95Us", "meanUs", "maxUs", "rssBytes", "peakRssBytes", "hits", "wallMs"]


def median_row(engine, rows):
    out = {"engine": engine, "runs": len(rows)}
    for key in METRICS:
        vals = [r[key] for r in rows if key in r]
        if vals:
            out[key] = statistics.median(vals)
            out[key + "_min"] = min(vals)
            out[key + "_max"] = max(vals)
    out["detail"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--engines", default="bsearch,bsearch-http,meilisearch")
    ap.add_argument("--port", type=int, default=7711)
    ap.add_argument("--json-out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    if not os.path.exists(CORPUS) or not os.path.exists(QUERIES):
        print("missing bench/out/corpus.jsonl or queries.json; run: python bench/make_corpus.py", file=sys.stderr)
        sys.exit(2)
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    docs = load_corpus()
    queries = load_queries()
    print(f"corpus: {len(docs)} docs, {os.path.getsize(CORPUS)} bytes; queries: {len(queries)}", file=sys.stderr)

    results = []
    if "bsearch" in engines:
        if not os.path.exists(BENCH_BIN):
            print(f"missing {BENCH_BIN}; build it with: blood build bsearch.bench.main --release --lto full -o bench/bsearch_bench.exe", file=sys.stderr)
            sys.exit(2)
        print("running bsearch (in-process)...", file=sys.stderr)
        results.append(median_row("bsearch", run_bsearch(args.runs, args.limit)))
    if "bsearch-http" in engines:
        if not os.path.exists(BSEARCH_BIN):
            print(f"missing {BSEARCH_BIN}; build it with: blood build bsearch.main --release --lto full -o bsearch.exe", file=sys.stderr)
            sys.exit(2)
        print("running bsearch-http...", file=sys.stderr)
        results.append(median_row("bsearch-http", run_bsearch_http(args.runs, args.limit, args.port + 1, docs, queries)))
    if "meilisearch" in engines:
        if not os.path.exists(MEILI_BIN):
            print(f"missing {MEILI_BIN}; download meilisearch-windows-amd64.exe into bench/out/", file=sys.stderr)
            sys.exit(2)
        print("running meilisearch...", file=sys.stderr)
        results.append(median_row("meilisearch", run_meilisearch(args.runs, args.limit, args.port, docs, queries)))

    out = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "runs": args.runs,
        "limit": args.limit,
        "corpus": {
            "name": "enwik8 (100 MB Wikipedia XML, one document per <page>)",
            "docs": len(docs),
            "jsonl_bytes": os.path.getsize(CORPUS),
            "queries": len(queries),
        },
        "results": results,
    }
    with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {args.json_out}", file=sys.stderr)
    for row in results:
        print(f"{row['engine']}: index {row['indexMs']:.0f} ms, size {row['indexBytes'] / 1e6:.1f} MB, p50 {row['p50Us']:.0f} us, p95 {row['p95Us']:.0f} us, peak RSS {row['peakRssBytes'] / 1e6:.0f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
