#!/usr/bin/env python3
"""
Serve the handwriting pad to an iPad on the same Wi-Fi, and write every sample
straight into the corpus on this Mac.

    python3 collect_server.py --out ~/hwgen/raw/own --writer loudon

Then open the printed http://<mac-ip>:8000/ in Safari on the iPad and write with
the Apple Pencil. Each "Save & next" POSTs the strokes here and lands as InkML in
<out>/<writer>/ — the same folder and format notebook 01 reads.

Standard library only: no pip install, no internet (beyond the KaTeX CDN for
rendering the prompts, which degrades to plain LaTeX source if unreachable).
"""
import argparse, http.server, json, os, re, socket, socketserver, sys, threading, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- InkML out --
from xml.sax.saxutils import escape
import hashlib

COLLECT_SCHEMA = "hwgen-collector-1"


def _safe(s, fallback="x"):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")
    return s[:60] or fallback


def sample_key(rec):
    payload = json.dumps([rec.get("label"), rec.get("writer_id"), rec.get("strokes"),
                          rec.get("captured_at")], sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def validate_record(rec):
    if not str(rec.get("label", "")).strip():
        raise ValueError("empty label")
    st = rec.get("strokes")
    if not isinstance(st, list) or not st:
        raise ValueError("no strokes")
    n = 0
    for s in st:
        if not isinstance(s, list) or not s:
            raise ValueError("empty stroke")
        for p in s:
            if len(p) < 3:
                raise ValueError(f"point with {len(p)} values, expected (x, y, t)")
            for v in p[:3]:
                if not isinstance(v, (int, float)) or v != v:
                    raise ValueError(f"non-finite coordinate {v!r}")
        n += len(s)
    if n < 2:
        raise ValueError(f"only {n} point(s) in the whole sample")
    if rec.get("content_type") not in ("math", "text", "symbol"):
        raise ValueError(f"bad content_type {rec.get('content_type')!r}")


def record_to_inkml(rec):
    """Exactly MathWriting's InkML dialect, so notebook 01's parse_own reads it."""
    ann = {
        "label": rec.get("label", ""),
        "contentType": rec.get("content_type", "math"),
        "writerId": rec.get("writer_id", "") or "",
        "sampleId": sample_key(rec),
        "promptId": rec.get("prompt_id", "") or "",
        "promptKind": rec.get("kind", "") or "",
        "capturedAt": rec.get("captured_at", "") or "",
        "inputType": rec.get("pointer_type", "") or "",
        "collector": COLLECT_SCHEMA,
    }
    cv = rec.get("canvas") or {}
    if cv:
        ann["captureCanvas"] = f"{cv.get('w')}x{cv.get('h')}@{cv.get('dpr')}"
    out = ['<ink xmlns="http://www.w3.org/2003/InkML">']
    for k, v in ann.items():
        if v != "":
            out.append(f'  <annotation type="{k}">{escape(str(v))}</annotation>')
    out += ['  <traceFormat>',
            '    <channel name="X" type="decimal" />',
            '    <channel name="Y" type="decimal" />',
            '    <channel name="T" type="decimal" units="ms" />',
            '  </traceFormat>']
    for i, st in enumerate(rec.get("strokes", [])):
        pts = ",".join(f"{float(p[0]):.2f} {float(p[1]):.2f} {float(p[2]):.1f}" for p in st)
        out.append(f'  <trace id="{i}">{pts}</trace>')
    out.append("</ink>")
    return "\n".join(out) + "\n"


def write_sample(rec, out_root, default_writer):
    rec = dict(rec)
    rec.setdefault("writer_id", default_writer)
    validate_record(rec)
    writer = _safe(rec.get("writer_id") or "anon", "anon")
    dest_dir = os.path.join(out_root, writer)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, f"{_safe(rec.get('prompt_id') or 'free')}_{sample_key(rec)}.inkml")
    if os.path.exists(dest):
        return dest, False
    tmp = dest + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(record_to_inkml(rec))
    os.replace(tmp, dest)
    return dest, True


# --------------------------------------------------------------------- page --
def build_page(html_path, prompts_json, reps, writer):
    html = open(html_path, encoding="utf-8").read()
    inject = ["<script>window.HWGEN_POST_URL='/save';"]
    if prompts_json:
        inject.append("window.HWGEN_PROMPTS=" + prompts_json + ";")
    inject.append(f"window.HWGEN_REPS={int(reps)};")
    inject.append("</script>")
    if writer:
        inject.append("<script>window.addEventListener('load',()=>{const w="
                      "document.getElementById('writer');"
                      f"if(w&&!w.value)w.value={json.dumps(writer)};}});</script>")
    marker = "<!-- HWGEN:BODY-START -->"
    if marker not in html:
        raise SystemExit(f"{html_path} is missing {marker} — is it the collector file?")
    return html.replace(marker, "".join(inject) + "\n" + marker, 1)


def lan_ip():
    """The address the iPad should use. No packets are actually sent."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))          # TEST-NET-1: routed nowhere
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def make_handler(page, out_root, writer, state, lock):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            body = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/status":
                with lock:
                    self._send(200, json.dumps(dict(state)))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/save":
                return self._send(404, json.dumps({"error": "not found"}))
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n <= 0 or n > 32 * 1024 * 1024:
                    raise ValueError(f"bad Content-Length {n}")
                rec = json.loads(self.rfile.read(n).decode("utf-8"))
                dest, created = write_sample(rec, out_root, writer)
                with lock:
                    if created:
                        state["saved"] += 1
                    else:
                        state["duplicates"] += 1
                    total = state["saved"]
                lab = str(rec.get("label", ""))[:28]
                ptype = rec.get("pointer_type", "?")
                print(f"  [{total:>4}] {'saved' if created else 'dup  '}  {lab:<30} "
                      f"{len(rec.get('strokes', [])):>2} strokes  via {ptype}", flush=True)
                self._send(200, json.dumps({"ok": True, "total": total,
                                            "file": os.path.basename(dest)}))
            except Exception as e:
                with lock:
                    state["rejected"] += 1
                print(f"  [!!] rejected: {type(e).__name__}: {e}", flush=True)
                self._send(400, json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))

        def log_message(self, *a):
            pass                                    # the POST handler does the logging
    return H


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/hwgen/raw/own"),
                    help="where InkML goes (default: ~/hwgen/raw/own)")
    ap.add_argument("--writer", default="", help="pre-fills the writer field")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reps", type=int, default=3, help="samples per prompt")
    ap.add_argument("--prompts", default="", help="optional JSON file with a prompt list")
    ap.add_argument("--html", default=os.path.join(HERE, "handwriting_collector.html"))
    a = ap.parse_args()

    prompts_json = ""
    if a.prompts:
        prompts = json.load(open(a.prompts, encoding="utf-8"))
        for i, p in enumerate(prompts):
            p.setdefault("id", f"p{i:04d}")
        prompts_json = json.dumps(prompts)
        print(f"prompt list: {len(prompts)} from {a.prompts}")

    out_root = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out_root, exist_ok=True)
    page = build_page(a.html, prompts_json, a.reps, a.writer)
    state = {"saved": 0, "duplicates": 0, "rejected": 0}
    lock = threading.Lock()

    existing = sum(1 for _, _, fs in os.walk(out_root) for f in fs if f.endswith(".inkml"))
    ip = lan_ip()
    print("\n" + "=" * 66)
    print(f"  writing to : {out_root}   ({existing:,} sample(s) already there)")
    print(f"  iPad opens : http://{ip}:{a.port}/")
    print(f"  this Mac   : http://localhost:{a.port}/")
    print("=" * 66)
    print("  Both devices must be on the SAME Wi-Fi. Nothing leaves your network.")
    print("  Ctrl-C to stop.\n")

    with Server(("0.0.0.0", a.port), make_handler(page, out_root, a.writer, state, lock)) as srv:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    print(f"\nstopped — {state['saved']:,} saved, {state['duplicates']:,} duplicate, "
          f"{state['rejected']:,} rejected this session")
    print(f"samples are in {out_root}")


if __name__ == "__main__":
    main()
