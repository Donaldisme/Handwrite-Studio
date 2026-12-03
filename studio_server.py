#!/usr/bin/env python3
"""Handwrite Studio: local, offline preview and PDF export. python3 studio_server.py"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.server
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "studio"
JOBS = {}
LOCK = threading.Lock()
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)
MAX_BODY = 24 * 1024 * 1024

EXAMPLES = {
    "math": {"header": {}, "items": [
        {"id": "1", "lines": [r"x^{2} - 5x + 6 = 0", r"(x-2)(x-3)=0", r"x=2\quad\text{or}\quad x=3"]},
        {"id": "2", "lines": [r"y=x^{3}+2x^{2}-5x", r"\frac{dy}{dx}=3x^{2}+4x-5", r"\text{The gradient changes with x.}"]},
        {"id": "3", "lines": [r"\text{The total uncertainty is small, so the result is reliable.}",
                                   r"\text{Therefore the answer is 3.0 cm to two significant figures.}"]}]},
    "repeats": {"header": {}, "items": [
        {"id": "", "lines": [r"\text{Every line, a little different.}"]},
        {"id": "", "lines": [r"x\quad x\quad x\quad x\quad x\quad x\quad x\quad x\quad x\quad x"] * 3},
        {"id": "", "lines": [r"\text{the answer the answer the answer}", r"\text{the result is small, so the result is reliable.}",
                                   r"x^{2}+x=2x\quad x^{3}-x=x(x^{2}-1)"]}]},
    "graph": {"header": {}, "items": [
        {"id": "1", "lines": [r"y=x^{2}-2x", r"\frac{dy}{dx}=2x-2", r"\text{The minimum is at } x=1,\quad y=-1."],
         "figure": {"size": [100, 65], "draw": [
             {"axes": {"x": [-1, 3], "y": [-2, 4], "xticks": [1, 2, 3], "yticks": [-1, 1, 2, 3], "xlabel": "x", "ylabel": "y"}},
             {"plot": {"expr": "x**2-2*x"}}, {"point": {"at": [1, -1], "label": "min"}}]}},
        {"id": "2", "lines": [r"\text{Forces on the block:}"], "figure": {"size": [80, 60], "draw": [
            {"rect": {"at": [-0.5, -0.5], "size": [1, 1]}},
            {"arrow": {"from": [0, 0], "to": [0, 1.8], "label": "N"}},
            {"arrow": {"from": [0, 0], "to": [0, -1.8], "label": "W"}},
            {"arrow": {"from": [0, 0], "to": [1.8, 0], "label": "F"}}]}}]}}


def mixed_line(line):
    """$...$ marks maths; ordinary English remains prose. No heuristic guessing."""
    if line.count("$") % 2:
        raise ValueError("A formula needs both opening and closing $ signs.")
    chunks = line.split("$")
    out = []
    for i, chunk in enumerate(chunks):
        if i % 2:
            if chunk.strip():
                out.append(chunk.strip())
        elif chunk:
            if any(c in chunk for c in "{}\\"):
                raise ValueError("Put LaTeX commands and braces inside $...$, or use JSON mode.")
            out.append(r"\text{%s}" % chunk)
    return "".join(out)


def handwriting_style(value="generated"):
    """Keep old drafts readable while selecting a single isolated inventory."""
    if value == "balanced":
        return "personal"
    if value not in ("generated", "personal"):
        raise ValueError("Choose either generated or personal handwriting.")
    return value


def profile_metadata(style):
    import hw_compose
    style = handwriting_style(style)
    bank = hw_compose.GlyphBank.for_homework(style=style)
    inventories = [bank, *getattr(bank, "function_banks", []), *getattr(bank, "chunk_banks", [])]
    labels = set().union(*(b.glyphs for b in inventories))
    return {"style": style, "origin": "provided" if style == "personal" else "imagegen",
            "natural_mm": bank.natural_mm,
            "letters": sum(len(k) == 1 and k.isascii() and k.isalpha() for k in labels),
            "digits": sum(len(k) == 1 and k.isascii() and k.isdigit() for k in labels),
            "words": sum(len(k) > 1 and not k.startswith("\\") for k in labels),
            "samples": sum(len(v) for b in inventories for v in b.glyphs.values()), "local": True}


def prepare_request(body):
    if not isinstance(body, dict):
        raise ValueError("Request must be a JSON object.")
    mode = body.get("mode", "page")
    if mode not in ("page", "sheet"):
        raise ValueError("Mode must be page or sheet.")
    answers = body.get("answers")
    if answers is None:
        text = body.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter some English text or a formula first.")
        paragraphs = re.split(r"\n\s*\n", text.strip())
        answers = {"header": body.get("header") or {}, "items": [
            {"id": str(i + 1) if body.get("numbered") else "",
             "lines": [mixed_line(line.strip()) for line in paragraph.splitlines() if line.strip()]}
            for i, paragraph in enumerate(paragraphs)]}
    if not isinstance(answers, (dict, list)):
        raise ValueError("Answers must be an object or list.")
    if len(json.dumps(answers)) > 60000:
        raise ValueError("Please render at most 60,000 characters at a time.")
    try:
        seed = int(body.get("seed", 28))
        cap = float(body.get("cap_mm", 3.3))
        variation = float(body.get("variation", 0.65))
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Size, naturalness and seed must be numbers.")
    if not 0 <= seed <= 2147483647:
        raise ValueError("Seed must be between 0 and 2147483647.")
    if not math.isfinite(cap) or not 2.0 <= cap <= 5.0:
        raise ValueError("Letter height must be between 2 and 5 mm.")
    if not math.isfinite(variation) or not 0 <= variation <= 1.6:
        raise ValueError("Naturalness must be between 0 and 1.6.")
    style = handwriting_style(body.get("style", "generated"))
    ink = body.get("ink", "#161616")
    if not isinstance(ink, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", ink):
        raise ValueError("Choose a valid ink colour.")
    upload = body.get("upload", "")
    if mode == "sheet" and (not isinstance(upload, str) or not re.fullmatch(r"[0-9a-f]{32}", upload)
                             or not (OUTPUT / upload / "worksheet.pdf").is_file()):
        raise ValueError("Upload a worksheet PDF first.")
    return answers, {"mode": mode, "seed": seed, "cap_mm": cap, "variation": variation,
                     "style": style,
                     "ink": ink, "ruled": bool(body.get("ruled", True)), "upload": upload}


def render_job(job_id, answers, options):
    folder = OUTPUT / job_id
    try:
        folder.mkdir(parents=True, exist_ok=True)
        answer_path = folder / "answers.json"
        answer_path.write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "settings.json").write_text(json.dumps(options, indent=2), encoding="utf-8")
        cmd = [sys.executable, str(ROOT / "hw_write.py"), options["mode"], "--answers", str(answer_path),
               "--out", str(folder / "handwriting.pdf"), "--seed", str(options["seed"]),
               "--cap-mm", str(options["cap_mm"]), "--variation", str(options["variation"]),
               "--style", options["style"], "--ink", options["ink"]]
        if options["mode"] == "sheet":
            cmd.extend(["--pdf", str(OUTPUT / options["upload"] / "worksheet.pdf")])
        if not options["ruled"]:
            cmd.append("--plain")
        start = time.monotonic()
        completed = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        try:
            report = json.loads(completed.stdout)
        except json.JSONDecodeError:
            detail = completed.stderr.strip().splitlines()
            raise ValueError((detail[-1] if detail else "The renderer could not complete this page.")[:600])
        if not (folder / "handwriting.pdf").exists():
            raise ValueError(report.get("error", "No PDF was created."))
        import fitz
        previews = []
        with fitz.open(folder / "handwriting.pdf") as doc:
            for i, page in enumerate(doc):
                filename = f"page-{i + 1}.png"
                page.get_pixmap(dpi=144).save(folder / filename)
                previews.append(f"/files/{job_id}/{filename}")
        report["render_seconds"] = round(time.monotonic() - start, 2)
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        result = {"state": "ready", "id": job_id, "style": options["style"],
                  "report": report, "previews": previews,
                  "pdf": f"/files/{job_id}/handwriting.pdf", "answers": f"/files/{job_id}/answers.json",
                  "report_url": f"/files/{job_id}/report.json"}
    except Exception as exc:
        result = {"state": "error", "id": job_id, "error": str(exc)[:600]}
    with LOCK:
        JOBS[job_id] = result


def upload_pdf(body):
    import fitz
    import hw_write
    encoded = body.get("data", "")
    if not isinstance(encoded, str):
        raise ValueError("PDF upload must contain base64 data.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except Exception:
        raise ValueError("Invalid PDF upload.")
    if len(data) > 16 * 1024 * 1024 or not data.startswith(b"%PDF"):
        raise ValueError("Choose a PDF under 16 MB.")
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("Remove the PDF password before uploading.")
        if not 1 <= len(doc) <= 40:
            raise ValueError("Choose a PDF with 1 to 40 pages.")
        if any(p.rect.width > 2000 or p.rect.height > 2000 for p in doc):
            raise ValueError("This PDF page is too large; use normal paper dimensions.")
        slots = hw_write.detect_slots(doc)
        uid = uuid.uuid4().hex
        dest = OUTPUT / uid
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "worksheet.pdf").write_bytes(data)
        doc[0].get_pixmap(dpi=100).save(dest / "worksheet.png")
        return {"id": uid, "pages": len(doc), "slots": [s.as_json(i) for i, s in enumerate(slots)],
                "preview": f"/files/{uid}/worksheet.png"}


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "HandwriteStudio/1.0"

    def log_message(self, fmt, *args):
        if args and str(args[1] if len(args) > 1 else "") not in ("200", "202"):
            super().log_message(fmt, *args)

    def allowed(self):
        hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host in hosts and (not origin or origin in {"http://" + h for h in hosts})

    def send_bytes(self, data, content_type, status=200, download=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="handwriting.pdf"')
        self.end_headers()
        self.wfile.write(data)

    def json(self, value, status=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False, default=float).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        if not self.allowed():
            return self.json({"error": "Only this local Studio can access the service."}, 403)
        url = urlsplit(self.path)
        path = url.path
        if path == "/favicon.ico":
            return self.send_bytes(b"", "image/x-icon", status=204)
        if path == "/api/profile":
            try:
                style = parse_qs(url.query).get("style", ["generated"])[0]
                return self.json(profile_metadata(style))
            except ValueError as exc:
                return self.json({"error": str(exc)}, 400)
        if path.startswith("/api/examples/"):
            key = path.rsplit("/", 1)[-1]
            return self.json(EXAMPLES[key]) if key in EXAMPLES else self.json({"error": "Unknown example"}, 404)
        if path.startswith("/api/jobs/"):
            with LOCK:
                result = JOBS.get(path.rsplit("/", 1)[-1])
            return self.json(result) if result else self.json({"error": "Job not found"}, 404)
        static = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
        if path in static:
            target = ROOT / "studio" / static[path]
        elif re.fullmatch(r"/files/[0-9a-f]{32}/(?:handwriting\.pdf|answers\.json|report\.json|worksheet\.png|page-[1-9][0-9]*\.png)", path):
            target = OUTPUT / path.split("/")[2] / path.split("/")[3]
        else:
            return self.json({"error": "Not found"}, 404)
        if not target.is_file():
            return self.json({"error": "Not found"}, 404)
        mime = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".png": "image/png", ".pdf": "application/pdf",
                ".json": "application/json; charset=utf-8"}.get(target.suffix, "application/octet-stream")
        self.send_bytes(target.read_bytes(), mime, download=path.startswith('/files/') and target.suffix == ".pdf")

    def do_POST(self):
        if not self.allowed():
            return self.json({"error": "Only this local Studio can access the service."}, 403)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.json({"error": "Expected application/json"}, 415)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                return self.json({"error": "Request too large or empty"}, 413)
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Request must be an object.")
            if self.path == "/api/upload":
                return self.json(upload_pdf(body))
            if self.path != "/api/render":
                return self.json({"error": "Not found"}, 404)
            answers, options = prepare_request(body)
            with LOCK:
                if sum(j["state"] == "working" for j in JOBS.values()) >= 3:
                    return self.json({"error": "Please wait for the current previews to finish."}, 429)
                job_id = uuid.uuid4().hex
                JOBS[job_id] = {"state": "working", "id": job_id}
            POOL.submit(render_job, job_id, answers, options)
            self.json({"id": job_id, "state": "working"}, 202)
        except (ValueError, TypeError, KeyError) as exc:
            self.json({"error": str(exc)[:600]}, 400)
        except Exception:
            self.json({"error": "Could not read this file. Please check it and try again."}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Handwrite Studio · {url}\nLocal files only. Press Ctrl+C to stop.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        POOL.shutdown(wait=False)


if __name__ == "__main__":
    main()
