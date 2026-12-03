#!/usr/bin/env python3
"""Generate the publishable Artifact page from handwriting_collector.html.

The Artifact platform supplies <!doctype>/<html>/<head>/<body> itself, so the
published file is the head fragment + body fragment only. One source of truth:
edit handwriting_collector.html and re-run this.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "handwriting_collector.html")
OUT = os.path.join(HERE, "artifact_collector.html")


def fragment(html, start, end):
    try:
        return html.split(start, 1)[1].split(end, 1)[0]
    except IndexError:
        sys.exit(f"marker {start!r} not found in {SRC}")


def main():
    html = open(SRC, encoding="utf-8").read()
    head = fragment(html, "<!-- HWGEN:HEAD-START -->", "<!-- HWGEN:HEAD-END -->")
    body = fragment(html, "<!-- HWGEN:BODY-START -->", "<!-- HWGEN:BODY-END -->")

    prompts = ""
    pj = os.path.join(HERE, "prompts.json")
    if os.path.exists(pj):
        ps = json.load(open(pj, encoding="utf-8"))
        for i, p in enumerate(ps):
            p.setdefault("id", f"p{i:04d}")
        prompts = ("<script>window.HWGEN_PROMPTS=" + json.dumps(ps, ensure_ascii=False)
                   + ";</script>\n")
        print(f"baked in {len(ps)} prompts from prompts.json")

    page = ("<title>Handwriting Sample Pad</title>\n" + head.strip() + "\n"
            + prompts + body.strip() + "\n")

    # The platform supplies the document skeleton, so the page must not carry one.
    # Scan with comments stripped: prose and CSS comments mention these names
    # harmlessly, and a raw substring search flags those as structure.
    import re
    scan = re.sub(r"<!--.*?-->", "", page, flags=re.S)
    scan = re.sub(r"/\*.*?\*/", "", scan, flags=re.S)
    for pat, label in ((r"<!doctype\b", "<!doctype>"), (r"</?html\b[^>]*>", "<html>"),
                       (r"</?body\b[^>]*>", "<body>"), (r"</?head\b[^>]*>", "<head>")):
        m = re.search(pat, scan, re.I)
        if m:
            sys.exit(f"{label} must not appear in an artifact page: {m.group(0)!r}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {OUT}  ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
