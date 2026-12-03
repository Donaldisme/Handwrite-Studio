"""Stream MathWriting and keep ONLY symbols/, stopping once past it.

gzip is not seekable, so a normal tool reads all 2.9 GB to find one folder.
Streaming lets us stop as soon as the archive moves on to the next directory --
and in this archive symbols/ comes first.
"""
import os, sys, tarfile, time, urllib.request

URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"
DEST = sys.argv[1]
os.makedirs(DEST, exist_ok=True)

class Counting:
    def __init__(self, f): self.f, self.n, self.t0 = f, 0, time.time()
    def read(self, k=-1):
        b = self.f.read(k); self.n += len(b); return b

resp = urllib.request.urlopen(URL, timeout=60)
total = int(resp.headers.get("Content-Length", 0))
src = Counting(resp)
got, seen_symbols, passed, other = 0, False, None, None
with tarfile.open(fileobj=src, mode="r|gz") as tf:
    for m in tf:
        name = m.name
        in_sym = "/symbols/" in name
        if in_sym or name.endswith("symbols.jsonl"):
            if m.isfile():
                tf.extract(m, DEST)
                if in_sym and name.endswith(".inkml"):
                    got += 1; seen_symbols = True
                    if got % 1000 == 0:
                        print(f"  {got:,} glyphs  ({src.n/1e6:,.0f} MB read)", flush=True)
        elif seen_symbols and m.isfile():
            passed, other = src.n, name     # moved on to the next folder: stop
            break
resp.close()
print(f"\nkept {got:,} glyph files")
print(f"read {src.n/1e6:,.1f} MB of {total/1e9:.2f} GB "
      f"({100*src.n/max(total,1):.2f}%) in {time.time()-src.t0:.0f}s")
if other:
    print(f"stopped at: {other}")
