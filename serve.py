#!/usr/bin/env python3
"""Static server with HTTP Range support.

Python's http.server ignores Range headers, so video seeking silently breaks: the
browser refetches from byte 0 and scrubbing stutters or dies. This is the minimum
that makes <video> seekable.
"""
import os, re, sys, mimetypes, socketserver
from http.server import SimpleHTTPRequestHandler

ROOT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "app")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
RANGE = re.compile(r"bytes=(\d*)-(\d*)")

class H(SimpleHTTPRequestHandler):
    def __init__(self,*a,**k): super().__init__(*a, directory=ROOT, **k)
    def log_message(self, *a): pass

    def do_GET(self):
        rng = self.headers.get("Range")
        if not rng:
            return super().do_GET()
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().do_GET()
        m = RANGE.match(rng)
        if not m:
            return super().do_GET()
        size = os.path.getsize(path)
        s, e = m.group(1), m.group(2)
        start = int(s) if s else 0
        end = int(e) if e else size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers(); return
        length = end - start + 1
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1 << 16, remaining))
                if not chunk: break
                try: self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError): return
                remaining -= len(chunk)

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

class S(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

if __name__ == "__main__":
    print(f"serving {ROOT} at http://127.0.0.1:{PORT}/  (Range supported)")
    S(("127.0.0.1", PORT), H).serve_forever()
