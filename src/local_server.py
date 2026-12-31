"""A small web server for this PC only, used by START-RATING.bat and START-SITE.bat.

- Listens on 127.0.0.1 only, so no other device can reach it.
- Serves one folder of plain files.
- With --ratings it also keeps the rating study's answers: the page sends them here and they are written to
  results/ratings/ as one CSV per rater. Nothing else can be written, and only this server's own page may send.
- Opens the page in Microsoft Edge, in the "Contests and Bounties" profile if that profile is found.
- Stops when its window is closed.

Usage: python -I src/local_server.py --dir site-dev --page rate.html --ratings --port 8765
"""
import argparse
import functools
import http.server
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATINGS = os.path.join(ROOT, "results", "ratings")
HEADER = "rater,study,trial,query,left,right,looks_more_alike,would_sponsor,seconds,answered_at"
EDGE_PATHS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
PROFILE_NAME = "Contests and Bounties"
ROW = re.compile(r"^[A-Za-z0-9_-]{1,20},shelter-twin-rating-1,\d{1,3},queries/q\d{3}\.jpg,gallery/\d{3}\.jpg,gallery/\d{3}\.jpg,"
                 r"(left|right|cant_tell),(left|right|neither),\d{1,6}(\.\d)?,[0-9T:.\-]{20,30}Z$")


def edge_profile_directory():
    """The folder name Edge uses for the project's profile (for example "Profile 3"), or None if it cannot be found.
    Reads only the list of profile names from Edge's own settings file."""
    try:
        state = os.path.join(os.environ["LOCALAPPDATA"], "Microsoft", "Edge", "User Data", "Local State")
        info = json.load(open(state, encoding="utf-8"))["profile"]["info_cache"]
        hits = [d for d, v in info.items() if v.get("name") == PROFILE_NAME]
        return hits[0] if len(hits) == 1 else None
    except Exception:
        return None


def open_page(url):
    edge = next((p for p in EDGE_PATHS if os.path.exists(p)), None)
    if not edge:
        print("Microsoft Edge was not found. Open this address in a browser yourself:", url)
        return
    profile = edge_profile_directory()
    args = [edge] + ([f"--profile-directory={profile}"] if profile else []) + [url]
    print(f'Opening Edge in {("the " + PROFILE_NAME + " profile") if profile else "its default window (the project profile was not found)"}.')
    subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_handler(directory, ratings, origin):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=directory, **k)

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _own_page(self):
            # only a page served by this server may read or write answers (other web sites are refused)
            return self.headers.get("Origin") in (None, origin()) and self.headers.get("Host") == origin().split("//")[1] \
                and (self.command == "GET" or self.headers.get("Origin") == origin())

        def do_GET(self):
            if ratings and self.path.startswith("/ratings/"):
                name = self.path[len("/ratings/"):]
                if not self._own_page() or not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", name):
                    return self._json(403, {"ok": False})
                p = os.path.join(RATINGS, f"shelter-twin-ratings-{name}.csv")
                return self._json(200, {"ok": True, "csv": open(p, encoding="utf-8").read() if os.path.exists(p) else ""})
            return super().do_GET()

        def do_POST(self):
            if not ratings or self.path != "/save-ratings":
                return self._json(404, {"ok": False, "error": "not found"})
            if not self._own_page():
                return self._json(403, {"ok": False, "error": "only this study's own page may save answers"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 200_000:
                return self._json(413, {"ok": False, "error": "too large"})
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                rater, text = data["rater"], data["csv"]
            except Exception:
                return self._json(400, {"ok": False, "error": "not understood"})
            lines = text.strip().split("\n") if isinstance(text, str) else []
            if (not isinstance(rater, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", rater) or not lines or lines[0] != HEADER
                    or len(lines) > 151 or any(not ROW.match(l) or not l.startswith(rater + ",") for l in lines[1:])
                    or len({l.split(",")[2] for l in lines[1:]}) != len(lines) - 1):
                return self._json(400, {"ok": False, "error": "the answers file is not in the expected form"})
            os.makedirs(RATINGS, exist_ok=True)
            path = os.path.join(RATINGS, f"shelter-twin-ratings-{rater}.csv")
            with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines) + "\n")
            os.replace(path + ".tmp", path)
            return self._json(200, {"ok": True, "saved": len(lines) - 1, "file": os.path.basename(path)})

    return Handler


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--page", default="index.html")
    a.add_argument("--port", type=int, default=0, help="preferred port; another free one is used if it is taken")
    a.add_argument("--ratings", action="store_true")
    args = a.parse_args()
    directory = os.path.join(ROOT, args.dir)
    if not os.path.exists(os.path.join(directory, args.page)):
        print(f"Cannot find {os.path.join(args.dir, args.page)}. Has it been built?")
        return 1
    box = {}
    handler = make_handler(directory, args.ratings, lambda: box["origin"])
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)     # the usual port is taken: use any free one
    box["origin"] = f"http://127.0.0.1:{srv.server_address[1]}"
    url = f"{box['origin']}/{args.page}"
    print(f"Serving {args.dir} at {url}\nOnly this computer can reach it. Close this window to stop.", flush=True)
    if args.ratings:
        print(f"Answers are saved in {RATINGS}", flush=True)
    if not os.environ.get("SHELTER_NO_BROWSER"):
        open_page(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
