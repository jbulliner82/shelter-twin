"""Headless-browser test of site/: serve it from a local static server, open selftest.html in headless Edge
with a throwaway profile, and compare the browser's embeddings with the Python ONNX embeddings.

Only the browser process started here is stopped. Writes results/site_test.json.
Usage: python -I src/site_test.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import functools  # noqa: E402
import http.server  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
RES = os.path.join(ROOT, "results")
IMG_DIR = os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train_images")
MODEL = os.path.join(SITE, "model", "dinov2_vits14_int8.onnx")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def main():
    # optional: python site_test.py <model path relative to site> <input size> <output json name>
    model_rel = sys.argv[1] if len(sys.argv) > 1 else "model/dinov2_vits14_int8.onnx"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 224
    out_name = sys.argv[3] if len(sys.argv) > 3 else "site_test.json"
    E.SIZE = size
    model_path = os.path.join(SITE, model_rel.replace("/", os.sep))
    pairs = pd.read_csv(os.path.join(RES, "pairs_fold0.csv"))
    files = [pairs["query"].iloc[0], pairs["query"].iloc[1]]
    pix = [E.load(os.path.join(IMG_DIR, f)) for f in files]
    tensors = [E.to_input(p[None]).astype("<f4").tobytes() for p in pix]
    sess = E.make_session(model_path, threads=4)
    py = [E.embed_imgs(sess, p[None])[0] for p in pix]
    py = [v / np.linalg.norm(v) for v in py]
    py32 = py
    if size == 224 and len(sys.argv) <= 1:
        sess32 = E.make_session(threads=4)
        py32 = [E.embed_imgs(sess32, p[None])[0] for p in pix]
        py32 = [v / np.linalg.norm(v) for v in py32]

    report, done, log = {}, threading.Event(), []

    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            log.append(fmt % args)

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/_test/manifest.json":
                return self._send(json.dumps({"images": [f"/_test/img/{i}.jpg" for i in range(len(files))],
                                              "tensors": [f"/_test/tensor/{i}.bin" for i in range(len(files))]}).encode(),
                                  "application/json")
            if self.path.startswith("/_test/img/"):
                i = int(self.path.rsplit("/", 1)[1].split(".")[0])
                return self._send(open(os.path.join(IMG_DIR, files[i]), "rb").read(), "image/jpeg")
            if self.path.startswith("/_test/tensor/"):
                i = int(self.path.rsplit("/", 1)[1].split(".")[0])
                return self._send(tensors[i], "application/octet-stream")
            return super().do_GET()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            report.update(json.loads(self.rfile.read(n)))
            self._send(b"ok", "text/plain")
            done.set()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=SITE))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not os.path.exists(EDGE):
        print("NO HEADLESS BROWSER: Edge not found at", EDGE)
        return 2
    profile = tempfile.mkdtemp(prefix="sheltertwin_edge_")
    proc = subprocess.Popen([EDGE, "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions",
                             "--disable-sync", "--no-default-browser-check", f"--user-data-dir={profile}",
                             f"http://127.0.0.1:{port}/selftest.html?model={model_rel}&size={size}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = done.wait(240)
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)  # only the browser started here
    srv.shutdown()
    if not ok:
        print("TIMEOUT: the page never reported. Requests seen:\n" + "\n".join(log[-30:]))
        return 1

    out = {k: v for k, v in report.items() if k not in ("images", "tensors")}
    out["requests_404"] = [l for l in log if '" 404' in l]
    out["cross_origin_requests"] = "none possible to observe here; the page only names relative URLs"
    if report.get("ok"):
        out["images"] = []
        for i, im in enumerate(report["images"]):
            b = np.array(im["embedding"], dtype=np.float32)
            out["images"].append({"file": f"starter test photo {i + 1}", "ms_runs": [round(x, 1) for x in im["ms"]],
                                  "cosine_browser_vs_python_8bit_own_resize": float(b @ py[i]),
                                  "cosine_browser_vs_python_full_precision_own_resize": float(b @ py32[i])})
        out["same_pixels"] = []
        for i, t in enumerate(report["tensors"]):
            b = np.array(t["embedding"], dtype=np.float32)
            out["same_pixels"].append({"file": f"starter test photo {i + 1}", "ms": round(t["ms"], 1),
                                       "cosine_browser_vs_python_8bit": float(b @ py[i]),
                                       "max_abs_difference": float(np.abs(b - py[i]).max())})
        out["cosine_between_the_two_photos_python"] = float(py[0] @ py[1])
    json.dump(out, open(os.path.join(RES, out_name), "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
