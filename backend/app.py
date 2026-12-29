"""Zero-dependency HTTP REST API & static file server for T20 Score Projection."""

from __future__ import annotations

import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from ml.predict import T20ScorePredictor

PREDICTOR: T20ScorePredictor | None = None


def get_predictor() -> T20ScorePredictor:
    global PREDICTOR
    if PREDICTOR is None:
        if not config.MODEL_ARTIFACT_PATH.exists():
            from data.generate_dataset import generate_dataset
            from ml.train import train_and_export

            generate_dataset()
            train_and_export()
        PREDICTOR = T20ScorePredictor()
    return PREDICTOR


class T20APIHandler(BaseHTTPRequestHandler):
    """Serves REST JSON endpoints under /api/* and static frontend assets."""

    def log_message(self, format: str, *args) -> None:
        # Keep console output crisp and readable.
        if "/api/" in (args[0] if args else ""):
            print(f"[API] {format % args}")

    def _send_json(self, status: int, data: dict | list) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, req_path: str) -> None:
        rel = "index.html" if req_path in ("/", "") else req_path.lstrip("/")
        safe_target = (config.FRONTEND_DIR / rel).resolve()
        if not str(safe_target).startswith(str(config.FRONTEND_DIR.resolve())) or not safe_target.is_file():
            # Fallback to index.html for unknown non-file routes
            safe_target = config.FRONTEND_DIR / "index.html"
            if not safe_target.is_file():
                self._send_json(404, {"error": "Frontend files not found."})
                return

        content_type, _ = mimetypes.guess_type(str(safe_target))
        if safe_target.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"
        elif safe_target.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif safe_target.suffix == ".svg":
            content_type = "image/svg+xml"
        elif not content_type:
            content_type = "application/octet-stream"

        data = safe_target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            pred = get_predictor()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model_version": pred.version,
                    "trained_at": pred.trained_at,
                },
            )
            return

        if path == "/api/metadata":
            pred = get_predictor()
            self._send_json(
                200,
                {
                    "teams": config.TEAMS,
                    "venues": config.VENUES,
                    "pitch_types": config.PITCH_TYPES,
                    "ensemble_weights": pred.weights,
                    "trained_at": pred.trained_at,
                    "models": [
                        {"id": "ensemble", "name": "Weighted Ensemble", "short": "Ensemble"},
                        {"id": "gradient_boosting", "name": "Gradient Boosting", "short": "GBR"},
                        {"id": "random_forest", "name": "Random Forest", "short": "RF"},
                        {"id": "ridge", "name": "Ridge Regression", "short": "Ridge"},
                        {"id": "crr_baseline", "name": "CRR Baseline", "short": "CRR"},
                    ],
                },
            )
            return

        if path == "/api/metrics":
            pred = get_predictor()
            self._send_json(200, pred.metrics)
            return

        if path == "/api/sample-matches":
            pred = get_predictor()
            self._send_json(200, {"matches": pred.sample_matches})
            return

        self._send_static(path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "Request body must be a JSON object."})
                return
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
            return

        try:
            pred = get_predictor()
            result = pred.predict(payload)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": f"Prediction failed: {exc}"})


def create_server(host: str = config.DEFAULT_HOST, port: int = config.DEFAULT_PORT) -> ThreadingHTTPServer:
    get_predictor()
    return ThreadingHTTPServer((host, port), T20APIHandler)


def main() -> None:
    port_env = os.environ.get("PORT")
    host = os.environ.get("HOST", "0.0.0.0" if port_env else config.DEFAULT_HOST)
    port = int(port_env) if port_env else config.DEFAULT_PORT
    server = create_server(host=host, port=port)
    print(f"T20 Score Projection server running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
