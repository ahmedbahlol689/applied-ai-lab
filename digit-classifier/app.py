from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.model import DigitMLP
from src.preprocess import data_url_to_vector


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODEL_PATH = ROOT / "models" / "digit_mlp.npz"
METRICS_PATH = ROOT / "models" / "metrics.json"


class DigitHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/metrics":
            if not METRICS_PATH.exists():
                self._send_json(404, {"error": "Train the model first with: python src/train.py"})
                return
            self._send_json(200, json.loads(METRICS_PATH.read_text(encoding="utf-8")))
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/predict":
            self._send_json(404, {"error": "Not found"})
            return
        if not MODEL_PATH.exists():
            self._send_json(400, {"error": "Model file is missing. Run: python src/train.py"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        try:
            payload = json.loads(body.decode("utf-8"))
            vector = data_url_to_vector(payload["image"])
            model = DigitMLP.load(str(MODEL_PATH))
            probabilities = model.predict_proba(vector)[0]
            prediction = int(probabilities.argmax())
            self._send_json(
                200,
                {
                    "prediction": prediction,
                    "confidence": float(probabilities[prediction]),
                    "probabilities": [float(p) for p in probabilities],
                },
            )
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def main() -> None:
    server = ThreadingHTTPServer(("localhost", 8000), DigitHandler)
    print("Local Digit Classifier running at http://localhost:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()
