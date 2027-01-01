"""Offline smoke tests using a synthetic streaming API, not a real GPU."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import benchmark

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions"
        assert payload["stream"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [{"choices": [{"delta": {"content": "Hello"}}]},
                  {"choices": [{"delta": {"content": " world"}}]},
                  {"choices": [], "usage": {"completion_tokens": 2}}]
        for event in events:
            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")
    def log_message(self, *args):
        pass

class BenchmarkTests(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(benchmark.percentile([1, 2, 3], .5), 2)
        self.assertIsNone(benchmark.percentile([], .95))
    def test_missing_usage(self):
        summary = benchmark.summarize([{"ok": True, "ttft_s": 1,
                    "latency_s": 2, "completion_tokens": None}], 2)
        self.assertIsNone(summary["aggregate_output_tokens_per_s"])
    def test_cli_with_mock_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)/"result.json"
                subprocess.run([sys.executable, "benchmark.py", "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1", "--model", "mock",
                    "--requests", "4", "--output", str(output)], check=True,
                    capture_output=True, timeout=20)
                result = json.loads(output.read_text())
                self.assertEqual(result["summary"]["successful"], 4)
                self.assertEqual(sum(r["completion_tokens"] for r in result["samples"]), 8)
                self.assertGreater(result["summary"]["aggregate_output_tokens_per_s"], 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

if __name__ == "__main__":
    unittest.main()
