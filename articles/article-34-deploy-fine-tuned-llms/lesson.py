import argparse
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def predict(report):
    return "urgent" if "blocked" in report.casefold() else "routine"

class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, result):
        body = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict":
            return self.send_json(404, {"error": "Use /predict"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError("Expected a JSON body up to 4096 bytes")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict) or not isinstance(data.get("report"), str) or not data["report"].strip():
                raise ValueError("report must be a nonempty string")
        except (ValueError, UnicodeError) as error:
            return self.send_json(400, {"error": str(error)})
        return self.send_json(200, {"priority": predict(data["report"]), "model_version": "priority-demo-1"})

def smoke_test():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            port = server.server_address[1]
            data = json.dumps({"report": "The exit is blocked."}).encode()
            request = urllib.request.Request(f"http://127.0.0.1:{port}/predict", data=data,
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:
                result = json.load(response)
            assert result == {"priority": "urgent", "model_version": "priority-demo-1"}
            print(result)
        finally:
            server.shutdown()
            worker.join()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        with ThreadingHTTPServer(("127.0.0.1", 8000), Handler) as server:
            server.serve_forever()
    else:
        smoke_test()
