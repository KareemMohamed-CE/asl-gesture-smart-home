"""Reference hub for the REST pathway: token check, confirmation for safety actions, simulated devices, and fault injection.
Standard library only. Devices are simulated in memory; this is not a commercial smart home platform."""
import json, random, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEVICES = {"light": ("off", "on"), "security": ("disarmed", "armed"), "door": ("locked", "unlocked")}
NEEDS_CONFIRM = {("security", "disarmed"), ("door", "unlocked")}

class Hub(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    def __init__(self, token, port=0, seed=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.token, self.lock, self.rng = token, threading.Lock(), random.Random(seed)
        self.state = {d: s[0] for d, s in DEVICES.items()}
        self.lose_request = self.lose_reply = 0.0   # probability that a message is lost before or after execution
        self.executed = 0
    def handle_error(self, request, client_address): pass

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    def log_message(self, *a): pass
    def reply(self, code, body):
        b = json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def drop(self): self.close_connection = True
    def do_POST(self):
        h = self.server; raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with h.lock: lose_a, lose_b = h.rng.random() < h.lose_request, h.rng.random() < h.lose_reply
        if lose_a: return self.drop()
        if self.headers.get("Authorization") != f"Bearer {h.token}": return self.reply(401, {"error": "invalid token"})
        parts = self.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "api" or parts[1] not in DEVICES or parts[2] not in ("state", "toggle"): return self.reply(404, {"error": "unknown endpoint"})
        d, action = parts[1], parts[2]
        try: body = json.loads(raw or b"{}"); assert isinstance(body, dict)
        except (ValueError, AssertionError): return self.reply(400, {"error": "invalid body"})
        with h.lock:
            target = body.get("target") if action == "state" else next(s for s in DEVICES[d] if s != h.state[d])
            if target not in DEVICES[d]: return self.reply(400, {"error": "invalid target"})
            if (d, target) in NEEDS_CONFIRM and body.get("confirmed") is not True: return self.reply(403, {"error": "confirmation required"})
            h.state[d] = target; h.executed += 1
        if lose_b: return self.drop()
        self.reply(200, {"device": d, "state": target})
