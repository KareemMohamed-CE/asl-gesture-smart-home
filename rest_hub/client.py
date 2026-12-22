"""Action layer for the REST pathway. A lost reply is reported or retried according to the policy."""
import http.client, json

class Client:
    def __init__(self, port, token, timeout=1.0): self.port, self.token, self.timeout, self.c = port, token, timeout, None
    def _once(self, path, body):
        if self.c is None: self.c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            self.c.request("POST", path, json.dumps(body), {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
            r = self.c.getresponse(); return r.status, json.loads(r.read())
        except (OSError, http.client.HTTPException):
            self.c.close(); self.c = None; return None, None
    def set_state(self, device, target, confirmed=False, retries=0):
        """Explicit target state: safe to repeat."""
        for _ in range(retries + 1):
            r = self._once(f"/api/{device}/state", {"target": target, "confirmed": confirmed})
            if r[0] is not None: return r
        return r
    def toggle(self, device, confirmed=False, retries=0):
        """Toggle: repeating it after a lost reply can reverse the first command."""
        for _ in range(retries + 1):
            r = self._once(f"/api/{device}/toggle", {"confirmed": confirmed})
            if r[0] is not None: return r
        return r
