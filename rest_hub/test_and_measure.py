"""Checks the hub, then measures latency, concurrency, and message loss. Usage: python test_and_measure.py [out.json] [quick]"""
import json, platform, secrets, statistics as st, sys, threading, time
from hub import Hub
from client import Client
QUICK = "quick" in sys.argv; N = 200 if QUICK else 2000
TOKEN = secrets.token_hex(16)
def start(seed=0):
    h = Hub(TOKEN, seed=seed); threading.Thread(target=h.serve_forever, daemon=True).start(); return h
pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
def summary(v): return {"n": len(v), "mean_ms": st.mean(v), "sd_ms": st.stdev(v), "median_ms": st.median(v), "p95_ms": pct(v, .95), "max_ms": max(v)}
h = start(); c = Client(h.server_address[1], TOKEN)
# functional checks
assert c.set_state("light", "on") == (200, {"device": "light", "state": "on"}) and h.state["light"] == "on"
assert Client(h.server_address[1], "wrong").set_state("light", "off")[0] == 401 and h.state["light"] == "on"
assert c.set_state("door", "unlocked")[0] == 403 and h.state["door"] == "locked"
assert c.set_state("door", "unlocked", confirmed=True)[0] == 200 and c.set_state("door", "locked")[0] == 200
assert c.set_state("door", "open")[0] == 400 and c.set_state("oven", "on")[0] == 404 and c.toggle("security")[0] == 200 and c.toggle("security")[0] == 403
h.lose_request = 1; assert c.set_state("light", "off") == (None, None) and h.state["light"] == "on"
h.lose_request = 0; h.lose_reply = 1; assert c.set_state("light", "off") == (None, None) and h.state["light"] == "off"; h.lose_reply = 0
h.shutdown(); h.server_close(); assert Client(h.server_address[1], TOKEN).set_state("light", "on") == (None, None)
print("CHECKS PASSED"); out = {"python": platform.python_version(), "system": platform.platform(), "n_per_client": N, "latency": {}, "loss": []}
for clients in (1, 4, 16):
    h = start(); v, fail = [], []
    def work(i):
        k = Client(h.server_address[1], TOKEN)
        for j in range(20): k.set_state("light", "on")
        for j in range(N // (1 if clients == 1 else 4)):
            t = time.perf_counter(); r = k.set_state("light", "on" if j % 2 else "off"); d = (time.perf_counter() - t) * 1e3
            v.append(d); r[0] == 200 or fail.append(r)
    T = [threading.Thread(target=work, args=(i,)) for i in range(clients)]; [t.start() for t in T]; [t.join() for t in T]
    out["latency"][clients] = {**summary(v), "failed": len(fail)}; h.shutdown(); h.server_close()
# loss: half of the lost messages are requests and half are replies. Is the light in the intended state after each command?
M = 500 if QUICK else 5000
for rate in (0, .01, .05, .10):
    for policy in ("toggle, no retry", "toggle, one retry", "target state, no retry", "target state, one retry", "target state, two retries"):
        h = start(seed=1); h.lose_request = h.lose_reply = rate / 2; k = Client(h.server_address[1], TOKEN); wrong = silent = 0
        retries = {"no": 0, "one": 1, "two": 2}[policy.split(", ")[1].split()[0]]
        for j in range(M):
            want = "on" if h.state["light"] == "off" else "off"   # the user always asks for the other state
            r = k.toggle("light", retries=retries) if policy.startswith("toggle") else k.set_state("light", want, retries=retries)
            bad = h.state["light"] != want; wrong += bad; silent += bad and r[0] == 200
        out["loss"].append({"loss_rate": rate, "policy": policy, "commands": M, "wrong_state": wrong / M, "wrong_but_reported_ok": silent / M}); h.shutdown(); h.server_close()
print(json.dumps(out, indent=1))
if len(sys.argv) > 1 and sys.argv[1].endswith(".json"): json.dump(out, open(sys.argv[1], "w"), indent=1)
