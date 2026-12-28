"""Reads extra_runs.jsonl: repeats of the main run with other random seeds, one training dataset only, or another image network (extra.py; every run that was started is in the file)."""
import json, os
S5 = "ABCDE"; RUNS = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_runs.jsonl"), encoding="utf8") if l.strip()]
def run(pool, seed, signer, net="mobilenetv2"):
    q = [r for r in RUNS if (r["pool"], r["seed"], r["signer"], r["net"]) == (pool, seed, signer, net)]; assert len(q) == 1, (pool, seed, signer, net, len(q)); return q[0]
def complete(pool, seed, net="mobilenetv2"): return all(any((r["pool"], r["seed"], r["signer"], r["net"]) == (pool, seed, s, net) for r in RUNS) for s in S5)
# extra.py counts an image in which no hand was found as the letter A for the landmark classifier alone. The paper counts it as an error, so the images of A
# without a found hand (the same ones in every run, because the landmark files are the same) are subtracted: signers A-E, and the test part of the main dataset.
MISSED = {"A": 3 / 12547, "B": 1 / 13898, "C": 12 / 13393, "D": 0, "E": 1 / 12782, "main": 284 / 28437}
def get(pool, seed, branch, test="new", what="acc", net="mobilenetv2"):
    fix = lambda s: MISSED[s if test == "new" else "main"] if branch == "landmark" and what == "acc" else 0
    return [run(pool, seed, s, net)[branch][test][what] - fix(s) for s in S5]
def replay(pool, seed, k, what, net="mobilenetv2"): return [next(x for x in run(pool, seed, s, net)["replay"] if x["k"] == k)[what] for s in S5]
MAIN_ONLY = run("main", 0, "ALL")
