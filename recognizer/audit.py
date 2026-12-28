"""Independent check of the whole run: recompute every score from the saved predictions and confirm the data sets never mix."""
import glob, json, re, numpy as np, pandas as pd
from sklearn.metrics import f1_score
W = "w/"; LET = list("ABCDEFGHIKLMNOPQRSTUVWXY"); ix = {l: i for i, l in enumerate(LET)}; rd = lambda f: pd.read_csv(f, keep_default_na=False)
fs, ms, mt = rd(W+"fs5.csv"), rd(W+"main_sample.csv"), rd(W+"main_test.csv"); y, sg, ym = fs.label.map(ix).values, fs.signer.values, mt.label.map(ix).values; bad = []
def check(n, ok): print("OK  " if ok else "FAIL", n); bad.append(n) if not ok else None
check("65,774 new-people photos", len(fs) == 65774); check("28,437 original-test photos", len(mt) == 28437); check("52,000 main training photos", len(ms) == 52000)
check("no test photo in training sample", not set(mt.path) & set(ms.path)); check("no duplicate rows", fs.path.is_unique and ms.path.is_unique and mt.path.is_unique)
check("signer and letter match the folder", all(p.split("/")[-3] == s and p.split("/")[-2].upper() == l for p, s, l in zip(fs.path, fs.signer, fs.label)))
check("main letters match the folder", all(p.split("/")[-2].upper() == l for d in (ms, mt) for p, l in zip(d.path, d.label)))
def sc(y, p): q = p.argmax(1); return [(q == y).mean(), f1_score(y, q, average="macro", labels=range(24), zero_division=0), (np.argsort(-p.astype("float32"), 1)[:, :3] == y[:, None]).any(1).mean()]
R = []
for m in ("plus", "fusion", "pool"):
    for s in "ABCDE":
        p, pm = np.load(f"{W}{m}_{s}.npy").astype("float32"), np.load(f"{W}{m}_main_{s}.npy").astype("float32"); t = y[sg == s]
        check(f"{m} {s}: sizes and probabilities", len(p) == len(t) and len(pm) == len(ym) and abs(p.sum(1) - 1).max() < .02 and np.isfinite(p).all())
        R.append([m, s, *sc(t, p), *sc(ym, pm)])
R = pd.DataFrame(R, columns=["model", "signer", "new_acc", "new_f1", "new_top3", "main_acc", "main_f1", "main_top3"])
for s in "ABCDE":
    for m in ("plus", "pool"):
        j = json.load(open(f"{W}{m}_{s}.json")); r = R[(R.model == m) & (R.signer == s)].iloc[0]; check(f"{m} {s}: matches its own log", abs(j["accuracy"] - r.new_acc) < 1e-3 and abs(j["main_test"]["accuracy"] - r.main_acc) < 1e-3)
    f = pd.read_csv(f"{W}final_{s}.csv").set_index("model"); q = R[R.signer == s].set_index("model")
    for a, b in (("image", "plus"), ("fusion", "fusion")): check(f"{b} {s}: matches the final table", abs(f.loc[a, "new_acc"] - q.loc[b, "new_acc"]) < 1e-3 and abs(f.loc[a, "main_acc"] - q.loc[b, "main_acc"]) < 1e-3)
    cm = pd.read_csv(f"{W}final_cm_{s}.csv", index_col=0, keep_default_na=False).values; check(f"confusion matrix {s}", cm.sum() == (sg == s).sum() and abs(np.trace(cm) / cm.sum() - q.loc["fusion", "new_acc"]) < 1e-3)
R.to_csv(W+"audit.csv", index=False); print("#AUDIT " + R.round(5).to_json(orient="values")); print(R.groupby("model").agg({c: ["mean", "std"] for c in R.columns[2:]}).round(4).to_string())
print("AUDIT", "PASSED" if not bad else "FAILED: " + "; ".join(bad))
