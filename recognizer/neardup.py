"""Smallest 64-bit difference-hash distance from each original-test photo to a training photo of the same letter that the new main model used (52,000 photos)."""
import sys, json, hashlib, base64, numpy as np, pandas as pd, cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); S = sys.argv[1]; al = pd.read_csv(S+"/run/main.csv", keep_default_na=False); al["label"] = al.path.str.replace("\\", "/").str.split("/").str[-2].str.upper(); al["order"] = al.groupby("label").cumcount()
L = list("ABCDEFGHIKLMNOPQRSTUVWXY"); ya = al.label.map({l: i for i, l in enumerate(L)}).fillna(-1).astype(int).values; rem = json.load(open(S+"/run/removed.json")); ov = np.zeros(len(al), bool)
for c, o in rem.items(): ov |= (al.label.values == c) & np.isin(al.order.values, o)
us = np.flatnonzero((ya >= 0) & ~ov); block = (al.order // 100).values; rng = np.random.default_rng(3); parts = ([], [], [])
for c in range(24):
    i = us[ya[us] == c]; un = block[i]; u = rng.permutation(np.unique(un)); h = max(1, round(.15 * len(u)))
    for p, g in zip(parts, (u[2*h:], u[:h], u[h:2*h])): p.append(i[np.isin(un, g)])
tr, va, te = [np.concatenate(p) for p in parts]; sm = al.iloc[tr][["path"]].assign(i=tr).sample(52000, random_state=0).i.values
rel = lambda ix: ["/".join(al.path[i].replace("\\", "/").split("/")[-2:]) for i in ix]; sha = lambda r: hashlib.sha256("\n".join(r).encode()).hexdigest()[:16]
def one(i): g = cv2.imdecode(np.fromfile(S+"/"+al.path[i].replace("\\", "/"), np.uint8), 0); d = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA); return np.packbits(d[:, 1:] > d[:, :-1])
with ThreadPoolExecutor(10) as ex: Ht, Hs = (np.stack(list(ex.map(one, x, chunksize=256))) for x in (te, sm))
pc = np.array([bin(i).count("1") for i in range(256)], np.uint8); m = np.zeros(len(te), np.uint8)
for c in range(24):
    a = Hs[ya[sm] == c]
    for k in np.flatnonzero(ya[te] == c): m[k] = pc[a ^ Ht[k]].sum(1).min()
print("shares: <=2 bits", (m <= 2).mean().round(4), "| >2", (m > 2).mean().round(4), "| >6", (m > 6).mean().round(4)); json.dump({"test_sha": sha(rel(te)), "sample_sha": sha(rel(sm)), "dist": base64.b64encode(m.tobytes()).decode()}, open("results_new/neardup.json", "w")); print("NEARDUP DONE", len(te), len(sm))
