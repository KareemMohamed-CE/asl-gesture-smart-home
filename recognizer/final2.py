"""Final analysis, fixed before any fusion or replay result was seen.
Main model = fusion: plain average of the combined image model and a hand-landmark classifier, both trained on the same pool
(four signers + training part of main split 3). Image model alone when no hand is found. Threshold 0.80 and k in (1,3,5,10) as in the paper."""
import os, sys, json; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import f1_score
W, LETTERS, S = "w/", list("ABCDEFGHIKLMNOPQRSTUVWXY"), sys.argv[1]; L = tf.keras.layers; ix = {l: i for i, l in enumerate(LETTERS)}; TAU, KS = .80, (1, 3, 5, 10); CT = np.array([ix[c] for c in "ABLV"])
rd = lambda f: pd.read_csv(f, keep_default_na=False)
fs, ms, mt, al = rd(W+"fs5.csv"), rd(W+"main_sample.csv"), rd(W+"main_test.csv"), rd("run/main.csv"); y, sg = fs.label.map(ix).values, fs.signer.values; y_ms, y_mt = ms.label.map(ix).values, mt.label.map(ix).values
def norm(A):
    f = ~np.isnan(A[:, 0]); x = A[:, :63].reshape(-1, 21, 3).copy(); x -= x[:, :1]; x[A[:, 63] != 1, :, 0] *= -1; return np.nan_to_num((x / np.maximum(np.abs(x[..., :2]).max((1, 2)), 1e-6)[:, None, None]).reshape(-1, 63)), f
Xf, ff = norm(np.load("lm_fs5.npy")); Xm, fm = norm(np.load("lm_main.npy")); row = {p: i for i, p in enumerate(al.path)}; r_ms, r_mt = np.array([row[p] for p in ms.path]), np.array([row[p] for p in mt.path])
lab = al.path.str.split("/").str[-2].str.upper(); r_un = np.flatnonzero(~lab.isin(LETTERS)); un_paths = al.path.values[r_un].astype(str)
def ld(f): x = tf.io.decode_image(tf.io.read_file(f), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.image.resize(x, (160, 160))
UN = np.concatenate([b.numpy().astype(np.uint8) for b in tf.data.Dataset.from_tensor_slices(un_paths).map(ld, num_parallel_calls=4).batch(256)]); print("unknown images", len(UN))
def res(y, p): q = p.argmax(1); return {"acc": (q == y).mean(), "f1": f1_score(y, q, average="macro", labels=range(24), zero_division=0), "top3": (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean()}
def gate(y, p): a = (p.max(1) > TAU) & np.isin(p.argmax(1), CT); c = np.isin(y, CT); return {"command_ok": (a & (p.argmax(1) == y))[c].mean(), "wrong_command": (a & (p.argmax(1) != y))[c].mean(), "other_false": a[~c].mean()}
def dispatches(p, k):
    out, last, run, cur = [], None, 0, None
    for i, (g, c) in enumerate(zip(p.argmax(1), p.max(1))):
        g = int(g) if c > TAU and g in CT else None; run = run + 1 if g is not None and g == cur else (1 if g is not None else 0); cur = g
        if g is not None and run >= k and g != last: out.append((i, g)); last = g
    return out
def replay(yy, p):
    R = []
    for k in KS:
        st = [(c, dispatches(p[yy == c], k), (yy == c).sum()) for c in range(24)]; C = [t for t in st if t[0] in CT]; O = [t for t in st if t[0] not in CT]
        R.append({"k": k, "cmd_seq_correct": np.mean([any(g == c for _, g in e) for c, e, n in C]), "cmd_seq_wrong": np.mean([any(g != c for _, g in e) for c, e, n in C]), "first_ok_frame": float(np.nanmedian([next((f + 1 for f, g in e if g == c), np.nan) for c, e, n in C])), "other_seq_false": np.mean([bool(e) for c, e, n in O]), "false_per_1000": 1000 * sum(len(e) for c, e, n in O) / sum(n for c, e, n in O)})
    return R
A, B = [], []; CM = np.zeros((24, 24), int)
for s in S:
    if not os.path.exists(W+f"plus_{s}.npy"): print("missing", s); continue
    te = sg == s; t = ~te & ff; tm = fm[r_ms]; tf.keras.utils.set_random_seed(0)
    h = tf.keras.Sequential([tf.keras.Input((63,)), L.Dense(128, activation="relu"), L.Dropout(.3), L.Dense(24, activation="softmax")]); h.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy"); h.fit(np.r_[Xf[t], Xm[r_ms][tm]], np.r_[y[t], y_ms[tm]], epochs=5, batch_size=256, verbose=0)
    core = tf.keras.models.load_model(W+f"plus_{s}.keras", compile=False); pu = np.concatenate([core(tf.constant(UN[k:k+256], tf.float32), training=False).numpy() for k in range(0, len(UN), 256)])
    def three(p, X, f): q = h.predict(X, verbose=0, batch_size=4096); f = f[:, None]; return {"image": p, "landmark": np.where(f, q, 0), "fusion": np.where(f, (p + q) / 2, p)}
    P, M, U = three(np.load(W+f"plus_{s}.npy"), Xf[te], ff[te]), three(np.load(W+f"plus_main_{s}.npy").astype("float32"), Xm[r_mt], fm[r_mt]), three(pu, Xm[r_un], fm[r_un])
    for m, p in P.items():
        r = {"signer": s, "model": m, **{"new_"+a: v for a, v in {**res(y[te], p), **gate(y[te], p)}.items()}}
        if m in M: r.update({"main_"+a: v for a, v in {**res(y_mt, M[m]), **gate(y_mt, M[m])}.items()}); r["unknown_false"] = ((U[m].max(1) > TAU) & np.isin(U[m].argmax(1), CT)).mean()
        A.append(r); B += [{"signer": s, "model": m, **q} for q in replay(y[te], p)]
    np.add.at(CM, (y[te], P["fusion"].argmax(1)), 1); np.save(W+f"fusion_{s}.npy", P["fusion"].astype(np.float16)); np.save(W+f"fusion_main_{s}.npy", M["fusion"].astype(np.float16)); h.save(W+f"landmark_{s}.keras")
A, B = pd.DataFrame(A), pd.DataFrame(B); A.to_csv(W+f"final_{S}.csv", index=False); B.to_csv(W+f"replay_{S}.csv", index=False); pd.DataFrame(CM, LETTERS, LETTERS).to_csv(W+f"final_cm_{S}.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("#PER SIGNER\n" + A.pivot(index="signer", columns="model", values="new_acc").round(4).to_csv()); print("#MEAN\n" + A.drop(columns="signer").groupby("model").mean().round(4).T.to_csv()); print("#SD\n" + A.drop(columns="signer").groupby("model").std().round(4)[["new_acc", "new_f1", "main_acc", "unknown_false"]].to_csv()); print("#REPLAY\n" + B.drop(columns="signer").groupby(["model", "k"]).mean().round(4).to_csv())
d = CM.copy(); np.fill_diagonal(d, 0); print("#RECALL", {l: round(CM[i, i] / CM[i].sum(), 2) for i, l in enumerate(LETTERS)}); print("#CONFUSED", [(LETTERS[i], LETTERS[j], int(d[i, j])) for i, j in zip(*np.unravel_index(np.argsort(-d, None)[:12], d.shape))]); print("#FULL " + A.to_json(orient="records", double_precision=6)); print("#REPLAYFULL " + B.to_json(orient="records", double_precision=5)); print("#CM " + json.dumps(CM.tolist(), separators=(",", ":"))); print("FINAL DONE", S)
