"""Adapting the recognizer to a new person with a few labelled images of that person.
Every setting was fixed before its results were seen, and every setting tried is reported.
  Start      the main models: trained on the four other signers and the main dataset; the new person was never seen in training.
  Images     each letter of the new person is one recording, frames in order of time; k = 1, 3, 5, 10 images per letter, evenly spaced in a pool (k = 1: its middle one)
               clip     pool = first 10% of the recording (one short moment);            test = last 80% (first analysis) and last 40%
               spread   pool = first 50% of the recording (more positions of the hand);  test = last 40%
               random   k images drawn at random from the whole recording;               test = all other images; mean of 5 draws
               control  as spread, but only images of the four control gestures A, B, L, V
             clip was run first. spread and random were added afterwards, to see whether the variety of the images matters and how much a random choice changes the result, and control last.
  Adaptation only the last layer of each branch (128 x 24 weights and 24 offsets). Mean cross-entropy of the k x 24 images + lam / 2 * squared distance from the trained weights (convex, L-BFGS).
  lam        chosen for each branch, choice of images, and k by the mean accuracy of that branch on the FOUR OTHER people; the person who is tested is never used.
             first analysis: .001 to 1. As the image network then took the smallest value, .0001 and .0003 were added for the second.
  Combined   as in the main model: plain average of the two branches, image network alone when no hand is found.
Usage: python personal.py features SIGNER (for each of A to E), then python personal.py adapt [CHOICE OF IMAGES]
Environment variables: MODELS folder with the trained models, CSV image list of fs5_index.py, LM landmarks of lm_extract_n.py, OUT output folder; optional: PRED saved predictions to compare with, THREADS"""
import os, sys, json, time, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
MODELS, CSV, LM, OUT = (os.environ[k].rstrip("/\\") for k in ("MODELS", "CSV", "LM", "OUT")); PRED = os.environ.get("PRED")
LET = list("ABCDEFGHIKLMNOPQRSTUVWXY"); ix = {l: i for i, l in enumerate(LET)}; CT = np.array([ix[c] for c in "ABLV"]); S5 = "ABCDE"; KS, LAMS, TAU = (1, 3, 5, 10), (.0001, .0003, .001, .003, .01, .03, .1, .3, 1.), .80
rows = [r.rstrip("\n").split(",", 2) for r in open(CSV, encoding="utf8")][1:]; sg = np.array([r[0] for r in rows]); y = np.array([ix[r[1]] for r in rows]); path = np.array([r[2] for r in rows])
frame = np.array([int(os.path.basename(p.replace("\\", "/")).split("_")[-1].split(".")[0]) for p in path])
def norm(A):
    f = ~np.isnan(A[:, 0]); x = A[:, :63].reshape(-1, 21, 3).copy(); x -= x[:, :1]; x[A[:, 63] != 1, :, 0] *= -1; return np.nan_to_num((x / np.maximum(np.abs(x[..., :2]).max((1, 2)), 1e-6)[:, None, None]).reshape(-1, 63)), f
def soft(z): z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
if sys.argv[1] == "features":
    import tensorflow as tf
    n = int(os.environ.get("THREADS", 3)); tf.config.threading.set_intra_op_parallelism_threads(n); tf.config.threading.set_inter_op_parallelism_threads(2); s = sys.argv[2]; lim = int(os.environ.get("LIMIT", 0)); q = np.flatnonzero(sg == s); q = q[:lim] if lim else q; t0 = time.time()
    m = tf.keras.models.load_model(f"{MODELS}/image_network_{s}.keras", compile=False); d = m.layers[-1]; W, b = [w.numpy() for w in d.weights]; f = tf.keras.Model(m.inputs, m.layers[-3].output)
    assert W.shape == (128, 24) and f.output.shape[-1] == 128, (W.shape, f.output.shape)
    def load(p): x = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.cast(tf.cast(tf.round(tf.image.resize(x, (160, 160))), tf.uint8), tf.float32)
    Z = []
    for i, x in enumerate(tf.data.Dataset.from_tensor_slices(path[q].astype(str)).map(load, num_parallel_calls=2).batch(32).prefetch(2)):
        Z.append(f(x, training=False).numpy())
        if i % 100 == 0: print(s, i * 32, "of", len(q), round(time.time() - t0), "s", flush=True)
    Z = np.concatenate(Z); h = [w.numpy() for w in tf.keras.models.load_model(f"{MODELS}/landmark_classifier_{s}.keras", compile=False).weights]; assert [w.shape for w in h] == [(63, 128), (128,), (128, 24), (24,)]
    p = soft(Z @ W + b)
    if PRED: r = np.load(f"{PRED}/image_new_people_{s}.npy").astype("f4")[:len(p)]; print("#CHECK", s, "same letter as the saved run", round(float((r.argmax(1) == p.argmax(1)).mean()), 5), "largest difference", round(float(np.abs(r - p).max()), 4), "accuracy", round(float((p.argmax(1) == y[q]).mean()), 5), "saved", round(float((r.argmax(1) == y[q]).mean()), 5))
    np.savez(f"{OUT}/feat_{s}.npz", Z=Z, W=W, b=b, h0=h[0], h1=h[1], h2=h[2], h3=h[3]); print(s, "DONE", len(q), round(time.time() - t0), "s")
else:
    from scipy.optimize import minimize
    X, found = norm(np.load(LM)); D = {}
    def fit(Z, t, W0, b0, lam):
        n = len(t); O = np.eye(24)[t]
        def fg(v):
            dW, db = v[:3072].reshape(128, 24), v[3072:]; a = Z @ (W0 + dW) + b0 + db; a -= a.max(1, keepdims=True); l = np.log(np.exp(a).sum(1)); P = np.exp(a - l[:, None]); G = (P - O) / n
            return (l - a[np.arange(n), t]).mean() + lam / 2 * (v @ v), np.r_[(Z.T @ G).ravel() + lam * dW.ravel(), G.sum(0) + lam * db]
        r = minimize(fg, np.zeros(3096), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6}); assert r.success or r.nit > 50, r.message; return W0 + r.x[:3072].reshape(128, 24), b0 + r.x[3072:]
    H = 2.7764451 / 5 ** .5                                           # half width of a 95% confidence interval over five people, times the SD
    for s in S5:
        F = np.load(f"{OUT}/feat_{s}.npz"); q = np.flatnonzero(sg == s); t, fr = y[q], frame[q]; pos = np.zeros(len(q), int); cnt = np.bincount(t, minlength=24)
        for c in range(24): j = np.flatnonzero(t == c); j = j[np.argsort(fr[j], kind="stable")]; pos[j] = np.arange(len(j))
        D[s] = dict(t=t, pos=pos, cnt=cnt, hand=found[q], B={"image": (F["Z"].astype("f8"), F["W"].astype("f8"), F["b"].astype("f8")), "landmark": (np.maximum(X[q] @ F["h0"] + F["h1"], 0).astype("f8"), F["h2"].astype("f8"), F["h3"].astype("f8"))})
    def picks(d, how, k, draw):
        o = np.zeros(len(d["t"]), bool); g = np.random.default_rng(1000 * k + draw)
        for c in CT if how == "control" else range(24):
            j = np.flatnonzero(d["t"] == c); j = j[np.argsort(d["pos"][j])]; m = int(np.floor({"clip": .1, "spread": .5, "control": .5, "random": 1}[how] * len(j))); assert m >= max(KS)
            o[j[g.choice(m, k, replace=False) if how == "random" else [m // 2] if k == 1 else np.round(np.linspace(0, m - 1, k)).astype(int)]] = True
        return o
    def run(how, start, draws=(0,), lams=LAMS):                       # start: the test images begin at this share of the recording (None: all images that were not used)
        A = {k: {m: [] for m in ("image", "landmark", "both")} for k in (0,) + KS}; C, LO, CH, GR = {k: [] for k in A}, {k: [] for k in A}, {k: [] for k in A}, {k: [] for k in KS}
        for draw in draws:
            for k in (0,) + KS:
                P, T = {}, {}
                for s in S5:
                    d = D[s]; c = picks(d, how, k, draw) if k else np.zeros(len(d["t"]), bool); T[s] = ~c if start is None else d["pos"] >= np.floor(start * d["cnt"][d["t"]]); assert c.sum() == (4 if how == "control" else 24) * k and not (c & T[s]).any()
                    for br, (Z, W, b) in d["B"].items():
                        u = c & (d["hand"] if br == "landmark" else True)
                        for lam in (lams if k else (None,)): w = fit(Z[u], d["t"][u], W, b, lam) if k else (W, b); P[s, br, lam] = soft(Z[T[s]] @ w[0] + w[1])
                acc = lambda s, br, lam: float(((P[s, br, lam].argmax(1) == D[s]["t"][T[s]]) & (D[s]["hand"][T[s]] if br == "landmark" else True)).mean())
                if k: GR[k].append({br: {lam: [acc(s, br, lam) for s in S5] for lam in lams} for br in ("image", "landmark")})
                r = {m: [] for m in A[k]}; g, lo, ch = [], [], []
                for s in S5:
                    d = D[s]; t, f = d["t"][T[s]], d["hand"][T[s]][:, None]; lam = {br: max(lams, key=lambda v: np.mean([acc(o, br, v) for o in S5 if o != s])) if k else None for br in ("image", "landmark")}; ch.append(list(lam.values()))
                    p, q = P[s, "image", lam["image"]], P[s, "landmark", lam["landmark"]]; u = {"image": p, "landmark": np.where(f, q, 0), "both": np.where(f, (p + q) / 2, p)}
                    for m, v in u.items(): r[m].append(float(((v.argmax(1) == t) & (v.max(1) > 0)).mean()))
                    v = u["both"]; a = (v.max(1) > TAU) & np.isin(v.argmax(1), CT); cc = np.isin(t, CT); ok = v.argmax(1) == t; g.append([float((a & ok)[cc].mean()), float((a & ~ok)[cc].mean()), float(a[~cc].mean())]); lo.append(int(sum(ok[t == i].mean() < .5 for i in range(24))))
                for m in r: A[k][m].append(r[m])
                C[k].append(g); LO[k].append(lo); CH[k].append(ch)
        A = {k: {m: np.mean(v, 0).tolist() for m, v in a.items()} for k, a in A.items()}; print(f"## {how}, test images from {start}, {len(draws)} draw(s)")
        for k in A:
            v = {m: 100 * np.array(x) for m, x in A[k].items()}; e = v["both"] - 100 * np.array(A[0]["both"]); h = H * e.std(ddof=1)
            print(f"k={k:2d} image {v['image'].mean():.1f} landmark {v['landmark'].mean():.1f} combined {v['both'].mean():.1f} (SD {v['both'].std(ddof=1):.1f}) {np.round(v['both'], 1).tolist()} gain {e.mean():.1f} [{e.mean() - h:.1f}, {e.mean() + h:.1f}] right/wrong/false commands {np.round(100 * np.mean(C[k], (0, 1)), 2).tolist()} letters below half {np.mean(LO[k], 0).round(1).tolist()} lam {CH[k][0]}")
        return {"accuracy": A, "commands_right_wrong_false": {k: np.mean(v, 0).tolist() for k, v in C.items()}, "letters_below_half": {k: np.mean(v, 0).tolist() for k, v in LO.items()}, "chosen_lam": CH, "all_lams": GR}
    jobs = {"clip_last80_first_analysis": ("clip", .2, (0,), LAMS[2:]), "clip_last80": ("clip", .2), "clip_last40": ("clip", .6), "spread_last40": ("spread", .6), "random_rest": ("random", None, range(5)), "control_last40": ("control", .6)}
    a = sys.argv[2] if len(sys.argv) > 2 else None; R = {n: run(*v) for n, v in jobs.items() if a in (None, n)}
    json.dump({"k": KS, "lams": LAMS, "threshold": TAU, "signers": S5, **R}, open(f"{OUT}/personal{'_' + a if a else ''}.json", "w"), indent=1); print("ADAPT DONE")
