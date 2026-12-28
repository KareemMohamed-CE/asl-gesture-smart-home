"""Further tests of the main model (image network + hand landmarks) with the stored models and predictions of the main run. Nothing is trained here.
All settings were fixed before any of these results were seen, and every setting tried is reported.
  python analysis.py stored   per-letter results, thresholds, agreement of the two branches, fusion weight, near-duplicates, replayed sequences
  python analysis.py final    main table with missed hands counted as errors of the landmark classifier, and correct against false commands for all thresholds
  python analysis.py images   unknown inputs, sequences of unknown inputs, altered photos (needs the image network)
Folders: V = files of the main run, D = landmark files, M = main photos, N = photos of the five signers."""
import os, sys, json, base64, hashlib, time, numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
V, D, M, N, OUT = (os.environ[k].rstrip("/") + "/" for k in ("V", "D", "M", "N", "OUT")); FAKE = os.environ.get("FAKE") == "1"; stage = sys.argv[1]
L = list("ABCDEFGHIKLMNOPQRSTUVWXY"); ix = {l: i for i, l in enumerate(L)}; CT = np.array([ix[c] for c in "ABLV"]); S5 = "ABCDE"; TAUS, KS, MODELS = (0, .5, .6, .7, .8, .9, .95), (1, 3, 5, 10), ("image", "landmark", "both")
rd = lambda f: pd.read_csv(f, keep_default_na=False); rel = lambda P, k: ["/".join(p.replace("\\", "/").split("/")[-k:]) for p in P]; sha = lambda r: hashlib.sha256("\n".join(r).encode()).hexdigest()[:16]
def out(tag, d): print("#" + tag, json.dumps(d, separators=(",", ":"), default=lambda v: round(float(v), 5)), flush=True)
def r4(a): return [round(float(v), 4) for v in np.ravel(a)]
def norm(A):
    f = ~np.isnan(A[:, 0]); x = A[:, :63].reshape(-1, 21, 3).copy(); x -= x[:, :1]; x[A[:, 63] != 1, :, 0] *= -1; return np.nan_to_num((x / np.maximum(np.abs(x[..., :2]).max((1, 2)), 1e-6)[:, None, None]).reshape(-1, 63)), f
def head(s):
    if FAKE: g = np.random.default_rng(ord(s)); return [g.normal(size=q).astype("f4") for q in ((63, 128), 128, (128, 24), 24)]
    import tensorflow as tf; return [w.numpy() for w in tf.keras.models.load_model(V + f"landmark_{s}.keras", compile=False).weights]
def lm_probs(w, X): z = np.maximum(X @ w[0] + w[1], 0) @ w[2] + w[3]; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
def three(p, q, f): f = f[:, None]; return {"image": p, "landmark": np.where(f, q, 0), "both": np.where(f, (p + q) / 2, p)}
def gate(y, p, t):
    a = (p.max(1) > t) & np.isin(p.argmax(1), CT) & (p.max(1) > 0)
    if y is None: return a.mean()
    c, ok = np.isin(y, CT), p.argmax(1) == y; return (a & ok)[c].mean(), (a & ~ok)[c].mean(), a[~c].mean()
def dispatches(p, k, t):                       # Algorithm 1 with the k-frame rule
    q, c = p.argmax(1), p.max(1); G = np.where((c > t) & (c > 0) & np.isin(q, CT), q, -1).tolist(); o, last, run, cur = [], None, 0, None
    for i, g in enumerate(G):
        if g < 0: run, cur = 0, None; continue
        run = run + 1 if g == cur else 1; cur = g
        if run >= k and g != last: o.append((i, g)); last = g
    return o
def sequences(st, k, t):                       # st: list of (true letter or -1, probabilities)
    C, O = [(y, dispatches(p, k, t)) for y, p in st if y in CT], [(len(p), dispatches(p, k, t)) for y, p in st if y not in CT]; r = {}
    if C: first = [next((f + 1 for f, g in e if g == y), np.nan) for y, e in C]; r.update(n_cmd=len(C), ok=np.mean([any(g == y for _, g in e) for y, e in C]), wrong=np.mean([any(g != y for _, g in e) for y, e in C]), first=np.nanmedian(first) if not np.isnan(first).all() else -1, first95=np.nanpercentile(first, 95) if not np.isnan(first).all() else -1)
    if O: r.update(n_oth=len(O), false=np.mean([bool(e) for _, e in O]), per1000=1000 * sum(len(e) for _, e in O) / sum(n for n, _ in O))
    return r
fs, mt, al = rd(V + "fs5.csv"), rd(V + "main_test.csv"), rd(D + "main.csv"); y, sg, ym = fs.label.map(ix).values, fs.signer.values, mt.label.map(ix).values
Xf, ff = norm(np.load(D + "lm_fs5.npy")); Xm, fm = norm(np.load(D + "lm_main.npy")); ar = rel(al.path, 2); row = {p: i for i, p in enumerate(ar)}; r_mt = np.array([row[p] for p in rel(mt.path, 2)])
H = {s: head(s) for s in S5}; T0 = time.time()

if stage == "stored":
    P, Q = {}, {}                              # P: new people, Q: original test
    for s in S5:
        te = sg == s; P[s] = three(np.load(V + f"plus_{s}.npy").astype("f4"), lm_probs(H[s], Xf[te]), ff[te]); Q[s] = three(np.load(V + f"plus_main_{s}.npy").astype("f4"), lm_probs(H[s], Xm[r_mt]), fm[r_mt])
        a, b = np.load(V + f"fusion_{s}.npy").argmax(1), np.load(V + f"fusion_main_{s}.npy").argmax(1); print(s, "same letters as the main run:", (P[s]["both"].argmax(1) == a).mean().round(5), (Q[s]["both"].argmax(1) == b).mean().round(5), "hand found", ff[te].mean().round(4), fm[r_mt].mean().round(4), flush=True)
    def prf(cm): tp = np.diag(cm); p, r = tp / np.maximum(cm.sum(0), 1), tp / cm.sum(1); return p, r, 2 * tp / (cm.sum(0) + cm.sum(1))
    def cmat(y, p): c = np.zeros((24, 24), int); np.add.at(c, (y, p.argmax(1)), 1); return c
    for m in MODELS:
        A, B = [cmat(y[sg == s], P[s][m]) for s in S5], [cmat(ym, Q[s][m]) for s in S5]
        out("LETTERS_NEW", {"model": m, "f1_pooled": r4(prf(sum(A))[2]), "f1_sd_over_signers": r4(np.std([prf(c)[2] for c in A], axis=0, ddof=1))})
        out("LETTERS_MAIN", {"model": m, "p": r4(np.mean([prf(c)[0] for c in B], 0)), "r": r4(np.mean([prf(c)[1] for c in B], 0)), "f1": r4(np.mean([prf(c)[2] for c in B], 0)), "n": np.bincount(ym, minlength=24).tolist()})
        if m == "both": out("CM_MAIN", sum(B).tolist())
    for m in MODELS:
        for t in TAUS: a, b = np.array([gate(y[sg == s], P[s][m], t) for s in S5]), np.array([gate(ym, Q[s][m], t) for s in S5]); out("TAU", {"model": m, "tau": t, "new_mean": r4(a.mean(0)), "new_sd": r4(a.std(0, ddof=1)), "main_mean": r4(b.mean(0)), "main_sd": r4(b.std(0, ddof=1))})
    for name, R, Y in (("new", P, {s: y[sg == s] for s in S5}), ("main", Q, {s: ym for s in S5})):
        z = []
        for s in S5: i, l, b = (R[s][m].argmax(1) == Y[s] for m in MODELS); l = l & (R[s]["landmark"].max(1) > 0); same = (R[s]["image"].argmax(1) == R[s]["landmark"].argmax(1)) & (R[s]["landmark"].max(1) > 0); z.append([(i & l).mean(), (i & ~l).mean(), (~i & l).mean(), (~i & ~l).mean(), same.mean(), i[same].mean(), b[i & ~l].mean(), b[~i & l].mean(), b[~i & ~l].mean()])
        out("AGREE", {"test": name, "cols": "both_right,only_image,only_landmark,both_wrong,share_same_letter,acc_when_same,fused_right_if_only_image,fused_right_if_only_landmark,fused_right_if_both_wrong", "mean": r4(np.mean(z, 0)), "by_signer": [r4(v) for v in z]})
        w = np.arange(0, 1.01, .1); acc = [[np.mean(np.where((R[s]["landmark"].max(1) > 0)[:, None], v * R[s]["image"] + (1 - v) * R[s]["landmark"], R[s]["image"]).argmax(1) == Y[s]) for v in w] for s in S5]; out("WEIGHT", {"test": name, "image_weight": r4(w), "acc_mean": r4(np.mean(acc, 0))})
    nd = json.load(open(D + "neardup.json")); d = np.frombuffer(base64.b64decode(nd["dist"]), np.uint8); assert nd["test_sha"] == sha(rel(mt.path, 2)) and nd["sample_sha"] == sha(rel(rd(V + "main_sample.csv").path, 2)), "near-duplicate file belongs to other photos"
    for m in MODELS: out("DUP", {"model": m, **{n: [round(float(k.mean()), 4), *r4([np.mean(v), np.std(v, ddof=1)])] for n, k in (("all", d >= 0), ("le2", d <= 2), ("gt2", d > 2), ("gt6", d > 6)) for v in [[(Q[s][m].argmax(1) == ym)[k].mean() for s in S5]]}})
    al["folder"] = [p.split("/")[0] for p in ar]; block = (al.groupby("folder").cumcount() // 100).values[r_mt]; blocks = [np.flatnonzero((ym == c) & (block == b)) for c in range(24) for b in np.unique(block[ym == c])]
    for m in MODELS:
        for t in TAUS[1:]:
            for k in KS:
                a = [sequences([(c, P[s][m][y[sg == s] == c]) for c in range(24)], k, t) for s in S5]; b = [sequences([(ym[i[0]], Q[s][m][i]) for i in blocks], k, t) for s in S5]
                out("SEQ", {"model": m, "tau": t, "k": k, "new": {q: round(float(np.mean([v[q] for v in a])), 4) for q in a[0]}, "main": {q: round(float(np.mean([v[q] for v in b])), 4) for q in b[0]}})
    g = rd(V + "loso_frozen.csv"); out("FROZEN5", {"by_signer": r4(g.groupby("signer").accuracy.mean()), "mean": g.accuracy.mean(), "sd_over_signers": g.groupby("signer").accuracy.mean().std(), "f1": g.macro_f1.mean()}); print("STORED DONE", round((time.time() - T0) / 60, 1), "min")

if stage == "final":
    P, Q = {}, {}
    for s in S5: te = sg == s; P[s] = three(np.load(V + f"plus_{s}.npy").astype("f4"), lm_probs(H[s], Xf[te]), ff[te]); Q[s] = three(np.load(V + f"plus_main_{s}.npy").astype("f4"), lm_probs(H[s], Xm[r_mt]), fm[r_mt])
    def row(y, p, f):                          # f: the classifier gave an answer; without an answer the photo is an error and counts for no predicted letter
        z = np.where(f, p.argmax(1), -1); n = lambda v: np.bincount(v, minlength=24); return [round(float(v), 6) for v in ((z == y).mean(), (2 * n(y[z == y]) / (n(z[z >= 0]) + n(y))).mean(), ((np.argsort(-p, 1)[:, :3] == y[:, None]).any(1) & f).mean(), (z == y)[f].mean())]
    T = np.arange(100) / 100
    for m in MODELS:
        g = lambda f: f if m == "landmark" else np.ones_like(f); out("ROW", {"model": m, "cols": "accuracy,macro_f1,top3,accuracy_when_answered", "new": [row(y[sg == s], P[s][m], g(ff[sg == s])) for s in S5], "main": [row(ym, Q[s][m], g(fm[r_mt])) for s in S5]})
        for name, A in (("new", [[gate(y[sg == s], P[s][m], t) for t in T] for s in S5]), ("main", [[gate(ym, Q[s][m], t) for t in T] for s in S5])):
            A = np.array(A); out("CURVE", {"model": m, "test": name, **{c: [round(float(v), 5) for v in A[..., j].mean(0)] for j, c in enumerate(("correct", "wrong", "other"))}}); out("GATE80", {"model": m, "test": name, "by_signer": [[round(float(v), 5) for v in a[80]] for a in A]})
    for name, A, Y in (("new", P, {s: y[sg == s] for s in S5}), ("main", Q, {s: ym for s in S5})):   # with more digits than in the first stage
        h = {s: A[s]["landmark"].max(1) > 0 for s in S5}; z = [[(i & l).mean(), (i & ~l).mean(), (~i & l).mean(), (~i & ~l).mean()] for s in S5 for i, l in [(A[s]["image"].argmax(1) == Y[s], (A[s]["landmark"].argmax(1) == Y[s]) & h[s])]]
        w = np.arange(11) / 10; v = [[(np.where(h[s][:, None], q * A[s]["image"] + (1 - q) * A[s]["landmark"], A[s]["image"]).argmax(1) == Y[s]).mean() for q in w] for s in S5]
        out("MORE", {"test": name, "both_right,only_image,only_landmark,both_wrong": [round(float(q), 6) for q in np.mean(z, 0)], "image_weight": [round(float(q), 1) for q in w], "acc": [round(float(q), 6) for q in np.mean(v, 0)]})
    print("FINAL DONE")

if stage == "images":
    import cv2; from concurrent.futures import ThreadPoolExecutor; from altered import alter, CONDS; cv2.setNumThreads(1)
    if FAKE: net = lambda s, X: np.random.default_rng(1).dirichlet(np.ones(24) * .05, len(X)).astype("f4")
    else:
        import tensorflow as tf; C = {s: tf.keras.models.load_model(V + f"plus_{s}.keras", compile=False) for s in S5}; F = {s: tf.function(lambda x, c=c: c(x, training=False), reduce_retracing=True) for s, c in C.items()}
        net = lambda s, X: np.concatenate([F[s](tf.constant(X[k:k+128], tf.float32)).numpy() for k in range(0, len(X), 128)])
    J = json.load(open(D + "alt_list.json")); A = np.load(D + "alt_lm.npy"); n, m0, u = len(J["new"]), len(J["main"]), len(J["unknown"]); assert len(A) == len(CONDS) * (n + m0) + u
    base = M + "ASL_Alphabet_Dataset/asl_alphabet_train/"; frow = {p: i for i, p in enumerate(rel(fs.path, 3))}; files = [N + p for p in J["new"]] + [base + p for p in J["main"]]
    def px(p, c=None, k=0):
        im = cv2.imdecode(np.fromfile(p, np.uint8), 1); im = im if c is None else alter(im, c, k); return cv2.cvtColor(cv2.resize(im, (160, 160), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    def stack(P, c=None):
        with ThreadPoolExecutor(4) as ex: return np.stack(list(ex.map(lambda t: px(t[1], c, t[0]), enumerate(P), chunksize=64)))
    def as_main_run(P):                        # unaltered photos: read exactly as in the main run
        if FAKE: return stack(P)
        def ld(f): x = tf.io.decode_image(tf.io.read_file(f), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.image.resize(x, (160, 160))
        return np.concatenate([b.numpy().astype(np.uint8) for b in tf.data.Dataset.from_tensor_slices(np.array(P)).map(ld, num_parallel_calls=4).batch(256)])
    # single photos and sequences of inputs that are none of the 24 letters
    lab = np.array([p.split("/")[0].upper() for p in ar]); r_un = np.flatnonzero(~np.isin(lab, L)); U1, U2 = as_main_run([base + ar[i] for i in r_un]), as_main_run([base + p for p in J["unknown"]]); X2, f2 = norm(A[len(CONDS) * (n + m0):]); g1, g2 = {m: [] for m in MODELS}, {m: {} for m in MODELS}
    for s in S5:
        R1, R2 = three(net(s, U1), lm_probs(H[s], Xm[r_un]), fm[r_un]), three(net(s, U2), lm_probs(H[s], X2), f2); np.save(OUT + f"unknown_both_{s}.npy", R1["both"].astype("f2"))
        for m in MODELS:
            g1[m].append([gate(None, R1[m], t) for t in TAUS])
            for t in TAUS[1:]:
                for k in KS: g2[m].setdefault((t, k), []).append(sequences([(-1, R2[m][q:q+100]) for q in range(0, u, 100)], k, t))
        print(s, "unknown done", round((time.time() - T0) / 60, 1), "min", flush=True)
    kinds = lab[r_un]; print("unknown photos", len(r_un), dict(zip(*np.unique(kinds, return_counts=True))), "hand found", fm[r_un].mean().round(4))
    for m in MODELS:
        out("UNKNOWN", {"model": m, "tau": TAUS, "mean": r4(np.mean(g1[m], 0)), "sd": r4(np.std(g1[m], 0, ddof=1))})
        for (t, k), v in g2[m].items(): out("SEQ_UNKNOWN", {"model": m, "tau": t, "k": k, "n": v[0]["n_oth"], "false": np.mean([a["false"] for a in v]), "per1000": np.mean([a["per1000"] for a in v])})
    # altered photos: every signer's photos go to the model that never saw the signer; the original-test photos go to all five models
    who, yn, yo = np.array([p.split("/")[0] for p in J["new"]]), np.array([ix[p.split("/")[1].upper()] for p in J["new"]]), np.array([ix[p.split("/")[0].upper()] for p in J["main"]])
    for j, c in [(-1, None)] + list(enumerate(CONDS)):
        X = stack(files, c)
        if c is None: x, f = np.r_[Xf[[frow[p] for p in J["new"]]], Xm[[row[p] for p in J["main"]]]], np.r_[ff[[frow[p] for p in J["new"]]], fm[[row[p] for p in J["main"]]]]
        else: x, f = norm(A[j * (n + m0):(j + 1) * (n + m0)])
        z = {m: ([], []) for m in MODELS}
        for s in S5:
            i = np.r_[np.flatnonzero(who == s), np.arange(n, n + m0)]; w = (who == s).sum(); R = three(net(s, X[i]), lm_probs(H[s], x[i]), f[i])
            for m in MODELS: z[m][0].append([(R[m][:w].argmax(1) == yn[who == s]).mean(), *gate(yn[who == s], R[m][:w], .8)]); z[m][1].append([(R[m][w:].argmax(1) == yo).mean(), *gate(yo, R[m][w:], .8)])
        out("ALT", {"cond": c or "none", "found_new": f[:n].mean(), "found_main": f[n:].mean(), **{m + "_" + t: {"mean": r4(np.mean(v, 0)), "sd": r4(np.std(v, 0, ddof=1))} for m in MODELS for t, v in zip(("new", "main"), z[m])}})
    print("IMAGES DONE", round((time.time() - T0) / 60, 1), "min")
