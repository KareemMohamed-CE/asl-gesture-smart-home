"""Repeats of the main run with other random seeds, another image network, or only one of the two training datasets.
Everything not named on the command line is as in the main run (plus3.py, final2.py): photos, augmentation, number of updates, fusion, threshold.
The person left out is never used for training or for any choice, and every run started is reported.
Usage: python extra.py SIGNER NETWORK SEED POOL
  SIGNER   A-E: the person left out; ALL: with POOL=main, test on all five people
  NETWORK  mobilenetv2 | efficientnetb0 | resnet50
  POOL     both: four signers + 52,000 photos of the main dataset | signers: four signers only | main: 52,000 photos of the main dataset only
           one, two: as both, but with only one or two signers. These are the next ones after the person left out (order A-E, starting again at A),
           so every signer is used equally often. Their photos are repeated to keep the number of updates and the balance of the batches."""
import os, sys, json, time; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import f1_score
a, NET, SEED, POOL = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; SMOKE = os.environ.get("SMOKE") == "1"; tag = f"{NET}_{SEED}_{POOL}_{a}"; t0 = time.time(); FEW = {"one": 1, "two": 2}.get(POOL, 0); MODE = "both" if FEW else POOL
W, IMG, LETTERS, TAU, KS = "w/", 160, list("ABCDEFGHIKLMNOPQRSTUVWXY"), .80, (1, 3, 5, 10); L, K = tf.keras.layers, tf.keras.applications; ix = {l: i for i, l in enumerate(LETTERS)}; CT = np.array([ix[c] for c in "ABLV"])
rd = lambda f: pd.read_csv(f, keep_default_na=False); fs, ms, mt, al = rd(W+"fs5.csv"), rd(W+"main_sample.csv"), rd(W+"main_test.csv"), rd("run/main.csv"); y, sg = fs.label.map(ix).values, fs.signer.values
if SMOKE: mt = mt.iloc[::100]
y2, ym = ms.label.map(ix).values, mt.label.map(ix).values; assert not set(mt.path) & set(ms.path) and (a == "ALL") == (POOL == "main")
te = np.ones(len(y), bool) if a == "ALL" else sg == a; tr, q = np.flatnonzero(~te), np.flatnonzero(te); q = q[::50] if SMOKE else q; assert not set(tr) & set(q)
four = tr; tr = tr[np.isin(sg[tr], ["ABCDE"[("ABCDE".index(a) + d) % 5] for d in range(1, FEW + 1)])] if FEW else tr; many = lambda v, n: v if len(v) == n else np.concatenate([rng.permutation(v) for _ in range(-(-n // len(v)))])[:n]
P1, P2 = np.load(W+"px.npy", mmap_mode="r"), np.load(W+"px_main.npy", mmap_mode="r")

# 1. image network
tf.keras.utils.set_random_seed(SEED)
aug = tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(.1), L.RandomTranslation(.15, .15), L.RandomZoom((-.35, .35)), L.RandomBrightness(.4, value_range=(0, 255)), L.RandomContrast(.5, value_range=(0, 255)), L.RandomSaturation((.2, .8), value_range=(0, 255)), L.RandomHue(.05, value_range=(0, 255)), L.RandomErasing(.3, scale=(.02, .15), value_range=(0, 255)), L.Lambda(lambda x: tf.clip_by_value(x, 0., 255.))])
kw = dict(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet", pooling="avg")
b, pre = {"mobilenetv2": lambda: (K.MobileNetV2(**kw), L.Rescaling(1/127.5, offset=-1.)),
          "efficientnetb0": lambda: (K.EfficientNetB0(**kw), L.Rescaling(1.)),                                                      # has its own input scaling
          "resnet50": lambda: (K.ResNet50(**kw), L.Lambda(lambda x: x[..., ::-1] - tf.constant([103.939, 116.779, 123.68])))}[NET]()   # its standard input scaling
i = tf.keras.Input((IMG, IMG, 3)); core = tf.keras.Model(i, L.Dense(24, activation="softmax")(L.Dropout(.3)(L.Dense(128, activation="relu")(b(pre(i), training=False))))); j = tf.keras.Input((IMG, IMG, 3)); m = tf.keras.Model(j, core(aug(j, training=True)))
B, E, warm, rng = 64, 5, 250, np.random.default_rng(SEED); steps = min(len(four) or len(y2), len(y2)) // B
if SMOKE: E, warm, steps = 1, 3, 4
def gen():
    while True:
        if MODE == "both":
            u, v = rng.permutation(tr) if not FEW else many(tr, len(four)), rng.permutation(len(y2))
            for k in range(steps): c, r = np.sort(u[k*B:k*B+B]), np.sort(v[k*B:k*B+B]); yield np.concatenate([P1[c], P2[r]]), np.concatenate([y[c], y2[r]])
        else:                                                      # same batch size and number of updates, all photos from one dataset
            P, Y, n = (P1, y, tr) if POOL == "signers" else (P2, y2, np.arange(len(y2))); u = rng.permutation(n)
            for k in range(len(u) // (2*B)): c = np.sort(u[k*2*B:(k+1)*2*B]); yield P[c], Y[c]
ds = tf.data.Dataset.from_generator(gen, output_signature=(tf.TensorSpec((None, IMG, IMG, 3), tf.uint8), tf.TensorSpec((None,), tf.int64))).prefetch(4)
loss = "sparse_categorical_crossentropy"; b.trainable = False; m.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"]); m.fit(ds, epochs=1, steps_per_epoch=warm, verbose=2)
b.trainable = True; m.compile(tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-4, E * steps, alpha=.05)), loss, metrics=["accuracy"]); m.fit(ds, epochs=E, steps_per_epoch=steps, verbose=2)
# Predictions are made in batches of 64 to save memory (256 in the first set of runs); this does not change them.
p = np.concatenate([core(tf.constant(np.asarray(P1[q[k:k+64]]), tf.float32), training=False).numpy() for k in range(0, len(q), 64)])
def ld(f): x = tf.io.decode_image(tf.io.read_file(f), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.image.resize(x, (IMG, IMG))
pm = np.concatenate([core(x, training=False).numpy() for x in tf.data.Dataset.from_tensor_slices(mt.path.values.astype(str)).map(ld, num_parallel_calls=4).batch(64).prefetch(2)])

# 2. hand-landmark classifier and fusion
def norm(A): f = ~np.isnan(A[:, 0]); x = A[:, :63].reshape(-1, 21, 3).copy(); x -= x[:, :1]; x[A[:, 63] != 1, :, 0] *= -1; return np.nan_to_num((x / np.maximum(np.abs(x[..., :2]).max((1, 2)), 1e-6)[:, None, None]).reshape(-1, 63)), f
Xf, ff = norm(np.load("lm_fs5.npy")); Xm, fm = norm(np.load("lm_main.npy")); row = {v: k for k, v in enumerate(al.path)}; r_ms, r_mt = np.array([row[v] for v in ms.path]), np.array([row[v] for v in mt.path]); t1, t2 = tr[ff[tr]], r_ms[fm[r_ms]]; t1 = np.resize(t1, int(ff[four].sum())) if FEW else t1
X, Y = {"both": lambda: (np.r_[Xf[t1], Xm[t2]], np.r_[y[t1], y2[fm[r_ms]]]), "signers": lambda: (Xf[t1], y[t1]), "main": lambda: (Xm[t2], y2[fm[r_ms]])}[MODE]()
tf.keras.utils.set_random_seed(SEED); h = tf.keras.Sequential([tf.keras.Input((63,)), L.Dense(128, activation="relu"), L.Dropout(.3), L.Dense(24, activation="softmax")]); h.compile(tf.keras.optimizers.Adam(1e-3), loss); h.fit(X, Y, epochs=1 if SMOKE else 5 if MODE == "both" else 10, batch_size=256, verbose=0)
def three(p, X, f): z = h.predict(X, verbose=0, batch_size=4096); f = f[:, None]; return {"image": p, "landmark": np.where(f, z, 0), "both": np.where(f, (p + z) / 2, p)}
def res(y, p): z = p.argmax(1); return {"acc": (z == y).mean(), "f1": f1_score(y, z, average="macro", labels=range(24), zero_division=0), "top3": (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean()}
def gate(y, p): g = (p.max(1) > TAU) & np.isin(p.argmax(1), CT); c = np.isin(y, CT); return {"command_ok": (g & (p.argmax(1) == y))[c].mean(), "wrong_command": (g & (p.argmax(1) != y))[c].mean(), "other_false": g[~c].mean()}
def dispatches(p, k):
    out, last, run, cur = [], None, 0, None
    for n, (g, c) in enumerate(zip(p.argmax(1), p.max(1))):
        g = int(g) if c > TAU and g in CT else None; run = run + 1 if g is not None and g == cur else (1 if g is not None else 0); cur = g
        if g is not None and run >= k and g != last: out.append((n, g)); last = g
    return out
def replay(yy, p):
    R = []
    for k in KS:
        st = [(c, dispatches(p[yy == c], k), (yy == c).sum()) for c in range(24)]; C, O = [t for t in st if t[0] in CT], [t for t in st if t[0] not in CT]
        R.append({"k": k, "ok": np.mean([any(g == c for _, g in e) for c, e, n in C]), "wrong": np.mean([any(g != c for _, g in e) for c, e, n in C]), "false": np.mean([bool(e) for c, e, n in O]), "per1000": 1000 * sum(len(e) for c, e, n in O) / sum(n for c, e, n in O)})
    return R
N, M = three(p, Xf[q], ff[q]), three(pm, Xm[r_mt], fm[r_mt]); who = sg[q]; R = {"net": NET, "seed": SEED, "pool": POOL, "signer": a, "trained_on": "".join(sorted(set(sg[tr]))), "params": core.count_params(), "steps": steps, "minutes": (time.time() - t0) / 60}
for n in N: R[n] = {"new": {**res(y[q], N[n]), **gate(y[q], N[n])}, "main": {**res(ym, M[n]), **gate(ym, M[n])}, "new_by_signer": {s: (N[n].argmax(1) == y[q])[who == s].mean() for s in np.unique(who)}}
if a != "ALL": R["replay"] = replay(y[q], N["both"])
if not SMOKE: np.save(W+f"x_{tag}.npy", p.astype("f2")); np.save(W+f"xm_{tag}.npy", pm.astype("f2")); np.save(W+f"xl_{tag}.npy", N["landmark"].astype("f2")); np.save(W+f"xlm_{tag}.npy", M["landmark"].astype("f2"))
print(("#SMOKE " if SMOKE else "#EXTRA ") + json.dumps(R, separators=(",", ":"), default=lambda v: round(float(v), 5)), flush=True)
