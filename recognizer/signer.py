"""Signer-independent tests on the ASL Finger Spelling Dataset (Pugeault and Bowden, 2011), dataset A: 5 signers, 24 letters.
All settings were fixed before any result was seen.
  cache   read the color images, store pixels, frozen MobileNetV2 features and hashes
  ext     test the stored main-dataset models on every image (no training on this dataset)
  loso    leave one signer out, frozen backbone, five seeds
  ft K    leave signer K out, fine-tuned; same recipe as for the main dataset
No image of the held-out signer is used for training or for choosing anything: epochs are fixed and there is no early stopping.
Usage: python signer.py STAGE DATA_ROOT WORK_DIR [MODELS_DIR | SIGNER]"""
import os, sys, json, time, re
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
stage, ROOT, W = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); W.mkdir(exist_ok=True, parents=True)
IMG, LETTERS, SIGNERS = 160, list("ABCDEFGHIKLMNOPQRSTUVWXY"), list("ABCDE")
EPOCHS, BATCH, LR = 5, 256, 1e-3                      # frozen: 5 epochs, the epoch with the lowest validation loss on the main dataset
FT_EPOCHS, FT_BATCH, FT_LR, FT_STEP = 5, 128, 1e-4, 1  # same recipe as on the main dataset, all training frames
WEIGHTS = os.environ.get("W_INIT", "imagenet") if os.environ.get("W_INIT") != "none" else None
A, L = tf.keras.applications, tf.keras.layers
def make_head(): return tf.keras.Sequential([tf.keras.Input((1280,)), L.Dense(128, activation="relu"), L.Dropout(.3), L.Dense(24, activation="softmax")])
def backbone(): return A.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights=WEIGHTS, pooling="avg")
def table():
    r = [(s, d.name.upper(), str(p)) for s in SIGNERS for d in sorted((ROOT / s).iterdir()) if d.is_dir() and d.name.upper() in LETTERS
         for p in sorted(d.glob("color_*"), key=lambda p: [int(t) for t in re.findall(r"\d+", p.name)])]
    return pd.DataFrame(r, columns=["signer", "label", "path"])
def res(y, p): q = p.argmax(1); return {"n": len(y), "accuracy": accuracy_score(y, q), "macro_f1": f1_score(y, q, average="macro", labels=range(24), zero_division=0), "top3": float((np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean())}
def log(tag, d): print("#" + tag, json.dumps(d, default=float), flush=True)

if stage == "cache":
    df = table(); print(df.groupby(["signer", "label"]).size().unstack(0).to_string(), len(df)); df.to_csv(W / "fs5.csv", index=False)
    inp = tf.keras.Input((IMG, IMG, 3)); ex = tf.keras.Model(inp, backbone()(inp / 127.5 - 1., training=False)); f_ = tf.function(lambda x: ex(x, training=False))
    def load(p):
        x = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False); x.set_shape([None, None, 3]); x = tf.image.resize(x, (IMG, IMG))
        g = tf.image.rgb_to_grayscale(tf.image.resize(x, (8, 9), antialias=True))[..., 0]; return x, tf.reshape(g[:, 1:] > g[:, :-1], [64])
    px = np.lib.format.open_memmap(W / "px.npy", "w+", np.uint8, (len(df), IMG, IMG, 3)); F = np.zeros((len(df), 1280), np.float16); H = np.zeros(len(df), np.uint64); k, t0 = 0, time.time()
    for x, h in tf.data.Dataset.from_tensor_slices(df.path.values.astype(str)).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(4):
        n = len(x); px[k:k+n] = np.round(x.numpy()); F[k:k+n] = f_(x).numpy(); H[k:k+n] = np.packbits(h.numpy(), axis=1).copy().view(np.uint64)[:, 0]; k += n
        if k // BATCH % 40 == 0: print(k, f"{(time.time()-t0)/60:.1f} min", flush=True)
    px.flush(); np.savez(W / "fs5.npz", F=F, H=H); print("CACHE DONE", k); sys.exit()

df = pd.read_csv(W / "fs5.csv", keep_default_na=False); z = np.load(W / "fs5.npz"); F, y = z["F"].astype("float32"), df.label.map({l: i for i, l in enumerate(LETTERS)}).values; sg = df.signer.values
def fit_frozen(tr, seed):
    tf.keras.utils.set_random_seed(seed); h = make_head(); h.compile(tf.keras.optimizers.Adam(LR), "sparse_categorical_crossentropy"); h.fit(F[tr], y[tr], epochs=EPOCHS, batch_size=BATCH, verbose=0); return h
if stage == "ext":
    M, rows = Path(sys.argv[4]), []; px = np.load(W / "px.npy", mmap_mode="r")
    for f in sorted(M.glob("head_split*.keras")) + sorted(M.glob("finetuned_split*.keras")):
        m = tf.keras.models.load_model(f, compile=False); X = F if f.name.startswith("head") else px
        p = np.concatenate([m(tf.constant(np.asarray(X[k:k+256]), tf.float32), training=False).numpy() for k in range(0, len(y), 256)])
        np.save(W / f"ext_{f.stem}.npy", p.astype(np.float16))
        for s in ["all"] + SIGNERS: g = np.ones(len(y), bool) if s == "all" else sg == s; rows.append({"model": f.stem, "signer": s, **res(y[g], p[g])})
        log("EXT", rows[-6])
    pd.DataFrame(rows).to_csv(W / "external.csv", index=False)
if stage == "loso":
    rows = []
    for s in SIGNERS:
        for seed in range(5):
            te = sg == s; p = fit_frozen(~te, seed)(F[te], training=False).numpy(); rows.append({"model": "frozen", "signer": s, "seed": seed, **res(y[te], p)})
            if seed == 0: np.save(W / f"loso_frozen_{s}.npy", p.astype(np.float16))
        log("LOSO", rows[-1])
    pd.DataFrame(rows).to_csv(W / "loso_frozen.csv", index=False)
if stage == "ft":
    s = sys.argv[4]; te = sg == s; tr = np.concatenate([np.flatnonzero((sg == q) & (y == c))[::FT_STEP] for q in SIGNERS if q != s for c in range(24)]); px = np.load(W / "px.npy", mmap_mode="r")
    assert not np.isin(tr, np.flatnonzero(te)).any(); t0 = time.time(); head = fit_frozen(~te, 0); tf.keras.utils.set_random_seed(0); P, Y = np.asarray(px[tr]), y[tr]
    aug = tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(.06), L.RandomTranslation(.15, .15), L.RandomZoom((-.3, .3)), L.RandomBrightness(.3, value_range=(0, 255)), L.RandomContrast(.4, value_range=(0, 255))])
    b = backbone(); b.trainable = True; i = tf.keras.Input((IMG, IMG, 3)); core = tf.keras.Model(i, head(b(L.Rescaling(1/127.5, offset=-1.)(i), training=False))); j = tf.keras.Input((IMG, IMG, 3)); m = tf.keras.Model(j, core(aug(j)))
    ds = tf.data.Dataset.from_tensor_slices((P, Y)).shuffle(len(Y), seed=0).batch(FT_BATCH).prefetch(4)
    m.compile(tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(FT_LR, FT_EPOCHS * len(ds), alpha=.05)), "sparse_categorical_crossentropy", metrics=["accuracy"])
    print("training frames", len(tr), flush=True); m.fit(ds, epochs=FT_EPOCHS, verbose=2)
    ix = np.flatnonzero(te); p = np.concatenate([core(tf.constant(np.asarray(px[ix[k:k+256]]), tf.float32), training=False).numpy() for k in range(0, len(ix), 256)]); np.save(W / f"loso_ft_{s}.npy", p.astype(np.float16))
    r = {"model": "finetuned", "signer": s, "seed": 0, "train": len(tr), "minutes": (time.time()-t0)/60, **res(y[te], p)}; log("FTLOSO", r); json.dump(r, open(W / f"loso_ft_{s}.json", "w"), default=float)
