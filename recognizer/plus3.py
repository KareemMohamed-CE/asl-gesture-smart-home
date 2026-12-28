"""Stronger recipe for unseen signers. Fixed before any of its results were seen; the held-out signer is never used for training or choices.
  1. training pool = four signers + an equally large random sample of the TRAINING part of main-dataset split 3; the test part of split 3 is only used for testing
  2. stronger augmentation (geometry, light, color, random erasing)
  3. fusion = plain average of the image model's and the hand-landmark model's probabilities; image model alone when no hand is found
Usage: python plus.py cache | python plus.py SIGNER | python plus.py fuse"""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
W, IMG, LETTERS, SIGNERS, N_MAIN = "w/", 160, list("ABCDEFGHIKLMNOPQRSTUVWXY"), "ABCDE", 52000
L = tf.keras.layers; ix = {l: i for i, l in enumerate(LETTERS)}; a = sys.argv[1]
fs = pd.read_csv(W + "fs5.csv", keep_default_na=False); y, sg = fs.label.map(ix).values, fs.signer.values
def res(y, p): q = p.argmax(1); return {"n": len(y), "accuracy": accuracy_score(y, q), "macro_f1": f1_score(y, q, average="macro", labels=range(24), zero_division=0), "top3": float((np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean())}
if a == "cache":
    g = {}; exec(open("header.py").read(), g); d = g["df"]; tr3, va3, te3 = g["split"](3, "block"); assert not set(tr3) & (set(te3) | set(va3))
    d.iloc[te3][["path", "label"]].to_csv(W + "main_test.csv", index=False); m = d.iloc[tr3][["path", "label"]].sample(N_MAIN, random_state=0).reset_index(drop=True); m.to_csv(W + "main_sample.csv", index=False); print("main train part", len(tr3), "test part", len(te3))
    def load(p): x = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.cast(tf.round(tf.image.resize(x, (IMG, IMG))), tf.uint8)
    px = np.lib.format.open_memmap(W + "px_main.npy", "w+", np.uint8, (N_MAIN, IMG, IMG, 3)); k = 0
    for x in tf.data.Dataset.from_tensor_slices(m.path.values.astype(str)).map(load, num_parallel_calls=4).batch(256).prefetch(2): px[k:k+len(x)] = x.numpy(); k += len(x)
    px.flush(); print("MAIN CACHE DONE", k)
elif a in SIGNERS:
    t0 = time.time(); tf.keras.utils.set_random_seed(0); te = sg == a; tr = np.flatnonzero(~te); P1, P2 = np.load(W + "px.npy", mmap_mode="r"), np.load(W + "px_main.npy", mmap_mode="r"); y2 = pd.read_csv(W + "main_sample.csv", keep_default_na=False).label.map(ix).values
    aug = tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(.1), L.RandomTranslation(.15, .15), L.RandomZoom((-.35, .35)), L.RandomBrightness(.4, value_range=(0, 255)), L.RandomContrast(.5, value_range=(0, 255)), L.RandomSaturation((.2, .8), value_range=(0, 255)), L.RandomHue(.05, value_range=(0, 255)), L.RandomErasing(.3, scale=(.02, .15), value_range=(0, 255)), L.Lambda(lambda x: tf.clip_by_value(x, 0., 255.))])
    b = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet", pooling="avg"); i = tf.keras.Input((IMG, IMG, 3))
    core = tf.keras.Model(i, L.Dense(24, activation="softmax")(L.Dropout(.3)(L.Dense(128, activation="relu")(b(L.Rescaling(1/127.5, offset=-1.)(i), training=False))))); j = tf.keras.Input((IMG, IMG, 3)); m = tf.keras.Model(j, core(aug(j, training=True)))
    B, E, rng = 64, 5, np.random.default_rng(0); steps = min(len(tr), len(y2)) // B
    def gen():
        while True:
            u, v = rng.permutation(tr), rng.permutation(len(y2))
            for k in range(steps): q, r = np.sort(u[k*B:k*B+B]), np.sort(v[k*B:k*B+B]); yield np.concatenate([P1[q], P2[r]]), np.concatenate([y[q], y2[r]])
    ds = tf.data.Dataset.from_generator(gen, output_signature=(tf.TensorSpec((None, IMG, IMG, 3), tf.uint8), tf.TensorSpec((None,), tf.int64))).prefetch(4)
    # warm-up of the new classifier with a frozen backbone, then the fine-tuning recipe used for the main dataset (learning rate 1e-4)
    loss = "sparse_categorical_crossentropy"; b.trainable = False; m.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"]); m.fit(ds, epochs=1, steps_per_epoch=250, verbose=2)
    b.trainable = True; m.compile(tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-4, E * steps, alpha=.05)), loss, metrics=["accuracy"])
    class Show(tf.keras.callbacks.Callback):
        def on_train_batch_end(self, k, logs=None):
            if k % 200 == 0: print("step", k, {a: round(float(b), 3) for a, b in logs.items()}, flush=True)
    m.fit(ds, epochs=E, steps_per_epoch=steps, verbose=2, callbacks=[Show()])
    q = np.flatnonzero(te); p = np.concatenate([core(tf.constant(np.asarray(P1[q[k:k+256]]), tf.float32), training=False).numpy() for k in range(0, len(q), 256)]); np.save(W + f"plus_{a}.npy", p)
    r = {"model": "plus", "signer": a, "minutes": (time.time() - t0) / 60, **res(y[te], p)}
    mt = pd.read_csv(W + "main_test.csv", keep_default_na=False); assert not set(mt.path) & set(pd.read_csv(W + "main_sample.csv", keep_default_na=False).path)
    def ld(f): x = tf.io.decode_image(tf.io.read_file(f), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.image.resize(x, (IMG, IMG))
    pm = np.concatenate([core(x, training=False).numpy() for x in tf.data.Dataset.from_tensor_slices(mt.path.values.astype(str)).map(ld, num_parallel_calls=4).batch(256).prefetch(2)]); np.save(W + f"plus_main_{a}.npy", pm.astype(np.float16)); r["main_test"] = res(mt.label.map(ix).values, pm)
    print("#PLUS", json.dumps(r, default=float)); json.dump(r, open(W + f"plus_{a}.json", "w"), default=float); core.save(W + f"plus_{a}.keras")
else:
    A = np.load("lm_fs5.npy"); found = ~np.isnan(A[:, 0]); x = A[:, :63].reshape(-1, 21, 3).copy(); x -= x[:, :1]; x[A[:, 63] != 1, :, 0] *= -1; X = np.nan_to_num((x / np.maximum(np.abs(x[..., :2]).max((1, 2)), 1e-6)[:, None, None]).reshape(-1, 63)); R = []
    for s in SIGNERS:
        te = sg == s; t = ~te & found; tf.keras.utils.set_random_seed(0); h = tf.keras.Sequential([tf.keras.Input((63,)), L.Dense(128, activation="relu"), L.Dropout(.3), L.Dense(24, activation="softmax")]); h.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy"); h.fit(X[t], y[t], epochs=5, batch_size=256, verbose=0)
        q = h.predict(X[te], verbose=0, batch_size=4096); p = np.load(W + f"plus_{s}.npy"); f = found[te][:, None]; u = np.where(f, (p + q) / 2, p); R += [{"model": "plus", "signer": s, **res(y[te], p)}, {"model": "landmarks", "signer": s, **res(y[te], np.where(f, q, 0))}, {"model": "fusion", "signer": s, **res(y[te], u)}]
    R = pd.DataFrame(R); R.to_csv(W + "plus.csv", index=False); print(R.groupby("model")[["accuracy", "macro_f1", "top3"]].agg(["mean", "std"]).round(4).to_string()); print("FUSE DONE")
