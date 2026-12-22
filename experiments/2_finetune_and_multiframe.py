import os, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; warnings.filterwarnings("ignore")
# 1. Setup
import os, re, json, time, random, shutil, zipfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             cohen_kappa_score, log_loss, confusion_matrix, classification_report,
                             top_k_accuracy_score)

IMG = 160
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")      # 24 static letters
CONTROL = ["A", "B", "L", "V"]                  # letters used by the smart home prototype
UNKNOWN = ["J", "Z", "DEL", "SPACE", "NOTHING"] # never trained on, used to test rejection
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 10
BATCH = 256
BLOCK = 100            # consecutive files kept together when splitting
MAX_UNKNOWN = 1000     # images per unknown class
WEIGHTS = "imagenet"
BACKBONES = ["MobileNetV2"]
MAIN_MODEL = "MobileNetV2"
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
if not tf.config.list_physical_devices("GPU"):
    print("No GPU. Use Runtime > Change runtime type > T4 GPU, then Run all again.")

import sys
ROOT = Path(sys.argv[1]); OUT = ROOT / 'out'; MAIN_PATH = str(ROOT / 'main'); REMOVED = json.load(open(ROOT / 'removed.json'))

# 3. Index the images
OUT.mkdir(parents=True, exist_ok=True)
EXTS = {".jpg", ".jpeg", ".png"}

def find_letter_root(path):
    """Return the folder whose subfolders are the letters."""
    best, best_n = None, 0
    for d, subs, _ in os.walk(path):
        n = len({s.upper() for s in subs} & set(LETTERS))
        if n > best_n: best, best_n = d, n
    if best_n < len(LETTERS):
        raise ValueError(f"Only {best_n} of {len(LETTERS)} letter folders found under {path}")
    return Path(best)

def natural(name): return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

def index(path, source, max_unknown=None):
    rows = []
    for d in sorted(find_letter_root(path).iterdir()):
        lab = d.name.upper()
        if not d.is_dir() or lab not in LETTERS + UNKNOWN: continue
        files = sorted((f.name for f in os.scandir(d) if Path(f.name).suffix.lower() in EXTS), key=natural)
        if lab in UNKNOWN and max_unknown and len(files) > max_unknown:
            files = [files[i] for i in np.linspace(0, len(files) - 1, max_unknown).astype(int)]
        rows += [(source, lab, str(d / f), i) for i, f in enumerate(files)]
    return pd.DataFrame(rows, columns=["source", "label", "path", "order"])

df = index(MAIN_PATH, "main", MAX_UNKNOWN)
print(df.groupby(["source", "label"]).size().unstack(0))

# 4. Run every image through the frozen backbones once (the slow step)
A = tf.keras.applications
def make_backbone(name, x):
    if name == "MobileNetV2":
        return A.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights=WEIGHTS, pooling="avg")(x / 127.5 - 1.0, training=False)
    if name == "EfficientNetB0":
        return A.EfficientNetB0(input_shape=(IMG, IMG, 3), include_top=False, weights=WEIGHTS, pooling="avg")(x, training=False)
    return A.ResNet50(input_shape=(IMG, IMG, 3), include_top=False, weights=WEIGHTS, pooling="avg")(A.resnet50.preprocess_input(x), training=False)

inp = tf.keras.Input((IMG, IMG, 3))              # RGB, 0 to 255
extractor = tf.keras.Model(inp, [make_backbone(b, inp) for b in BACKBONES])

def load(i, path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (IMG, IMG))
    g = tf.image.rgb_to_grayscale(tf.image.resize(img, (8, 9), antialias=True))[..., 0]
    return i, img, tf.reshape(g[:, 1:] > g[:, :-1], [64])   # 64-bit difference hash

ds = (tf.data.Dataset.from_tensor_slices((np.arange(len(df)), df.path.values.astype(str)))
      .map(load, num_parallel_calls=tf.data.AUTOTUNE).ignore_errors().batch(BATCH).prefetch(2))

@tf.function
def extract(x): return tf.nest.flatten(extractor(x, training=False))   # always a list

if (OUT / "feats.npz").exists():
    z = np.load(OUT / "feats.npz"); assert len(z["ok"]) == len(df); feats, hashes, ok = {MAIN_MODEL: z["f"]}, z["h"], z["ok"]; print("features reloaded")
else:
    feats = {b: np.zeros((len(df), extractor.outputs[k].shape[-1]), np.float16) for k, b in enumerate(BACKBONES)}
    hashes = np.zeros(len(df), np.uint64); ok = np.zeros(len(df), bool)
    t0, done = time.time(), 0
    for step, (i, x, h) in enumerate(ds):
        i = i.numpy()
        for b, f in zip(BACKBONES, extract(x)):
            assert f.shape == (len(i), feats[b].shape[1]), "Feature shape mismatch"
            feats[b][i] = f.numpy()
        hashes[i] = np.packbits(h.numpy(), axis=1).copy().view(np.uint64)[:, 0]
        ok[i] = True; done += len(i)
        if step % 50 == 0: print(f"{done:,}/{len(df):,} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("Unreadable images skipped:", int((~ok).sum()))
    np.savez(OUT / "feats.npz", f=feats[MAIN_MODEL], h=hashes, ok=ok)

# 5. Remove overlap with the external test set, then build the splits
def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    for s in (8, 16, 32): x = x + (x >> np.uint64(s))
    return x & np.uint64(0x7F)

is_ext = (df.source == "external").values
ext_all = np.where(is_ext & ok)[0]
overlap = np.zeros(len(df), bool)
main_all = np.where(~is_ext & ok)[0]
labels = df.label.values
for c, o in REMOVED.items(): overlap |= (labels == c) & np.isin(df.order.values, o)
print("Removed as in the paper:", int(overlap.sum()))
y_all = df.label.map({c: k for k, c in enumerate(LETTERS)}).fillna(-1).astype(int).values
known = y_all >= 0
usable = np.where(~is_ext & ok & known & ~overlap)[0]
main_unknown = np.where(~is_ext & ok & ~known & ~overlap)[0]
ext_known, ext_unknown = np.where(is_ext & ok & known)[0], np.where(is_ext & ok & ~known)[0]
block_id = (df.order // BLOCK).values

def split(seed, mode):
    """70/15/15 within every letter, by block of consecutive files or by single image."""
    rng, parts = np.random.default_rng(seed), ([], [], [])
    for c in range(len(LETTERS)):
        idx = usable[y_all[usable] == c]
        unit = block_id[idx] if mode == "block" else np.arange(len(idx))
        u = rng.permutation(np.unique(unit)); n = len(u)
        hold = max(1, round(.15 * n))
        for p, g in zip(parts, (u[2 * hold:], u[:hold], u[hold:2 * hold])): p.append(idx[np.isin(unit, g)])
    return [np.concatenate(p) for p in parts]

def near_duplicate_rate(train, test):
    hit = 0
    for c in range(len(LETTERS)):
        a, b = hashes[train[y_all[train] == c]], hashes[test[y_all[test] == c]]
        hit += sum(int((popcount(a ^ h) <= 2).any()) for h in b)
    return hit / len(test)

summary = {"config": {"img": IMG, "epochs": EPOCHS, "batch": BATCH, "block": BLOCK, "seeds": SEEDS, "letters": LETTERS,
                      "tensorflow": tf.__version__, "main_model": MAIN_MODEL,
                      "main_dataset": "kaggle debashishsau/aslamerican-sign-language-aplhabet-dataset",
                      "external_dataset": "kaggle danrasband/asl-alphabet-test"},
           "images": {"used": len(usable), "per_letter": {c: int((y_all[usable] == k).sum()) for k, c in enumerate(LETTERS)},
                      "unreadable": int((~ok).sum()), "removed_overlap": int(overlap.sum()),
                      "external_known": len(ext_known), "external_unknown": len(ext_unknown), "main_unknown": len(main_unknown)}}
for mode in ("block", "random"):
    tr, va, te = split(0, mode)
    summary[f"split0_{mode}"] = {"train": len(tr), "val": len(va), "test": len(te), "near_duplicate_rate": near_duplicate_rate(tr, te)}
    print(mode, summary[f"split0_{mode}"])
def save_summary(): (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
save_summary()
print("#REMOVED", json.dumps({c: df.order.values[overlap & (labels == c)].tolist() for c in LETTERS}, separators=(",", ":")))

# 6. Train the classifiers (five splits per model, plus the random-split check)
class Batches(tf.keras.utils.PyDataset):
    def __init__(self, X, idx, seed=None):
        super().__init__(); self.X, self.idx = X, idx.copy(); self.rng = None if seed is None else np.random.default_rng(seed); self.on_epoch_end()
    def __len__(self): return -(-len(self.idx) // BATCH)
    def __getitem__(self, k):
        j = self.idx[k * BATCH:(k + 1) * BATCH]; return self.X[j].astype("float32"), y_all[j]
    def on_epoch_end(self):
        if self.rng is not None: self.rng.shuffle(self.idx)

def make_head(dim):
    return tf.keras.Sequential([tf.keras.Input((dim,)), tf.keras.layers.Dense(128, activation="relu"),
                                tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(len(LETTERS), activation="softmax")])

def probs(head, X, idx):
    return np.concatenate([head(X[idx[k:k + 4096]].astype("float32"), training=False).numpy() for k in range(0, len(idx), 4096)])

def scores(y, p):
    q, lab = p.argmax(1), np.arange(len(LETTERS))
    return {"accuracy": accuracy_score(y, q), "balanced_accuracy": balanced_accuracy_score(y, q),
            "macro_f1": f1_score(y, q, average="macro", labels=lab, zero_division=0), "mcc": matthews_corrcoef(y, q),
            "kappa": cohen_kappa_score(y, q), "top3": top_k_accuracy_score(y, p, k=3, labels=lab),
            "top5": top_k_accuracy_score(y, p, k=5, labels=lab), "log_loss": log_loss(y, p / p.sum(1, keepdims=True), labels=lab)}

heads = {}
for seed in SEEDS: heads[MAIN_MODEL, "block", seed] = tf.keras.models.load_model(OUT / f"head_split{seed}.keras")


# 8. Confidence threshold and unknown gestures
ctrl = np.array([LETTERS.index(c) for c in CONTROL])
def control_rates(p, y, t):
    """y=None means none of these images is a valid gesture."""
    q, fire = p.argmax(1), (p.max(1) >= t) & np.isin(p.argmax(1), ctrl)
    if y is None: return {"false_activation": fire.mean()}
    c = np.isin(y, ctrl)
    return {"correct_command": (fire & (q == y))[c].mean(), "wrong_command": (fire & (q != y))[c].mean(),
            "missed": (~fire)[c].mean(), "false_activation": fire[~c].mean()}



# Multi-frame agreement: does requiring k consecutive agreeing frames reduce false commands?
# Fixed before running: threshold 0.80, k in (1, 3, 5, 10), streams = blocks of consecutive files. Every k is reported.
TAU, KS, N_SEQ = 0.80, (1, 3, 5, 10), 10
CTRL = np.array([LETTERS.index(c) for c in CONTROL])

def dispatches(p, k, tau=TAU):
    """Algorithm 1 with a k-frame agreement rule. Returns [(frame, letter index)]. k=1 is the single-frame prototype rule."""
    out, last, run, cur = [], None, 0, None
    for i, (g, c) in enumerate(zip(p.argmax(1), p.max(1))):
        g = int(g) if c > tau and g in CTRL else None
        run = run + 1 if g is not None and g == cur else (1 if g is not None else 0)
        cur = g
        if g is not None and run >= k and g != last: out.append((i, g)); last = g
    return out

def streams(idx):
    """Group test images into streams: same letter, same block, in file order."""
    d = pd.DataFrame({"i": np.arange(len(idx)), "y": y_all[idx], "b": block_id[idx], "o": df.order.values[idx]}).sort_values(["y", "b", "o"])
    return [(int(y), g.i.values) for (y, b), g in d.groupby(["y", "b"], sort=True)]

def multiframe(p_test, idx, p_unknown):
    rows, st = [], streams(idx)
    for k in KS:
        right, delay, wrong_c, frames_c, false_o, frames_o, hit_o, n_c, n_o = 0, [], 0, 0, 0, 0, 0, 0, 0
        for y, i in st:
            e = dispatches(p_test[i], k)
            if y in CTRL:
                ok_ = [f for f, g in e if g == y]; n_c += 1; frames_c += len(i); wrong_c += sum(g != y for _, g in e)
                if ok_: right += 1; delay.append(ok_[0] + 1)
            else: n_o += 1; frames_o += len(i); false_o += len(e); hit_o += bool(e)
        u = [dispatches(q, k) for q in p_unknown]
        rows.append({"k": k, "control_streams": n_c, "correct_streams": right / n_c, "median_first_frame": float(np.median(delay)) if delay else None,
                     "p95_first_frame": float(np.percentile(delay, 95)) if delay else None,
                     "wrong_per_1000_control": 1000 * wrong_c / frames_c, "other_streams": n_o, "false_per_1000_other": 1000 * false_o / frames_o,
                     "other_streams_with_false": hit_o / n_o, "unknown_streams": len(u), "false_per_1000_unknown": 1000 * sum(map(len, u)) / sum(map(len, p_unknown)),
                     "unknown_streams_with_false": float(np.mean([bool(e) for e in u]))})
    return rows

# Consecutive images of inputs that were never trained on
seq_paths = []
for d in sorted(find_letter_root(MAIN_PATH).iterdir()):
    if d.is_dir() and d.name.upper() in UNKNOWN:
        fs = sorted((f.name for f in os.scandir(d) if Path(f.name).suffix.lower() in EXTS), key=natural)
        for s in np.unique(np.linspace(0, max(0, len(fs) // BLOCK - 1), N_SEQ).astype(int)): seq_paths.append([str(d / f) for f in fs[s * BLOCK:(s + 1) * BLOCK]])
flat = [p for s in seq_paths for p in s]; cuts = np.cumsum([len(s) for s in seq_paths])[:-1]
SEQ = np.zeros((len(flat), IMG, IMG, 3), np.uint8)
for i, x, _ in tf.data.Dataset.from_tensor_slices((np.arange(len(flat)), flat)).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH): SEQ[i.numpy()] = np.round(x.numpy())
SEQ_F = np.concatenate([np.asarray(extract(tf.constant(SEQ[k:k + BATCH], tf.float32))[0]) for k in range(0, len(SEQ), BATCH)])
mf_rows = []
for seed in SEEDS:
    te_ = split(seed, "block")[2]; hd = heads[MAIN_MODEL, "block", seed]
    q = np.split(hd(SEQ_F, training=False).numpy(), cuts)
    mf_rows += [{"model": "frozen", "seed": seed, **r} for r in multiframe(probs(hd, feats[MAIN_MODEL], te_), te_, q)]
MF = pd.DataFrame(mf_rows); MF.to_csv(OUT / "multiframe_frozen.csv", index=False)
print("#MF frozen"); print(MF.round(4).to_csv(index=False), flush=True)


# Fine-tuned model on all five splits. Same settings as before; splits 3 and 4 run first because they were missing.
FT_EPOCHS, FT_BATCH, FT_LR = 5, 128, 1e-4
need = usable; pos = np.full(len(df), -1); pos[need] = np.arange(len(need))
pix = np.memmap(str(ROOT / "pixels.u8"), np.uint8, "w+", shape=(len(need), IMG, IMG, 3)); t0 = time.time()
for step, (i, x) in enumerate(tf.data.Dataset.from_tensor_slices((need, df.path.values[need].astype(str)))
        .map(lambda i, p: (i, tf.cast(tf.round(load(i, p)[1]), tf.uint8)), num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(4)): pix[pos[i.numpy()]] = x.numpy()
print("cached", len(need), f"{(time.time() - t0) / 60:.1f} min", flush=True)
unk_pix = np.zeros((len(main_unknown), IMG, IMG, 3), np.uint8)
for i, x, _ in tf.data.Dataset.from_tensor_slices((np.arange(len(main_unknown)), df.path.values[main_unknown].astype(str))).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH): unk_pix[i.numpy()] = np.round(x.numpy())

def stream(idx, train_seed=None):
    rng = np.random.default_rng(train_seed)
    def gen():
        j = idx if train_seed is None else rng.permutation(idx)
        for k in range(0, len(j), FT_BATCH):
            b = np.sort(j[k:k + FT_BATCH]) if train_seed is not None else j[k:k + FT_BATCH]; yield pix[pos[b]], y_all[b]
    d = tf.data.Dataset.from_generator(gen, output_signature=(tf.TensorSpec((None, IMG, IMG, 3), tf.uint8), tf.TensorSpec((None,), tf.int64)))
    return d.apply(tf.data.experimental.assert_cardinality(-(-len(idx) // FT_BATCH))).prefetch(8)

L = tf.keras.layers
def finetune_model(head):
    aug = tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(.06), L.RandomTranslation(.15, .15), L.RandomZoom((-.3, .3)),
                               L.RandomBrightness(.3, value_range=(0, 255)), L.RandomContrast(.4, value_range=(0, 255))], name="augment")
    base = A.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights=WEIGHTS, pooling="avg"); base.trainable = True
    h2 = make_head(1280); h2.set_weights(head.get_weights()); i = tf.keras.Input((IMG, IMG, 3))
    core = tf.keras.Model(i, h2(base(L.Rescaling(1 / 127.5, offset=-1.0)(i), training=False)), name="core")
    i2 = tf.keras.Input((IMG, IMG, 3)); return tf.keras.Model(i2, core(aug(i2))), core
def predict_px(core, a): return np.concatenate([core(tf.constant(a[k:k + 256], tf.float32), training=False).numpy() for k in range(0, len(a), 256)])
def predict_idx(core, idx): return np.concatenate([core(tf.cast(x, tf.float32), training=False).numpy() for x, _ in stream(idx)])

ft_runs, ft_mf = [], []
for seed in [3, 4, 0, 1, 2]:
    if seed not in SEEDS: continue
    tf.keras.utils.set_random_seed(seed); t0 = time.time(); tr, va, te = split(seed, "block")
    m_train, core = finetune_model(heads[MAIN_MODEL, "block", seed])
    sched = tf.keras.optimizers.schedules.CosineDecay(FT_LR, FT_EPOCHS * -(-len(tr) // FT_BATCH), alpha=.05)
    m_train.compile(tf.keras.optimizers.Adam(sched), "sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = m_train.fit(stream(tr, seed), validation_data=stream(va), epochs=FT_EPOCHS, verbose=2,
                       callbacks=[tf.keras.callbacks.ModelCheckpoint(str(OUT / "ft.weights.h5"), monitor="val_loss", save_best_only=True, save_weights_only=True)])
    m_train.load_weights(str(OUT / "ft.weights.h5")); pt = predict_idx(core, te); pu = predict_px(core, unk_pix); core.save(OUT / f"finetuned_split{seed}.keras")
    r = {"seed": seed, "minutes": (time.time() - t0) / 60, **scores(y_all[te], pt)}; ft_runs.append(r); pd.DataFrame(ft_runs).to_csv(OUT / "finetuned_all.csv", index=False)
    print("#FT", json.dumps(r, default=float), flush=True)
    print("#FTHIST", json.dumps({k: np.round(v, 5).tolist() for k, v in hist.history.items()}))
    print("#FTCM", seed, json.dumps(confusion_matrix(y_all[te], pt.argmax(1), labels=np.arange(len(LETTERS))).tolist()))
    print("#FTTAU", json.dumps([{"tau": t, **control_rates(pt, y_all[te], t), "unknown": float(control_rates(pu, None, t)["false_activation"])} for t in (0, .5, .8, .9, .95)], default=float))
    rows = [{"model": "finetuned", "seed": seed, **x} for x in multiframe(pt, te, np.split(predict_px(core, SEQ), cuts))]; ft_mf += rows
    print("#FTMF", json.dumps(rows, default=float), flush=True); pd.DataFrame(ft_mf).to_csv(OUT / "multiframe_finetuned.csv", index=False)
print("ALL FINE-TUNING DONE", len(ft_runs))

