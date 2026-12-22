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



# Extra tests, fixed before running. Every condition is reported.
from PIL import Image, ImageFilter
need = usable; pos = np.full(len(df), -1); pos[need] = np.arange(len(need))
pix = np.memmap(str(ROOT / "pixels.u8"), np.uint8, "r", shape=(len(need), IMG, IMG, 3))
def min_hash(tr, te):
    """Smallest hash distance from each test image to a training image of the same letter."""
    m = np.zeros(len(te), int)
    for c in range(len(LETTERS)):
        a = hashes[tr[y_all[tr] == c]]
        for k in np.where(y_all[te] == c)[0]: m[k] = int(popcount(a ^ hashes[te[k]]).min())
    return m
rot = lambda a, d: np.asarray(Image.fromarray(a).rotate(d, Image.BILINEAR))
CONDITIONS = {
    "clean": lambda a, g: a,
    "dark": lambda a, g: (a * .4).astype(np.uint8),
    "bright": lambda a, g: np.clip(a * 1.6, 0, 255).astype(np.uint8),
    "blur": lambda a, g: np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(2))),
    "noise": lambda a, g: np.clip(a + g.normal(0, 25, a.shape), 0, 255).astype(np.uint8),
    "tilt": lambda a, g: rot(a, 15 if g.random() < .5 else -15)}
PER_LETTER = 100
@tf.function(reduce_retracing=True)
def frozen_f(x): return extractor(x, training=False)
def frozen_px(hd, a): return np.concatenate([hd(tf.nest.flatten(frozen_f(tf.constant(a[k:k + 256], tf.float32)))[0], training=False).numpy() for k in range(0, len(a), 256)])
dup_rows, rob_rows = [], []
for seed in SEEDS:
    f = OUT / f"finetuned_split{seed}.keras"
    if not f.exists(): print("skipped split", seed, "(no fine-tuned model)"); continue
    tr, va, te = split(seed, "block"); hd = heads[MAIN_MODEL, "block", seed]; core = tf.keras.models.load_model(f)
    ff = tf.function(lambda x: core(x, training=False), reduce_retracing=True)
    ft_px = lambda a: np.concatenate([ff(tf.constant(a[k:k + 256], tf.float32)).numpy() for k in range(0, len(a), 256)])
    P_ = {"frozen": hd(feats[MAIN_MODEL][te].astype("float32"), training=False).numpy(), "finetuned": np.concatenate([ft_px(np.asarray(pix[pos[te[k:k + 4096]]])) for k in range(0, len(te), 4096)])}
    m = min_hash(tr, te)
    for name, p in P_.items():
        hit = p.argmax(1) == y_all[te]
        for lab, sel in (("all", m >= 0), ("near_copy_le2", m <= 2), ("no_copy_gt2", m > 2), ("no_copy_gt6", m > 6)):
            dup_rows.append({"model": name, "seed": seed, "subset": lab, "images": int(sel.sum()), "accuracy": float(hit[sel].mean()) if sel.any() else None,
                             "macro_f1": float(f1_score(y_all[te][sel], p.argmax(1)[sel], average="macro", labels=np.arange(len(LETTERS)), zero_division=0)) if sel.any() else None})
    g = np.random.default_rng(seed)
    pick = np.concatenate([g.choice(te[y_all[te] == c], min(PER_LETTER, int((y_all[te] == c).sum())), replace=False) for c in range(len(LETTERS))])
    base = np.asarray(pix[pos[pick]]); y = y_all[pick]
    for cond, fn in CONDITIONS.items():
        g2 = np.random.default_rng(1000 + seed); a = np.stack([fn(x, g2) for x in base])
        for name, p in (("frozen", frozen_px(hd, a)), ("finetuned", ft_px(a))):
            rob_rows.append({"model": name, "seed": seed, "condition": cond, "images": len(y), "accuracy": float((p.argmax(1) == y).mean()), **{k: float(v) for k, v in control_rates(p, y, .8).items()}})
    print("split", seed, "done", flush=True)
DUP, ROB = pd.DataFrame(dup_rows), pd.DataFrame(rob_rows)
DUP.to_csv(OUT / "near_copy_subsets.csv", index=False); ROB.to_csv(OUT / "robustness.csv", index=False)
print("#DUP"); print(DUP.groupby(["model", "subset"])[["images", "accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string())
print("#ROB"); print(ROB.groupby(["model", "condition"])[["accuracy", "correct_command", "false_activation"]].agg(["mean", "std"]).round(4).to_string()); print("STAGE C DONE")
