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
ROOT = Path('/content/run'); OUT = ROOT / 'out'; MAIN_PATH = str(ROOT / 'main'); REMOVED = json.load(open(ROOT / 'removed.json'))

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


ok = np.ones(len(df), bool); hashes = np.zeros(len(df), np.uint64)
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
    summary[f"split0_{mode}"] = {"train": len(tr), "val": len(va), "test": len(te), "n": 0}
    print(mode, summary[f"split0_{mode}"])
def save_summary(): (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
save_summary()
print("#REMOVED", json.dumps({c: df.order.values[overlap & (labels == c)].tolist() for c in LETTERS}, separators=(",", ":")))

