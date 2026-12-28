import sys, os, json, gzip, time, re, numpy as np, pandas as pd, cv2, mediapipe as mp
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from altered import alter, CONDS
def init(): global H; cv2.setNumThreads(1); H = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=.3)
def landmarks(im):      # same procedure as lm_extract_n.py
    s = 256 / min(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s) if s > 1 else im; b = int(.5 * max(im.shape[:2]))
    for x in (im, cv2.copyMakeBorder(im, b, b, b, b, cv2.BORDER_REPLICATE)):
        r = H.process(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
        if r.multi_hand_landmarks:
            h, w = x.shape[:2]; a = np.array([[q.x * w, q.y * h, q.z * w] for q in r.multi_hand_landmarks[0].landmark], "float32"); return np.append(a.ravel(), r.multi_handedness[0].classification[0].label == "Right").astype("float32")
    return np.full(64, np.nan, "float32")
def one(t): p, c, k = t; im = cv2.imdecode(np.fromfile(p, np.uint8), 1); return landmarks(im if c is None else alter(im, c, k))
if __name__ == "__main__":
    S, out = sys.argv[1], sys.argv[2]; LET = "ABCDEFGHIKLMNOPQRSTUVWXY"; rng = np.random.default_rng(0)
    fs = pd.read_csv(S+"/lmrun/fs5.csv", keep_default_na=False); rel = lambda p, k: "/".join(p.replace("\\", "/").split("/")[-k:])
    n1 = np.concatenate([np.sort(rng.choice(np.flatnonzero((fs.signer == s) & (fs.label == l)), 50, replace=False)) for s in "ABCDE" for l in LET]); A = [(fs.path[i], rel(fs.path[i], 3)) for i in n1]
    mt = json.load(open(S+"/main_test_rel.json")); lab = np.array([p.split("/")[0].upper() for p in mt]); base = S+"/run/main/ASL_Alphabet_Dataset/asl_alphabet_train/"
    n2 = np.concatenate([np.sort(rng.choice(np.flatnonzero(lab == l), 100, replace=False)) for l in LET]); B = [(base+mt[i], mt[i]) for i in n2]
    nat = lambda n: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", n)]; U = []
    for d in ("J", "Z", "del", "nothing", "space"):
        f = sorted((x.name for x in os.scandir(base+d) if x.name.lower().endswith((".jpg", ".jpeg", ".png"))), key=nat)
        for s in np.unique(np.linspace(0, max(0, len(f) // 100 - 1), 10).astype(int)): U += [(base+d+"/"+x, d+"/"+x) for x in f[s*100:(s+1)*100]]
    T = [(p, c, k) for c in CONDS for k, (p, _) in enumerate(A + B)] + [(p, None, 0) for p, _ in U]; print(len(A), len(B), len(U), "photos,", len(T), "to do", flush=True); t0 = time.time(); R = np.zeros((len(T), 64), "float32")
    with Pool(11, init) as pool:
        for k, v in enumerate(pool.imap(one, T, chunksize=64)):
            R[k] = v
            if k % 10000 == 0: print(k, f"{(time.time()-t0)/60:.1f} min", flush=True)
    m = len(A) + len(B); found = ~np.isnan(R[:, 0])
    for j, c in enumerate(CONDS): f = found[j*m:(j+1)*m]; print(c, "hand found: new people", f[:len(A)].mean().round(3), "original test", f[len(A):].mean().round(3))
    print("sequences of unknown inputs, hand found", found[len(CONDS)*m:].mean().round(3)); np.save(out+"/alt_lm.npy", R.astype("float32")); json.dump({"new": [r for _, r in A], "main": [r for _, r in B], "unknown": [r for _, r in U]}, open(out+"/alt_list.json", "w")); print("ALTERED DONE", f"{(time.time()-t0)/60:.1f} min")
