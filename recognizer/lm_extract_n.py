# Hand landmarks (MediaPipe Hands) for a list of images. Same fixed procedure for both datasets, chosen before any accuracy was seen.
import sys, cv2, numpy as np, pandas as pd, mediapipe as mp, time
from multiprocessing import Pool
def init(): global H; H = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=.3)
def one(p):
    im = cv2.imread(p)
    if im is None: return np.full(64, np.nan, "float32")
    s = 256 / min(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s) if s > 1 else im
    b = int(.5 * max(im.shape[:2]))
    for x in (im, cv2.copyMakeBorder(im, b, b, b, b, cv2.BORDER_REPLICATE)):      # second try with a border, for tightly cropped hands
        r = H.process(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
        if r.multi_hand_landmarks:
            h, w = x.shape[:2]; a = np.array([[q.x * w, q.y * h, q.z * w] for q in r.multi_hand_landmarks[0].landmark], "float32"); return np.append(a.ravel(), r.multi_handedness[0].classification[0].label == "Right").astype("float32")
    return np.full(64, np.nan, "float32")
if __name__ == "__main__":
    P = pd.read_csv(sys.argv[1], keep_default_na=False).path.tolist(); out = np.zeros((len(P), 64), "float32"); t = time.time()
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else None, init) as pool:
        for k, v in enumerate(pool.imap(one, P, chunksize=32)):
            out[k] = v
            if k % 10000 == 0: print(k, len(P), f"{(time.time()-t)/60:.1f} min", "found", round(float((~np.isnan(out[:k+1, 0])).mean()), 3), flush=True)
    np.save(sys.argv[2], out); print("LANDMARKS DONE", len(P), "found", float((~np.isnan(out[:, 0])).mean()))
