"""Time of the hand-landmark branch on the prototype laptop (CPU): MediaPipe Hands with the settings of the evaluation, plus the small classifier.
Frames are 1920x1080. "hand" frames show a dataset photo enlarged to the frame height; "empty" frames are photos of the empty-scene class.
As in the evaluation, a second try with a border runs when the first finds no hand.
Usage: python landmark_latency.py PHOTO_ROOT OUT.json [session]"""
import sys, json, time, numpy as np, cv2, mediapipe as mp
from pathlib import Path
R, out, ses = Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "1"
rng = np.random.default_rng(int(ses))
def frames(letters, n):
    F = []
    for l in letters:
        P = sorted(p.name for p in (R / l).iterdir())
        for i in rng.choice(len(P), n, replace=False):
            im = cv2.imdecode(np.fromfile(R / l / P[i], np.uint8), 1)
            s = 1080 / im.shape[0]; im = cv2.resize(im, None, fx=s, fy=s)[:1080, :1920]; w = 1920 - im.shape[1]
            F.append(cv2.copyMakeBorder(im, 0, 1080 - im.shape[0], w // 2, w - w // 2, cv2.BORDER_REPLICATE))
    return F
W1, B1, W2, B2 = rng.normal(0, .1, (63, 128)).astype("f4"), np.zeros(128, "f4"), rng.normal(0, .1, (128, 24)).astype("f4"), np.zeros(24, "f4")
def classify(r):
    q = r.multi_hand_landmarks[0].landmark; x = np.array([[a.x * 1920, a.y * 1080, a.z * 1920] for a in q], "f4"); x -= x[:1]
    if r.multi_handedness[0].classification[0].label != "Right": x[:, 0] *= -1
    x = (x / max(np.abs(x[:, :2]).max(), 1e-6)).reshape(1, 63); z = np.maximum(x @ W1 + B1, 0) @ W2 + B2; z -= z.max(); p = np.exp(z); return p / p.sum()
def run(F, static, tries, n=500):
    H = mp.solutions.hands.Hands(static_image_mode=static, max_num_hands=1, min_detection_confidence=.3); T, hit = [], 0
    for k in range(n + 30):
        f = F[k % len(F)] if static else F[(k // 60) % len(F)]          # tracking mode: the same scene for two seconds
        t = time.perf_counter(); x = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); r = H.process(x)
        if not r.multi_hand_landmarks and tries == 2: b = 960; r = H.process(cv2.copyMakeBorder(x, b, b, b, b, cv2.BORDER_REPLICATE))
        if r.multi_hand_landmarks: classify(r)
        if k >= 30: T.append((time.perf_counter() - t) * 1e3); hit += bool(r.multi_hand_landmarks)
    H.close(); a = np.array(T); return {"runs": n, "found": hit / n, "mean": a.mean(), "sd": a.std(ddof=1), "median": np.median(a), "p95": np.percentile(a, 95), "max": a.max()}
hand, empty = frames("ABLV", 10), frames(["nothing"], 40); res = {}
for name, F, st, tr in (("hand_static", hand, True, 2), ("empty_static", empty, True, 2), ("hand_tracking", hand, False, 1), ("empty_tracking", empty, False, 1)):
    res[name] = {k: round(float(v), 3) for k, v in run(F, st, tr).items()}; print(ses, name, res[name], flush=True)
json.dump(res, open(out, "w"), indent=1)
