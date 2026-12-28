"""Memory of the process that runs the hand-landmark branch (MediaPipe Hands and the small classifier), measured like the image network in latency_benchmark.py:
working set of the process after the warm-up and 100 more frames, with only the frames in use held in memory.
Usage: python landmark_memory.py PHOTO_ROOT OUT.json"""
import sys, json, ctypes, ctypes.wintypes as w
from pathlib import Path
class P(ctypes.Structure): _fields_ = [("cb", w.DWORD), ("pf", w.DWORD)] + [(n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "page", "ppage")]
def mem():
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = w.HANDLE; q = ctypes.WinDLL("psapi").GetProcessMemoryInfo; q.argtypes = [w.HANDLE, ctypes.POINTER(P), w.DWORD]
    p = P(); p.cb = ctypes.sizeof(p); q(k.GetCurrentProcess(), ctypes.byref(p), p.cb); return round(p.ws / 1e6), round(p.peak / 1e6)
m0 = mem()
import numpy as np, cv2, mediapipe as mp
R, out = Path(sys.argv[1]), sys.argv[2]; rng = np.random.default_rng(1)
def frame(l):
    N = sorted(p.name for p in (R / l).iterdir()); im = cv2.imdecode(np.fromfile(R / l / N[rng.integers(len(N))], np.uint8), 1)
    s = 1080 / im.shape[0]; im = cv2.resize(im, None, fx=s, fy=s)[:1080, :1920]; g = 1920 - im.shape[1]; return cv2.copyMakeBorder(im, 0, 1080 - im.shape[0], g // 2, g - g // 2, cv2.BORDER_REPLICATE)
W1, W2 = rng.normal(0, .1, (63, 128)).astype("f4"), rng.normal(0, .1, (128, 24)).astype("f4"); F = [frame("B"), frame("nothing")]; m1 = mem()
H = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=.3); hit = 0
for k in range(130):
    x = cv2.cvtColor(F[k % 2], cv2.COLOR_BGR2RGB); r = H.process(x)
    if not r.multi_hand_landmarks: r = H.process(cv2.copyMakeBorder(x, 960, 960, 960, 960, cv2.BORDER_REPLICATE))
    if r.multi_hand_landmarks: q = np.array([[a.x, a.y, a.z] for a in r.multi_hand_landmarks[0].landmark], "f4").reshape(1, 63); np.maximum(q @ W1, 0) @ W2; hit += 1
m2 = mem(); H.close(); res = {"MB_before_imports": m0[0], "MB_before_model": m1[0], "MB_after_130_frames": m2[0], "MB_peak": m2[1], "frames_with_hand": hit, "frames": 130}
json.dump(res, open(out, "w"), indent=1); print(res)
