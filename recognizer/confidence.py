"""Does a low probability reveal the errors on people not seen in training? Uses only the recorded outputs of the main run.
An image without a detected hand has the same output from the image network and from the combined recognizer; for all other images the
output of the landmark classifier is 2 * combined - image.
Usage (from the repository folder): python recognizer/confidence.py results_recognizer"""
import sys, json, numpy as np
D = sys.argv[1]; N = {k: np.array(v) for k, v in json.load(open(f"{D}/cm_new_people.json", encoding="utf8")).items()}; res = {}
for s in "ABCDE":
    y = np.repeat(np.arange(24), N[s].sum(1)); im, co = (np.load(f"{D}/predictions/{k}_new_people_{s}.npy").astype(np.float64) for k in ("image", "combined")); every = np.ones(len(y), bool); hand = np.abs(im - co).max(1) >= 1e-6
    for k, p, use in (("image", im, every), ("landmark", np.clip(2 * co - im, 0, 1), hand), ("combined", co, every)):
        c, ok = p.max(1)[use], p.argmax(1)[use] == y[use]
        r = {"accuracy": ok.mean(), "errors_above_0.80": (c[~ok] > .8).mean(), "accuracy_above_0.80": ok[c > .8].mean(), "share_above_0.80": (c > .8).mean()}
        for share in (.8, .9): r[f"accuracy_top_{int(100 * share)}"] = ok[np.argsort(-c, kind="stable")[:int(round(share * len(c)))]].mean()
        res.setdefault(k, {})[s] = {a: round(float(b), 5) for a, b in r.items()}
for k in res: print(k, {a: round(100 * float(np.mean([res[k][s][a] for s in "ABCDE"])), 2) for a in res[k]["A"]})
json.dump(res, open(f"{D}/confidence.json", "w"), indent=1)
