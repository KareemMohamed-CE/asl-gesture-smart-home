"""Altered photos for the new main model. All settings were fixed before any result was seen, and every condition is reported.
Both sides (laptop: hand landmarks, server: image network) build the altered photos with alter() from the original files."""
import cv2, numpy as np
CONDS = ["dark", "bright", "tilt", "blur", "noise", "lowres"]
def alter(im, cond, sample):
    """im: BGR uint8 photo at its original size; sample: its number, which fixes the random choices."""
    g = np.random.default_rng([CONDS.index(cond), sample]); h, w = im.shape[:2]; s = min(h, w)
    if cond == "dark": return (im * .4).astype(np.uint8)
    if cond == "bright": return np.clip(im * 1.6, 0, 255).astype(np.uint8)
    if cond == "tilt": return cv2.warpAffine(im, cv2.getRotationMatrix2D((w / 2, h / 2), 15 if g.random() < .5 else -15, 1), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if cond == "blur": return cv2.GaussianBlur(im, (0, 0), 2 * s / 160)                                    # two pixels at the network input size
    if cond == "noise": return np.clip(im + g.normal(0, 25, im.shape), 0, 255).astype(np.uint8)
    if cond == "lowres": f = 40 / s; return cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)   # shorter side 40 pixels
