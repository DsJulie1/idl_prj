"""Check training/G47Aug.py re-rendering on human frames: projected dots must land on the drawn dots, and an edited
frame (hand state flipped, hand from 10 frames earlier, object scaled) must look like a native one.

python tests_g47/check_overlay.py MPS_PATH FRAME OUT.png
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.G47Aug import OverlayRenderer, SessionOverlay  # noqa: E402


def hit_rate(img, pts):
    ok = 0
    for u, v, col, r in pts:
        u, v = int(u), int(v)
        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            ok += np.abs(img[v, u].astype(int) - 255).sum() < 60          # white core at the dot centre
    return ok / max(1, len(pts))


def main():
    mps, fn, out = sys.argv[1:4]
    so, R = SessionOverlay(mps), OverlayRenderer()
    img = cv2.imread(os.path.join(so.all_data, fn, "rgb_WoArm_WArmObjKpts.png"))
    K, w2c = so.cam(fn)
    T, closed = so.hand(fn)
    hp = R.hand_points(T, closed, K, w2c)
    tr = so.obj_tracks(fn)
    pal = R.c["obj_colors"]
    op = []
    for i, (k, v) in enumerate(tr.items()):
        op += R.obj_points(v, pal[i % len(pal)])
    print("hand dots on drawn cores:", round(hit_rate(img, hp), 2), "| object dots:", round(hit_rate(img, op), 2))
    # edits: flip grasp state, hand 10 frames earlier, obj1 scaled 0.6 about its lowest image point
    fprev = f"{int(fn) - 10:05d}"
    Tp, _ = so.hand(fprev) or (T, closed)
    e1 = R.redraw(img, hp, R.hand_points(T, not closed, K, w2c))
    e2 = R.redraw(img, hp, R.hand_points(Tp, closed, K, w2c))
    b = tr["obj1"]
    piv = b[np.nanargmax(b[:, 1])]
    bs = piv + 0.6 * (b - piv)
    e3 = R.redraw(img, R.obj_points(b, pal[0]), R.obj_points(bs, pal[0]))
    grid = np.concatenate([np.concatenate([img, e1], 1), np.concatenate([e2, e3], 1)], 0)
    for (x, y), t in zip([(10, 30), (650, 30), (10, 510), (650, 510)],
                         ["original", "grasp state flipped", "hand from 10 frames earlier", "obj1 scaled x0.6"]):
        cv2.putText(grid, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
        cv2.putText(grid, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)
    cv2.imwrite(out, grid)


if __name__ == "__main__":
    main()
