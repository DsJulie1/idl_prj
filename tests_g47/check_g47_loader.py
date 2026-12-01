"""Sanity check of the IDL G47 (a)/(b) dataloader options on one human session.

python tests_g47/check_g47_loader.py MPS_PATH OUT.png
Prints how far (b) moves the grasp onsets, the gnow / flag statistics under (a), and saves policy images of
frames around the first onset: plain vs with the lagged hand and stale flag (token flag printed on each tile).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.FlowMatchingDataloader import FlowMatchingDataloader, MPSSessions  # noqa: E402


def make(mps, **kw):
    return FlowMatchingDataloader(sessions=[MPSSessions(mps_path=mps)], single_hand=True, frame_mode="camera_frame",
                                  use_pcd_features=False, use_aux_obj_dynamics=False, use_aux_visual_foresight=False,
                                  use_aux_temporal_contrastive=False, enable_augmentation=True, enable_aug_img=False,
                                  enable_aug_rrc=False, enable_aug_target_jittering=False, enable_aug_cutout=False,
                                  use_legacy_image_loading=True, use_legacy_rng=True, **kw)


def main():
    mps, out = sys.argv[1:3]
    plain = make(mps)
    ds = make(mps, g47_flag_lag=1.0, g47_flag_lag_max=15)   # a'
    o = np.array([ds._g47_orig[p] for p in ds.samples]); n = np.array([ds._g47_label[p] for p in ds.samples])
    on_o = [i for i in range(1, len(o)) if o[i] and not o[i - 1]]
    on_n = [i for i in range(1, len(n)) if n[i] and not n[i - 1]]
    print("onsets orig", on_o, "relabelled", on_n, "| frames changed", int((o != n).sum()))
    i0 = on_n[0]
    tiles, gs = [], []
    for i in [i0 - 12, i0 - 4, i0, i0 + 6]:
        np.random.seed(i)
        a = plain[i]; b = ds[i]
        hand_tok = lambda s: s["x_ict"][0]
        for tag, smp in (("plain", a), ("g47", b)):
            img = (smp["x_rgb"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[..., ::-1].copy()
            txt = f"{tag} f{i} flag={float(hand_tok(smp)[-1]):.0f} gnow={float(smp['y_gnow']):.0f}"
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(img)
    dsc = make(mps, g47_scale_aug=1.0, g47_scale_range=(1.3, 1.3), g47_scale_z_range=(0.5, 0.5))   # c': wide + flat
    for i in [i0 - 30, i0 + 6, i0 + 150]:
        np.random.seed(i)
        a, b = plain[i], dsc[i]
        for tag, smp in (("plain", a), ("sxy1.3 sz0.5", b)):
            img = (smp["x_rgb"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[..., ::-1].copy()
            z = float(smp["x_ict"][0][3]); zo = float(smp["x_ict"][1][3])
            txt = f"{tag} f{i} hand_z(norm)={z:.3f} obj={zo:.3f}"
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(img)
    rows = [np.concatenate(tiles[k:k + 2], 1) for k in range(0, len(tiles), 2)]
    cv2.imwrite(out, np.concatenate(rows, 0))
    # statistics over random samples
    st = []
    for i in np.random.RandomState(0).choice(len(ds), 300, replace=False):
        b = ds[int(i)]
        st.append((float(b["x_ict"][0][-1]), float(b["y_gnow"])))
    st = np.array(st)
    print("300 samples: gnow=1 %.2f | flag!=gnow %.3f" % (st[:, 1].mean(), (st[:, 0] != st[:, 1]).mean()))


if __name__ == "__main__":
    main()
