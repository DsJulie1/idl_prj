"""Check the history samples on real data: shapes, and that history entries are real past frames."""
import glob, sys
import numpy as np
from training.FlowMatchingDataloader import FlowMatchingDataloader, MPSSessions

sess = sorted(glob.glob("data/serve_bread/aria/mps_serve_bread_*_vrs"))[:1]
ds = FlowMatchingDataloader(sessions=[MPSSessions(p) for p in sess], use_pcd_features=False,
                            use_aux_obj_dynamics=False, use_aux_visual_foresight=False,
                            use_aux_temporal_contrastive=False, enable_augmentation=False,
                            frame_mode="camera_frame", use_legacy_image_loading=True,
                            use_ict_history=True, hist_len=4, hist_stride=15)
for i in (0, 20, len(ds) // 2):
    s = ds[i]
    xh, x = s["x_ict_hist"].numpy(), s["x_ict"].numpy()
    hand = [int(np.argmax(np.isin(np.round(xx[:, 0]), [1, 2]))) for xx in [x] + list(xh)]
    d = [float(np.abs(xh[k, hand[k + 1], 1:4] - x[hand[0], 1:4]).sum()) for k in range(4)]
    print(i, tuple(xh.shape), tuple(s["ict_mask_hist"].shape), "hand-pos change vs now per entry:", np.round(d, 3))
