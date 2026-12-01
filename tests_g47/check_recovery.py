"""Unit check for the recovery-aware model: history tokens + grasp head (CPU, random inputs)."""
import torch
from training.FlowMatchingModel import FlowMatchingModel

torch.manual_seed(0)
B, K, T, H = 2, 50, 8, 4
m = FlowMatchingModel(single_hand=True, use_pcd_features=False, use_aux_obj_dynamics=False,
                      use_aux_visual_foresight=False, use_aux_temporal_contrastive=False,
                      use_region_attn=True, use_pre_norm=True, use_ctx_norm=True,
                      use_ict_history=True, hist_len=H, use_grasp_head=True)
m.eval()  # deterministic (dropout off) for the equality checks
kw = dict(x_rgb=torch.randn(B, 3, 240, 320), x_ict=torch.randn(B, T, 20), ict_mask=torch.ones(B, T, dtype=torch.bool),
          x_t=torch.randn(B, K, 10), t=torch.rand(B, 1), anchor_uv=torch.rand(B, 2))
hist = dict(x_ict_hist=torch.randn(B, H, T, 20), ict_mask_hist=torch.ones(B, H, T, dtype=torch.bool))
out = m(**kw, **hist)
assert out["v_pred"].shape == (B, K, 10) and out["grasp_logit"].shape == (B, K, 1)
# history changes the output; no history == history equal to the current frame
out0 = m(**kw)
out_rep = m(**kw, x_ict_hist=kw["x_ict"][:, None].expand(-1, H, -1, -1), ict_mask_hist=kw["ict_mask"][:, None].expand(-1, H, -1))
assert not torch.allclose(out["v_pred"], out0["v_pred"])
assert torch.allclose(out0["v_pred"], out_rep["v_pred"], atol=1e-5)
# a masked-out history token has no effect
h2 = {k: v.clone() for k, v in hist.items()}
h2["ict_mask_hist"][:, 2, 3] = False
o_a = m(**kw, **h2); h2["x_ict_hist"][:, 2, 3] += 5.0; o_b = m(**kw, **h2)
assert torch.allclose(o_a["v_pred"], o_b["v_pred"], atol=1e-5)
m.train()
out = m(**kw, **hist)
loss = m.compute_loss(out, {"v_target": torch.randn(B, K, 10), "y_done": torch.zeros(B, 1),
                            "y_g": torch.randint(0, 2, (B, K, 1)).float()},
                      weights={"w_grasp_head": 1.0})
loss["loss"].backward()
assert m.head_grasp.weight.grad is not None and m.hist_time_emb.grad is not None
print("ok  params:", sum(p.numel() for p in m.parameters()), " loss_grasp_head:", float(loss["loss_grasp_head"]))
