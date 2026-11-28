"""Sanity checks for the IDL G47 cue-attention encoders. Run from repo root inside the container."""
import sys, torch
sys.path.insert(0, ".")
from training.CueAttention import CueAttention
from training.FlowMatchingModel import FlowMatchingModel

B, T = 4, 8
x = torch.randn(B, T, 20); x[:, :, 0] = torch.tensor([2., 3., 4., 4., 0, 0, 0, 0]); x[:, 4:, :] = 0
mask = x[..., 0] > 0
task = torch.zeros(B, dtype=torch.long); ph = torch.tensor([0, 1, 2, 3])
for mode in ["task_phase", "content"]:
    ca = CueAttention(20, 384, mode=mode).eval()
    o = ca(x, mask, task, ph)
    assert torch.allclose(o["attn"][:, :2], torch.full_like(o["attn"][:, :2], 0.5)), "attention not uniform at init"
    # at init the encoder is linear in the cue components
    lin = ca.tg_proj(torch.stack([x[..., 0], x[..., -1]], -1)) + sum(p(x[..., a:b]) for p, (a, b) in zip(ca.value, ca.comp_slices))
    assert torch.allclose(o["tokens"], lin, atol=1e-5)
    # flag column never goes through attention: perturb q, change only flag -> difference is linear in flag
    torch.nn.init.normal_((ca.q_net if mode == "task_phase" else ca.q_net[-1]).weight, std=0.5)
    o1 = ca(x, mask, task, ph); o2 = ca(x, mask, task, torch.tensor([3, 2, 1, 0]))
    dphase = float((o1["tokens"] - o2["tokens"]).abs().max())
    print(f"1 [{mode}] uniform+linear at init OK; output change when phase ids change = {dphase:.3g}",
          "(must be 0 for content)" if mode == "content" else "(>0 expected)")
    if mode == "content": assert dphase == 0.0
    else: assert dphase > 0

    m = FlowMatchingModel(single_hand=True, use_pcd_features=False, use_aux_obj_dynamics=False,
                          use_aux_visual_foresight=False, use_aux_temporal_contrastive=False,
                          use_cue_attn=True, cue_attn_mode=mode).cuda()
    assert not hasattr(m, "state_proj")
    out = m(x_rgb=torch.randn(B, 3, 240, 320).cuda(), x_ict=x.cuda(), ict_mask=mask.cuda(),
            x_t=torch.randn(B, 50, m.action_dim).cuda(), t=torch.rand(B, 1).cuda(), anchor_uv=torch.rand(B, 2).cuda(),
            task_id=task.cuda(), phase_id=ph.cuda())
    out["v_pred"].pow(2).mean().backward()
    qn = m.cue_attn.q_net if mode == "task_phase" else m.cue_attn.q_net[-1]
    n_new = sum(p.numel() for p in m.cue_attn.parameters())
    print(f"2 [{mode}] fwd/bwd OK; q grad {float(qn.weight.grad.norm()):.3g}; attn {tuple(out['cue_attn'].shape)}; encoder params {n_new}")
print("ALL OK")
