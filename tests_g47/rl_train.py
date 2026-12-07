"""IDL G47 robot-side residual grasp policy: PPO in simulation on top of the frozen human-data policy.

  python tests_g47/rl_train.py --out /workspace/rl/run1 --iters 40            # train
  python tests_g47/rl_train.py --out /workspace/rl/g0 --mode zero --iters 1   # G0: residual off (sanity)
  python tests_g47/rl_train.py --out /workspace/rl/left1 --arm left           # left arm, two-arm scenes

Episodes are cut once the grasp outcome is known (bread held > 10 cm up, or 20 s). Practice scenes: croissant / bun /
brioche with +-20 % size, seeds 50000+ (never the eval seeds 7777 / 8888 / 9001+). Reward: +1 bread lifted and held,
-0.5 bread pushed > 3 cm without a lift, -0.02 x mean squared residual per step.
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "simulation")); sys.path.insert(0, REPO)
from humanego_sim import evaluate as E                                   # noqa: E402
from humanego_sim.sampling import sample_scenes                          # noqa: E402
from humanego_sim.g47_residual import ResidualNet                        # noqa: E402

V3 = {"grasp_latch": False, "use_idle_done": False, "should_grasp_method": "aligned", "done_threshold": 0.8,
      "g47_settle_close": {"tol": 0.01}}


def overrides(a, pol_path):
    c = dict(V3)
    c["g47_residual"] = {"path": pol_path, "mode": a.mode, "until_lift": bool(a.until_lift), "sides": [a.arm]}
    if a.scratch:                                               # IDL G47 E10 scratch
        c["g47_residual"]["scratch"] = True
    if not a.no_stop:
        c["g47_rl_stop"] = {"lift_z": 0.10, "t_max": a.t_max, "sides": [a.arm]}
    return {"profile": "production", "mode": scene_mode(a), "policy": {"ckpt": a.ckpt}, "control": c}


def scene_mode(a):
    """The right arm trains in the single-arm scenes; the left arm in the two-arm scenes (the right arm runs the
    plain released policy there, the left arm starts after the simulator's 6 s bimanual delay)."""
    return "single" if a.arm == "right" else "bimanual"


def episode_data(r, a):
    """(steps of the right arm, reward per step) for one episode result."""
    rl = (r.get("metrics") or {}).get("g47_rl") or {}
    out = (rl.get("out") or {}).get(a.arm, {})
    st = [s for s in rl.get("steps", []) if s["side"] == a.arm]
    lifted = bool(out.get("lifted"))
    R = 1.0 if lifted else (-0.5 if out.get("shift", 0.0) > 0.03 else 0.0)
    rew = [-a.act_cost * float(np.mean(np.tanh(np.asarray(s["u"])) ** 2)) for s in st]
    if rew:
        rew[-1] += R
    return st, rew, lifted, out


def ppo_update(net, opt, batch, a):
    O = torch.tensor(np.array([s["obs"] for s in batch]), dtype=torch.float32)
    U = torch.tensor(np.array([s["u"] for s in batch]), dtype=torch.float32)
    C = torch.tensor([s["c"] for s in batch], dtype=torch.long)
    LP0 = torch.tensor([s["logp"] for s in batch], dtype=torch.float32)
    ADV = torch.tensor([s["adv"] for s in batch], dtype=torch.float32)
    RET = torch.tensor([s["ret"] for s in batch], dtype=torch.float32)
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    n, info = len(batch), {}
    for ep in range(a.ppo_epochs):
        perm = torch.randperm(n)
        for i in range(0, n, a.minibatch):
            j = perm[i:i + a.minibatch]
            nd, cd = net.dist(O[j])
            lp = nd.log_prob(U[j]).sum(-1) + cd.log_prob(C[j])
            ratio = (lp - LP0[j]).exp()
            pl = -torch.min(ratio * ADV[j], ratio.clamp(1 - a.clip, 1 + a.clip) * ADV[j]).mean()
            vl = ((net.value(O[j]) - RET[j]) ** 2).mean()
            ent = nd.entropy().sum(-1).mean() + cd.entropy().mean()
            loss = pl + 0.5 * vl - a.ent * ent
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            info = {"pi_loss": float(pl), "v_loss": float(vl), "entropy": float(ent),
                    "kl": float((LP0[j] - lp).mean()), "clipfrac": float(((ratio - 1).abs() > a.clip).float().mean())}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="/workspace/HumanEgo/checkpoints/serve_bread/latest.pt")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--eps", type=int, default=112)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed_base", type=int, default=50000)
    ap.add_argument("--variation", default='{"bread_type": ["croissant", "bun", "brioche"], "bread_scale": 0.2}')
    ap.add_argument("--mode", default="sample")                  # sample | mean | zero
    ap.add_argument("--no_stop", action="store_true")
    ap.add_argument("--t_max", type=float, default=None)          # default 20 s (right), 26 s (left: 6 s start delay)
    ap.add_argument("--arm", default="right", choices=["right", "left"])
    ap.add_argument("--init", default=None)
    ap.add_argument("--seed", type=int, default=None)            # torch seed (network init, PPO minibatches)
    ap.add_argument("--until_lift", type=int, default=0)         # 0 = recipe of run2 (training episodes end at the lift anyway)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ppo_epochs", type=int, default=8)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--act_cost", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--scratch", action="store_true")            # IDL G47 E10 scratch: grasp policy without the human prior
    a = ap.parse_args()
    if a.t_max is None:
        a.t_max = 20.0 if a.arm == "right" else 26.0
    os.makedirs(a.out, exist_ok=True)
    pol_path = os.path.join(a.out, "policy.pt")
    if a.seed is not None:
        torch.manual_seed(a.seed)
    net = ResidualNet(scratch=a.scratch)                     # IDL G47 E10 scratch
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    torch.save(net.state_dict(), pol_path + ".tmp"); os.replace(pol_path + ".tmp", pol_path)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    ctx = mp.get_context("spawn")
    var = json.loads(a.variation) if a.variation else {}
    with ctx.Pool(processes=a.workers, initializer=E._worker_init, initargs=(overrides(a, pol_path), "cuda", False)) as pool:
        for it in range(a.iters):
            t0 = time.time()
            sd = a.seed_base + it
            scenes = sample_scenes(a.eps, sd, scene_mode(a), 1.0, variation=var)
            jobs = [(i, sc, sd * 1000 + i, None, False) for i, sc in enumerate(scenes)]
            res = list(pool.imap_unordered(E._worker_run, jobs))
            errs = [r for r in res if "error" in r]
            batch, lifted, shifts, n_act, closes, succ = [], [], [], [], [], []
            for r in res:
                if "error" in r:
                    continue
                st, rew, lf, out = episode_data(r, a)
                lifted.append(lf); shifts.append(out.get("shift", 0.0)); n_act.append(len(st))
                succ.append(bool(r["per_side"][a.arm]["success"]))
                if not st:
                    continue
                with torch.no_grad():
                    v = net.value(torch.tensor(np.array([s["obs"] for s in st]), dtype=torch.float32)).numpy()
                gae, nxt = 0.0, 0.0
                for k in reversed(range(len(st))):
                    delta = rew[k] + a.gamma * nxt - v[k]
                    gae = delta + a.gamma * a.lam * gae
                    st[k]["adv"], st[k]["ret"] = gae, gae + v[k]
                    nxt = v[k]
                batch += st; closes += [s["c"] for s in st]
            info = ppo_update(net, opt, batch, a) if (batch and a.mode == "sample") else {}
            if a.mode == "sample":
                torch.save(net.state_dict(), pol_path + ".tmp"); os.replace(pol_path + ".tmp", pol_path)
                if (it + 1) % 5 == 0:
                    torch.save(net.state_dict(), os.path.join(a.out, f"policy_it{it + 1:03d}.pt"))
            U = np.array([s["u"] for s in batch]) if batch else np.zeros((1, 4))
            row = {"iter": it + 1, "n": len(lifted), "errors": len(errs), "lifted": float(np.mean(lifted)) if lifted else None,
                   "success_at_cut": float(np.mean(succ)) if succ else None, "shift_gt3cm": float(np.mean(np.array(shifts) > 0.03)) if shifts else None,
                   "steps_per_ep": float(np.mean(n_act)) if n_act else None, "steps": len(batch),
                   "close_choice": np.bincount(closes, minlength=3).tolist() if closes else [0, 0, 0],
                   "mean_tanh_u": np.round(np.tanh(U).mean(0), 3).tolist(), "std": np.round(net.log_std.exp().detach().numpy(), 3).tolist(),
                   "wall_s": round(time.time() - t0, 1), **info}
            print(json.dumps(row), flush=True)
            with open(os.path.join(a.out, "log.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
            if errs:
                print("first error:", errs[0].get("error"), errs[0].get("trace", "")[-800:], flush=True)
            if a.mode != "sample":
                json.dump(res, open(os.path.join(a.out, f"results_it{it + 1:03d}.json"), "w"), default=str)


if __name__ == "__main__":
    main()
