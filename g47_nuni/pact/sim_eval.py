"""Closed-loop serve_bread evaluation in the official HumanEgo MuJoCo simulator (third_party/HumanEgo/simulation).

The official scene sampler, controller, success test, seeds and statistics (Wilson / McNemar / scene bootstrap) are
used unchanged. We only plug in (a) our checkpoints, (b) a phase source, (c) the report's perception noise
(per-episode object pose offset 1 cm / 5 deg), (d) stage-wise logging. Image-free policies skip rendering the policy image.

    python -m pact.sim_eval --jobs jobs.json --workers 96
job: {"name","ckpt" ("released" or path),"phase": rule|oracle|learned|rule_flip30,"noise":0/1,"profile","seed","n"}
"""
import argparse, json, os, sys, time, traceback
import multiprocessing as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # g47_nuni/
HE = os.environ.get("HUMANEGO", f"{ROOT}/third_party/HumanEgo")             # clone of github.com/TX-Leo/HumanEgo
W = {}


def _setup(gpu_q):
    gid = gpu_q.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gid)
    os.environ.setdefault("MUJOCO_GL", "egl")
    for p in (HE, f"{HE}/simulation", f"{HE}/inference", ROOT):
        if p not in sys.path: sys.path.insert(0, p)
    import cv2, torch, warnings
    warnings.filterwarnings("ignore")
    cv2.setNumThreads(1); torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass
    _define()


def _define():
    import torch
    from humanego_sim import runner as R, robustness as rb
    from humanego_sim.perception import SimPerception
    from policy import ICTPolicy
    from pact import phases as P
    from pact.model import Policy
    from pact.data import build_tokens

    def rand_rot(rng, deg):
        a = rng.normal(size=3); a /= np.linalg.norm(a); th = np.radians(deg)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

    class Perc(SimPerception):
        def __init__(self, env, **kw):
            super().__init__(env, **kw)
            self._n = None
            if W["noise"]:
                rng = np.random.default_rng([int(W["ep_seed"]), 4242]); self._n = {}
                for s in ("left", "right"):
                    for k in self.obj_keys:
                        d = rng.normal(size=3); d /= np.linalg.norm(d)
                        self._n[s, k] = (d * 0.01, rand_rot(rng, 5.0))

        def estimate_objects(self, sides, shared_context=True):
            out = super().estimate_objects(sides, shared_context)
            if self._n:
                for s, so in out.items():
                    for k, m in so.objs_meta.items():
                        d, Rn = self._n[s, k]
                        T = np.array(m["T_obj_in_cam_static"], float)
                        T[:3, :3] = Rn @ T[:3, :3]; T[:3, 3] = T[:3, 3] + d
                        m["T_obj_in_cam_static"] = T
                        kl = np.asarray(m["kpts_local"]).reshape(-1, 3)
                        m["kpts_3d"] = (T[:3, :3] @ kl.T).T + T[:3, 3]
                        so.dynamic_obj_poses[k] = T.copy()
                    so.T_anchor_in_cam_static = so.objs_meta[self.anchor_key]["T_obj_in_cam_static"].copy()
            return out

        def clean_background(self):
            return np.zeros((self.env.H, self.env.W, 3), np.uint8) if W["blind"] else super().clean_background()

        def make_side_image(self, side, so, clean_bg, arm, is_grasp, **kw):
            return clean_bg if W["blind"] else super().make_side_image(side, so, clean_bg, arm, is_grasp, **kw)

    R.SimPerception = Perc

    class PactPolicy(ICTPolicy):
        def __init__(self, ckpt, device="cuda"):
            z = torch.load(ckpt, map_location=device, weights_only=False)
            self.device, self.z = device, z
            st = z["stats"]["serve_bread"]["pos"]
            self.pos_mean, self.pos_std = (np.array(st[k], np.float32) for k in ("mean", "std"))
            self.single_hand, self.single_hand_side, self.frame_mode, self.action_mode = True, "right", "camera_frame", "absolute"
            self.pred_horizon, self.img_size, self.use_region_attn, self.num_inference_steps = 50, (240, 320), False, 20
            self.model = Policy(z["variant"], multi_task=z["multi_task"], phase_head=z["phase_head"]).to(device)
            self.model.load_state_dict(z["model"]); self.model.eval()
            self.noise = torch.randn(1, 50, 20, device=device)
            self.mean, self.std = torch.tensor(self.pos_mean, device=device), torch.tensor(self.pos_std, device=device)
            self.phase_now, self.phase_src, self.learned = 0, "rule", -1

        def prepare_image(self, rgb): return None
        def compute_anchor_uv(self, *a): return None

        def build_ict(self, ee, grip, objs, anchor_key="obj1"):
            dev = self.device
            f = lambda T: torch.as_tensor(np.asarray(T), dtype=torch.float32, device=dev)
            hT = torch.eye(4, device=dev).repeat(1, 2, 1, 1); hT[0, 1] = f(ee["right"])
            oT = torch.eye(4, device=dev).repeat(1, 2, 1, 1); ook = torch.zeros(1, 2, dtype=torch.bool, device=dev)
            for j, k in enumerate(("obj1", "obj2")):
                if k in objs: oT[0, j] = f(objs[k].T_in_cam); ook[0, j] = True
            enc = lambda T: torch.cat([(T[..., :3, 3] - self.mean) / self.std, T[..., :3, :2].flatten(-2)], -1)
            g = torch.tensor([[0.0, 1.0 if grip["right"] > 0.5 else 0.0]], device=dev)
            return build_tokens(enc, hT, torch.tensor([[False, True]], device=dev), g, oT, ook)

        @torch.no_grad()
        def infer(self, x_rgb, x_ict, mask, anchor_uv=None):
            dev = self.device
            am = torch.zeros(1, 20, device=dev); am[:, 3:6] = am[:, 12:18] = 1; am[:, 19] = 1
            ph = torch.tensor([[P.APPROACH, self.phase_now]], device=dev)
            b = dict(x_ict=x_ict, ict_mask=mask, y=self.noise, act_mask=am, phase=ph, task=torch.zeros(1, dtype=torch.long, device=dev),
                     mean=self.mean[None], std=self.std[None])
            if self.model.phase_head_on:
                lg = self.model.phase_logits(b)
                self.learned = int(lg[0, 1].argmax())
                if self.phase_src != "learned":
                    b["force_phase"] = torch.nn.functional.one_hot(ph, P.N_PHASE).float()
            x, c = self.model.sample(b, 20, noise=self.noise)
            a = x[0].float().cpu().numpy()
            done = float(torch.sigmoid(self.model.done_logit(c).float())[0, 0])
            return {"right": (a[:, 3:6], a[:, 12:18], 1 / (1 + np.exp(-a[:, 19:20])))}, done

    class Runner(R.EpisodeRunner):
        def _run_side(self, ctx, clean, t):
            env, arm, s = self.env, self.env.arms[ctx.side], ctx.side
            if not hasattr(ctx, "tr"):
                ctx.tr = {k: P.PhaseTracker(True) for k in ("rule", "oracle")}
                ctx.rng = np.random.default_rng([int(W["ep_seed"]), 7 if s == "left" else 8]); ctx.log = []
                ctx.reach = False
                self._ctx_ref[s] = ctx
            Tr = arm.get_T_ee_in_cam() @ self.T_align
            Tv = R.mirror_pose(Tr) if ctx.is_flip else Tr
            gv = self._grasp_val(arm)
            # ORACLE: simulator ground truth (true bread pose; closed on the bread)
            pw = (env.T_cam_in_world @ Tr)[:3, 3]; pb = np.asarray(env.object_pos(f"bread_{s}"))
            orc = ctx.tr["oracle"].update(t, pw, gv, pb, gv > 0.5 and np.linalg.norm(pw - pb) < 0.10)
            # RULE: the latch the runner is about to hold after this observation
            st = ctx.hand; anc = ctx.objs.dynamic_obj_poses.get("obj1")
            latched = bool(st["latched_obj"]) if st["is_grasping"] else False
            if gv > 0.5 and not st["is_grasping"]:
                latched = any(np.linalg.norm(Tv[:3, 3] - T[:3, 3]) < self.latch_dist for T in ctx.objs.dynamic_obj_poses.values())
            rul = ctx.tr["rule"].update(t, Tv[:3, 3], gv, None if anc is None else anc[:3, 3], gv > 0.5 and latched)
            pol = self.policy
            src = W["phase"]
            ph = orc if src == "oracle" else rul
            if src.startswith("rule_flip") and ctx.rng.random() < int(src[9:]) / 100:
                ph = int(ctx.rng.integers(P.N_PHASE))
            if isinstance(pol, PactPolicy):
                pol.phase_now, pol.phase_src = ph, src
            out = super()._run_side(ctx, clean, t)
            ctx.log.append((rul, orc, getattr(pol, "learned", -1)))
            pl = env.body_T_world("plate")[:2, 3]
            if pb[2] > 0.05 and np.linalg.norm(pb[:2] - pl) < env.meta["objects"]["plate"]["R"] + 0.03:
                ctx.reach = True
            return out

        def run(self, **kw):
            self._ctx_ref = {}
            res = super().run(**kw)
            for s, c in self._ctx_ref.items():
                L = np.array(c.log)
                v = res.per_side[s]
                lift = v["bread_max_z"] > 0.07
                v["stage"] = dict(lift=bool(lift), transport=bool(lift and (c.reach or v["success"])), place=bool(v["success"]))
                v["phase_log"] = [int(x) for x in L[:, 0]]
                v["rule_vs_oracle"] = float((L[:, 0] == L[:, 1]).mean())
                v["learned_vs_oracle"] = float((L[:, 2] == L[:, 1]).mean()) if (L[:, 2] >= 0).any() else None
            return res

    W["PactPolicy"], W["Runner"] = PactPolicy, Runner
    W["pol"], W["env"] = {}, {}


def _run(job):
    import torch
    from humanego_sim.env import load_config, ServeBreadSim
    j, i, scene, seed = job
    try:
        W.update(noise=j["noise"], phase=j["phase"], ep_seed=seed, blind=j["ckpt"] != "released")
        ov = {"profile": j["profile"]}
        if j["ckpt"] == "released":
            ov["policy"] = {"ckpt": f"{HE}/checkpoints/serve_bread/latest.pt"}
        cfg = load_config(None, ov)
        if W["env"].get("k") != j["profile"]:
            W["env"] = {"k": j["profile"], "e": ServeBreadSim(cfg)}
        if j["ckpt"] not in W["pol"]:
            if len(W["pol"]) > 3: W["pol"].clear()
            if j["ckpt"] == "released":
                from humanego_sim.runner import load_policy
                W["pol"][j["ckpt"]] = load_policy(cfg)
            else:
                W["pol"][j["ckpt"]] = W["PactPolicy"](j["ckpt"])
        r = W["Runner"](cfg, policy=W["pol"][j["ckpt"]], env=W["env"]["e"]).run(scene=scene, seed=seed, verbose=False, intro=False)
        return j["name"], dict(idx=i, seed=seed, success=r.success, per_side=r.per_side, duration=r.duration, wall=r.wall_time)
    except Exception as e:
        return j["name"], dict(idx=i, seed=seed, success=False, error=repr(e), trace=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True); ap.add_argument("--out", default="results/sim")
    ap.add_argument("--workers", type=int, default=96); ap.add_argument("--gpus", type=int, default=4)
    a = ap.parse_args()
    for p in (HE, f"{HE}/simulation", f"{HE}/inference", ROOT): sys.path.insert(0, p)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
    from humanego_sim.sampling import sample_scene
    from humanego_sim.stats import check_seed
    from humanego_sim.evaluate import summarize
    jobs = json.load(open(a.jobs)); os.makedirs(a.out, exist_ok=True)
    todo, need = [], {}
    for j in jobs:
        if os.path.exists(f"{a.out}/{j['name']}.json"): continue
        check_seed([j["seed"]], j.get("final", False))
        rng = np.random.default_rng(j["seed"])
        scs = [sample_scene(rng, "bimanual", 1.0) for _ in range(j["n"])]     # identical to humanego_sim.evaluate
        need[j["name"]] = (j, [])
        todo += [(j, i, sc, j["seed"] * 1000 + i) for i, sc in enumerate(scs)]
    print(len(need), "jobs", len(todo), "episodes", flush=True)
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    for w in range(a.workers): q.put(w % a.gpus)
    t0, nd = time.time(), 0
    with ctx.Pool(a.workers, initializer=_setup, initargs=(q,), maxtasksperchild=None) as pool:
        for name, r in pool.imap_unordered(_run, todo, chunksize=1):
            nd += 1
            j, L = need[name]; L.append(r)
            if nd % 100 == 0: print(f"{nd}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
            if len(L) == j["n"]:
                L.sort(key=lambda x: x["idx"]); s = summarize(L)
                json.dump({"job": j, "stats": s, "results": L}, open(f"{a.out}/{name}.json", "w"))
                print(f"[{name}] per-arm {s['per_side_success_rate']*100:.1f} both {s['success_rate']*100:.1f} {s['side_success']} {s['failure_modes']}", flush=True)
                for r_ in L:
                    if "error" in r_: print("ERR", r_["error"], r_["trace"][-600:], flush=True); break


if __name__ == "__main__":
    main()
