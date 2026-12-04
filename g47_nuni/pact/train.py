"""Train one variant. Everything on GPU, bf16, fused AdamW, EMA, cosine schedule (HumanEgo optimiser settings,
batch size and step count changed: large batch, lr scaled by sqrt(bs/32))."""
import argparse, json, os, time, copy
import numpy as np, torch
from . import data as D
from .model import Policy

VARIANTS = {  # id: (variant, multi_task, phase_head)
    "B0": ("plain", False, False), "B0raw": ("plain", False, False), "B1": ("plain", True, False),
    "B2": ("ptoken", True, False), "S": ("gate_static", True, False), "T": ("gate_task", True, False),
    "P": ("gate_phase", True, False), "PL": ("gate_phase", True, True),
    "N": ("ifpoe", True, False),
    "C": ("plain", True, False), "PC": ("gate_phase", True, False), "NC": ("ifpoe", True, False), "B0C": ("plain", False, False), "Nuni": ("ifpoe_uni", True, False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, choices=list(VARIANTS))
    ap.add_argument("--task", default="serve_bread", help="only for single-task B0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training recordings")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    variant, mt, ph = VARIANTS[a.id]
    tasks = D.TASKS if mt else [a.task]
    name = f"{a.id}" + ("" if mt else f"_{a.task}") + (f"_f{int(a.frac*100)}" if a.frac < 1 else "") + f"_s{a.seed}"
    out = a.out or f"results/ckpt/{name}"
    os.makedirs(out, exist_ok=True)
    t_load = time.time()
    sets, stats = {}, {}
    for t in tasks:
        _, recs = D.load_task(t, do_latch=a.id != "B0raw")
        tr = recs[D.N_TEST:]
        n = max(2, round(len(tr) * a.frac))
        tr = [tr[i] for i in np.random.RandomState(1000 + a.seed).permutation(len(tr))[:n]] if a.frac < 1 else tr
        sets[t] = D.GpuData(t, tr, dev); stats[t] = sets[t].stats
    t_load = time.time() - t_load
    model = Policy(variant, multi_task=mt, phase_head=ph).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    lr = a.lr or 1e-4 * (a.bs / 32) ** 0.5
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    lossf = torch.compile(model.loss) if a.compile else model.loss
    hist, t0 = [], time.time()
    ps, pe = list(model.parameters()), list(ema.parameters())
    for step in range(a.steps):
        k = step / a.steps
        cur = lr * min(1, (step + 1) / 500) * (0.05 + 0.475 * (1 + np.cos(np.pi * k)))
        for g in opt.param_groups: g["lr"] = cur
        bt = []
        for t in tasks:
            s = sets[t]
            idx = s.valid[torch.randint(len(s.valid), (a.bs // len(tasks),), device=dev)]
            bt.append(s.batch(idx, aug=True, cf=a.id in ("C", "PC", "NC", "B0C")))
        b = {k_: torch.cat([x[k_] for x in bt]) for k_ in bt[0] if k_ not in ("T_fut", "g_fut", "idx")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            L = lossf(b)
        opt.zero_grad(set_to_none=True)
        L["total"].backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        dec = min(0.999, (step + 1) / (step + 10))
        with torch.no_grad():
            torch._foreach_lerp_(pe, ps, 1 - dec)
        if step % 250 == 0 or step == a.steps - 1:
            r = {k_: float(v) for k_, v in L.items()}
            r.update(step=step, t=time.time() - t0); hist.append(r)
            if not np.isfinite(r["total"]): raise SystemExit("NaN loss")
            if step % 2500 == 0: print(name, {k_: round(v, 4) for k_, v in r.items()}, flush=True)
        if a.bench and step == a.bench: 
            print("it/s", a.bench / (time.time() - t0)); return
    wall = time.time() - t0
    torch.save({"model": ema.state_dict(), "variant": variant, "multi_task": mt, "phase_head": ph, "id": a.id,
                "tasks": tasks, "stats": stats, "seed": a.seed, "frac": a.frac, "relatch": a.id != "B0raw"}, f"{out}/model.pt")
    json.dump({"hist": hist, "wall_s": wall, "load_s": t_load, "params": nparam, "args": vars(a),
               "samples_per_s": a.steps * a.bs / wall, "n_train_frames": {t: int(len(s.valid)) for t, s in sets.items()},
               "gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9}, open(f"{out}/train.json", "w"))
    print(name, "done", round(wall), "s", flush=True)


if __name__ == "__main__":
    main()
