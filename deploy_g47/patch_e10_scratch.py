"""IDL G47 E10 (review comment 6): an opt-in "scratch" grasp policy in simulation/humanego_sim/g47_residual.py and
tests_g47/rl_train.py. Default behaviour (the residual) is unchanged; nothing changes unless cfg "scratch" is true
(runner) or --scratch is passed (trainer).

Scratch = the same window (last 10 cm before the perceived bread, until the first 5 cm lift), the same network size,
PPO recipe and practice budget, but without the human prior inside the window:
  * observation: the human policy's target (3) and grasp command (1) are zeroed;
  * action: an absolute grasp target relative to the perceived bread (long / short axis and height, +-5 cm each) and
    an absolute finger angle to the bread's long axis (+-90 deg); inside the window the gripper is moved there
    (blended in by the same 10 -> 5 cm weight) instead of following the human chunk;
  * gripper: keep open / keep open / close now; once closed it stays closed until the lift;
  * network: default random initialization (no zero-initialized output), and no action cost (--act_cost 0 in E10).
Outside the window the human-video policy still does the approach, transport and placement.
Run from the HumanEgo-adaptive root:  python3 patch_e10_scratch.py   (idempotent; keeps *.bak_e10)
"""
import pathlib, shutil

TAG = "# IDL G47 E10 scratch"

p = pathlib.Path("simulation/humanego_sim/g47_residual.py"); s = p.read_text()
if TAG in s:
    print("g47_residual.py already patched")
else:
    shutil.copy(p, p.with_name("g47_residual.py.bak_e10"))
    rep = [
        ("    def __init__(self, hidden: int = 64):\n        super().__init__()\n",
         f"    def __init__(self, hidden: int = 64, scratch: bool = False):   {TAG}: scratch keeps the default random init\n"
         "        super().__init__()\n"),
        ("        nn.init.zeros_(self.mu.weight); nn.init.zeros_(self.mu.bias)          # starts as the human policy\n"
         "        nn.init.zeros_(self.close.weight)\n"
         "        with torch.no_grad():\n"
         "            self.close.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))              # P(follow) ~ 0.78 at the start\n",
         "        if not scratch:\n"
         "            nn.init.zeros_(self.mu.weight); nn.init.zeros_(self.mu.bias)          # starts as the human policy\n"
         "            nn.init.zeros_(self.close.weight)\n"
         "            with torch.no_grad():\n"
         "                self.close.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))              # P(follow) ~ 0.78 at the start\n"),
        ("        self.path_left = cfg.get(\"path_left\")                 # separate network for the left arm (None = share `path`)\n",
         "        self.path_left = cfg.get(\"path_left\")                 # separate network for the left arm (None = share `path`)\n"
         f"        self.scratch = bool(cfg.get(\"scratch\", False))        {TAG}\n"),
        ("        obs = np.r_[rel, L, W, H, tgt, bc_grasp, np.cos(c2),",
         f"        if self.scratch:                                        {TAG}: no human target / command in the input\n"
         "            tgt, bc_grasp = np.zeros(3), 0.0\n"
         "        obs = np.r_[rel, L, W, H, tgt, bc_grasp, np.cos(c2),"),
        ("        dl, ds, dz, dyaw = a[0] * MAX_D * w, a[1] * MAX_D * w, a[2] * MAX_D * w, a[3] * MAX_YAW * w\n",
         f"        if self.scratch:                                        {TAG}: absolute grasp target, own gripper decision\n"
         "            tw = np.r_[bread_w[:2] + P @ np.array([a[0], a[1]]) * 0.05, bread_w[2] + a[2] * 0.05]\n"
         "            dp = w * (tw - np.asarray(bc_target_w, float))\n"
         "            psi = 0.5 * c2                                          # finger angle to the long axis (axis-symmetric)\n"
         "            err = (a[3] * np.pi / 2 - psi + np.pi / 2) % np.pi - np.pi / 2\n"
         "            if c == 2:\n"
         "                st[\"hold_until\"] = t + 1e9                          # closed until the lift\n"
         "                return dp, float(w * err), 1.0\n"
         "            return dp, float(w * err), 0.0\n"
         "        dl, ds, dz, dyaw = a[0] * MAX_D * w, a[1] * MAX_D * w, a[2] * MAX_D * w, a[3] * MAX_YAW * w\n"),
    ]
    for a_, b_ in rep:
        assert s.count(a_) == 1, a_[:60]
        s = s.replace(a_, b_)
    p.write_text(s); print("g47_residual.py patched")

p = pathlib.Path("tests_g47/rl_train.py"); s = p.read_text()
if TAG in s:
    print("rl_train.py already patched")
else:
    shutil.copy(p, p.with_name("rl_train.py.bak_e10"))
    rep = [
        ('    c["g47_residual"] = {"path": pol_path, "mode": a.mode, "until_lift": bool(a.until_lift), "sides": [a.arm]}\n',
         '    c["g47_residual"] = {"path": pol_path, "mode": a.mode, "until_lift": bool(a.until_lift), "sides": [a.arm]}\n'
         f'    if a.scratch:                                               {TAG}\n'
         '        c["g47_residual"]["scratch"] = True\n'),
        ('    ap.add_argument("--lam", type=float, default=0.95)\n',
         '    ap.add_argument("--lam", type=float, default=0.95)\n'
         f'    ap.add_argument("--scratch", action="store_true")            {TAG}: grasp policy without the human prior\n'),
        ("    net = ResidualNet()\n", f"    net = ResidualNet(scratch=a.scratch)                     {TAG}\n"),
    ]
    for a_, b_ in rep:
        assert s.count(a_) == 1, a_[:60]
        s = s.replace(a_, b_)
    p.write_text(s); print("rl_train.py patched")
