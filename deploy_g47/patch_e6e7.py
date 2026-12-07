"""IDL G47, review comment 5: two opt-in hooks in simulation/humanego_sim/runner.py (both off by default, so every
existing configuration runs exactly as before).

  control.g47_left_offset_w = [dx, dy, dz]   (E6) constant world-frame shift, in metres, of every target pose of the
                                             LEFT arm's chunk (the arm that runs the mirrored policy); applied after
                                             the residual, before execution.
  control.g47_log_orient = true              (E7) adds the gripper and real bread orientation (world frame, first two
                                             rotation columns) to each G47_DIAG_DIR step record.
Run from the HumanEgo-adaptive root:  python3 patch_e6e7.py   (idempotent; keeps runner.py.bak_e6e7)
"""
import pathlib, shutil

p = pathlib.Path("simulation/humanego_sim/runner.py")
s = p.read_text()
TAG = "# IDL G47 E6/E7"
if TAG in s:
    print("already patched"); raise SystemExit
shutil.copy(p, p.with_name("runner.py.bak_e6e7"))

a = ("        if self._g47_res is not None and len(raw):\n"
     "            grasp = self._g47_apply_residual(ctx, so, arm, t, raw, pT_world, grasp)\n")
assert s.count(a) == 1
s = s.replace(a, a + f"""        off = self.cc.get("g47_left_offset_w")      {TAG}: constant world shift of the left arm's targets (off by default)
        if off and ctx.is_flip and len(raw):
            d_w = np.asarray(off, float)
            d_c = env.T_cam_in_world[:3, :3].T @ d_w
            for k in range(len(raw)):
                raw[k] = np.r_[raw[k][:3] + d_c, raw[k][3:]]
                pT_world[k] = np.asarray(pT_world[k]) + d_w
""")

b = ('                "pred_w": np.round(np.asarray(pT_world), 4)[[0, len(pT_world) // 2, -1]].tolist() if len(pT_world) else None})\n')
assert s.count(b) == 1
s = s.replace(b, b + f"""            if self.cc.get("g47_log_orient"):           {TAG}: orientations for the drop analysis (off by default)
                Re = (Tcw @ np.asarray(arm.get_T_ee_in_cam(), float))[:3, :2]
                Rb = np.asarray(env.body_T_world(f"bread_{{ctx.side}}"), float)[:3, :2]
                self.diag[-1].update({{"ee_R2": np.round(Re, 4).tolist(), "bread_R2": np.round(Rb, 4).tolist()}})
""")
p.write_text(s)
print("patched")
