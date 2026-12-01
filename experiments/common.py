# -*- coding: utf-8 -*-
"""Shared helpers for the phase-adaptive experiments (run folders, model loading, naming)."""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from typing import Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CONDITIONS = ["B0", "B2", "S", "G", "A"]          # mid-term Table 4 (single-task serve_bread subset)
COND_DESC = {
    "REL": "released HumanEgo checkpoint (mid-term baseline)",
    "B0": "original ICT, shared linear projection (retrained)",
    "B2": "B0 + direct phase token, no weighting",
    "S": "static learned component weights (per entity type)",
    "G": "phase-conditioned scalar gating (Eq. 3)",
    "A": "phase-conditioned component attention (Eq. 4)",
}
RUN_RE = re.compile(r"^(?P<cond>[A-Za-z0-9]+)_s(?P<seed>\d+)_f(?P<frac>\d+)(?P<extra>.*)$")


def run_name(cond: str, seed: int, frac: float, extra: str = "") -> str:
    return f"{cond}_s{seed}_f{int(round(100 * frac))}{extra}"


def parse_run_name(name: str) -> Optional[Dict]:
    m = RUN_RE.match(name)
    if not m:
        return None
    return {"cond": m["cond"], "seed": int(m["seed"]), "frac": int(m["frac"]), "extra": m["extra"]}


def load_run(run_dir: str) -> Tuple[dict, dict]:
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(run_dir, "dataset_stats.json")) as f:
        stats = json.load(f)
    return cfg, stats


def build_model(cfg: dict, device: str = "cuda"):
    from training.FlowMatchingModel import FlowMatchingModel
    return FlowMatchingModel(
        single_hand=cfg.get("single_hand", False), pred_horizon=cfg.get("pred_horizon", 50),
        max_ict=cfg.get("max_ict", 8), img_size=tuple(cfg.get("image_size", [240, 320])),
        patch_size=cfg.get("patch_size", 16), vision_embed_dim=cfg.get("vision_embed_dim", 384),
        num_decoder_layers=cfg.get("num_decoder_layers", 6), num_heads=cfg.get("num_heads", 8),
        mlp_ratio=cfg.get("mlp_ratio", 4.0), dropout=cfg.get("dropout", 0.05),
        horizon_weighting=cfg.get("model_horizon_weighting", "uniform"),
        horizon_beta=cfg.get("model_horizon_beta", 0.0),
        use_pcd_features=cfg.get("use_pcd_features", False),
        use_aux_obj_dynamics=cfg.get("use_aux_obj_dynamics", False),
        use_aux_visual_foresight=cfg.get("use_aux_visual_foresight", False),
        use_aux_temporal_contrastive=cfg.get("use_aux_temporal_contrastive", False),
        use_region_attn=cfg.get("use_region_attn", False),
        use_pre_norm=cfg.get("use_pre_norm", True), use_ctx_norm=cfg.get("use_ctx_norm", True),
        use_done_in_flow=cfg.get("use_done_in_flow", False),
        spatial_encoder=cfg.get("spatial_encoder", "linear"), n_tasks=cfg.get("n_tasks", 1),
        cond_on_phase=cfg.get("cond_on_phase", True), cond_on_task=cfg.get("cond_on_task", False),
        cond_dim=cfg.get("cond_dim", 32), gate_hidden=cfg.get("gate_hidden", 128),
    ).to(device)


def load_model(run_dir: str, device: str = "cuda"):
    import torch
    cfg, stats = load_run(run_dir)
    model = build_model(cfg, device)
    ck = torch.load(os.path.join(run_dir, "latest.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model", ck), strict=True)
    model.eval()
    return model, cfg, stats


def find_runs(root: str):
    """{run name: run dir} for every run folder with a checkpoint under root."""
    out = {}
    for ck in sorted(glob.glob(os.path.join(root, "*", "latest.pt"))):
        d = os.path.dirname(ck)
        out[os.path.basename(d)] = d
    return out
