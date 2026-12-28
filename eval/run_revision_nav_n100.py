"""Resumable N=100 Closed-Loop Navigation Suite with 95% Wilson CIs & Fisher's Exact Tests.

Evaluates B0, M2, and M1 across:
  1. Debug Lava Bridge (make_debug_bridge_course)
  2. In-Distribution RL1 (dense + Hybrid Safety Gate tau=0.05)
  3. 4 Zero-Shot Unseen Biomes (OtherWorlds/*) for B0, M2, M1
  4. Hard Occlusion & Multi-Target Tasks (RL2, RL3-Beacon, RL3-Flash, RL4-Beacon, RL4-Flash)

Saves each completed cell immediately to results/n100/<cell_name>.json and skips
already-completed cells on restart. Compiles merged summary with 95% Wilson CIs
and two-sided Fisher's exact test p-values to results/revision_nav_n100_summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import fisher_exact

from data.schema import MAX_POOL_CHANNELS
from env.minecraft_env import MinecraftNavEnv
from eval.eval_gating_pareto import (
    XLA_MFLOPS_DUAL_LSTM,
    XLA_MFLOPS_PER_SHELL,
    XLA_MFLOPS_TRANSFORMER,
)
from eval.eval_navigation import DENSE_MFLOPS_BY_MODEL
from eval.sim_env import VoxelNavEnv, make_debug_bridge_course
from eval.train_ppo_nav import (
    ActorCriticHead,
    _forward_encoder_tokens,
    _forward_temporal_step,
    extract_step_feature,
)
from models.gating import _encode_shell, _encode_transformer
from models.temporal_lstm import DualLSTMTemporalIntegrator
from models.transformer import SpatialJEPA
from train.checkpoint import load_checkpoint


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def wilson_ci_95(successes: int, n: int) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval (percentages in [0, 100])."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _fisher_p(s1: int, n1: int, s2: int, n2: int) -> float:
    table = [[s1, n1 - s1], [s2, n2 - s2]]
    _, pval = fisher_exact(table, alternative="two-sided")
    return float(pval)


# ---------------------------------------------------------------------------
# Hybrid Safety Gate (same logic as eval/run_revision_diagnostics.py)
# ---------------------------------------------------------------------------

class HybridSafetyGate:
    """Zero-parameter cache triggering on mean L1 > tau OR max |delta safety_ch| >= 0.5."""

    def __init__(self, encoder: Any, tau_gate: float = 0.05) -> None:
        self.encoder = encoder
        self.tau_gate = float(tau_gate)
        self.safety_idx = list(MAX_POOL_CHANNELS)
        self.prev_shells: Optional[np.ndarray] = None
        self.prev_cnn_tokens: Optional[np.ndarray] = None
        self.prev_z_tokens: Optional[jax.Array] = None
        self.total_steps = 0
        self.shell_evals = [0, 0, 0]
        self.transformer_evals = 0

    def reset_cache(self) -> None:
        self.prev_shells = None
        self.prev_cnn_tokens = None
        self.prev_z_tokens = None

    def reset(self) -> None:
        self.reset_cache()
        self.total_steps = 0
        self.shell_evals = [0, 0, 0]
        self.transformer_evals = 0

    def step(self, shells: np.ndarray) -> jax.Array:
        sh_np = np.asarray(shells, dtype=np.float32)
        if sh_np.ndim == 6:
            sh_np = sh_np[0]
        self.total_steps += 1

        if self.prev_shells is None or self.prev_cnn_tokens is None or self.prev_z_tokens is None:
            tok_list = []
            for l in range(3):
                t_l = _encode_shell(self.encoder, jnp.asarray(sh_np[l : l + 1]))
                self.shell_evals[l] += 1
                tok_list.append(np.asarray(t_l[0], dtype=np.float32))
            self.prev_shells = np.array(sh_np, copy=True)
            self.prev_cnn_tokens = np.stack(tok_list, axis=0)  # (3, 64, 256)
            flat = jnp.asarray(self.prev_cnn_tokens.reshape((1, 192, 256)))
            self.prev_z_tokens = _encode_transformer(self.encoder, flat)
            self.transformer_evals += 1
            return self.prev_z_tokens

        any_changed = False
        for l in range(3):
            diff = np.abs(sh_np[l] - self.prev_shells[l])
            mean_l1 = float(np.mean(diff))
            max_safe = float(np.max(diff[..., self.safety_idx]))
            if mean_l1 > self.tau_gate or max_safe >= 0.5:
                any_changed = True
                t_l = _encode_shell(self.encoder, jnp.asarray(sh_np[l : l + 1]))
                self.shell_evals[l] += 1
                self.prev_shells[l] = sh_np[l]
                self.prev_cnn_tokens[l] = np.asarray(t_l[0], dtype=np.float32)

        if any_changed:
            flat = jnp.asarray(self.prev_cnn_tokens.reshape((1, 192, 256)))
            self.prev_z_tokens = _encode_transformer(self.encoder, flat)
            self.transformer_evals += 1

        return self.prev_z_tokens

    def stats(self, is_m1: bool) -> Dict[str, float]:
        denom = max(1, self.total_steps)
        mflops = (
            sum(self.shell_evals) * XLA_MFLOPS_PER_SHELL
            + self.transformer_evals * XLA_MFLOPS_TRANSFORMER
            + (denom * XLA_MFLOPS_DUAL_LSTM if is_m1 else 0.0)
        ) / denom
        return {
            "transformer_skip_pct": float((1.0 - self.transformer_evals / denom) * 100.0),
            "mean_eff_mflops": float(mflops),
        }


# ---------------------------------------------------------------------------
# Cell Definition Registry
# ---------------------------------------------------------------------------

def build_cell_specs() -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []

    # 1. Debug Lava Bridge
    cells.append({"name": "bridge_b0", "task_group": "bridge", "env": "bridge", "task": "rl1", "model": "b0_blind", "policy": "checkpoints/ppo_nav_b0_rl1/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "bridge_m2", "task_group": "bridge", "env": "bridge", "task": "rl1", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_overnight/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "bridge_m1", "task_group": "bridge", "env": "bridge", "task": "rl1", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_overnight/best_ppo.pkl", "hybrid_tau": None})

    # 2. In-Distribution RL1
    cells.append({"name": "rl1_b0", "task_group": "rl1", "env": "data/baked_regions", "task": "rl1", "model": "b0_blind", "policy": "checkpoints/ppo_nav_b0_rl1/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl1_m2_dense", "task_group": "rl1", "env": "data/baked_regions", "task": "rl1", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_overnight/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl1_m1_dense", "task_group": "rl1", "env": "data/baked_regions", "task": "rl1", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_overnight/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl1_m2_hybrid005", "task_group": "rl1_hybrid", "env": "data/baked_regions", "task": "rl1", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_overnight/best_ppo.pkl", "hybrid_tau": 0.05})
    cells.append({"name": "rl1_m1_hybrid005", "task_group": "rl1_hybrid", "env": "data/baked_regions", "task": "rl1", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_overnight/best_ppo.pkl", "hybrid_tau": 0.05})

    # 3. 4 Zero-Shot Unseen Biomes
    for biome in ("dripstone_caves", "forest_biome", "lush_caves", "stony_peaks"):
        rdir = f"OtherWorlds/{biome}/baked_regions"
        cells.append({"name": f"{biome}_b0", "task_group": biome, "env": rdir, "task": "rl1", "model": "b0_blind", "policy": "checkpoints/ppo_nav_b0_rl1/best_ppo.pkl", "hybrid_tau": None})
        cells.append({"name": f"{biome}_m2", "task_group": biome, "env": rdir, "task": "rl1", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_overnight/best_ppo.pkl", "hybrid_tau": None})
        cells.append({"name": f"{biome}_m1", "task_group": biome, "env": rdir, "task": "rl1", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_overnight/best_ppo.pkl", "hybrid_tau": None})

    # 4. Hard Occlusion & Multi-Target Tasks
    cells.append({"name": "rl2_m2", "task_group": "rl2", "env": "data/baked_regions", "task": "rl2", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_rl2/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl2_m1", "task_group": "rl2", "env": "data/baked_regions", "task": "rl2", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_rl2_195/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl3_beacon_m2", "task_group": "rl3_beacon", "env": "data/baked_regions", "task": "rl3_beacon", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_rl3_beacon/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl3_beacon_m1", "task_group": "rl3_beacon", "env": "data/baked_regions", "task": "rl3_beacon", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_rl3_beacon/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl3_flash_m2", "task_group": "rl3_flash", "env": "data/baked_regions", "task": "rl3_flash", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_rl3_flash_195/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl3_flash_m1", "task_group": "rl3_flash", "env": "data/baked_regions", "task": "rl3_flash", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_rl3_flash/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl4_beacon_m1", "task_group": "rl4_beacon", "env": "data/baked_regions", "task": "rl4_beacon", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_rl4_beacon/best_ppo.pkl", "hybrid_tau": None})
    cells.append({"name": "rl4_flash_m1", "task_group": "rl4_flash", "env": "data/baked_regions", "task": "rl4_flash", "model": "m1_full", "policy": "checkpoints/ppo_nav_m1_rl4_flash/best_ppo.pkl", "hybrid_tau": None})

    # 5. Matched 390-update M2 RL1 checkpoint (latest_ppo.pkl)
    cells.append({"name": "rl1_m2_latest", "task_group": "rl1_m2_latest", "env": "data/baked_regions", "task": "rl1", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_overnight/latest_ppo.pkl", "hybrid_tau": None})
    for biome in ("dripstone_caves", "forest_biome", "lush_caves", "stony_peaks"):
        rdir = f"OtherWorlds/{biome}/baked_regions"
        cells.append({"name": f"{biome}_m2_latest", "task_group": f"{biome}_m2_latest", "env": rdir, "task": "rl1", "model": "m2_static", "policy": "checkpoints/ppo_nav_m2_overnight/latest_ppo.pkl", "hybrid_tau": None})
    return cells


TASK_DEFAULTS = {
    "rl1": (1, 0.0, 0, 250),
    "rl2": (5, 0.5, 0, 600),
    "rl3_beacon": (1, 1.0, 0, 250),
    "rl3_flash": (1, 0.0, 3, 250),
    "rl4_beacon": (5, 1.0, 0, 600),
    "rl4_flash": (5, 0.0, 3, 600),
}


def eval_single_cell(
    spec: Dict[str, Any],
    backbone: SpatialJEPA,
    temporal_model: DualLSTMTemporalIntegrator,
    num_episodes: int,
    seed: int,
    smoke_test: bool,
    env_cache: Dict[str, MinecraftNavEnv],
) -> Dict[str, Any]:
    model_type = spec["model"]
    task = spec["task"]
    hybrid_tau = spec["hybrid_tau"]
    policy_path = spec["policy"]
    if not os.path.isfile(policy_path):
        raise FileNotFoundError(f"Policy checkpoint missing for cell {spec['name']}: {policy_path}")

    feat_dim = 0 if model_type == "b0_blind" else (256 if model_type == "m2_static" else 448)
    policy = ActorCriticHead(feat_dim=feat_dim, num_actions=12, rngs=nnx.Rngs(seed))
    load_checkpoint(policy_path, policy)

    num_targets, occ_prob, flash_ticks, default_max_steps = TASK_DEFAULTS[task]
    max_steps = 25 if smoke_test else default_max_steps

    use_bridge = spec["env"] == "bridge"
    real_env: Optional[MinecraftNavEnv] = None
    if not use_bridge:
        cache_key = f"{spec['env']}|{task}|{max_steps}|{model_type == 'b0_blind'}"
        if cache_key not in env_cache:
            env_cache[cache_key] = MinecraftNavEnv(
                region_dir=spec["env"],
                max_steps=max_steps,
                num_targets=num_targets,
                compass_occlusion_prob=occ_prob,
                occlusion_burst_len=6,
                flash_compass_ticks=flash_ticks,
                skip_shells=(model_type == "b0_blind"),
            )
        real_env = env_cache[cache_key]

    gate = HybridSafetyGate(backbone.context_encoder, tau_gate=hybrid_tau) if hybrid_tau is not None else None

    success_list: List[int] = []
    spl_list: List[float] = []
    chns_list: List[float] = []
    steps_list: List[int] = []
    targets_list: List[int] = []
    e2e_times_ms: List[float] = []

    for ep_idx in range(num_episodes):
        if use_bridge:
            vol, start, wps = make_debug_bridge_course(seed=seed + ep_idx)
            l_ref = max(1.0, float(np.linalg.norm(np.array(wps[-1], dtype=float) - np.array(start, dtype=float))))
            env: Any = VoxelNavEnv(volume=vol, start=start, waypoints=wps, max_steps=max_steps)
            obs = env.reset()
            leg_refs = [l_ref]
        else:
            assert real_env is not None
            env = real_env
            obs = env.reset(seed=seed + ep_idx)
            l_ref = max(1.0, float(getattr(env, "shortest_path_len", 10.0)))
            wps = [tuple(t) for t in getattr(env, "targets", [getattr(env, "target_pos", (0, 0, 0))])]
            if len(wps) <= 1:
                leg_refs = [l_ref]
            elif hasattr(env, "target_paths") and len(env.target_paths) == len(wps):
                leg_refs = [max(1.0, float(len(p) - 1)) if p and len(p) > 1 else l_ref / len(wps) for p in env.target_paths]
            else:
                leg_refs = [l_ref / max(1, len(wps))] * len(wps)

        if gate is not None:
            gate.reset_cache()
        hidden = temporal_model.init_hidden(1) if model_type == "m1_full" else None
        done = False
        ep_steps = 0
        prev_plen = 0.0
        prev_wp = 0
        leg_plens: List[float] = []
        last_info: Dict[str, Any] = {}

        while not done and ep_steps < max_steps:
            t0 = time.perf_counter()
            ep_steps += 1
            if gate is not None:
                tokens = gate.step(obs["shells"])
                z = jnp.mean(tokens, axis=1)
                if model_type == "m1_full":
                    c_t, hidden = _forward_temporal_step(
                        temporal_model,
                        tokens,
                        jnp.asarray(obs["state"], dtype=jnp.float32).reshape((1, 12)),
                        jnp.zeros((1,), dtype=jnp.int32),
                        hidden,
                    )
                    feat = jnp.concatenate([z, c_t], axis=-1)
                else:
                    feat = z
            else:
                feat, hidden = extract_step_feature(
                    backbone=None if model_type == "b0_blind" else backbone,
                    model_type=model_type,
                    shells=obs["shells"],
                    state=obs["state"],
                    temporal_model=temporal_model if model_type == "m1_full" else None,
                    temporal_hidden=hidden,
                )
            logits, _ = policy(feat, obs["goal_vec"])
            action = int(jnp.argmax(logits[0]))
            obs, _, done, last_info = env.step(action)
            e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

            curr_plen = float(last_info.get("path_length", 0.0))
            curr_wp = int(last_info.get("waypoints_reached", 0))
            if curr_wp > prev_wp:
                lp = max(0.0, curr_plen - prev_plen)
                for _ in range(prev_wp, curr_wp):
                    leg_plens.append(lp)
                    lp = 0.0
                prev_plen = curr_plen
                prev_wp = curr_wp

        succ = bool(last_info.get("success", False))
        plen = float(last_info.get("path_length", 0.0))
        spl_i = float(l_ref / max(plen, l_ref)) if succ else 0.0

        k_tot = max(1, len(leg_refs))
        c_num, c_den = 0.0, 0.0
        for idx, lk in enumerate(leg_refs, start=1):
            mk = 1.0 + 0.5 * (idx - 1) / max(k_tot - 1, 1)
            c_den += lk * mk
            if idx <= len(leg_plens):
                c_num += lk * mk * min(1.0, lk / max(leg_plens[idx - 1], lk))
        chns_i = 100.0 * c_num / max(c_den, 1e-8)

        success_list.append(1 if succ else 0)
        spl_list.append(spl_i)
        chns_list.append(chns_i)
        steps_list.append(ep_steps)
        targets_list.append(int(last_info.get("waypoints_reached", 1 if succ else 0)))

    succ_sum = int(sum(success_list))
    ci_lo, ci_hi = wilson_ci_95(succ_sum, num_episodes)
    res: Dict[str, Any] = {
        "name": spec["name"],
        "task_group": spec["task_group"],
        "env": spec["env"],
        "task": task,
        "model": model_type,
        "policy": policy_path,
        "hybrid_tau": hybrid_tau,
        "n_episodes": num_episodes,
        "successes": succ_sum,
        "sr_pct": float(100.0 * succ_sum / max(1, num_episodes)),
        "ci_low_pct": float(ci_lo),
        "ci_high_pct": float(ci_hi),
        "spl_mean": float(np.mean(spl_list)),
        "spl_std": float(np.std(spl_list)),
        "chns_mean": float(np.mean(chns_list)),
        "chns_std": float(np.std(chns_list)),
        "steps_mean": float(np.mean(steps_list)),
        "steps_std": float(np.std(steps_list)),
        "targets_reached_mean": float(np.mean(targets_list)),
        "mean_e2e_latency_ms": float(np.mean(e2e_times_ms)),
    }
    if gate is not None:
        res.update(gate.stats(is_m1=(model_type == "m1_full")))
    else:
        res["transformer_skip_pct"] = 0.0
        res["mean_eff_mflops"] = float(DENSE_MFLOPS_BY_MODEL.get(model_type, 0.0))
    return res


def compile_summary(cell_results: Dict[str, Dict[str, Any]], out_path: str) -> Dict[str, Any]:
    """Compute Fisher's exact tests and write merged summary JSON."""
    fisher_tests: Dict[str, Dict[str, float]] = {}
    groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for c in cell_results.values():
        g = c["task_group"]
        groups.setdefault(g, {})[c["model"]] = c

    for g, by_m in groups.items():
        ft: Dict[str, float] = {}
        if "m1_full" in by_m and "m2_static" in by_m:
            a, b = by_m["m1_full"], by_m["m2_static"]
            ft["m1_vs_m2_p"] = _fisher_p(a["successes"], a["n_episodes"], b["successes"], b["n_episodes"])
        if "m1_full" in by_m and "b0_blind" in by_m:
            a, b = by_m["m1_full"], by_m["b0_blind"]
            ft["m1_vs_b0_p"] = _fisher_p(a["successes"], a["n_episodes"], b["successes"], b["n_episodes"])
        if "m2_static" in by_m and "b0_blind" in by_m:
            a, b = by_m["m2_static"], by_m["b0_blind"]
            ft["m2_vs_b0_p"] = _fisher_p(a["successes"], a["n_episodes"], b["successes"], b["n_episodes"])
        if ft:
            fisher_tests[g] = ft

    summary = {"cells": cell_results, "fisher_exact_tests": fisher_tests}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def print_markdown_table(summary: Dict[str, Any]) -> None:
    print("\n| Cell | N | SR % [95% Wilson CI] | SPL | CHNS | Steps | Skip % | MFLOPs | E2E ms |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for c in summary["cells"].values():
        print(
            f"| `{c['name']}` | {c['n_episodes']} | {c['sr_pct']:.1f}% [{c['ci_low_pct']:.1f}, {c['ci_high_pct']:.1f}] "
            f"| {c['spl_mean']:.3f} | {c['chns_mean']:.1f} | {c['steps_mean']:.1f} "
            f"| {c['transformer_skip_pct']:.1f}% | {c['mean_eff_mflops']:.1f} | {c['mean_e2e_latency_ms']:.1f} |"
        )
    if summary["fisher_exact_tests"]:
        print("\n### Fisher's Exact Tests (two-sided p-values)")
        for g, ft in summary["fisher_exact_tests"].items():
            parts = [f"{k}={v:.4g}" for k, v in ft.items()]
            print(f"- **{g}:** " + ", ".join(parts))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable N=100 Closed-Loop Navigation Suite")
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--summary_json", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cells", type=str, nargs="*", default=None, help="Optional subset of cell names to run.")
    parser.add_argument("--merge_only", action="store_true", help="Only merge existing cell JSONs into summary.")
    args = parser.parse_args(argv)

    n_ep = 2 if args.smoke_test else args.num_episodes
    out_dir = args.out_dir or ("results/n100_smoke" if args.smoke_test else "results/n100")
    summary_path = args.summary_json or (
        "results/revision_nav_n100_smoke_summary.json"
        if args.smoke_test
        else "results/revision_nav_n100_summary.json"
    )
    os.makedirs(out_dir, exist_ok=True)

    specs = build_cell_specs()
    if args.merge_only:
        cell_results: Dict[str, Dict[str, Any]] = {}
        for spec in specs:
            p = os.path.join(out_dir, f"{spec['name']}.json")
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    cell_results[spec["name"]] = json.load(f)
        summary = compile_summary(cell_results, summary_path)
        print_markdown_table(summary)
        print(f"\nMerged {len(cell_results)} cells into {summary_path}", flush=True)
        return 0

    if args.cells:
        wanted = set(args.cells)
        specs = [s for s in specs if s["name"] in wanted]

    rng = nnx.Rngs(args.seed)
    backbone = SpatialJEPA(num_shells=3, rngs=rng)
    temporal_model = DualLSTMTemporalIntegrator(rngs=rng)
    load_checkpoint("checkpoints/spatial_finetuned_best.pkl", backbone)
    load_checkpoint("checkpoints/temporal_best.pkl", temporal_model)

    env_cache: Dict[str, MinecraftNavEnv] = {}
    cell_results = {}

    t_start = time.perf_counter()
    for i, spec in enumerate(specs, start=1):
        cell_path = os.path.join(out_dir, f"{spec['name']}.json")
        if os.path.isfile(cell_path) and not args.force:
            with open(cell_path, "r", encoding="utf-8") as f:
                cell_results[spec["name"]] = json.load(f)
            print(f"[{i}/{len(specs)}] SKIP (exists): {spec['name']}", flush=True)
            continue

        if not os.path.isfile(spec["policy"]):
            print(f"[{i}/{len(specs)}] SKIP (missing policy): {spec['name']} ({spec['policy']})", flush=True)
            continue

        print(f"[{i}/{len(specs)}] RUN: {spec['name']} (N={n_ep})...", flush=True)
        res = eval_single_cell(
            spec=spec,
            backbone=backbone,
            temporal_model=temporal_model,
            num_episodes=n_ep,
            seed=args.seed,
            smoke_test=args.smoke_test,
            env_cache=env_cache,
        )
        with open(cell_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        cell_results[spec["name"]] = res
        print(
            f"    -> SR={res['sr_pct']:.1f}% [{res['ci_low_pct']:.1f}, {res['ci_high_pct']:.1f}], "
            f"SPL={res['spl_mean']:.3f}, CHNS={res['chns_mean']:.1f}",
            flush=True,
        )

    summary = compile_summary(cell_results, summary_path)
    print_markdown_table(summary)
    print(f"\nSaved summary to {summary_path} (elapsed {time.perf_counter() - t_start:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
