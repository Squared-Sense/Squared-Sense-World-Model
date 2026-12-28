"""Fast CPU camera-ready micro-checks (~2 min total).

Saves verified outputs to results/camera_ready_checks.json:
  1. Matched-sample RankMe (N=300 rows, 5 seeds) vs full [57,600, 256] tokens.
  2. Isolated HybridSafetyGate (tau=0.05) CPU steady-state latency (20 warmup -> 200 timed)
     for both M2 and M1, including true per-step paired E2E percentiles.
  3. Static persistence baseline on the exact same 100 validation clips (h=1, 4, 8).
  4. Exact two-sided Fisher's exact tests & pooled N=400 unseen-biome stats + SPL means.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import fisher_exact

from data.dataset import extract_temporal_clips, load_episode_splits
from env.minecraft_env import MinecraftNavEnv
from eval.run_revision_diagnostics import (
    _block_ready,
    _collect_eval_trajectory,
    _extract_all_stages,
    _stats_ms,
)
from eval.run_revision_nav_n100 import HybridSafetyGate
from eval.train_ppo_nav import ActorCriticHead, _forward_encoder_tokens, _forward_temporal_step
from models.temporal_lstm import DualLSTMTemporalIntegrator
from models.transformer import SpatialJEPA
from train.checkpoint import load_checkpoint
from train.diagnostics import compute_rankme


def _fisher_p(s1: int, n1: int, s2: int, n2: int) -> float:
    _, p = fisher_exact([[s1, n1 - s1], [s2, n2 - s2]], alternative="two-sided")
    return float(p)


def main() -> int:
    t0 = time.perf_counter()
    rng = nnx.Rngs(42)
    backbone = SpatialJEPA(num_shells=3, rngs=rng)
    temporal_model = DualLSTMTemporalIntegrator(rngs=rng)
    policy_m1 = ActorCriticHead(feat_dim=448, num_actions=12, rngs=rng)
    policy_m2 = ActorCriticHead(feat_dim=256, num_actions=12, rngs=rng)

    load_checkpoint("checkpoints/spatial_finetuned_best.pkl", backbone)
    load_checkpoint("checkpoints/temporal_best.pkl", temporal_model)
    load_checkpoint("checkpoints/ppo_nav_m1_overnight/best_ppo.pkl", policy_m1)
    load_checkpoint("checkpoints/ppo_nav_m2_overnight/latest_ppo.pkl", policy_m2)

    splits = load_episode_splits("data/episodes", seed=42, as_uint8=False)
    val_eps = splits["val"]

    # 1. Matched-sample RankMe (N=300 rows, 5 seeds)
    print("[1/4] Matched-sample RankMe (300 rows x 5 seeds)...", flush=True)
    feats = _extract_all_stages(backbone, temporal_model, val_eps, max_frames=300, batch_size=16)
    cnn_flat = feats["cnn_tokens"].reshape(-1, 256)
    tr_flat = feats["tr_tokens"].reshape(-1, 256)
    seeds = [0, 1, 2, 3, 4]
    cnn_sub, tr_sub = [], []
    for sd in seeds:
        rs = np.random.default_rng(sd)
        idx_c = rs.choice(len(cnn_flat), size=300, replace=False)
        idx_t = rs.choice(len(tr_flat), size=300, replace=False)
        cnn_sub.append(float(compute_rankme(cnn_flat[idx_c])))
        tr_sub.append(float(compute_rankme(tr_flat[idx_t])))

    rankme_res: Dict[str, Any] = {
        "frames_used": int(feats["frames_used"]),
        "subsample_rows": 300,
        "seeds": seeds,
        "post_convnext_full": {"value": round(float(compute_rankme(cnn_flat)), 4), "shape": list(cnn_flat.shape)},
        "post_convnext_sub300": {
            "mean": round(float(np.mean(cnn_sub)), 4),
            "std": round(float(np.std(cnn_sub)), 4),
            "per_seed": [round(v, 4) for v in cnn_sub],
        },
        "post_transformer_full": {"value": round(float(compute_rankme(tr_flat)), 4), "shape": list(tr_flat.shape)},
        "post_transformer_sub300": {
            "mean": round(float(np.mean(tr_sub)), 4),
            "std": round(float(np.std(tr_sub)), 4),
            "per_seed": [round(v, 4) for v in tr_sub],
        },
        "mean_pooled_z_300": {"value": round(float(compute_rankme(feats["z_mean"])), 4), "shape": list(feats["z_mean"].shape)},
        "dual_lstm_c_300": {"value": round(float(compute_rankme(feats["c_ctx"])), 4), "shape": list(feats["c_ctx"].shape)},
        "m1_concat_zc_300": {"value": round(float(compute_rankme(feats["zc_concat"])), 4), "shape": list(feats["zc_concat"].shape)},
    }

    # 2. Isolated HybridSafetyGate (tau=0.05) CPU timing
    print("[2/4] Isolated HybridSafetyGate (tau=0.05) CPU latency (20 warmup -> 200 timed)...", flush=True)
    warmup_steps, timed_steps = 20, 200
    total_needed = warmup_steps + timed_steps
    env = MinecraftNavEnv(region_dir="data/baked_regions", max_steps=250, num_targets=1, compass_occlusion_prob=0.0)
    shells_seq, states_seq, goals_seq, _, env_ms_all = _collect_eval_trajectory(
        env=env,
        policy=policy_m1,
        backbone=backbone,
        temporal_model=temporal_model,
        num_steps=total_needed,
        seed=1000,
    )
    env_ms = np.asarray(env_ms_all[warmup_steps:], dtype=np.float64)
    env_stats = _stats_ms(env_ms.tolist())

    def _time_hybrid(is_m1: bool) -> Dict[str, Any]:
        gate = HybridSafetyGate(encoder=backbone.context_encoder, tau_gate=0.05)
        hidden = temporal_model.init_hidden(1) if is_m1 else None
        for i in range(warmup_steps):
            tok = gate.step(shells_seq[i])
            z = jnp.mean(tok, axis=1)
            gv = jnp.asarray(goals_seq[i])[None, ...]
            if is_m1:
                st = jnp.asarray(states_seq[i])[None, ...]
                c_t, hidden = _forward_temporal_step(temporal_model, tok, st, jnp.zeros((1,), dtype=jnp.int32), hidden)
                logits, _ = policy_m1(jnp.concatenate([z, c_t], axis=-1), gv)
            else:
                logits, _ = policy_m2(z, gv)
            _block_ready(logits)

        gate.reset()
        enc_times: List[float] = []
        for i in range(warmup_steps, total_needed):
            t_s = time.perf_counter()
            tok = gate.step(shells_seq[i])
            z = jnp.mean(tok, axis=1)
            gv = jnp.asarray(goals_seq[i])[None, ...]
            if is_m1:
                st = jnp.asarray(states_seq[i])[None, ...]
                c_t, hidden = _forward_temporal_step(temporal_model, tok, st, jnp.zeros((1,), dtype=jnp.int32), hidden)
                logits, _ = policy_m1(jnp.concatenate([z, c_t], axis=-1), gv)
            else:
                logits, _ = policy_m2(z, gv)
            _block_ready(logits)
            enc_times.append((time.perf_counter() - t_s) * 1000.0)

        enc_arr = np.asarray(enc_times, dtype=np.float64)
        e2e_paired = env_ms + enc_arr
        st_g = gate.stats(is_m1=is_m1)
        enc_s = _stats_ms(enc_times)
        e2e_s = _stats_ms(e2e_paired.tolist())
        return {
            "tau_gate": 0.05,
            "enc_mean_ms": round(enc_s["mean"], 2),
            "enc_std_ms": round(enc_s["std"], 2),
            "enc_p50_ms": round(enc_s["p50"], 2),
            "enc_p95_ms": round(enc_s["p95"], 2),
            "skip_pct": round(st_g["transformer_skip_pct"], 2),
            "effective_mflops": round(st_g["mean_eff_mflops"], 2),
            "e2e_env_mean_plus_enc_mean_ms": round(env_stats["mean"] + enc_s["mean"], 2),
            "e2e_env_mean_plus_enc_p50_ms": round(env_stats["mean"] + enc_s["p50"], 2),
            "e2e_env_mean_plus_enc_p95_ms": round(env_stats["mean"] + enc_s["p95"], 2),
            "e2e_paired_mean_ms": round(e2e_s["mean"], 2),
            "e2e_paired_p50_ms": round(e2e_s["p50"], 2),
            "e2e_paired_p95_ms": round(e2e_s["p95"], 2),
        }

    hybrid_lat = {
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "env_step_and_lod_ms": {k: round(v, 2) if isinstance(v, float) else v for k, v in env_stats.items()},
        "m2_hybrid_tau_0.05": _time_hybrid(is_m1=False),
        "m1_hybrid_tau_0.05": _time_hybrid(is_m1=True),
    }

    # 3. Static persistence baseline on the exact same 100 validation clips
    print("[3/4] Static persistence on same 100 val clips...", flush=True)
    clips = extract_temporal_clips(val_eps, clip_len=16, stride=8)
    n_clips = min(100, len(clips["shells"]))
    c_sh = jnp.asarray(clips["shells"][:n_clips], dtype=jnp.float32)
    b, T = c_sh.shape[:2]
    z_list = []
    for i in range(0, b * T, 64):
        tok_b = _forward_encoder_tokens(backbone.context_encoder, c_sh.reshape((b * T, 3, 16, 16, 16, 16))[i : i + 64])
        z_list.append(np.asarray(jnp.mean(tok_b, axis=1), dtype=np.float32))
    z_seq = np.concatenate(z_list, axis=0).reshape((b, T, 256))
    persist: Dict[str, Any] = {"n_clips": n_clips}
    for h in (1, 4, 8):
        z0 = z_seq[:, :-h, :]
        zh = z_seq[:, h:, :]
        l1 = float(np.mean(np.abs(zh - z0)))
        dot = np.sum(zh * z0, axis=-1)
        cos = float(np.mean(dot / (np.linalg.norm(zh, axis=-1) * np.linalg.norm(z0, axis=-1) + 1e-8)))
        persist[f"h{h}"] = {"l1": round(l1, 4), "cosine_sim": round(cos, 4)}

    # 4. Exact Fisher tests, pooled N=400 unseen biomes, SPL means, and hazard key check
    print("[4/4] Exact Fisher tests & pooled N=400 unseen-biome stats...", flush=True)
    n100_dir = os.path.join(ROOT_DIR, "results", "n100")
    data: Dict[str, Dict[str, Any]] = {}
    hazard_keys_found: List[str] = []
    for fn in sorted(os.listdir(n100_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(n100_dir, fn), "r", encoding="utf-8") as f:
                d = json.load(f)
            data[fn[:-5]] = d
            for k in d.keys():
                if any(w in k.lower() for w in ("hazard", "fall", "death", "lava", "term")):
                    hazard_keys_found.append(f"{fn}:{k}")

    biomes = ["dripstone_caves", "forest_biome", "lush_caves", "stony_peaks"]
    pooled = {}
    for label, suffix in [("b0", "b0"), ("m2_early", "m2"), ("m2_390", "m2_latest"), ("m1", "m1")]:
        succ = sum(int(data[f"{bm}_{suffix}"]["successes"]) for bm in biomes)
        n_tot = sum(int(data[f"{bm}_{suffix}"]["n_episodes"]) for bm in biomes)
        spl_m = float(np.mean([data[f"{bm}_{suffix}"]["spl_mean"] for bm in biomes]))
        steps_m = float(np.mean([data[f"{bm}_{suffix}"]["steps_mean"] for bm in biomes]))
        pooled[label] = {
            "successes": succ,
            "n": n_tot,
            "sr_pct": round(succ / n_tot * 100.0, 2),
            "mean_spl": round(spl_m, 4),
            "mean_steps": round(steps_m, 2),
        }

    fisher_res = {
        "rl1_m2_390_vs_b0": round(_fisher_p(data["rl1_m2_latest"]["successes"], 100, data["rl1_b0"]["successes"], 100), 6),
        "rl1_m2_390_vs_m1": round(_fisher_p(data["rl1_m2_latest"]["successes"], 100, data["rl1_m1_dense"]["successes"], 100), 6),
        "rl1_m2_390_vs_m2_early": round(_fisher_p(data["rl1_m2_latest"]["successes"], 100, data["rl1_m2_dense"]["successes"], 100), 6),
        "pooled_unseen_m2_390_vs_b0": round(_fisher_p(pooled["m2_390"]["successes"], 400, pooled["b0"]["successes"], 400), 8),
        "pooled_unseen_m2_390_vs_m1": round(_fisher_p(pooled["m2_390"]["successes"], 400, pooled["m1"]["successes"], 400), 10),
        "pooled_unseen_m2_early_vs_b0": round(_fisher_p(pooled["m2_early"]["successes"], 400, pooled["b0"]["successes"], 400), 8),
        "pooled_unseen_m1_vs_b0": round(_fisher_p(pooled["m1"]["successes"], 400, pooled["b0"]["successes"], 400), 8),
        "per_biome_m2_390_vs_b0": {
            bm: round(_fisher_p(data[f"{bm}_m2_latest"]["successes"], 100, data[f"{bm}_b0"]["successes"], 100), 6)
            for bm in biomes
        },
        "per_biome_m2_390_vs_m1": {
            bm: round(_fisher_p(data[f"{bm}_m2_latest"]["successes"], 100, data[f"{bm}_m1"]["successes"], 100), 6)
            for bm in biomes
        },
    }

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "rankme_matched_300": rankme_res,
        "hybrid_gate_cpu_latency": hybrid_lat,
        "static_persistence_100clips": persist,
        "pooled_unseen_n400": pooled,
        "fisher_exact_p": fisher_res,
        "hazard_keys_in_n100_json": hazard_keys_found,
    }

    out_path = os.path.join(ROOT_DIR, "results", "camera_ready_checks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
