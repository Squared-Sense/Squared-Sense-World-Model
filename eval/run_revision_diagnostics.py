"""Self-contained Revision Diagnostics Script for Squared Sense World Model.

Runs 6 read-only diagnostic blocks on existing frozen checkpoints without
modifying any existing training, model, or eval scripts or overwriting any
checkpoints:
  1. Hardware, Environment & Dataset Audit
  2. Warmup-Corrected CPU Latency & End-to-End Timing
  3. Apples-to-Apples RankMe Audit (Same Validation Batch)
  4. Corrected 100-Episode Probes + Pre- vs. Post-Pooling Beacon Probe
  5. Counterfactual Action Sensitivity Test (Stage 1B World Model Check)
  6. Single-Block Hazard Gating Stress Test (Standard vs. Hybrid Safety Gate)

Saves results to results/revision_diagnostics.json and prints a concise
Markdown summary to stdout.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Prevent loky/joblib multiprocessing fork issues after JAX init
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import psutil
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.dataset import (
    compute_local_hazard_labels,
    extract_temporal_clips,
    load_episode_splits,
)
from data.schema import Channel, MAX_POOL_CHANNELS
from env.minecraft_env import CARDINAL_VECTORS, MinecraftNavEnv
from eval.eval_gating_pareto import (
    XLA_MFLOPS_DUAL_LSTM,
    XLA_MFLOPS_PER_SHELL,
    XLA_MFLOPS_TRANSFORMER,
)
from eval.train_ppo_nav import (
    ActorCriticHead,
    _forward_encoder_tokens,
    _forward_temporal_step,
)
from models.baselines import Uniform32JEPA
from models.gating import EventDrivenShellGate
from models.temporal_lstm import DualLSTMTemporalIntegrator
from models.transformer import SpatialJEPA
from train.checkpoint import load_checkpoint
from train.diagnostics import compute_rankme


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _get_cpu_model_name() -> str:
    """Resolve human-readable CPU model name on Windows/Linux/macOS."""
    if sys.platform == "win32":
        # Try registry first (fast, no PowerShell profile issues)
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if name and str(name).strip():
                return str(name).strip()
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
            if lines:
                return lines[0]
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if "model name" in line.lower():
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    proc = platform.processor()
    return proc.strip() if proc and proc.strip() else "UNKNOWN"


def _stats_ms(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "n": int(arr.size),
    }


def _block_ready(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def _ego_beacon_vec(env: MinecraftNavEnv) -> np.ndarray:
    """Compute true egocentric (dx, dy, dz) to active target regardless of compass occlusion."""
    p = np.asarray(env.player_pos, dtype=np.float32)
    t = np.asarray(env.target_pos, dtype=np.float32)
    world_dx = float(t[0] - p[0])
    world_dy = float(t[1] - p[1])
    world_dz = float(t[2] - p[2])
    fwd = CARDINAL_VECTORS[env.cardinal]["forward"]
    right = CARDINAL_VECTORS[env.cardinal]["right"]
    ego_x = world_dx * right[0] + world_dz * right[1]
    ego_z = world_dx * fwd[0] + world_dz * fwd[1]
    return np.array([ego_x, world_dy, ego_z], dtype=np.float32)


def _audit_episode_dir(ep_dir: str, seed: int = 42) -> Dict[str, Any]:
    """Audit .npz episode files and spatial overlap across 70/15/15 split."""
    if not os.path.isdir(ep_dir):
        return {"exists": False, "path": ep_dir}
    files = sorted(
        [
            os.path.join(ep_dir, f)
            for f in os.listdir(ep_dir)
            if f.endswith(".npz")
            and not f.endswith(".heightmap.npz")
            and not f.endswith(".spawns.npz")
        ]
    )
    if not files:
        return {"exists": True, "path": ep_dir, "num_episodes": 0}

    lengths: List[int] = []
    bboxes: Dict[str, Tuple[float, float, float, float]] = {}
    chunks_by_file: Dict[str, set] = {}
    beacon_active_frames = 0
    total_frames = 0

    for fp in files:
        with np.load(fp) as archive:
            key = "shells" if "shells" in archive else "voxels"
            sh = archive[key]
            T = int(sh.shape[0]) if sh.ndim == 6 else 1
            lengths.append(T)
            total_frames += T

            # Check Channel 8 (WAYPOINT / beacon) activity
            if sh.ndim == 6:
                ch8 = sh[:, :, :, :, :, Channel.WAYPOINT]
            else:
                ch8 = sh[:, :, :, :, Channel.WAYPOINT]
            beacon_active_frames += int(np.sum(np.any(ch8 > 0, axis=tuple(range(1, ch8.ndim)))))

            if "meta" in archive and archive["meta"].shape[0] > 0:
                meta = archive["meta"]
                xs = meta[:, 0].astype(np.float64)
                zs = meta[:, 2].astype(np.float64)
                bboxes[fp] = (float(xs.min()), float(xs.max()), float(zs.min()), float(zs.max()))
                c_set = set(zip((np.floor(xs) // 16).astype(int).tolist(), (np.floor(zs) // 16).astype(int).tolist()))
                chunks_by_file[fp] = c_set

    # Replicate exact 70/15/15 split from data/dataset.py:99-123
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(files))
    n = len(shuffled)
    if n >= 3:
        n_train = max(1, int(round(n * 0.70)))
        n_val = max(1, int(round(n * 0.15)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_files = shuffled[:n_train]
        val_files = shuffled[n_train : n_train + n_val]
        test_files = shuffled[n_train + n_val :]
    else:
        train_files = shuffled
        val_files = shuffled
        test_files = shuffled

    def _bbox_overlaps(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
        return (a[0] <= b[1] and a[1] >= b[0]) and (a[2] <= b[3] and a[3] >= b[2])

    train_chunks = set().union(*(chunks_by_file.get(f, set()) for f in train_files))
    val_chunks = set().union(*(chunks_by_file.get(f, set()) for f in val_files))
    test_chunks = set().union(*(chunks_by_file.get(f, set()) for f in test_files))

    test_vs_train_bbox_hits = sum(
        1
        for tf in test_files
        if tf in bboxes and any(tr in bboxes and _bbox_overlaps(bboxes[tf], bboxes[tr]) for tr in train_files)
    )
    val_vs_train_bbox_hits = sum(
        1
        for vf in val_files
        if vf in bboxes and any(tr in bboxes and _bbox_overlaps(bboxes[vf], bboxes[tr]) for tr in train_files)
    )
    test_vs_train_chunks = test_chunks & train_chunks
    val_vs_train_chunks = val_chunks & train_chunks

    return {
        "exists": True,
        "path": ep_dir,
        "num_episodes": len(files),
        "total_frames": total_frames,
        "beacon_active_frames": beacon_active_frames,
        "ep_len_min": int(np.min(lengths)),
        "ep_len_median": float(np.median(lengths)),
        "ep_len_max": int(np.max(lengths)),
        "split_counts": {
            "train_episodes": len(train_files),
            "val_episodes": len(val_files),
            "test_episodes": len(test_files),
        },
        "spatial_overlap": {
            "test_bbox_overlap_with_train_pct": 100.0 * test_vs_train_bbox_hits / max(1, len(test_files)),
            "val_bbox_overlap_with_train_pct": 100.0 * val_vs_train_bbox_hits / max(1, len(val_files)),
            "train_unique_chunks": len(train_chunks),
            "val_unique_chunks": len(val_chunks),
            "test_unique_chunks": len(test_chunks),
            "test_chunk_overlap_with_train_count": len(test_vs_train_chunks),
            "test_chunk_overlap_with_train_pct": 100.0 * len(test_vs_train_chunks) / max(1, len(test_chunks)),
            "val_chunk_overlap_with_train_count": len(val_vs_train_chunks),
            "val_chunk_overlap_with_train_pct": 100.0 * len(val_vs_train_chunks) / max(1, len(val_chunks)),
        },
    }


def _collect_eval_trajectory(
    env: MinecraftNavEnv,
    policy: ActorCriticHead,
    backbone: SpatialJEPA,
    temporal_model: Optional[DualLSTMTemporalIntegrator],
    num_steps: int,
    seed: int = 1000,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int], List[float]]:
    """Collect a real trajectory for apples-to-apples latency benchmarking."""
    shells_list: List[np.ndarray] = []
    states_list: List[np.ndarray] = []
    goals_list: List[np.ndarray] = []
    actions_list: List[int] = []
    env_step_ms: List[float] = []

    ep_seed = seed
    obs = env.reset(seed=ep_seed)
    hidden = temporal_model.init_hidden(1) if temporal_model is not None else None

    for _ in range(num_steps):
        sh = np.asarray(obs["shells"], dtype=np.float32)
        st = np.asarray(obs["state"], dtype=np.float32)
        gv = np.asarray(obs["goal_vec"], dtype=np.float32)

        tokens = _forward_encoder_tokens(backbone.context_encoder, jnp.asarray(sh)[None, ...])
        z = jnp.mean(tokens, axis=1)
        if temporal_model is not None:
            c_t, hidden = _forward_temporal_step(
                temporal_model,
                tokens,
                jnp.asarray(st)[None, ...],
                jnp.zeros((1,), dtype=jnp.int32),
                hidden,
            )
            feat = jnp.concatenate([z, c_t], axis=-1)
        else:
            feat = z
        logits, _ = policy(feat, jnp.asarray(gv)[None, ...])
        action = int(jnp.argmax(logits[0]))

        shells_list.append(sh)
        states_list.append(st)
        goals_list.append(gv)
        actions_list.append(action)

        t0 = time.perf_counter()
        obs, _, done, _ = env.step(action)
        env_step_ms.append((time.perf_counter() - t0) * 1000.0)

        if done:
            ep_seed += 1
            obs = env.reset(seed=ep_seed)
            hidden = temporal_model.init_hidden(1) if temporal_model is not None else None

    return shells_list, states_list, goals_list, actions_list, env_step_ms


# ---------------------------------------------------------------------------
# Block 1: Hardware, Environment & Dataset Audit
# ---------------------------------------------------------------------------

def run_block1_audit(seed: int = 42) -> Dict[str, Any]:
    print("[Block 1/6] Hardware, Environment & Dataset Audit...", flush=True)
    vm = psutil.virtual_memory()
    thread_vars = {
        k: os.environ.get(k)
        for k in [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT",
            "XLA_FLAGS",
        ]
    }
    return {
        "hardware": {
            "cpu_model": _get_cpu_model_name(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "total_ram_gb": round(vm.total / (1024**3), 2),
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "machine": platform.machine(),
        },
        "software": {
            "python": sys.version.split()[0],
            "jax": _get_pkg_version("jax"),
            "flax": _get_pkg_version("flax"),
            "optax": _get_pkg_version("optax"),
            "numpy": _get_pkg_version("numpy"),
            "scikit_learn": _get_pkg_version("scikit-learn"),
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(d) for d in jax.devices()],
            "thread_env_vars": thread_vars,
        },
        "datasets": {
            "data_episodes": _audit_episode_dir("data/episodes", seed=seed),
            "data_baked_regions_episodes": _audit_episode_dir("data/baked_regions/episodes", seed=seed),
        },
    }


# ---------------------------------------------------------------------------
# Block 2: Warmup-Corrected CPU Latency & End-to-End Timing
# ---------------------------------------------------------------------------

def run_block2_latency(
    backbone: SpatialJEPA,
    temporal_model: DualLSTMTemporalIntegrator,
    policy_m1: ActorCriticHead,
    policy_m2: ActorCriticHead,
    region_dir: str,
    warmup_steps: int = 20,
    timed_steps: int = 200,
    seed: int = 1000,
) -> Dict[str, Any]:
    print(f"[Block 2/6] Warmup-Corrected Latency ({warmup_steps} warmup + {timed_steps} timed steps)...", flush=True)
    total_needed = warmup_steps + timed_steps
    env = MinecraftNavEnv(region_dir=region_dir, max_steps=250, num_targets=1, compass_occlusion_prob=0.0)

    shells_seq, states_seq, goals_seq, _, env_step_ms_all = _collect_eval_trajectory(
        env=env,
        policy=policy_m1,
        backbone=backbone,
        temporal_model=temporal_model,
        num_steps=total_needed,
        seed=seed,
    )
    env_stats = _stats_ms(env_step_ms_all[warmup_steps:])

    @nnx.jit
    def _m2_dense_step(enc, pol, sh, gv):
        tok = enc(sh, visible_idx=None)
        z = jnp.mean(tok, axis=1)
        logits, _ = pol(z, gv)
        return logits

    @nnx.jit
    def _m1_dense_step(enc, tmp, pol, sh, st, gv, hidden):
        tok = enc(sh, visible_idx=None)
        z = jnp.mean(tok, axis=1)
        _, c_t, next_h = tmp.step(tok, st, jnp.zeros((1,), dtype=jnp.int32), hidden)
        feat = jnp.concatenate([z, c_t], axis=-1)
        logits, _ = pol(feat, gv)
        return logits, next_h

    @nnx.jit
    def _b4_forward(enc, x32):
        return enc(x32, visible_idx=None)

    def _bench_m1(tau: float, use_gate: bool) -> Dict[str, Any]:
        gate = EventDrivenShellGate(backbone=backbone.context_encoder, tau_gate=tau) if use_gate else None
        hidden = temporal_model.init_hidden(1)
        times: List[float] = []
        # Warmup
        for i in range(warmup_steps):
            sh = jnp.asarray(shells_seq[i])[None, ...]
            st = jnp.asarray(states_seq[i])[None, ...]
            gv = jnp.asarray(goals_seq[i])[None, ...]
            if gate is not None:
                tok = gate.step(sh)
                z = jnp.mean(tok, axis=1)
                c_t, hidden = _forward_temporal_step(temporal_model, tok, st, jnp.zeros((1,), dtype=jnp.int32), hidden)
                logits, _ = policy_m1(jnp.concatenate([z, c_t], axis=-1), gv)
                _block_ready(logits)
            else:
                logits, hidden = _m1_dense_step(backbone.context_encoder, temporal_model, policy_m1, sh, st, gv, hidden)
                _block_ready((logits, hidden))

        if gate is not None:
            gate.reset()
        # Timed
        for i in range(warmup_steps, total_needed):
            sh = jnp.asarray(shells_seq[i])[None, ...]
            st = jnp.asarray(states_seq[i])[None, ...]
            gv = jnp.asarray(goals_seq[i])[None, ...]
            t0 = time.perf_counter()
            if gate is not None:
                tok = gate.step(sh)
                z = jnp.mean(tok, axis=1)
                c_t, hidden = _forward_temporal_step(temporal_model, tok, st, jnp.zeros((1,), dtype=jnp.int32), hidden)
                logits, _ = policy_m1(jnp.concatenate([z, c_t], axis=-1), gv)
                _block_ready(logits)
            else:
                logits, hidden = _m1_dense_step(backbone.context_encoder, temporal_model, policy_m1, sh, st, gv, hidden)
                _block_ready((logits, hidden))
            times.append((time.perf_counter() - t0) * 1000.0)

        out = _stats_ms(times)
        if gate is not None:
            st_g = gate.get_stats()
            tot = max(1, st_g["total_steps"])
            mflops = (
                sum(st_g["shell_eval_counts"]) * XLA_MFLOPS_PER_SHELL
                + st_g["transformer_eval_count"] * XLA_MFLOPS_TRANSFORMER
                + tot * XLA_MFLOPS_DUAL_LSTM
            ) / tot
            out.update({
                "tau_gate": float(tau),
                "shell_skip_pct": [round(r * 100.0, 2) for r in st_g["shell_skip_rates"]],
                "transformer_skip_pct": round(st_g["transformer_skip_rate"] * 100.0, 2),
                "effective_mflops": round(mflops, 2),
            })
        else:
            out.update({
                "tau_gate": 0.0,
                "shell_skip_pct": [0.0, 0.0, 0.0],
                "transformer_skip_pct": 0.0,
                "effective_mflops": round(3 * XLA_MFLOPS_PER_SHELL + XLA_MFLOPS_TRANSFORMER + XLA_MFLOPS_DUAL_LSTM, 2),
            })
        out["end_to_end_mean_ms"] = round(out["mean"] + env_stats["mean"], 2)
        out["meets_200ms_e2e"] = bool(out["end_to_end_mean_ms"] <= 200.0)
        return out

    def _bench_m2(tau: float, use_gate: bool) -> Dict[str, Any]:
        gate = EventDrivenShellGate(backbone=backbone.context_encoder, tau_gate=tau) if use_gate else None
        times: List[float] = []
        for i in range(warmup_steps):
            sh = jnp.asarray(shells_seq[i])[None, ...]
            gv = jnp.asarray(goals_seq[i])[None, ...]
            if gate is not None:
                tok = gate.step(sh)
                logits, _ = policy_m2(jnp.mean(tok, axis=1), gv)
                _block_ready(logits)
            else:
                logits = _m2_dense_step(backbone.context_encoder, policy_m2, sh, gv)
                _block_ready(logits)

        if gate is not None:
            gate.reset()
        for i in range(warmup_steps, total_needed):
            sh = jnp.asarray(shells_seq[i])[None, ...]
            gv = jnp.asarray(goals_seq[i])[None, ...]
            t0 = time.perf_counter()
            if gate is not None:
                tok = gate.step(sh)
                logits, _ = policy_m2(jnp.mean(tok, axis=1), gv)
                _block_ready(logits)
            else:
                logits = _m2_dense_step(backbone.context_encoder, policy_m2, sh, gv)
                _block_ready(logits)
            times.append((time.perf_counter() - t0) * 1000.0)

        out = _stats_ms(times)
        if gate is not None:
            st_g = gate.get_stats()
            tot = max(1, st_g["total_steps"])
            mflops = (
                sum(st_g["shell_eval_counts"]) * XLA_MFLOPS_PER_SHELL
                + st_g["transformer_eval_count"] * XLA_MFLOPS_TRANSFORMER
            ) / tot
            out.update({
                "tau_gate": float(tau),
                "shell_skip_pct": [round(r * 100.0, 2) for r in st_g["shell_skip_rates"]],
                "transformer_skip_pct": round(st_g["transformer_skip_rate"] * 100.0, 2),
                "effective_mflops": round(mflops, 2),
            })
        else:
            out.update({
                "tau_gate": 0.0,
                "shell_skip_pct": [0.0, 0.0, 0.0],
                "transformer_skip_pct": 0.0,
                "effective_mflops": round(3 * XLA_MFLOPS_PER_SHELL + XLA_MFLOPS_TRANSFORMER, 2),
            })
        out["end_to_end_mean_ms"] = round(out["mean"] + env_stats["mean"], 2)
        out["meets_200ms_e2e"] = bool(out["end_to_end_mean_ms"] <= 200.0)
        return out

    # B4 Uniform 32^3 random init encoder-only latency
    b4_model = Uniform32JEPA(rngs=nnx.Rngs(0))
    dummy_32 = jnp.zeros((1, 1, 32, 32, 32, 16), dtype=jnp.float32)
    b4_warmup = min(5, warmup_steps)
    b4_timed = min(20, timed_steps)
    for _ in range(b4_warmup):
        _block_ready(_b4_forward(b4_model.context_encoder, dummy_32))
    b4_times: List[float] = []
    for _ in range(b4_timed):
        t0 = time.perf_counter()
        _block_ready(_b4_forward(b4_model.context_encoder, dummy_32))
        b4_times.append((time.perf_counter() - t0) * 1000.0)
    b4_stats = _stats_ms(b4_times)
    b4_stats["note"] = f"random init Uniform32JEPA encoder-only, {b4_warmup} warmup + {b4_timed} timed steps"
    b4_stats["end_to_end_mean_ms"] = round(b4_stats["mean"] + env_stats["mean"], 2)

    m1_res: Dict[str, Any] = {"dense_tau_0.0": _bench_m1(0.0, use_gate=False)}
    m2_res: Dict[str, Any] = {"dense_tau_0.0": _bench_m2(0.0, use_gate=False)}
    for tau in (0.05, 0.10, 0.20):
        m1_res[f"gated_tau_{tau:.2f}"] = _bench_m1(tau, use_gate=True)
        m2_res[f"gated_tau_{tau:.2f}"] = _bench_m2(tau, use_gate=True)

    return {
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "env_step_and_lod_extract_ms": env_stats,
        "m1_full": m1_res,
        "m2_static": m2_res,
        "b4_uniform32": b4_stats,
    }


# ---------------------------------------------------------------------------
# Block 3: Apples-to-Apples RankMe Audit
# ---------------------------------------------------------------------------

def _extract_all_stages(
    backbone: SpatialJEPA,
    temporal_model: DualLSTMTemporalIntegrator,
    episodes: List[Dict[str, np.ndarray]],
    max_frames: int = 400,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Extract representations across all architectural stages on identical frames."""
    cnn_tok_list, tr_tok_list, z_list, c_list = [], [], [], []
    frames_used = 0
    ep_lens_used: List[int] = []

    @nnx.jit
    def _cnn_and_tr(enc, bx):
        cnn_tok = enc.cnn(bx)
        tr_tok = enc.encode_tokens(cnn_tok, visible_idx=None)
        return cnn_tok, tr_tok

    for ep in episodes:
        if frames_used >= max_frames:
            break
        take = min(len(ep["shells"]), max_frames - frames_used)
        sh_ep = np.asarray(ep["shells"][:take], dtype=np.float32)
        st_ep = np.asarray(ep["state"][:take], dtype=np.float32)
        ac_ep = np.asarray(ep["action"][:take], dtype=np.int32)

        ep_tr_toks = []
        for i in range(0, take, batch_size):
            bx = jnp.asarray(sh_ep[i : i + batch_size])
            ct, tt = _cnn_and_tr(backbone.context_encoder, bx)
            cnn_tok_list.append(np.asarray(ct, dtype=np.float32))
            tr_tok_list.append(np.asarray(tt, dtype=np.float32))
            z_list.append(np.asarray(jnp.mean(tt, axis=1), dtype=np.float32))
            ep_tr_toks.append(tt)

        tr_cat = jnp.concatenate(ep_tr_toks, axis=0)
        hidden = temporal_model.init_hidden(1)
        ep_c = []
        for t in range(take):
            c_t, hidden = _forward_temporal_step(
                temporal_model,
                tr_cat[t : t + 1],
                jnp.asarray(st_ep[t : t + 1]),
                jnp.asarray(ac_ep[t : t + 1]),
                hidden,
            )
            ep_c.append(np.asarray(c_t[0], dtype=np.float32))
        c_list.append(np.stack(ep_c, axis=0))
        frames_used += take
        ep_lens_used.append(take)

    return {
        "cnn_tokens": np.concatenate(cnn_tok_list, axis=0),
        "tr_tokens": np.concatenate(tr_tok_list, axis=0),
        "z_mean": np.concatenate(z_list, axis=0),
        "c_ctx": np.concatenate(c_list, axis=0),
        "zc_concat": np.concatenate([np.concatenate(z_list, axis=0), np.concatenate(c_list, axis=0)], axis=-1),
        "frames_used": np.array(frames_used),
        "ep_lens_used": np.array(ep_lens_used),
    }


def run_block3_rankme(
    backbone: SpatialJEPA,
    temporal_model: DualLSTMTemporalIntegrator,
    val_eps: List[Dict[str, np.ndarray]],
    max_frames: int = 300,
) -> Dict[str, Any]:
    print(f"[Block 3/6] Apples-to-Apples RankMe Audit (up to {max_frames} val frames)...", flush=True)
    feats = _extract_all_stages(backbone, temporal_model, val_eps, max_frames=max_frames, batch_size=16)

    # Also compute rollout h=1 and h=4 predictions on validation clips
    clips = extract_temporal_clips(val_eps, clip_len=16, stride=8)
    n_clips = min(len(clips["shells"]), 24 if max_frames >= 200 else 4)
    c_sh = jnp.asarray(clips["shells"][:n_clips], dtype=jnp.float32)
    c_st = jnp.asarray(clips["states"][:n_clips], dtype=jnp.float32)
    c_ac = jnp.asarray(clips["actions"][:n_clips], dtype=jnp.int32)
    b, T = c_sh.shape[:2]
    flat_tok = _forward_encoder_tokens(backbone.context_encoder, c_sh.reshape((b * T, 3, 16, 16, 16, 16)))
    tok_seq = flat_tok.reshape((b, T, 192, 256))
    pred_future, _ = temporal_model.rollout(tok_seq, c_st, c_ac, k_steps=4)
    pred_np = np.asarray(pred_future, dtype=np.float32)
    h1_np = pred_np[:, :, 0, :].reshape(-1, 256)
    h4_np = pred_np[:, :, 3, :].reshape(-1, 256)

    return {
        "frames_used": int(feats["frames_used"]),
        "rollout_clips_used": int(n_clips),
        "rankme": {
            "post_convnext_tokens": {
                "value": round(compute_rankme(feats["cnn_tokens"]), 4),
                "shape": list(feats["cnn_tokens"].reshape(-1, 256).shape),
            },
            "post_transformer_tokens": {
                "value": round(compute_rankme(feats["tr_tokens"]), 4),
                "shape": list(feats["tr_tokens"].reshape(-1, 256).shape),
            },
            "mean_pooled_z": {
                "value": round(compute_rankme(feats["z_mean"]), 4),
                "shape": list(feats["z_mean"].shape),
            },
            "dual_lstm_c": {
                "value": round(compute_rankme(feats["c_ctx"]), 4),
                "shape": list(feats["c_ctx"].shape),
            },
            "m1_concat_zc": {
                "value": round(compute_rankme(feats["zc_concat"]), 4),
                "shape": list(feats["zc_concat"].shape),
            },
            "stage1b_rollout_h1": {
                "value": round(compute_rankme(h1_np), 4),
                "shape": list(h1_np.shape),
            },
            "stage1b_rollout_h4": {
                "value": round(compute_rankme(h4_np), 4),
                "shape": list(h4_np.shape),
            },
        },
    }


# ---------------------------------------------------------------------------
# Block 4: Corrected 100-Episode Probes + Pre- vs Post-Pooling Beacon Probe
# ---------------------------------------------------------------------------

def _eval_regression_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> Dict[str, Any]:
    reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))
    reg.fit(X_tr, y_tr)
    pred = reg.predict(X_te)
    dot = np.sum(pred * y_te, axis=-1)
    cos = dot / (np.linalg.norm(pred, axis=-1) * np.linalg.norm(y_te, axis=-1) + 1e-7)
    return {
        "r2": float(r2_score(y_te, pred)),
        "mae": float(mean_absolute_error(y_te, pred)),
        "rmse": float(root_mean_squared_error(y_te, pred)),
        "mean_cosine_sim": float(np.mean(cos)),
        "best_alpha": float(reg.named_steps["ridgecv"].alpha_),
        "target_train_mean": np.mean(y_tr, axis=0).tolist(),
        "target_train_std": np.std(y_tr, axis=0).tolist(),
        "target_test_mean": np.mean(y_te, axis=0).tolist(),
        "target_test_std": np.std(y_te, axis=0).tolist(),
    }


def _eval_hazard_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> Dict[str, Any]:
    tr_pos, tr_neg = int(np.sum(y_tr == 1)), int(np.sum(y_tr == 0))
    te_pos, te_neg = int(np.sum(y_te == 1)), int(np.sum(y_te == 0))
    out: Dict[str, Any] = {
        "class_balance": {
            "train_pos": tr_pos,
            "train_neg": tr_neg,
            "test_pos": te_pos,
            "test_neg": te_neg,
        },
        "f1": None,
        "balanced_accuracy": None,
        "auroc": None,
    }
    if tr_pos == 0 or tr_neg == 0:
        out["note"] = "Single-class training split; classifier skipped."
        return out
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    out["f1"] = float(f1_score(y_te, pred, zero_division=0.0))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_te, pred))
    if te_pos == 0 or te_neg == 0:
        out["auroc"] = None
        out["note"] = "Single-class test split; AUROC reported as null."
    else:
        prob = clf.predict_proba(X_te)[:, 1]
        out["auroc"] = float(roc_auc_score(y_te, prob))
    return out


def run_block4_probes(
    backbone: SpatialJEPA,
    temporal_model: DualLSTMTemporalIntegrator,
    splits: Dict[str, List[Dict[str, np.ndarray]]],
    region_dir: str,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    print("[Block 4/6] Corrected 100-Episode Probes + Beacon Pooling Bottleneck Probe...", flush=True)
    train_eps = splits["train"]
    test_eps = splits["test"]

    def _collect_meta_targets(ep_list: List[Dict[str, np.ndarray]], max_ep: int) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
        sub = ep_list[:max_ep]
        goals, vels, hazs = [], [], []
        for ep in sub:
            goals.append(np.asarray(ep["meta"][:, 3:6], dtype=np.float32))
            vels.append(np.asarray(ep["state"][:, 0:3], dtype=np.float32))
            hazs.append(compute_local_hazard_labels(ep["shells"]))
        return sub, np.concatenate(goals, axis=0), np.concatenate(vels, axis=0), np.concatenate(hazs, axis=0)

    max_tr_ep = 4 if smoke_test else len(train_eps)
    max_te_ep = 2 if smoke_test else len(test_eps)
    tr_sub, y_goal_tr, y_vel_tr, y_haz_tr = _collect_meta_targets(train_eps, max_tr_ep)
    te_sub, y_goal_te, y_vel_te, y_haz_te = _collect_meta_targets(test_eps, max_te_ep)

    max_tr_frames = 120 if smoke_test else sum(len(e["shells"]) for e in tr_sub)
    max_te_frames = 60 if smoke_test else sum(len(e["shells"]) for e in te_sub)

    tr_feats = _extract_all_stages(backbone, temporal_model, tr_sub, max_frames=max_tr_frames, batch_size=32)
    te_feats = _extract_all_stages(backbone, temporal_model, te_sub, max_frames=max_te_frames, batch_size=32)
    n_tr, n_te = int(tr_feats["frames_used"]), int(te_feats["frames_used"])

    probes_100ep = {
        "n_train_frames": n_tr,
        "n_test_frames": n_te,
        "m2_static": {
            "goal": _eval_regression_probe(tr_feats["z_mean"], y_goal_tr[:n_tr], te_feats["z_mean"], y_goal_te[:n_te]),
            "velocity": _eval_regression_probe(tr_feats["z_mean"], y_vel_tr[:n_tr], te_feats["z_mean"], y_vel_te[:n_te]),
            "hazard": _eval_hazard_probe(tr_feats["z_mean"], y_haz_tr[:n_tr], te_feats["z_mean"], y_haz_te[:n_te]),
        },
        "m1_full": {
            "goal": _eval_regression_probe(tr_feats["zc_concat"], y_goal_tr[:n_tr], te_feats["zc_concat"], y_goal_te[:n_te]),
            "velocity": _eval_regression_probe(tr_feats["zc_concat"], y_vel_tr[:n_tr], te_feats["zc_concat"], y_vel_te[:n_te]),
            "hazard": _eval_hazard_probe(tr_feats["zc_concat"], y_haz_tr[:n_tr], te_feats["zc_concat"], y_haz_te[:n_te]),
        },
    }

    # --- Pre- vs Post-Pooling Beacon Probe ---
    beacon_ep_count = 30 if not smoke_test else 3
    beacon_target_frames = 1500 if not smoke_test else 60
    print(f"  [Beacon Probe] Collecting up to {beacon_target_frames} active-beacon frames across {beacon_ep_count} RL3-Beacon episodes...", flush=True)

    env_b = MinecraftNavEnv(
        region_dir=region_dir,
        max_steps=60 if not smoke_test else 25,
        num_targets=1,
        compass_occlusion_prob=1.0,
    )
    rng_np = np.random.default_rng(123)
    ep_records: List[Dict[str, np.ndarray]] = []
    collected = 0
    for ep_i in range(beacon_ep_count):
        if collected >= beacon_target_frames:
            break
        obs = env_b.reset(seed=5000 + ep_i)
        sh_buf, gv_buf = [], []
        done = False
        while not done and collected < beacon_target_frames:
            sh = np.asarray(obs["shells"], dtype=np.float32)
            # Active beacon check (Channel 8 anywhere in the 3 shells)
            if np.any(sh[:, :, :, :, Channel.WAYPOINT] > 0.0):
                sh_buf.append(sh)
                gv_buf.append(_ego_beacon_vec(env_b))
                collected += 1
            mask = obs.get("action_mask", None)
            if mask is not None and np.any(mask):
                act = int(rng_np.choice(np.where(mask)[0]))
            else:
                act = int(rng_np.integers(0, 12))
            obs, _, done, _ = env_b.step(act)
        if sh_buf:
            ep_records.append({
                "shells": np.stack(sh_buf, axis=0),
                "beacon_vec": np.stack(gv_buf, axis=0),
            })

    n_b_eps = len(ep_records)
    split_idx = max(1, int(round(0.70 * n_b_eps))) if n_b_eps >= 2 else 1
    b_tr_eps = ep_records[:split_idx]
    b_te_eps = ep_records[split_idx:] if n_b_eps >= 2 else ep_records[:1]

    def _extract_poolings(eps: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sh_all = np.concatenate([e["shells"] for e in eps], axis=0)
        gv_all = np.concatenate([e["beacon_vec"] for e in eps], axis=0)
        mean_l, max_l, shell_mm_l = [], [], []
        for i in range(0, len(sh_all), 32):
            bx = jnp.asarray(sh_all[i : i + 32], dtype=jnp.float32)
            tok = np.asarray(_forward_encoder_tokens(backbone.context_encoder, bx), dtype=np.float32)  # (B, 192, 256)
            mean_l.append(np.mean(tok, axis=1))
            max_l.append(np.max(tok, axis=1))
            tok_3 = tok.reshape((len(tok), 3, 64, 256))
            sh_mean = np.mean(tok_3, axis=2).reshape((len(tok), 768))
            sh_max = np.max(tok_3, axis=2).reshape((len(tok), 768))
            shell_mm_l.append(np.concatenate([sh_mean, sh_max], axis=-1))  # (B, 1536)
        return (
            np.concatenate(mean_l, axis=0),
            np.concatenate(max_l, axis=0),
            np.concatenate(shell_mm_l, axis=0),
            gv_all,
        )

    tr_mean, tr_max, tr_smm, tr_bv = _extract_poolings(b_tr_eps)
    te_mean, te_max, te_smm, te_bv = _extract_poolings(b_te_eps)

    beacon_probe = {
        "n_episodes": n_b_eps,
        "n_train_frames": int(len(tr_bv)),
        "n_test_frames": int(len(te_bv)),
        "mean_pooled_z_256d": _eval_regression_probe(tr_mean, tr_bv, te_mean, te_bv),
        "max_pooled_z_256d": _eval_regression_probe(tr_max, tr_bv, te_max, te_bv),
        "per_shell_max_mean_1536d": _eval_regression_probe(tr_smm, tr_bv, te_smm, te_bv),
    }

    return {
        "probes_100ep": probes_100ep,
        "beacon_pooling_probe": beacon_probe,
    }


# ---------------------------------------------------------------------------
# Block 5: Counterfactual Action Sensitivity Test
# ---------------------------------------------------------------------------

def run_block5_counterfactual(
    backbone: SpatialJEPA,
    temporal_model: DualLSTMTemporalIntegrator,
    val_eps: List[Dict[str, np.ndarray]],
    max_clips: int = 100,
) -> Dict[str, Any]:
    print(f"[Block 5/6] Counterfactual Action Sensitivity Test (up to {max_clips} val clips)...", flush=True)
    clips = extract_temporal_clips(val_eps, clip_len=16, stride=4)
    n_clips = min(len(clips["shells"]), max_clips)
    shells = clips["shells"][:n_clips]
    states = clips["states"][:n_clips]
    actions = clips["actions"][:n_clips]
    horizons = (1, 4, 8)
    k_max = max(horizons)

    # Weight norm sanity check on action embedding & predictor MLP
    act_emb_w = np.asarray(temporal_model.action_embed.embedding[...])
    pred_mlp1_w = np.asarray(temporal_model.pred_mlp1.kernel[...])
    act_slice_norm = float(np.linalg.norm(pred_mlp1_w[192:, :]))
    ctx_slice_norm = float(np.linalg.norm(pred_mlp1_w[:192, :]))

    # Encode tokens & EMA targets
    b, T = shells.shape[:2]
    flat_tok = _forward_encoder_tokens(
        backbone.context_encoder, jnp.asarray(shells.reshape((b * T, 3, 16, 16, 16, 16)), dtype=jnp.float32)
    )
    tok_seq = flat_tok.reshape((b, T, 192, 256))

    tgt_tok = _forward_encoder_tokens(
        backbone.target_encoder, jnp.asarray(shells.reshape((b * T, 3, 16, 16, 16, 16)), dtype=jnp.float32)
    )
    mean_p = jnp.mean(tgt_tok, axis=1)
    norm_p = (mean_p - jnp.mean(mean_p, axis=-1, keepdims=True)) / jnp.sqrt(jnp.var(mean_p, axis=-1, keepdims=True) + 1e-6)
    ema_targets = np.asarray(norm_p, dtype=np.float32).reshape((b, T, 256))

    st_j = jnp.asarray(states, dtype=jnp.float32)
    ac_true_j = jnp.asarray(actions, dtype=jnp.int32)
    rng = np.random.default_rng(42)
    ac_shuf = np.array(actions, copy=True)
    for bi in range(b):
        rng.shuffle(ac_shuf[bi])
    ac_shuf_j = jnp.asarray(ac_shuf, dtype=jnp.int32)
    ac_zero_j = jnp.zeros_like(ac_true_j)

    valid_len = T - k_max

    def _rollout_metrics(act_j: jax.Array) -> Dict[str, float]:
        pred_f, _ = temporal_model.rollout(tok_seq, st_j, act_j, k_steps=k_max)
        p_np = np.asarray(pred_f, dtype=np.float32)[:, :valid_len]
        res: Dict[str, float] = {}
        for h in horizons:
            ph = p_np[:, :, h - 1, :]
            th = ema_targets[:, h : h + valid_len, :]
            dot = np.sum(ph * th, axis=-1)
            cos = dot / (np.linalg.norm(ph, axis=-1) * np.linalg.norm(th, axis=-1) + 1e-7)
            res[f"l1_h{h}"] = float(np.mean(np.abs(ph - th)))
            res[f"cosine_h{h}"] = float(np.mean(cos))
        return res

    true_m = _rollout_metrics(ac_true_j)
    shuf_m = _rollout_metrics(ac_shuf_j)
    zero_m = _rollout_metrics(ac_zero_j)

    # All 12 counterfactual constant actions from exact same initial (z_t, h_t) at t=4
    t_start = 4
    hidden = temporal_model.init_hidden(b)
    for t in range(t_start):
        z_t, _, hidden = temporal_model.step(tok_seq[:, t], st_j[:, t], ac_true_j[:, t], hidden)

    cf_preds: Dict[int, np.ndarray] = {h: [] for h in horizons}  # list of (B, 256)
    for a_idx in range(12):
        h_roll = hidden
        act_const = jnp.full((b,), a_idx, dtype=jnp.int32)
        cur_z = tok_seq[:, t_start]
        step_outs: Dict[int, np.ndarray] = {}
        for step_k in range(1, k_max + 1):
            cur_z, _, h_roll = temporal_model.step(cur_z, st_j[:, t_start + step_k - 1], act_const, h_roll)
            if step_k in horizons:
                step_outs[step_k] = np.asarray(cur_z, dtype=np.float32)
        for h in horizons:
            cf_preds[h].append(step_outs[h])

    div_report: Dict[str, Any] = {}
    for h in horizons:
        arr = np.stack(cf_preds[h], axis=0)  # (12, B, 256)
        pw_l1, pw_l2, pw_1mcos = [], [], []
        for i in range(12):
            for j in range(i + 1, 12):
                diff = arr[i] - arr[j]
                pw_l1.append(np.mean(np.abs(diff), axis=-1))
                pw_l2.append(np.linalg.norm(diff, axis=-1))
                dot = np.sum(arr[i] * arr[j], axis=-1)
                cos = dot / (np.linalg.norm(arr[i], axis=-1) * np.linalg.norm(arr[j], axis=-1) + 1e-7)
                pw_1mcos.append(1.0 - cos)
        nat_motion_l2 = float(np.mean(np.linalg.norm(ema_targets[:, t_start + h] - ema_targets[:, t_start], axis=-1)))
        mean_l2 = float(np.mean(pw_l2))
        div_report[f"h{h}"] = {
            "mean_pairwise_l1": float(np.mean(pw_l1)),
            "max_pairwise_l1": float(np.max(pw_l1)),
            "mean_pairwise_l2": mean_l2,
            "max_pairwise_l2": float(np.max(pw_l2)),
            "mean_1_minus_cos": float(np.mean(pw_1mcos)),
            "natural_gt_motion_l2": nat_motion_l2,
            "cf_l2_to_natural_motion_ratio": mean_l2 / max(nat_motion_l2, 1e-7),
        }

    return {
        "n_clips": int(n_clips),
        "weight_norms": {
            "action_embed_fro_norm": float(np.linalg.norm(act_emb_w)),
            "pred_mlp1_ctx_slice_norm": ctx_slice_norm,
            "pred_mlp1_action_slice_norm": act_slice_norm,
        },
        "true_actions": true_m,
        "shuffled_actions": shuf_m,
        "zero_actions": zero_m,
        "counterfactual_12_actions": div_report,
    }


# ---------------------------------------------------------------------------
# Block 6: Single-Block Hazard Gating Stress Test
# ---------------------------------------------------------------------------

def run_block6_hazard_gating(
    backbone: SpatialJEPA,
    policy_m1: ActorCriticHead,
    temporal_model: DualLSTMTemporalIntegrator,
    val_eps: List[Dict[str, np.ndarray]],
    region_dir: str,
    n_samples: int = 200,
    n_rl1_eps: int = 10,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    print("[Block 6/6] Single-Block Hazard Gating Stress Test...", flush=True)
    taus = (0.01, 0.05, 0.10, 0.20)
    safety_idx = list(MAX_POOL_CHANNELS)

    # Gather consecutive real LOD-0 frame pairs (X_{t-1}, X_t)
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for ep in val_eps:
        sh = ep["shells"]
        for t in range(1, len(sh)):
            pairs.append((np.asarray(sh[t - 1, 0], dtype=np.float32), np.asarray(sh[t, 0], dtype=np.float32)))
            if len(pairs) >= n_samples:
                break
        if len(pairs) >= n_samples:
            break

    def _inject(lod0: np.ndarray, kind: str) -> np.ndarray:
        out = np.array(lod0, copy=True)
        # Voxel directly ahead of agent (agent at x=8, y=4, z=4; ahead at x=8, y=4, z=5)
        if kind == "lava":
            out[8, 4, 5, Channel.HAZARD] = 1.0
        elif kind == "lethal_drop":
            out[8, 4, 5, Channel.LETHAL_DROP] = 1.0
        elif kind == "solid_wall":
            out[8, 4, 5, Channel.TERRAIN] = 1.0
            out[8, 4, 5, Channel.COLLISION_HEIGHT] = 1.0
            out[8, 4, 5, Channel.AIR] = 0.0
        return out

    hazard_results: Dict[str, Any] = {}
    for kind in ("lava", "lethal_drop", "solid_wall"):
        deltas_a, max_safe_a = [], []
        deltas_b, max_safe_b = [], []
        for prev_l0, curr_l0 in pairs:
            # Regime A: Stationary (identical except 1 voxel)
            inj_a = _inject(prev_l0, kind)
            diff_a = np.abs(inj_a - prev_l0)
            deltas_a.append(float(np.mean(diff_a)))
            max_safe_a.append(float(np.max(diff_a[..., safety_idx])))
            # Regime B: Moving (real consecutive frame + 1 voxel at t)
            inj_b = _inject(curr_l0, kind)
            diff_b = np.abs(inj_b - prev_l0)
            deltas_b.append(float(np.mean(diff_b)))
            max_safe_b.append(float(np.max(diff_b[..., safety_idx])))

        da, ma = np.asarray(deltas_a), np.asarray(max_safe_a)
        db, mb = np.asarray(deltas_b), np.asarray(max_safe_b)
        by_tau = {}
        for tau in taus:
            by_tau[f"tau_{tau:.2f}"] = {
                "regime_a_stationary_std_detect_pct": float(np.mean(da > tau) * 100.0),
                "regime_a_stationary_hybrid_detect_pct": float(np.mean((da > tau) | (ma >= 0.5)) * 100.0),
                "regime_b_moving_std_detect_pct": float(np.mean(db > tau) * 100.0),
                "regime_b_moving_hybrid_detect_pct": float(np.mean((db > tau) | (mb >= 0.5)) * 100.0),
            }
        hazard_results[kind] = {
            "regime_a_mean_delta0": float(np.mean(da)),
            "regime_b_mean_delta0": float(np.mean(db)),
            "regime_a_mean_max_safety_diff": float(np.mean(ma)),
            "regime_b_mean_max_safety_diff": float(np.mean(mb)),
            "by_tau": by_tau,
        }

    # Skip-rate comparison of Standard vs Hybrid Safety Gate on real RL1 episodes
    env_r = MinecraftNavEnv(region_dir=region_dir, max_steps=120 if not smoke_test else 20, num_targets=1)
    n_ep = n_rl1_eps if not smoke_test else 2
    traj_shells: List[List[np.ndarray]] = []
    for ep_i in range(n_ep):
        obs = env_r.reset(seed=9000 + ep_i)
        hidden = temporal_model.init_hidden(1)
        ep_sh = []
        done = False
        while not done:
            sh = np.asarray(obs["shells"], dtype=np.float32)
            ep_sh.append(sh)
            tok = _forward_encoder_tokens(backbone.context_encoder, jnp.asarray(sh)[None, ...])
            z = jnp.mean(tok, axis=1)
            c_t, hidden = _forward_temporal_step(
                temporal_model, tok, jnp.asarray(obs["state"])[None, ...], jnp.zeros((1,), dtype=jnp.int32), hidden
            )
            logits, _ = policy_m1(jnp.concatenate([z, c_t], axis=-1), jnp.asarray(obs["goal_vec"])[None, ...])
            obs, _, done, _ = env_r.step(int(jnp.argmax(logits[0])))
        traj_shells.append(ep_sh)

    skip_cmp: Dict[str, Any] = {}
    for tau in (0.05, 0.10, 0.20):
        tot_steps = 0
        std_shell_evals = [0, 0, 0]
        std_tr_evals = 0
        hyb_shell_evals = [0, 0, 0]
        hyb_tr_evals = 0
        for ep_sh in traj_shells:
            prev_std = None
            prev_hyb = None
            for sh in ep_sh:
                tot_steps += 1
                if prev_std is None:
                    prev_std = np.array(sh, copy=True)
                    prev_hyb = np.array(sh, copy=True)
                    for l in range(3):
                        std_shell_evals[l] += 1
                        hyb_shell_evals[l] += 1
                    std_tr_evals += 1
                    hyb_tr_evals += 1
                    continue
                any_std = False
                any_hyb = False
                for l in range(3):
                    d_std = float(np.mean(np.abs(sh[l] - prev_std[l])))
                    if d_std > tau:
                        any_std = True
                        std_shell_evals[l] += 1
                        prev_std[l] = sh[l]
                    diff_h = np.abs(sh[l] - prev_hyb[l])
                    d_hyb = float(np.mean(diff_h))
                    ms_hyb = float(np.max(diff_h[..., safety_idx]))
                    if d_hyb > tau or ms_hyb >= 0.5:
                        any_hyb = True
                        hyb_shell_evals[l] += 1
                        prev_hyb[l] = sh[l]
                if any_std:
                    std_tr_evals += 1
                if any_hyb:
                    hyb_tr_evals += 1
        d = max(1, tot_steps)
        skip_cmp[f"tau_{tau:.2f}"] = {
            "total_steps": tot_steps,
            "standard_shell_skip_pct": [round((1.0 - c / d) * 100.0, 2) for c in std_shell_evals],
            "standard_transformer_skip_pct": round((1.0 - std_tr_evals / d) * 100.0, 2),
            "hybrid_shell_skip_pct": [round((1.0 - c / d) * 100.0, 2) for c in hyb_shell_evals],
            "hybrid_transformer_skip_pct": round((1.0 - hyb_tr_evals / d) * 100.0, 2),
        }

    return {
        "n_pairs": len(pairs),
        "safety_channels": safety_idx,
        "hazards": hazard_results,
        "rl1_skip_rate_comparison": skip_cmp,
    }


# ---------------------------------------------------------------------------
# Markdown Summary Printer
# ---------------------------------------------------------------------------

def _print_summary(res: Dict[str, Any]) -> None:
    b1 = res["block1_audit"]
    b2 = res["block2_latency"]
    b3 = res["block3_rankme"]
    b4 = res["block4_probes"]
    b5 = res["block5_counterfactual"]
    b6 = res["block6_hazard_gating"]

    print("\n## Revision Diagnostics Summary")
    print(f"- **CPU:** {b1['hardware']['cpu_model']} ({b1['hardware']['physical_cores']}c/{b1['hardware']['logical_cores']}t, {b1['hardware']['total_ram_gb']} GB RAM)")
    print(f"- **Software:** Python {b1['software']['python']} | JAX {b1['software']['jax']} ({b1['software']['jax_backend']}) | Flax {b1['software']['flax']} | Optax {b1['software']['optax']}")
    de = b1["datasets"]["data_episodes"]
    if de.get("num_episodes", 0) > 0:
        so = de["spatial_overlap"]
        print(f"- **`data/episodes/`:** {de['num_episodes']} eps, {de['total_frames']} frames (len min/med/max={de['ep_len_min']}/{de['ep_len_median']}/{de['ep_len_max']}), test-train chunk overlap: **{so['test_chunk_overlap_with_train_pct']:.1f}%**, bbox overlap: **{so['test_bbox_overlap_with_train_pct']:.1f}%**")

    print("\n### Latency (ms/step, 20 warmup -> 200 timed, batch=1)")
    print(f"- `env.step` + LOD extraction: **{b2['env_step_and_lod_extract_ms']['mean']:.2f} ms** (p95={b2['env_step_and_lod_extract_ms']['p95']:.2f})")
    print(f"- `M1` dense (`tau=0`): **{b2['m1_full']['dense_tau_0.0']['mean']:.2f} ms** (E2E: {b2['m1_full']['dense_tau_0.0']['end_to_end_mean_ms']:.2f} ms)")
    print(f"- `M2` dense (`tau=0`): **{b2['m2_static']['dense_tau_0.0']['mean']:.2f} ms** (E2E: {b2['m2_static']['dense_tau_0.0']['end_to_end_mean_ms']:.2f} ms)")
    print(f"- `B4` (Uniform32 random init): **{b2['b4_uniform32']['mean']:.2f} ms** (E2E: {b2['b4_uniform32']['end_to_end_mean_ms']:.2f} ms)")

    print("\n### Apples-to-Apples RankMe (same val batch)")
    for k, v in b3["rankme"].items():
        print(f"- `{k}` {v['shape']}: **{v['value']:.2f}**")

    print("\n### Beacon Pooling Probe (Channel 8 active)")
    bp = b4["beacon_pooling_probe"]
    print(f"- Frames: {bp['n_train_frames']} train / {bp['n_test_frames']} test")
    for k in ("mean_pooled_z_256d", "max_pooled_z_256d", "per_shell_max_mean_1536d"):
        m = bp[k]
        print(f"- `{k}`: R²={m['r2']:.4f}, cos={m['mean_cosine_sim']:.4f}, MAE={m['mae']:.4f}")

    print("\n### Counterfactual Action Sensitivity (h=1/4/8)")
    for h in ("h1", "h4", "h8"):
        cf = b5["counterfactual_12_actions"][h]
        print(f"- `{h}`: mean_pw_L1={cf['mean_pairwise_l1']:.5f}, mean_pw_L2={cf['mean_pairwise_l2']:.5f}, ratio_to_nat={cf['cf_l2_to_natural_motion_ratio']:.4f}")

    print("\n### Single-Block Lava Gating Stress Test (`tau=0.05`)")
    lv = b6["hazards"]["lava"]["by_tau"]["tau_0.05"]
    print(f"- Stationary detect: std=**{lv['regime_a_stationary_std_detect_pct']:.1f}%**, hybrid=**{lv['regime_a_stationary_hybrid_detect_pct']:.1f}%**")
    print(f"- Moving detect: std=**{lv['regime_b_moving_std_detect_pct']:.1f}%**, hybrid=**{lv['regime_b_moving_hybrid_detect_pct']:.1f}%**")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Self-contained revision diagnostics for Squared Sense")
    parser.add_argument("--region_dir", type=str, default="data/baked_regions")
    parser.add_argument("--episodes_dir", type=str, default="data/episodes")
    parser.add_argument("--spatial_ckpt", type=str, default="checkpoints/spatial_finetuned_best.pkl")
    parser.add_argument("--temporal_ckpt", type=str, default="checkpoints/temporal_best.pkl")
    parser.add_argument("--m1_policy_ckpt", type=str, default="checkpoints/ppo_nav_m1_overnight/best_ppo.pkl")
    parser.add_argument("--m2_policy_ckpt", type=str, default="checkpoints/ppo_nav_m2_overnight/best_ppo.pkl")
    parser.add_argument("--out_json", type=str, default="results/revision_diagnostics.json")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    rng = nnx.Rngs(42)

    # Load frozen checkpoints
    print("Loading frozen checkpoints...", flush=True)
    backbone = SpatialJEPA(num_shells=3, rngs=rng)
    temporal_model = DualLSTMTemporalIntegrator(rngs=rng)
    policy_m1 = ActorCriticHead(feat_dim=448, num_actions=12, rngs=rng)
    policy_m2 = ActorCriticHead(feat_dim=256, num_actions=12, rngs=rng)

    load_checkpoint(args.spatial_ckpt, backbone)
    load_checkpoint(args.temporal_ckpt, temporal_model)
    load_checkpoint(args.m1_policy_ckpt, policy_m1)
    load_checkpoint(args.m2_policy_ckpt, policy_m2)

    # Load 100-episode splits
    splits = load_episode_splits(args.episodes_dir, seed=42, as_uint8=False)

    results: Dict[str, Any] = {
        "smoke_test": bool(args.smoke_test),
        "checkpoints": {
            "spatial_ckpt": args.spatial_ckpt,
            "temporal_ckpt": args.temporal_ckpt,
            "m1_policy_ckpt": args.m1_policy_ckpt,
            "m2_policy_ckpt": args.m2_policy_ckpt,
        },
    }

    results["block1_audit"] = run_block1_audit(seed=42)
    results["block2_latency"] = run_block2_latency(
        backbone=backbone,
        temporal_model=temporal_model,
        policy_m1=policy_m1,
        policy_m2=policy_m2,
        region_dir=args.region_dir,
        warmup_steps=3 if args.smoke_test else 20,
        timed_steps=10 if args.smoke_test else 200,
    )
    results["block3_rankme"] = run_block3_rankme(
        backbone=backbone,
        temporal_model=temporal_model,
        val_eps=splits["val"],
        max_frames=60 if args.smoke_test else 300,
    )
    results["block4_probes"] = run_block4_probes(
        backbone=backbone,
        temporal_model=temporal_model,
        splits=splits,
        region_dir=args.region_dir,
        smoke_test=args.smoke_test,
    )
    results["block5_counterfactual"] = run_block5_counterfactual(
        backbone=backbone,
        temporal_model=temporal_model,
        val_eps=splits["val"],
        max_clips=4 if args.smoke_test else 100,
    )
    results["block6_hazard_gating"] = run_block6_hazard_gating(
        backbone=backbone,
        policy_m1=policy_m1,
        temporal_model=temporal_model,
        val_eps=splits["val"],
        region_dir=args.region_dir,
        n_samples=20 if args.smoke_test else 200,
        n_rl1_eps=2 if args.smoke_test else 10,
        smoke_test=args.smoke_test,
    )
    results["total_runtime_sec"] = round(time.perf_counter() - t_start, 2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _print_summary(results)
    print(f"\nSaved full results to {args.out_json} (elapsed {results['total_runtime_sec']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
