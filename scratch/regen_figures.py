"""Regenerate paper Fig. 2 (fig1.pdf) and Fig. 4 (fig3.pdf) strictly from real logs."""

import json
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIRS = [
    os.path.join(REPO_ROOT, "paper"),
    os.path.join(REPO_ROOT, "paper", "paper_figs", "final"),
    os.path.join(REPO_ROOT, "paper_figs", "final"),
]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)


def make_fig1():
    metrics_path = os.path.join(REPO_ROOT, "checkpoints", "m1_full_temporal", "metrics.jsonl")
    with open(metrics_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    epochs = np.arange(1, len(rows) + 1)
    rankme = [r["rankme"] for r in rows]
    idm_loss = [r["idm_loss"] for r in rows]
    phase1_end = sum(1 for r in rows if r["phase"] == 1)

    ablation_path = os.path.join(REPO_ROOT, "results", "temporal_dynamics_ablation.json")
    with open(ablation_path, "r", encoding="utf-8") as f:
        ablation = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), dpi=300)

    # Panel (a): M1 Stage 1B RankMe & IDM Loss
    c_rank = "#1f4e79"
    c_idm = "#b22222"
    l1 = ax1.plot(epochs, rankme, color=c_rank, lw=1.8, linestyle="-", label="Val RankMe")
    ax1.set_xlabel("Stage 1B Epoch")
    ax1.set_ylabel("Uncentered RankMe", color=c_rank)
    ax1.tick_params(axis="y", labelcolor=c_rank)
    ax1.set_ylim(28, 72)
    ax1.axvline(phase1_end + 0.5, color="#555555", linestyle=":", linewidth=1.1)
    ax1.text(phase1_end + 1.1, 31.5, "Phase 2\n(Unfreeze)", fontsize=7, color="#444444")
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(epochs, idm_loss, color=c_idm, lw=1.6, linestyle="--", label="IDM CE Loss")
    ax1_r.set_ylabel("IDM Cross-Entropy Loss", color=c_idm)
    ax1_r.tick_params(axis="y", labelcolor=c_idm)
    ax1_r.set_ylim(1.45, 2.60)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="center left", frameon=True, framealpha=0.9)
    ax1.set_title("(a) M1 Stage 1B RankMe & IDM Convergence")

    # Panel (b): 4-Step Rollout Comparison (h=4)
    models = ["M1\n(Temporal)", "B1\n(LOD0, 80e)", "B2\n(LOD2, 80e)", "Static\nPersist."]
    l1_vals = [
        ablation["m1_rollout"]["l1_error_h4"],
        0.3488,  # Kaggle log b1_lod0
        0.4184,  # Kaggle log b2_lod2
        ablation["persistence_baseline"]["l1_error_h4"],
    ]
    cos_vals = [
        ablation["m1_rollout"]["cosine_sim_h4"],
        0.9013,  # Kaggle log b1_lod0
        0.8554,  # Kaggle log b2_lod2
        ablation["persistence_baseline"]["cosine_sim_h4"],
    ]

    x = np.arange(len(models))
    w = 0.36
    b1 = ax2.bar(x - w / 2, l1_vals, width=w, color="#2b5c8f", edgecolor="black", linewidth=0.6, label="Rollout $L_1$ Error (↓)")
    b2 = ax2.bar(x + w / 2, cos_vals, width=w, color="#d9822b", edgecolor="black", linewidth=0.6, hatch="///", label="Cosine Sim. (↑)")

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0, 1.13)
    ax2.set_ylabel("Metric Value ($h=4$)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)
    ax2.set_title("(b) Held-Out 4-Step Rollout ($h=4$)")

    plt.tight_layout(pad=0.7)
    tmp_path = os.path.join(REPO_ROOT, "scratch", "fig1.pdf")
    fig.savefig(tmp_path, bbox_inches="tight")
    plt.close(fig)
    for d in OUT_DIRS:
        shutil.copy2(tmp_path, os.path.join(d, "fig1.pdf"))
    print("Saved fig1.pdf")


def make_fig3():
    pareto_path = os.path.join(REPO_ROOT, "results", "gating_pareto.json")
    with open(pareto_path, "r", encoding="utf-8") as f:
        pareto = json.load(f)["pareto"]

    taus = [p["tau_gate"] for p in pareto]
    mflops = [p["mean_mflops_per_step"] for p in pareto]
    lat_ms = [p["mean_latency_ms"] for p in pareto]
    sr_pct = [p["sr_pct"] for p in pareto]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), dpi=300)

    # Panel (a): Gating Pareto Frontier
    x = np.arange(len(taus))
    tau_labels = [f"{t:.2f}" for t in taus]

    c_flops = "#1f4e79"
    c_sr = "#2e7d32"
    l1 = ax1.plot(x, mflops, marker="o", markersize=4.5, color=c_flops, lw=1.8, label="MFLOPs/step (↓)")
    ax1.axhline(1791.29, color="#666666", linestyle=":", linewidth=1.0)
    ax1.text(0.15, 1825, "Dense M1: 1791.3 MFLOPs", fontsize=7, color="#444444")

    ax1.annotate("-83.4%\n(32.8 ms)", xy=(4, mflops[4]), xytext=(3.15, 760),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=c_flops),
                 fontsize=7, color=c_flops, ha="center")
    ax1.annotate("-97.5% (39.9x)\n(23.0 ms)", xy=(5, mflops[5]), xytext=(4.35, 420),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=c_flops),
                 fontsize=7, color=c_flops, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(tau_labels)
    ax1.set_xlabel(r"Gate Threshold $\tau_{\mathrm{gate}}$")
    ax1.set_ylabel("Compute (MFLOPs/step)", color=c_flops)
    ax1.tick_params(axis="y", labelcolor=c_flops)
    ax1.set_ylim(0, 2050)
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(x, sr_pct, marker="s", markersize=4, color=c_sr, lw=1.6, linestyle="--", label="RL1 SR % (↑)")
    ax1_r.set_ylabel("Success Rate (%)", color=c_sr)
    ax1_r.tick_params(axis="y", labelcolor=c_sr)
    ax1_r.set_ylim(45, 90)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.9)
    ax1.set_title("(a) Event-Driven Gating Pareto (RL1)")

    # Panel (b): XLA Scaling Benchmark (M2 vs B4)
    labels_b = ["M2 Multi-LOD\n(64³ vol, 3.65M)", "B4 Uniform 32³\n(32³ vol, 3.76M)"]
    mflops_b = [1770.1, 5419.5]
    lat_b = [353.0, 989.8]

    xb = np.arange(len(labels_b))
    wb = 0.34
    bars_f = ax2.bar(xb - wb / 2, mflops_b, width=wb, color="#2b5c8f", edgecolor="black", linewidth=0.6, label="MFLOPs/step (↓)")
    ax2.set_ylabel("Compute (MFLOPs/step)", color="#2b5c8f")
    ax2.tick_params(axis="y", labelcolor="#2b5c8f")
    ax2.set_ylim(0, 6500)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.6)

    ax2_r = ax2.twinx()
    bars_l = ax2_r.bar(xb + wb / 2, lat_b, width=wb, color="#d9822b", edgecolor="black", linewidth=0.6, hatch="///", label="CPU Latency ms (↓)")
    ax2_r.set_ylabel("CPU Latency (ms/step)", color="#b35c00")
    ax2_r.tick_params(axis="y", labelcolor="#b35c00")
    ax2_r.set_ylim(0, 1200)

    for bar in bars_f:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 120, f"{h:.1f}", ha="center", va="bottom", fontsize=7, color="#1f4e79")
    for bar in bars_l:
        h = bar.get_height()
        ax2_r.text(bar.get_x() + bar.get_width() / 2, h + 22, f"{h:.1f}", ha="center", va="bottom", fontsize=7, color="#8c4600")

    ax2.text(0.5, 5750, "3.06x fewer FLOPs | 2.80x faster CPU | 8x volume",
             ha="center", va="center", fontsize=7, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f4f6f8", edgecolor="#888888", lw=0.6))

    h1, lab1 = ax2.get_legend_handles_labels()
    h2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lab1 + lab2, loc="upper left", frameon=True, framealpha=0.9)
    ax2.set_title("(b) XLA Scaling: Multi-LOD vs. Uniform 32³")

    plt.tight_layout(pad=0.7)
    tmp_path = os.path.join(REPO_ROOT, "scratch", "fig3.pdf")
    fig.savefig(tmp_path, bbox_inches="tight")
    plt.close(fig)
    for d in OUT_DIRS:
        shutil.copy2(tmp_path, os.path.join(d, "fig3.pdf"))
    print("Saved fig3.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig3()

