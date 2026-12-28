"""Generate publication-grade monochrome vector figures for Squared Sense.

Outputs (under paper/figures/):
  - fig_architecture_overview.pdf / .png  (Fig. 1)
  - fig_systems_pareto.pdf / .png         (Fig. 4: Hybrid Latency + Connected Whiskers & Pareto)

Strict grayscale palette, sharp rectangular borders (1.5-2 pt), proper LaTeX
mathtext, zero overlapping/clipped text, values loaded directly from JSON.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

# Strict monochrome palette
WHITE = "#FFFFFF"
LIGHT_GRAY = "#F2F2F2"
MID_GRAY = "#D9D9D9"
DARK_GRAY = "#404040"
DASH_GRAY = "#555555"
BLACK = "#000000"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIAG_JSON = os.path.join(REPO_ROOT, "results", "revision_diagnostics.json")
CR_JSON = os.path.join(REPO_ROOT, "results", "camera_ready_checks.json")
PARETO_JSON = os.path.join(REPO_ROOT, "results", "gating_pareto.json")
OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rect_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = WHITE,
    ec: str = BLACK,
    lw: float = 1.6,
    ls: str = "-",
    title_fs: float = 8.4,
    sub_fs: float = 6.9,
    zorder: int = 3,
    hatch: str | None = None,
    title_color: str = BLACK,
    sub_color: str = DARK_GRAY,
) -> Rectangle:
    patch = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        hatch=hatch,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
            linespacing=1.12,
        )
        ax.text(
            cx,
            y + h * 0.27,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_color,
            zorder=zorder + 1,
            linespacing=1.20,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
    return patch


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = BLACK,
    lw: float = 1.25,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=color,
            lw=lw,
            ls=ls,
            shrinkA=1,
            shrinkB=1,
        ),
        zorder=zorder,
    )


def _tag(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fc: str = WHITE,
    ec: str = BLACK,
    tc: str = BLACK,
    fs: float = 6.7,
    bold: bool = True,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        bbox=dict(boxstyle="square,pad=0.22", facecolor=fc, edgecolor=ec, linewidth=0.9),
        zorder=6,
    )


def generate_fig_architecture(diag: dict, cr: dict) -> None:
    """Fig. 1: End-to-end architecture with matched N=300 RankMe values."""
    rk = cr["rankme_matched_300"]
    rk_cnn = rk["post_convnext_sub300"]["mean"]
    rk_tr = rk["post_transformer_sub300"]["mean"]
    rk_z = rk["mean_pooled_z_300"]["value"]
    rk_c = rk["dual_lstm_c_300"]["value"]

    fig, ax = plt.subplots(figsize=(11.6, 5.15))
    ax.set_xlim(0.0, 15.5)
    ax.set_ylim(0.0, 7.25)
    ax.axis("off")

    # Group 1: Static Perception Branch (M2)
    ax.add_patch(
        Rectangle(
            (2.26, 3.30),
            9.92,
            2.62,
            facecolor=LIGHT_GRAY,
            edgecolor=BLACK,
            linewidth=1.6,
            zorder=0,
        )
    )
    ax.text(
        2.42,
        5.72,
        r"$\mathbf{M2}$ Perception Branch  (3.65M infer)",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=BLACK,
    )

    # Group 2: Temporal Branch (M1 only)
    ax.add_patch(
        Rectangle(
            (2.26, 0.25),
            9.92,
            2.52,
            facecolor=WHITE,
            edgecolor=DARK_GRAY,
            linewidth=1.5,
            zorder=0,
        )
    )
    ax.text(
        2.42,
        2.58,
        r"$\mathbf{M1}$ Temporal Branch  (+ Dual-LSTM Integrator, 4.46M total infer params)",
        ha="left",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=BLACK,
    )

    # Group 3: Training-Only Scaffolding
    ax.add_patch(
        Rectangle(
            (4.32, 6.14),
            7.86,
            0.96,
            facecolor=WHITE,
            edgecolor=DASH_GRAY,
            linewidth=1.2,
            linestyle="--",
            zorder=0,
        )
    )
    ax.text(
        4.48,
        6.92,
        "Training-Only Scaffolding (Discarded at Inference)",
        ha="left",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=DASH_GRAY,
    )

    # Input Column
    _rect_box(
        ax, 0.16, 3.92, 1.80, 1.50,
        "Multi-LOD\nVoxelizer",
        r"$3 \times 16^3 \times 16$" + "\n" + r"($1\times, 2\times, 4\times$ scales)" + "\n7 AVG, 9 MAX ch.",
        fc=WHITE, ec=BLACK, lw=1.6,
    )
    _rect_box(
        ax, 0.16, 0.85, 1.80, 1.24,
        "Proprioception\n" + r"($\mathbf{s}_t$)",
        "12-D state\n(vel., disp., yaw,\npitch, status)",
        fc=WHITE, ec=BLACK, lw=1.5,
    )

    # M2 Branch Boxes
    _rect_box(
        ax, 2.44, 3.92, 1.68, 1.50,
        "Hybrid\nSafety Gate",
        r"$\delta_{t,l} > \tau_{\mathrm{gate}}$  OR" + "\n" + r"$\max|\Delta_{\mathrm{safety}}| \geq 0.5$" + "\n(9 safety ch.)",
        fc=MID_GRAY, ec=BLACK, lw=1.6,
    )
    _rect_box(
        ax, 4.39, 3.92, 1.90, 1.50,
        "Siamese 3D\nConvNeXt + SE",
        "Coord. channels\n" + r"$(3B, 16^3, 19)$" + "\n" + r"$\rightarrow (B, 192, 256)$",
        fc=WHITE, ec=BLACK, lw=1.5,
    )
    _rect_box(
        ax, 6.56, 3.92, 2.10, 1.50,
        "4-Layer Pre-LN\nTransformer",
        "+ Pos. & Scale Emb.\n" + r"$D=256,\; H=8$" + "\nFFN 1024, GELU",
        fc=WHITE, ec=BLACK, lw=1.5,
    )
    _rect_box(
        ax, 8.94, 3.92, 1.32, 1.50,
        "Global\nMean-Pool",
        r"$192 \rightarrow 1$" + "\n(Bottleneck)",
        fc=DARK_GRAY, ec=BLACK, lw=1.6,
        title_color=WHITE, sub_color=LIGHT_GRAY,
    )
    _rect_box(
        ax, 10.52, 3.92, 1.46, 1.50,
        "Spatial Latent\n" + r"($\mathbf{z}_t$)",
        r"$256$-D vector" + "\n" + r"(+3-D goal" + "\n" + r"$= 259$-D)",
        fc=WHITE, ec=BLACK, lw=1.5,
    )

    # Matched N=300 RankMe Badges
    _tag(ax, 5.34, 3.60, f"RankMe: {rk_cnn:.1f}*", fc=WHITE, ec=DARK_GRAY, tc=BLACK)
    _tag(ax, 7.61, 3.60, f"Tokens RankMe: {rk_tr:.1f}*", fc=BLACK, ec=BLACK, tc=WHITE)
    _tag(ax, 11.25, 3.60, r"$\mathbf{z}_t$" + f" RankMe: {rk_z:.2f}", fc=MID_GRAY, ec=BLACK, tc=BLACK)

    # Training-Only Boxes
    _rect_box(
        ax, 4.48, 6.24, 3.70, 0.56,
        r"Stage 1A: EMA Teacher ($m_t: 0.996 \rightarrow 1.0$)",
        r"CNN + Transformer, 2-layer predictor, Huber + VICReg",
        fc=LIGHT_GRAY, ec=DASH_GRAY, lw=1.15, ls="--",
        title_fs=6.8, sub_fs=6.2,
    )
    _rect_box(
        ax, 8.36, 6.24, 3.64, 0.56,
        r"Stage 1B: 4-Step Rollout MLP + Aux. IDM",
        r"Action-cond. $L_1$ + Inverse Dynamics CE",
        fc=LIGHT_GRAY, ec=DASH_GRAY, lw=1.15, ls="--",
        title_fs=6.8, sub_fs=6.2,
    )

    # M1 Temporal Branch Boxes
    _rect_box(
        ax, 2.44, 1.12, 1.76, 1.24,
        r"$2^3$ Block" + "\nAvg-Pool",
        r"$192 \rightarrow 24$ slots" + "\n" + r"$(3 \times 2^3 \times 256)$",
        fc=LIGHT_GRAY, ec=BLACK, lw=1.4,
    )
    _rect_box(
        ax, 4.49, 1.12, 2.04, 1.24,
        "3D Ego-Motion\nShift (Trilinear)",
        r"$\Delta \mathbf{p}\,/\,(8 \cdot s_l)$" + "\n" + r"$s_l \in \{1, 2, 4\}$",
        fc=LIGHT_GRAY, ec=BLACK, lw=1.4,
    )
    _rect_box(
        ax, 6.82, 1.12, 1.92, 1.24,
        "Dual-LSTM\nMemory",
        r"Spatial ($24 \times 192$)" + "\n" + r"State ($12 \rightarrow 64$)",
        fc=LIGHT_GRAY, ec=BLACK, lw=1.4,
    )
    _rect_box(
        ax, 9.02, 1.12, 1.48, 1.24,
        "Query\nCross-Attn.",
        r"$D=192,\; H=6$" + "\n" + r"Context $\mathbf{c}_t$ (192-D)",
        fc=LIGHT_GRAY, ec=BLACK, lw=1.4,
    )
    _rect_box(
        ax, 10.76, 1.12, 1.22, 1.24,
        "Fusion\n" + r"$[\mathbf{z}_t;\,\mathbf{c}_t]$",
        r"$448$-D vector" + "\n(+3-D goal\n" + r"$= 451$-D)",
        fc=WHITE, ec=BLACK, lw=1.5,
    )
    _tag(ax, 9.76, 0.74, r"$\mathbf{c}_t$" + f" RankMe: {rk_c:.2f}", fc=WHITE, ec=BLACK, tc=BLACK)

    # Policy Output Column
    _rect_box(
        ax, 12.56, 3.92, 2.66, 1.50,
        r"$\mathbf{M2}$ Policy Head",
        "2-Layer MLP (51K)\n" + r"$259$-D $\rightarrow$ 12 actions" + "\n(no recurrent state)",
        fc=WHITE, ec=BLACK, lw=1.7,
    )
    _rect_box(
        ax, 12.56, 1.12, 2.66, 1.24,
        r"$\mathbf{M1}$ Policy Head",
        "2-Layer MLP (76K)\n" + r"$451$-D $\rightarrow$ 12 actions" + "\n(+ Temporal Context " + r"$\mathbf{c}_t$)",
        fc=WHITE, ec=BLACK, lw=1.7,
    )

    # Arrows: M2 pipeline
    _arrow(ax, 1.97, 4.67, 2.42, 4.67)
    _arrow(ax, 4.13, 4.67, 4.37, 4.67)
    _arrow(ax, 6.30, 4.67, 6.54, 4.67)
    _arrow(ax, 8.67, 4.67, 8.92, 4.67)
    _arrow(ax, 10.27, 4.67, 10.50, 4.67)
    _arrow(ax, 11.99, 4.67, 12.54, 4.67)

    # Arrows: Training-only dashed links
    _arrow(ax, 6.22, 5.43, 6.22, 6.22, color=DASH_GRAY, lw=1.0, ls="--")
    _arrow(ax, 7.61, 5.43, 7.61, 6.22, color=DASH_GRAY, lw=1.0, ls="--")
    _arrow(ax, 11.25, 5.43, 10.68, 6.22, color=DASH_GRAY, lw=1.0, ls="--")

    # Arrow: Token Sequence Z_t -> 2^3 Block Avg-Pool
    ax.plot([7.61, 7.61, 3.32, 3.32], [3.91, 3.01, 3.01, 2.40], color=BLACK, lw=1.25, zorder=2)
    _arrow(ax, 3.32, 2.50, 3.32, 2.38, lw=1.25)
    ax.text(
        5.46, 3.07,
        r"Token Sequence $\mathbf{Z}_t$ ($192 \times 256$)",
        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=BLACK,
    )

    # Arrow: z_t -> Fusion
    _arrow(ax, 11.37, 3.91, 11.37, 2.38, color=DARK_GRAY, lw=1.2, ls="-.")

    # Arrow: s_t -> State LSTM & Ego-Shift
    ax.plot([1.97, 2.13, 2.13, 7.78, 7.78], [1.02, 1.02, 0.50, 0.50, 1.10], color=DARK_GRAY, lw=1.1, zorder=2)
    _arrow(ax, 7.78, 0.94, 7.78, 1.10, color=DARK_GRAY, lw=1.1)
    ax.text(
        4.92, 0.55,
        r"Proprioception $\mathbf{s}_t$ (disp., vel., rot.) $\rightarrow$ State LSTM & Ego-Shift",
        ha="center", va="bottom", fontsize=6.4, color=DARK_GRAY,
    )

    # Arrows: M1 internal
    _arrow(ax, 4.21, 1.74, 4.47, 1.74)
    _arrow(ax, 6.54, 1.74, 6.80, 1.74)
    _arrow(ax, 8.75, 1.74, 9.00, 1.74)
    _arrow(ax, 10.51, 1.74, 10.74, 1.74)
    _arrow(ax, 11.99, 1.74, 12.54, 1.74)

    ax.text(
        0.16, 0.08,
        r"*Matched $N=300$ subsample mean (5 seeds); full 57,600-token RankMe: ConvNeXt 87.1, Transformer 249.0.",
        ha="left", va="bottom", fontsize=6.2, style="italic", color=DARK_GRAY,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    pdf_path = os.path.join(OUT_DIR, "fig_architecture_overview.pdf")
    png_path = os.path.join(OUT_DIR, "fig_architecture_overview.png")
    fig.tight_layout(pad=0.22)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path}")


def generate_fig_systems_pareto(diag: dict, cr: dict, pareto: dict) -> None:
    """Fig. 4: Merged 2-panel systems figure.

    Panel (a): Steady-state E2E CPU latency with Hybrid Safety Gate (tau=0.05),
               Dense M2/M1, and B4 Uniform 32^3, using CONNECTED range whiskers
               spanning [min(mean, p50), p95] with vertical tick at p50.
    Panel (b): Mean-Only Gating Pareto frontier (M1, N=20, seed=1000).
    """
    lat = diag["block2_latency"]
    env_dense = lat["env_step_and_lod_extract_ms"]["mean"]
    hyb = cr["hybrid_gate_cpu_latency"]
    env_hyb = hyb["env_step_and_lod_ms"]["mean"]

    m2h = hyb["m2_hybrid_tau_0.05"]
    m1h = hyb["m1_hybrid_tau_0.05"]
    b4 = lat["b4_uniform32"]
    m1d = lat["m1_full"]["dense_tau_0.0"]
    m2d = lat["m2_static"]["dense_tau_0.0"]

    # Each row: (label, env_ms, enc_mean, tot_p50, tot_p95, fc, hatch)
    rows = [
        (r"$\mathbf{B4}$ Uniform $32^3$ ($\tau=0.0$)*", env_dense, b4["mean"], env_dense + b4["p50"], env_dense + b4["p95"], BLACK, None),
        (r"$\mathbf{M1}$ Dense ($\tau=0.0$)", env_dense, m1d["mean"], env_dense + m1d["p50"], env_dense + m1d["p95"], DARK_GRAY, None),
        (r"$\mathbf{M2}$ Dense ($\tau=0.0$)", env_dense, m2d["mean"], env_dense + m2d["p50"], env_dense + m2d["p95"], DARK_GRAY, None),
        (r"$\mathbf{M1}$ Hybrid ($\tau=0.05$)", env_hyb, m1h["enc_mean_ms"], m1h["e2e_paired_p50_ms"], m1h["e2e_paired_p95_ms"], WHITE, "..."),
        (r"$\mathbf{M2}$ Hybrid ($\tau=0.05$)", env_hyb, m2h["enc_mean_ms"], m2h["e2e_paired_p50_ms"], m2h["e2e_paired_p95_ms"], WHITE, "..."),
    ]

    labels = [r[0] for r in rows]
    env_vals = np.array([r[1] for r in rows])
    enc_vals = np.array([r[2] for r in rows])
    tot_mean = env_vals + enc_vals
    tot_p50 = np.array([r[3] for r in rows])
    tot_p95 = np.array([r[4] for r in rows])
    y = np.arange(len(rows))

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(11.8, 3.70), gridspec_kw={"width_ratios": [1.48, 1.0]}
    )

    # ---- Panel (a): Stacked Bars + CONNECTED [min(mean, p50), p95] Whiskers ----
    ax0.barh(
        y, env_vals, height=0.56,
        color=MID_GRAY, edgecolor=BLACK, linewidth=1.0, hatch="///", zorder=2,
    )
    for yi, em, lv, (_, _, _, _, _, fc, hch) in zip(y, enc_vals, env_vals, rows):
        ax0.barh(
            yi, em, left=lv, height=0.56,
            color=fc, edgecolor=BLACK, linewidth=1.0, hatch=hch, zorder=2,
        )

    # Connected whiskers strictly anchored to bar edge: [min(mean, p50), p95]
    for yi, tm, p50, p95 in zip(y, tot_mean, tot_p50, tot_p95):
        lo = min(tm, p50)
        hi = max(tm, p95)
        ax0.plot([lo, hi], [yi, yi], color=BLACK, linewidth=1.55, zorder=5)
        # Vertical tick at p50
        ax0.plot([p50, p50], [yi - 0.14, yi + 0.14], color=BLACK, linewidth=1.6, zorder=6)
        # End cap at p95
        ax0.plot([p95, p95], [yi - 0.14, yi + 0.14], color=BLACK, linewidth=1.6, zorder=6)

    # 200 ms (5 Hz budget) vertical dashed line
    ax0.axvline(200.0, color=BLACK, linestyle="--", linewidth=1.4, zorder=4)
    ax0.text(
        200.0, 1.02,
        "200 ms (5 Hz)",
        transform=ax0.get_xaxis_transform(),
        ha="center", va="bottom",
        fontsize=7.3, fontweight="bold", color=BLACK,
    )

    # Non-overlapping value annotations strictly past max(mean, p95)
    for yi, tm, p95 in zip(y, tot_mean, tot_p95):
        tx = max(tm, p95) + 26.0
        ax0.text(
            tx, yi,
            f"{tm:.1f} ms (p95: {p95:.1f})",
            va="center", ha="left",
            fontsize=6.9, fontweight="bold", color=BLACK,
        )

    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=7.9, color=BLACK)
    ax0.set_xlabel("End-to-End Step Latency (ms, CPU, batch = 1)", fontsize=8.3, color=BLACK)
    ax0.set_xlim(0.0, 1780.0)
    ax0.set_ylim(-0.55, len(rows) - 0.35)
    ax0.grid(axis="x", linestyle=":", color="#999999", alpha=0.8)
    ax0.set_axisbelow(True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor=MID_GRAY, edgecolor=BLACK, hatch="///", label="Env+LOD"),
        mpatches.Patch(facecolor=WHITE, edgecolor=BLACK, hatch="...", label="Hybrid Gate"),
        mpatches.Patch(facecolor=DARK_GRAY, edgecolor=BLACK, label="Dense"),
        mpatches.Patch(facecolor=BLACK, edgecolor=BLACK, label=r"$\mathbf{B4}$ $32^3$"),
        plt.Line2D([0], [0], color=BLACK, lw=1.55, marker="|", markersize=7, label=r"p50–p95"),
    ]
    ax0.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.24),
        ncol=5,
        fontsize=6.5,
        frameon=True,
        facecolor=WHITE,
        edgecolor=BLACK,
        handlelength=1.4,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    ax0.set_title(
        "(a) Steady-State E2E Latency (Mean + p50–p95)",
        fontsize=8.6, fontweight="bold", color=BLACK, loc="left", pad=36,
    )
    ax0.text(
        0.0, -0.24,
        r"*$\mathbf{B4}$ (random init, 5 warmup $\rightarrow$ 20 timed) exceeded 4.25 GiB GPU RAM.",
        transform=ax0.transAxes,
        fontsize=6.4, style="italic", color=DARK_GRAY,
    )

    # ---- Panel (b): Mean-Only Gating Pareto Frontier (M1, N=20, seed=1000) ----
    pts = pareto["pareto"]
    taus = [p["tau_gate"] for p in pts]
    sr_vals = [p["sr_pct"] for p in pts]
    mflops = [p["mean_mflops_per_step"] for p in pts]

    x_idx = np.arange(len(taus))
    ax1.bar(
        x_idx, mflops, width=0.56,
        color=MID_GRAY, edgecolor=BLACK, linewidth=1.0, label="Mean MFLOPs/step",
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{t:.2f}" for t in taus], fontsize=7.8)
    ax1.set_xlabel(r"Mean-Only Gating Threshold ($\tau_{\mathrm{gate}}$)", fontsize=8.3, color=BLACK)
    ax1.set_ylabel("Mean Perception MFLOPs / step", fontsize=8.1, color=BLACK)
    ax1.set_ylim(0, 1880)
    ax1.grid(axis="y", linestyle=":", color="#999999", alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(
        x_idx, sr_vals, color=BLACK, marker="o", markersize=5.2,
        linewidth=1.6, linestyle="-", label=r"$\mathbf{RL1}$ SR (%)",
    )
    ax1_r.set_ylabel(r"$\mathbf{RL1}$ Success Rate (%)", fontsize=8.1, color=BLACK)
    ax1_r.set_ylim(0, 100)
    ax1_r.spines["top"].set_visible(False)

    # Annotate tau=0.00 (15.0% exact-zero skips) and tau=0.20 (39.9x vs dense 1791.3)
    ax1.text(
        x_idx[0], mflops[0] + 40,
        f"{mflops[0]:.0f}*",
        ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=BLACK,
    )
    ax1.text(
        x_idx[-1], mflops[-1] + 55,
        f"{mflops[-1]:.0f}\n(39.9x)",
        ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=BLACK,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2,
        loc="upper center", bbox_to_anchor=(0.50, 1.24),
        ncol=2, fontsize=6.8, frameon=True, facecolor=WHITE, edgecolor=BLACK,
    )
    ax1.set_title(
        r"(b) Mean-Only Gating ($\mathbf{M1}$, $N=20$, seed 1000)",
        fontsize=8.6, fontweight="bold", color=BLACK, loc="left", pad=36,
    )
    ax1.text(
        0.0, -0.24,
        r"*$\tau=0.00$ skips 15.0% exact-zero $\delta$ ticks (vs. 1791.3 dense MFLOPs).",
        transform=ax1.transAxes,
        fontsize=6.3, style="italic", color=DARK_GRAY,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    pdf_path = os.path.join(OUT_DIR, "fig_systems_pareto.pdf")
    png_path = os.path.join(OUT_DIR, "fig_systems_pareto.png")
    fig.subplots_adjust(left=0.17, right=0.94, top=0.77, bottom=0.20, wspace=0.27)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path}")


def main() -> int:
    diag = _load_json(DIAG_JSON)
    cr = _load_json(CR_JSON)
    pareto = _load_json(PARETO_JSON)
    generate_fig_architecture(diag, cr)
    generate_fig_systems_pareto(diag, cr, pareto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
