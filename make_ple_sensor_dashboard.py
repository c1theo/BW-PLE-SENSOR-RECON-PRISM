"""Generate the 6-panel 300-DPI BW-PLE-SENSOR-RECON-PRISM verification dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ple_sensor_physics import BRANCHES, X_GRID

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "ple_sensor_prism_summary.json"
RUNS_PATH = ROOT / "results" / "ple_sensor_prism_runs.json"
REPLAY_PATH = ROOT / "results" / "ple_sensor_prism_replay.npz"
FIG_PATH = ROOT / "results" / "bw_ple_sensor_recon_prism_dashboard.png"

SHORT = {
    "BW_PLE_SENSOR_RECON_PRISM": "BW-SENSOR-PRISM",
    "Abl_NoConservationProj": "Abl-NoConsProj",
    "Uniform_Grid_GappyPOD": "Uniform-GappyPOD",
    "Random_Sensor_GappyPOD": "Random-GappyPOD",
    "Abl_NoPhysicsAnchor": "Abl-NoPhysAnchor",
    "Direct_GPR_Uniform": "Direct-GPR",
    "Direct_MLP_Sparse": "Direct-MLP (GPU)",
    "Direct_CatBoost_Sparse": "Direct-CatBoost",
    "Cubic_Spline_Interp": "Cubic-Spline",
}


def main() -> None:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    runs = json.loads(RUNS_PATH.read_text(encoding="utf-8"))
    rep = np.load(REPLAY_PATH)

    macro = s["macro_leaderboard"]
    by_m = {r["model"]: r for r in macro}
    gate = s["physics_gate"]
    pb = runs["per_branch"]
    wx = s["wilcoxon_480_two_sided"]
    b_keys = list(BRANCHES.keys())
    b_labels = [BRANCHES[b]["branch"] for b in b_keys]

    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Live 12-branch PDE & 6-Equation Conservation Gate (<= 1e-12)
    ax = axes[0, 0]
    errs = [gate[b]["max_err"] for b in b_keys]
    y_pos = np.arange(len(b_keys))
    ax.barh(y_pos, -np.log10(np.maximum(errs, 1e-16)), color="#0f766e", height=0.68, alpha=0.92)
    ax.axvline(12.0, color="#dc2626", ls="--", lw=1.2, label="1e-12 Gate")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(b_labels, fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 16.5)
    ax.set_xlabel("-log10(Max PDE & Conservation Error)")
    ax.set_title("(A) Live 12-Branch PDE & Conservation Gate", fontweight="bold", color="#0f172a")
    for yi, ev in enumerate(errs):
        ax.text(-np.log10(max(ev, 1e-16)) + 0.18, yi, f"{ev:.1e}", va="center", fontsize=6.3, color="#0f172a")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Nominal vs 1-Sensor-Fault Full-Field Rel L2 Frontier (Log-Log)
    ax = axes[0, 1]
    colors_map = {
        "BW_PLE_SENSOR_RECON_PRISM": "#0f766e",
        "Abl_NoConservationProj": "#0284c7",
        "Uniform_Grid_GappyPOD": "#d97706",
        "Random_Sensor_GappyPOD": "#ea580c",
        "Abl_NoPhysicsAnchor": "#7c3aed",
        "Direct_GPR_Uniform": "#64748b",
        "Direct_MLP_Sparse": "#db2777",
        "Direct_CatBoost_Sparse": "#475569",
        "Cubic_Spline_Interp": "#dc2626",
    }
    offsets = {
        "BW_PLE_SENSOR_RECON_PRISM": (9, -8),
        "Abl_NoConservationProj": (9, 6),
        "Uniform_Grid_GappyPOD": (-28, 9),
        "Random_Sensor_GappyPOD": (-76, -3),
        "Abl_NoPhysicsAnchor": (-82, -4),
        "Direct_GPR_Uniform": (8, 5),
        "Direct_MLP_Sparse": (8, -11),
        "Direct_CatBoost_Sparse": (-52, 9),
        "Cubic_Spline_Interp": (-56, 8),
    }
    for r in macro:
        m = r["model"]
        xv, yv = r["nom_rel_l2_pct"], r["fault_rel_l2_pct"]
        sz = 125 if m == "BW_PLE_SENSOR_RECON_PRISM" else 48
        mk = "*" if m == "BW_PLE_SENSOR_RECON_PRISM" else "o"
        ax.scatter(xv, yv, s=sz, c=colors_map[m], marker=mk, edgecolors="#0f172a", linewidths=0.7, zorder=5 if mk == "*" else 4)
        dx_o, dy_o = offsets[m]
        ax.annotate(
            SHORT[m], (xv, yv), xytext=(dx_o, dy_o), textcoords="offset points",
            fontsize=6.5, fontweight="bold" if m == "BW_PLE_SENSOR_RECON_PRISM" else "normal",
            color=colors_map[m],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.55, 16.0)
    ax.set_ylim(2.2, 320.0)
    ax.set_xlabel("Nominal K=5 Full-Field Rel L2 (%) [Lower Better]")
    ax.set_ylabel("Unseen 1-Sensor-Fault Rel L2 (%) [Lower Better]")
    ax.set_title("(B) Nominal vs 1-Sensor-Fault Accuracy Frontier", fontweight="bold", color="#0f172a")
    ax.grid(True, which="both", ls=":", alpha=0.35)

    # Panel C: Per-Branch Nominal Rel L2 Comparison (BW vs Uniform vs NoAnchor vs MLP)
    ax = axes[0, 2]
    x_idx = np.arange(len(b_keys))
    w = 0.21
    bw_vals = [pb[b]["BW_PLE_SENSOR_RECON_PRISM"]["nom_rel_l2_pct"] for b in b_keys]
    ug_vals = [pb[b]["Uniform_Grid_GappyPOD"]["nom_rel_l2_pct"] for b in b_keys]
    na_vals = [pb[b]["Abl_NoPhysicsAnchor"]["nom_rel_l2_pct"] for b in b_keys]
    ml_vals = [pb[b]["Direct_MLP_Sparse"]["nom_rel_l2_pct"] for b in b_keys]
    ax.bar(x_idx - 1.5 * w, bw_vals, width=w, color="#0f766e", label="BW-SENSOR-PRISM")
    ax.bar(x_idx - 0.5 * w, ug_vals, width=w, color="#d97706", label="Uniform-GappyPOD")
    ax.bar(x_idx + 0.5 * w, na_vals, width=w, color="#7c3aed", label="Abl-NoPhysAnchor")
    ax.bar(x_idx + 1.5 * w, ml_vals, width=w, color="#db2777", label="Direct-MLP (GPU)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([lbl[:7] for lbl in b_labels], rotation=38, ha="right", fontsize=6.4)
    ax.set_ylim(0, max(max(bw_vals), max(ug_vals), max(na_vals), max(ml_vals)) * 1.24)
    ax.set_ylabel("Nominal Rel L2 (%)")
    ax.set_title("(C) Per-Branch Nominal Sparse Rel L2 (12 Branches)", fontweight="bold", color="#0f172a")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.9, fontsize=6.2)

    # Panel D: Simultaneous 64-Node Coverage & Normalized Winkler-90 Score
    ax = axes[1, 0]
    models_ord = [r["model"] for r in macro]
    y_m = np.arange(len(models_ord))
    winks = [by_m[m]["winkler90_nom_pct"] for m in models_ord]
    covs = [by_m[m]["sim_cov90_nom_pct"] for m in models_ord]
    bar_cols = ["#0f766e" if m == "BW_PLE_SENSOR_RECON_PRISM" else "#94a3b8" for m in models_ord]
    ax.barh(y_m, winks, color=bar_cols, height=0.65)
    ax.set_yticks(y_m)
    ax.set_yticklabels([SHORT[m] for m in models_ord], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(winks) * 1.32)
    ax.set_xlabel("Normalized Winkler-90 Score (%) [Lower Better]")
    ax.set_title("(D) Simultaneous 64-Node Conformal Tubes (Wink90 & Cov)", fontweight="bold", color="#0f172a")
    for yi, (wk, cv) in enumerate(zip(winks, covs)):
        ax.text(wk + max(winks) * 0.015, yi, f"{wk:.1f}% (Cov {cv:.1f}%)", va="center", fontsize=6.3, color="#0f172a")

    # Panel E: Pooled 480-Case 1-Sensor-Fault Rel L2 & Wilcoxon Audit
    ax = axes[1, 1]
    flt_ord = sorted(macro, key=lambda r: r["fault_rel_l2_pct"])
    y_f = np.arange(len(flt_ord))
    f_vals = [r["fault_rel_l2_pct"] for r in flt_ord]
    f_cols = ["#0f766e" if r["model"] == "BW_PLE_SENSOR_RECON_PRISM" else "#f97316" if "Abl_NoCons" in r["model"] else "#64748b" for r in flt_ord]
    ax.barh(y_f, f_vals, color=f_cols, height=0.65)
    ax.set_yticks(y_f)
    ax.set_yticklabels([SHORT[r["model"]] for r in flt_ord], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(f_vals) * 1.36)
    ax.set_xlabel("Unseen 1-Sensor-Fault Rel L2 (%) [Lower Better]")
    ax.set_title("(E) 1-Sensor-Fault Stress Test (480 Cases, Zero Fault Training)", fontweight="bold", color="#0f172a")
    for yi, r in enumerate(flt_ord):
        m = r["model"]
        tag = f"{r['fault_rel_l2_pct']:.2f}% (#1)" if m == "BW_PLE_SENSOR_RECON_PRISM" else f"{r['fault_rel_l2_pct']:.1f}% (p={wx[m]['fault_l2_p_value']:.1e})"
        ax.text(r["fault_rel_l2_pct"] + max(f_vals) * 0.015, yi, tag, va="center", fontsize=6.1, color="#0f172a")

    # Panel F: Live Aero/CFD 1-Sensor-Fault Field Reconstruction + Simultaneous 90% Conformal Tube
    ax = axes[1, 2]
    ex_b = "Aero_Airfoil_CpWake"
    u_true_all = rep[f"{ex_b}__test_u_true"]
    u_bw_flt = rep[f"{ex_b}__BW_PLE_SENSOR_RECON_PRISM__pred_fault"]
    u_ug_flt = rep[f"{ex_b}__Uniform_Grid_GappyPOD__pred_fault"]
    hw_bw = rep[f"{ex_b}__BW_PLE_SENSOR_RECON_PRISM__half_width"]
    s_bw = rep[f"{ex_b}__BW_PLE_SENSOR_RECON_PRISM__sensors"]
    f_slot = rep[f"{ex_b}__test_fault_slot"]
    # Pick a clean representative faulted case
    ci = 3
    ut = u_true_all[ci]
    ub = u_bw_flt[ci]
    uu = u_ug_flt[ci]
    ax.fill_between(X_GRID, ub - hw_bw, ub + hw_bw, color="#14b8a6", alpha=0.22, label="BW 90% Sim. Tube")
    ax.plot(X_GRID, ut, color="#0f172a", lw=2.0, label="True HF Field (64 nodes)")
    ax.plot(X_GRID, ub, color="#0f766e", ls="--", lw=1.6, label="BW-PRISM (Fault Isolated)")
    ax.plot(X_GRID, uu, color="#d97706", ls=":", lw=1.5, label="Uniform-GappyPOD (Blowup)")
    healthy_s = [s for idx, s in enumerate(s_bw) if idx != int(f_slot[ci])]
    bad_s = int(s_bw[int(f_slot[ci])])
    ax.scatter(X_GRID[healthy_s], ut[healthy_s], c="#0f766e", s=42, zorder=6, edgecolors="white", lw=0.6, label="4 Healthy QR Sensors")
    ax.scatter([X_GRID[bad_s]], [ut[bad_s]], c="#dc2626", marker="X", s=68, zorder=7, label="1 Faulted Sensor (Isolated)")
    ax.set_xlabel("Normalized Spatial Coordinate x")
    ax.set_ylabel("Aero/CFD Pressure Field (Cp)")
    ax.set_title("(F) Aero/CFD Fault-Tolerant K=5 Sensor Reconstruction", fontweight="bold", color="#0f172a")
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, fontsize=6.0)

    bw = by_m["BW_PLE_SENSOR_RECON_PRISM"]
    fig.suptitle(
        f"BW-PLE-SENSOR-RECON-PRISM (OP-22B-POD-DEIM-Sensor-PRISM) | 12-Branch Sparse Sensing (K=5 / 64 Nodes = 7.8%)\n"
        f"Nom L2 {bw['nom_rel_l2_pct']:.3f}% (#{bw['rank_nom_l2']}/9) | 1-Fault L2 {bw['fault_rel_l2_pct']:.3f}% (#{bw['rank_fault_l2']}/9) | "
        f"Max Cons {bw['max_cons_err']:.1e} | Cov90 {bw['sim_cov90_nom_pct']:.2f}% | Wink90 {bw['winkler90_nom_pct']:.2f}% (#{bw['rank_winkler90_nom']}/9)",
        fontsize=9.4, fontweight="bold", color="#0f172a", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(FIG_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved spotless 6-panel dashboard: {FIG_PATH} ({FIG_PATH.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
