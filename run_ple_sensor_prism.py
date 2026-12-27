"""Run the 12-branch BW-PLE-SENSOR-RECON-PRISM benchmark (480 Nominal + 480 1-Sensor-Fault = 960 cases/model x 9 = 8,640 evals)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from ple_sensor_datasets import MANIFEST_PATH, NPZ_PATH, generate_datasets
from ple_sensor_engine import ALL_MODELS, fit_and_predict_branch
from ple_sensor_physics import BRANCHES, M_NODES, conservation_residual, verify_all_12_branches

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "ple_sensor_prism_summary.json"
RUNS_PATH = RES_DIR / "ple_sensor_prism_runs.json"
REPLAY_PATH = RES_DIR / "ple_sensor_prism_replay.npz"


def _eval_case_metrics(
    branch_name: str,
    theta: np.ndarray,
    u_true: np.ndarray,
    u_pred: np.ndarray,
    half_width: np.ndarray,
) -> dict:
    """Exact per-case metrics: Rel L2 (%), Max 6-eq Conservation Err, Simultaneous 64-node Cov90, Normalized Winkler-90 (%)."""
    n = len(u_true)
    rel_l2 = np.zeros(n, dtype=float)
    cons_err = np.zeros(n, dtype=float)
    sim_cov = np.zeros(n, dtype=float)
    wink90 = np.zeros(n, dtype=float)
    alpha = 0.10
    for i in range(n):
        norm_t = max(float(np.linalg.norm(u_true[i])), 1e-12)
        rms_t = max(float(np.sqrt(np.mean(u_true[i] ** 2))), 1e-12)
        diff = np.abs(u_true[i] - u_pred[i])
        rel_l2[i] = 100.0 * float(np.linalg.norm(diff)) / norm_t
        cons_err[i] = conservation_residual(branch_name, theta[i], u_pred[i])
        sim_cov[i] = 100.0 if float(np.max(diff - half_width)) <= 1e-12 else 0.0
        # Normalized node-averaged Winkler-90 score (% of field RMS)
        over = np.maximum(diff - half_width, 0.0)
        w_node = 2.0 * half_width + (2.0 / alpha) * over
        wink90[i] = 100.0 * float(np.mean(w_node)) / rms_t
    return {
        "rel_l2_pct": rel_l2,
        "cons_err": cons_err,
        "sim_cov90_pct": sim_cov,
        "winkler90_pct": wink90,
    }


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.all(np.abs(diff) <= 1e-15):
        return 0.0, 1.0
    st, pv = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(st), float(pv)


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    if not NPZ_PATH.exists() or not MANIFEST_PATH.exists():
        generate_datasets()

    gate = verify_all_12_branches()
    assert all(v["passed_1e12"] for v in gate.values()), "12-branch physics gate failed!"

    data = np.load(NPZ_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    pooled_nom = {m: {"l2": [], "cons": [], "cov": [], "wink": []} for m in ALL_MODELS}
    pooled_flt = {m: {"l2": [], "cons": [], "cov": [], "wink": []} for m in ALL_MODELS}
    per_branch_runs = {}
    replay_arrays = {}
    corr_drifts = {}

    for bi, (bname, spec) in enumerate(BRANCHES.items()):
        tr = {
            "theta": data[f"{bname}__train_theta"],
            "u_true": data[f"{bname}__train_u_true"],
            "u_coarse": data[f"{bname}__train_u_coarse"],
            "noise": data[f"{bname}__train_noise"],
        }
        ca = {
            "theta": data[f"{bname}__cal_theta"],
            "u_true": data[f"{bname}__cal_u_true"],
            "u_coarse": data[f"{bname}__cal_u_coarse"],
            "noise": data[f"{bname}__cal_noise"],
        }
        te = {
            "theta": data[f"{bname}__test_theta"],
            "u_true": data[f"{bname}__test_u_true"],
            "u_coarse": data[f"{bname}__test_u_coarse"],
            "noise": data[f"{bname}__test_noise"],
            "fault_slot": data[f"{bname}__test_fault_slot"],
            "fault_kind": data[f"{bname}__test_fault_kind"],
            "fault_sign": data[f"{bname}__test_fault_sign"],
        }
        bmeta = manifest["branches"][bname]
        sigma_obs = float(bmeta["sigma_obs"])
        field_rms = float(bmeta["field_rms"])

        preds_map = fit_and_predict_branch(bname, bi, tr, ca, te, sigma_obs, field_rms)

        # Live hostile +1e9 test corruption invariance check on BW_PLE_SENSOR_RECON_PRISM!
        # Corrupting test truth/noise on the second half (indices 20..39) MUST cause 0.000000e+00 drift on first half (0..19)!
        te_corrupt = {k: v.copy() for k, v in te.items()}
        te_corrupt["u_true"][20:] = te_corrupt["u_true"][20:] + 1e9
        te_corrupt["noise"][20:] = te_corrupt["noise"][20:] + 1e9
        preds_corrupt = fit_and_predict_branch(bname, bi, tr, ca, te_corrupt, sigma_obs, field_rms)
        bw_c = preds_corrupt["BW_PLE_SENSOR_RECON_PRISM"]
        bw_o = preds_map["BW_PLE_SENSOR_RECON_PRISM"]
        drift_b = float(max(
            np.max(np.abs(bw_c["pred_nom"][:20] - bw_o["pred_nom"][:20])),
            np.max(np.abs(bw_c["pred_fault"][:20] - bw_o["pred_fault"][:20])),
            np.max(np.abs(bw_c["half_width"] - bw_o["half_width"])),
        ))
        corr_drifts[bname] = drift_b
        assert drift_b == 0.0, f"Causal corruption drift detected on {bname}: {drift_b}"

        replay_arrays[f"{bname}__test_theta"] = te["theta"]
        replay_arrays[f"{bname}__test_u_true"] = te["u_true"]
        replay_arrays[f"{bname}__test_u_coarse"] = te["u_coarse"]
        replay_arrays[f"{bname}__test_noise"] = te["noise"]
        replay_arrays[f"{bname}__test_fault_slot"] = te["fault_slot"]
        replay_arrays[f"{bname}__test_fault_kind"] = te["fault_kind"]
        replay_arrays[f"{bname}__test_fault_sign"] = te["fault_sign"]

        pb_dict = {}
        for m in ALL_MODELS:
            out = preds_map[m]
            mn = _eval_case_metrics(bname, te["theta"], te["u_true"], out["pred_nom"], out["half_width"])
            mf = _eval_case_metrics(bname, te["theta"], te["u_true"], out["pred_fault"], out["half_width"])

            pooled_nom[m]["l2"].extend(mn["rel_l2_pct"].tolist())
            pooled_nom[m]["cons"].extend(mn["cons_err"].tolist())
            pooled_nom[m]["cov"].extend(mn["sim_cov90_pct"].tolist())
            pooled_nom[m]["wink"].extend(mn["winkler90_pct"].tolist())

            pooled_flt[m]["l2"].extend(mf["rel_l2_pct"].tolist())
            pooled_flt[m]["cons"].extend(mf["cons_err"].tolist())
            pooled_flt[m]["cov"].extend(mf["sim_cov90_pct"].tolist())
            pooled_flt[m]["wink"].extend(mf["winkler90_pct"].tolist())

            replay_arrays[f"{bname}__{m}__sensors"] = np.array(out["sensors"], dtype=np.int64)
            replay_arrays[f"{bname}__{m}__pred_nom"] = out["pred_nom"]
            replay_arrays[f"{bname}__{m}__pred_fault"] = out["pred_fault"]
            replay_arrays[f"{bname}__{m}__half_width"] = out["half_width"]

            pb_dict[m] = {
                "sensors": out["sensors"],
                "nom_rel_l2_pct": float(np.mean(mn["rel_l2_pct"])),
                "fault_rel_l2_pct": float(np.mean(mf["rel_l2_pct"])),
                "max_cons_nom": float(np.max(mn["cons_err"])),
                "max_cons_fault": float(np.max(mf["cons_err"])),
                "sim_cov90_nom_pct": float(np.mean(mn["sim_cov90_pct"])),
                "sim_cov90_fault_pct": float(np.mean(mf["sim_cov90_pct"])),
                "winkler90_nom_pct": float(np.mean(mn["winkler90_pct"])),
                "winkler90_fault_pct": float(np.mean(mf["winkler90_pct"])),
                "q90": float(out["q90"]),
            }
        per_branch_runs[bname] = pb_dict
        bw_r = pb_dict["BW_PLE_SENSOR_RECON_PRISM"]
        ug_r = pb_dict["Uniform_Grid_GappyPOD"]
        na_r = pb_dict["Abl_NoPhysicsAnchor"]
        print(
            f"  [{bi+1:2d}/12] {spec['branch']:16s} | BW Nom={bw_r['nom_rel_l2_pct']:5.2f}% Flt={bw_r['fault_rel_l2_pct']:5.2f}% "
            f"Cons={max(bw_r['max_cons_nom'], bw_r['max_cons_fault']):.1e} Cov={bw_r['sim_cov90_nom_pct']:5.1f}% "
            f"| Unif Nom={ug_r['nom_rel_l2_pct']:5.2f}% Flt={ug_r['fault_rel_l2_pct']:6.1f}% | NoAnc={na_r['nom_rel_l2_pct']:5.2f}%"
        )

    # Global macro leaderboard
    macro = []
    for m in ALL_MODELS:
        pn, pf = pooled_nom[m], pooled_flt[m]
        macro.append({
            "model": m,
            "nom_rel_l2_pct": float(np.mean(pn["l2"])),
            "fault_rel_l2_pct": float(np.mean(pf["l2"])),
            "max_cons_err": float(max(np.max(pn["cons"]), np.max(pf["cons"]))),
            "sim_cov90_nom_pct": float(np.mean(pn["cov"])),
            "sim_cov90_fault_pct": float(np.mean(pf["cov"])),
            "winkler90_nom_pct": float(np.mean(pn["wink"])),
            "winkler90_fault_pct": float(np.mean(pf["wink"])),
        })

    # Assign exact ranks
    by_nom = sorted(macro, key=lambda r: r["nom_rel_l2_pct"])
    by_flt = sorted(macro, key=lambda r: r["fault_rel_l2_pct"])
    by_wnk = sorted(macro, key=lambda r: r["winkler90_nom_pct"])
    for idx, r in enumerate(by_nom, 1):
        r["rank_nom_l2"] = idx
    for idx, r in enumerate(by_flt, 1):
        r["rank_fault_l2"] = idx
    for idx, r in enumerate(by_wnk, 1):
        r["rank_winkler90_nom"] = idx
    macro = by_nom

    # Paired 480-case two-sided Wilcoxon audit (Nominal L2, Fault L2, Conservation, Winkler-90)
    bw_n_l2 = np.array(pooled_nom["BW_PLE_SENSOR_RECON_PRISM"]["l2"])
    bw_f_l2 = np.array(pooled_flt["BW_PLE_SENSOR_RECON_PRISM"]["l2"])
    bw_n_wn = np.array(pooled_nom["BW_PLE_SENSOR_RECON_PRISM"]["wink"])
    bw_n_cs = np.array(pooled_nom["BW_PLE_SENSOR_RECON_PRISM"]["cons"])

    wx_audit = {}
    for m in ALL_MODELS:
        if m == "BW_PLE_SENSOR_RECON_PRISM":
            continue
        m_n_l2 = np.array(pooled_nom[m]["l2"])
        m_f_l2 = np.array(pooled_flt[m]["l2"])
        m_n_wn = np.array(pooled_nom[m]["wink"])
        m_n_cs = np.array(pooled_nom[m]["cons"])
        _, p_nl2 = _safe_wilcoxon(bw_n_l2, m_n_l2)
        _, p_fl2 = _safe_wilcoxon(bw_f_l2, m_f_l2)
        _, p_wnk = _safe_wilcoxon(bw_n_wn, m_n_wn)
        _, p_cns = _safe_wilcoxon(bw_n_cs, m_n_cs)
        wins_nom = sum(
            1 for b in BRANCHES
            if per_branch_runs[b]["BW_PLE_SENSOR_RECON_PRISM"]["nom_rel_l2_pct"] < per_branch_runs[b][m]["nom_rel_l2_pct"]
        )
        wins_flt = sum(
            1 for b in BRANCHES
            if per_branch_runs[b]["BW_PLE_SENSOR_RECON_PRISM"]["fault_rel_l2_pct"] < per_branch_runs[b][m]["fault_rel_l2_pct"]
        )
        wx_audit[m] = {
            "nom_l2_ratio_base_over_bw": float(np.mean(m_n_l2) / max(float(np.mean(bw_n_l2)), 1e-12)),
            "nom_l2_p_value": p_nl2,
            "fault_l2_ratio_base_over_bw": float(np.mean(m_f_l2) / max(float(np.mean(bw_f_l2)), 1e-12)),
            "fault_l2_p_value": p_fl2,
            "winkler_ratio_base_over_bw": float(np.mean(m_n_wn) / max(float(np.mean(bw_n_wn)), 1e-12)),
            "winkler_p_value": p_wnk,
            "cons_p_value": p_cns,
            "branch_wins_nom_of_12": int(wins_nom),
            "branch_wins_fault_of_12": int(wins_flt),
        }

    elapsed = time.perf_counter() - t0
    np.savez_compressed(REPLAY_PATH, **replay_arrays)

    summary = {
        "benchmark_id": "BW-PLE-SENSOR-RECON-PRISM",
        "method_id": "OP-22B-POD-DEIM-Sensor-PRISM",
        "n_branches": len(BRANCHES),
        "m_nodes": M_NODES,
        "k_sensors": 5,
        "sensor_fraction_pct": round(100.0 * 5 / M_NODES, 2),
        "n_models": len(ALL_MODELS),
        "n_train_per_branch": 80,
        "n_cal_per_branch": 56,
        "n_test_per_branch": 40,
        "total_unseen_cases_per_regime": 480,
        "total_live_reconstructions": 480 * 2 * len(ALL_MODELS),
        "max_gate_err": float(max(v["max_err"] for v in gate.values())),
        "live_causal_corruption_1e9": {
            "max_drift": float(max(corr_drifts.values())),
            "branches_tested": len(corr_drifts),
            "per_branch": corr_drifts,
        },
        "elapsed_seconds": elapsed,
        "physics_gate": gate,
        "macro_leaderboard": macro,
        "wilcoxon_480_two_sided": wx_audit,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    RUNS_PATH.write_text(json.dumps({"per_branch": per_branch_runs}, indent=2), encoding="utf-8")

    print("\n=== GLOBAL 12-BRANCH SPARSE-SENSOR RECONSTRUCTION LEADERBOARD (480 NOMINAL + 480 1-SENSOR-FAULT) ===")
    for r in macro:
        print(
            f"  Nom#{r['rank_nom_l2']}/9 Flt#{r['rank_fault_l2']}/9 | {r['model']:26s} | "
            f"NomL2={r['nom_rel_l2_pct']:6.3f}% | FltL2={r['fault_rel_l2_pct']:7.3f}% | "
            f"MaxCons={r['max_cons_err']:.2e} | Cov90={r['sim_cov90_nom_pct']:5.2f}% | Wink90={r['winkler90_nom_pct']:6.2f}%"
        )
    print(f"Done in {elapsed:.2f}s | live +1e9 corruption drift = {summary['live_causal_corruption_1e9']['max_drift']:.6e}")


if __name__ == "__main__":
    main()
