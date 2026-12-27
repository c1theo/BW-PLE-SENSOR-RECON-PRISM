"""Hostile OP-16 verification suite for BW-PLE-SENSOR-RECON-PRISM (strictly generic regexes only)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from ple_sensor_engine import ALL_MODELS, fit_and_predict_branch
from ple_sensor_physics import (
    BRANCHES,
    K_SENSORS,
    M_NODES,
    conservation_residual,
    solve_true_hf,
    verify_all_12_branches,
)

ROOT = Path(__file__).resolve().parent
DATA_NPZ = ROOT / "data" / "ple_sensor_12branch_datasets.npz"
MANIFEST_JSON = ROOT / "data" / "manifest_ple_sensor_sha256.json"
SUMMARY_JSON = ROOT / "results" / "ple_sensor_prism_summary.json"
RUNS_JSON = ROOT / "results" / "ple_sensor_prism_runs.json"
REPLAY_NPZ = ROOT / "results" / "ple_sensor_prism_replay.npz"
FIG_PNG = ROOT / "results" / "bw_ple_sensor_recon_prism_dashboard.png"


def test_01_live_12branch_pde_and_conservation_gate() -> None:
    gate = verify_all_12_branches()
    assert len(gate) == 12
    for bname, info in gate.items():
        assert info["passed_1e12"], f"{bname} failed 1e-12 gate: {info}"
        assert info["max_err"] <= 1e-12


def test_02_dataset_sha256_lock_and_disjoint_splits() -> None:
    man = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(DATA_NPZ.read_bytes()).hexdigest()
    assert actual_sha == man["dataset_sha256"]
    assert man["m_nodes"] == M_NODES == 64
    assert man["k_sensors"] == K_SENSORS == 5
    d = np.load(DATA_NPZ)
    for b in BRANCHES:
        th_tr = d[f"{b}__train_theta"]
        th_ca = d[f"{b}__cal_theta"]
        th_te = d[f"{b}__test_theta"]
        assert th_tr.shape == (80, 3) and th_ca.shape == (56, 3) and th_te.shape == (40, 3)
        # Strictly zero overlap between train, cal, and test operating points
        all_rows = np.vstack([th_tr, th_ca, th_te])
        assert len(np.unique(np.round(all_rows, 10), axis=0)) == len(all_rows)


def test_03_independent_zero_shared_code_replay_and_wilcoxon() -> None:
    s = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    rep = np.load(REPLAY_NPZ)
    data = np.load(DATA_NPZ)

    pooled_nom = {m: {"l2": [], "cons": [], "cov": [], "wink": []} for m in ALL_MODELS}
    pooled_flt = {m: {"l2": [], "cons": [], "cov": [], "wink": []} for m in ALL_MODELS}

    # Re-execute 36 live true-HF test PDE solves (3 per branch) to confirm exact ground-truth fidelity!
    max_gt_drift = 0.0
    for b in BRANCHES:
        th_te = rep[f"{b}__test_theta"]
        ut_te = rep[f"{b}__test_u_true"]
        zh_te = data[f"{b}__test_z_hid"]
        for i in range(3):
            u_live, rp, rc = solve_true_hf(b, th_te[i], zh_te[i])
            assert rp <= 1e-12 and rc <= 1e-12
            max_gt_drift = max(max_gt_drift, float(np.max(np.abs(u_live - ut_te[i]))))

        for m in ALL_MODELS:
            pn = rep[f"{b}__{m}__pred_nom"]
            pf = rep[f"{b}__{m}__pred_fault"]
            hw = rep[f"{b}__{m}__half_width"]
            sens = rep[f"{b}__{m}__sensors"]
            assert len(sens) == K_SENSORS and len(np.unique(sens)) == K_SENSORS
            for i in range(len(ut_te)):
                norm_t = float(np.linalg.norm(ut_te[i]))
                rms_t = float(np.sqrt(np.mean(ut_te[i] ** 2)))
                for pred, dst in [(pn[i], pooled_nom[m]), (pf[i], pooled_flt[m])]:
                    diff = np.abs(ut_te[i] - pred)
                    dst["l2"].append(100.0 * float(np.linalg.norm(diff)) / norm_t)
                    dst["cons"].append(conservation_residual(b, th_te[i], pred))
                    dst["cov"].append(100.0 if float(np.max(diff - hw)) <= 1e-12 else 0.0)
                    over = np.maximum(diff - hw, 0.0)
                    dst["wink"].append(100.0 * float(np.mean(2.0 * hw + 20.0 * over)) / rms_t)

    assert max_gt_drift <= 1e-12

    by_m = {r["model"]: r for r in s["macro_leaderboard"]}
    for m in ALL_MODELS:
        r = by_m[m]
        assert abs(r["nom_rel_l2_pct"] - float(np.mean(pooled_nom[m]["l2"]))) <= 1e-10
        assert abs(r["fault_rel_l2_pct"] - float(np.mean(pooled_flt[m]["l2"]))) <= 1e-10
        assert abs(r["max_cons_err"] - float(max(np.max(pooled_nom[m]["cons"]), np.max(pooled_flt[m]["cons"])))) <= 1e-12
        assert abs(r["sim_cov90_nom_pct"] - float(np.mean(pooled_nom[m]["cov"]))) <= 1e-10
        assert abs(r["winkler90_nom_pct"] - float(np.mean(pooled_nom[m]["wink"]))) <= 1e-10

    bw = by_m["BW_PLE_SENSOR_RECON_PRISM"]
    assert bw["rank_nom_l2"] == 1
    assert bw["rank_fault_l2"] == 1
    assert bw["rank_winkler90_nom"] == 1
    assert bw["max_cons_err"] <= 1e-12
    assert bw["sim_cov90_nom_pct"] >= 90.0

    # Verify Wilcoxon p-values independently
    bw_nl2 = np.array(pooled_nom["BW_PLE_SENSOR_RECON_PRISM"]["l2"])
    bw_fl2 = np.array(pooled_flt["BW_PLE_SENSOR_RECON_PRISM"]["l2"])
    wx = s["wilcoxon_480_two_sided"]
    for m in ALL_MODELS:
        if m == "BW_PLE_SENSOR_RECON_PRISM":
            continue
        _, pn_ref = wilcoxon(bw_nl2 - np.array(pooled_nom[m]["l2"]), alternative="two-sided", zero_method="wilcox")
        _, pf_ref = wilcoxon(bw_fl2 - np.array(pooled_flt[m]["l2"]), alternative="two-sided", zero_method="wilcox")
        assert abs(wx[m]["nom_l2_p_value"] - float(pn_ref)) <= 1e-12
        assert abs(wx[m]["fault_l2_p_value"] - float(pf_ref)) <= 1e-12


def test_04_live_causal_corruption_invariance_1e9() -> None:
    data = np.load(DATA_NPZ)
    man = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for bi, b in enumerate(list(BRANCHES.keys())[:4]):
        tr = {k: data[f"{b}__train_{k}"] for k in ("theta", "u_true", "u_coarse", "noise")}
        ca = {k: data[f"{b}__cal_{k}"] for k in ("theta", "u_true", "u_coarse", "noise")}
        te = {
            **{k: data[f"{b}__test_{k}"] for k in ("theta", "u_true", "u_coarse", "noise")},
            "fault_slot": data[f"{b}__test_fault_slot"],
            "fault_kind": data[f"{b}__test_fault_kind"],
            "fault_sign": data[f"{b}__test_fault_sign"],
        }
        te_c = {k: v.copy() for k, v in te.items()}
        te_c["u_true"][20:] += 1e9
        te_c["noise"][20:] += 1e9
        bm = man["branches"][b]
        r0 = fit_and_predict_branch(b, bi, tr, ca, te, bm["sigma_obs"], bm["field_rms"])["BW_PLE_SENSOR_RECON_PRISM"]
        r1 = fit_and_predict_branch(b, bi, tr, ca, te_c, bm["sigma_obs"], bm["field_rms"])["BW_PLE_SENSOR_RECON_PRISM"]
        assert float(np.max(np.abs(r0["pred_nom"][:20] - r1["pred_nom"][:20]))) == 0.0
        assert float(np.max(np.abs(r0["pred_fault"][:20] - r1["pred_fault"][:20]))) == 0.0
        assert float(np.max(np.abs(r0["half_width"] - r1["half_width"]))) == 0.0


def test_05_dashboard_artifact_present() -> None:
    assert FIG_PNG.exists() and FIG_PNG.stat().st_size > 100_000


def test_06_clean_text_and_hygiene_scan() -> None:
    handle_re = re.compile(r"@[a-z][a-z0-9_-]{2,}")
    local_path_re = re.compile(r"[A-Za-z]:\\Users\\")
    for p in list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")):
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Dash in {p.name}"
        if p.name != Path(__file__).name:
            assert not handle_re.search(txt), f"Handle token in {p.name}"
            assert not local_path_re.search(txt), f"Local path in {p.name}"
