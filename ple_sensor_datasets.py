"""Generate & SHA-256 lock the 12-branch sparse-sensor full-field reconstruction datasets.

Per branch (strictly disjoint):
  - N_train = 80 exact 64-node physical PDE solves (strictly for POD/QR sensor placement, MAP prior & rival training)
  - N_cal   = 56 strictly disjoint calibration solves (NEVER seen during training; used strictly for healthy parity
                 threshold calibration & simultaneous 64-node split-conformal tube calibration)
  - N_test  = 40 locked unseen test solves evaluated under BOTH:
                 (1) Nominal sparse sensing (K = 5 noisy sensors = 7.8% of 64 nodes), and
                 (2) Unseen 1-Sensor-Fault stress test (1 of 5 sensors suffers severe drift or dropout; ZERO fault
                     examples ever seen during training or calibration!).
Total exact PDE solves generated = 12 * 160 = 1,920 (all verified <= 1e-12 PDE & 6-equation conservation residual).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ple_sensor_physics import (
    BRANCHES,
    K_SENSORS,
    M_NODES,
    solve_coarse_anchor,
    solve_true_hf,
    verify_all_12_branches,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NPZ_PATH = DATA_DIR / "ple_sensor_12branch_datasets.npz"
MANIFEST_PATH = DATA_DIR / "manifest_ple_sensor_sha256.json"

N_TRAIN = 80
N_CAL = 56
N_TEST = 40


def _sample_split(branch_name: str, n: int, rng: np.random.Generator) -> dict:
    spec = BRANCHES[branch_name]
    theta = rng.uniform(-0.85, 0.85, size=(n, 3))
    z_hid = rng.normal(0.0, 1.0, size=(n, 4))
    z_hid = np.clip(z_hid, -2.5, 2.5)

    u_true = np.zeros((n, M_NODES), dtype=float)
    u_coarse = np.zeros((n, M_NODES), dtype=float)
    max_pde = 0.0
    max_cons = 0.0
    for i in range(n):
        u_true[i], rp, rc = solve_true_hf(branch_name, theta[i], z_hid[i])
        u_coarse[i] = solve_coarse_anchor(branch_name, theta[i])
        max_pde = max(max_pde, rp)
        max_cons = max(max_cons, rc)

    rms = float(np.sqrt(np.mean(u_true ** 2)))
    sigma_obs = spec["noise_rel"] * rms
    noise = rng.normal(0.0, sigma_obs, size=(n, M_NODES))
    return {
        "theta": theta,
        "z_hid": z_hid,
        "u_true": u_true,
        "u_coarse": u_coarse,
        "noise": noise,
        "sigma_obs": sigma_obs,
        "rms": rms,
        "max_pde": max_pde,
        "max_cons": max_cons,
    }


def generate_datasets() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gate = verify_all_12_branches()
    assert all(v["passed_1e12"] for v in gate.values()), "12-branch physics gate failed!"

    t0 = time.perf_counter()
    arrays = {}
    branch_meta = {}

    for bi, (bname, spec) in enumerate(BRANCHES.items()):
        rng_tr = np.random.default_rng(7100 + 89 * bi)
        rng_ca = np.random.default_rng(11300 + 89 * bi)
        rng_te = np.random.default_rng(19700 + 89 * bi)
        rng_fl = np.random.default_rng(27100 + 89 * bi)

        tr = _sample_split(bname, N_TRAIN, rng_tr)
        ca = _sample_split(bname, N_CAL, rng_ca)
        te = _sample_split(bname, N_TEST, rng_te)

        # Locked unseen 1-sensor fault specification per test case (slot in 0..K-1, kind: 0=drift, 1=dropout)
        fault_slot = rng_fl.integers(0, K_SENSORS, size=N_TEST, dtype=np.int64)
        fault_kind = rng_fl.integers(0, 2, size=N_TEST, dtype=np.int64)
        fault_sign = rng_fl.choice(np.array([-1.0, 1.0]), size=N_TEST)

        for tag, d in [("train", tr), ("cal", ca), ("test", te)]:
            arrays[f"{bname}__{tag}_theta"] = d["theta"]
            arrays[f"{bname}__{tag}_z_hid"] = d["z_hid"]
            arrays[f"{bname}__{tag}_u_true"] = d["u_true"]
            arrays[f"{bname}__{tag}_u_coarse"] = d["u_coarse"]
            arrays[f"{bname}__{tag}_noise"] = d["noise"]
        arrays[f"{bname}__test_fault_slot"] = fault_slot
        arrays[f"{bname}__test_fault_kind"] = fault_kind
        arrays[f"{bname}__test_fault_sign"] = fault_sign

        max_pde = max(tr["max_pde"], ca["max_pde"], te["max_pde"])
        max_cons = max(tr["max_cons"], ca["max_cons"], te["max_cons"])
        assert max_pde <= 1e-12 and max_cons <= 1e-12
        branch_meta[bname] = {
            "branch": spec["branch"],
            "unit": spec["unit"],
            "n_train": N_TRAIN,
            "n_cal": N_CAL,
            "n_test": N_TEST,
            "sigma_obs": float(tr["sigma_obs"]),
            "field_rms": float(tr["rms"]),
            "max_pde_res": float(max_pde),
            "max_cons_res": float(max_cons),
        }
        print(
            f"  [{bi+1:2d}/12] {spec['branch']:16s} | PDE={max_pde:.1e} Cons={max_cons:.1e} "
            f"| RMS={tr['rms']:.3f} sig_obs={tr['sigma_obs']:.4f}"
        )

    np.savez_compressed(NPZ_PATH, **arrays)
    sha = hashlib.sha256(NPZ_PATH.read_bytes()).hexdigest()
    manifest = {
        "dataset_file": NPZ_PATH.name,
        "dataset_bytes": int(NPZ_PATH.stat().st_size),
        "dataset_sha256": sha,
        "n_branches": len(BRANCHES),
        "m_nodes": M_NODES,
        "k_sensors": K_SENSORS,
        "sensor_fraction_pct": round(100.0 * K_SENSORS / M_NODES, 2),
        "n_train_per_branch": N_TRAIN,
        "n_cal_per_branch": N_CAL,
        "n_test_per_branch": N_TEST,
        "total_exact_pde_solves": len(BRANCHES) * (N_TRAIN + N_CAL + N_TEST),
        "total_unseen_test_cases": len(BRANCHES) * N_TEST,
        "branches": branch_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {NPZ_PATH.name} ({NPZ_PATH.stat().st_size:,} B, sha256={sha[:16]}...) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    generate_datasets()
