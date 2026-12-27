"""BW-PLE-SENSOR-RECON-PRISM (OP-22B-POD-DEIM-Sensor-PRISM): 12-Branch Sparse-Sensor Full-Field Physics Kernel.

Grand 12-Leg Dodecalogy Capstone covering ALL 12 Physical-Engineering Branches on an M = 64 spatial node grid x in [0, 1]:
  - Known operating setpoint theta_op = [p0, p1, p2] determines:
      (1) exact boundary values u(0) = u_L(theta_op), u(1) = u_R(theta_op),
      (2) fast nominal reduced-order physics anchor u_coarse(theta_op), and
      (3) exact 6-equation linear physical conservation + boundary operator C_cons(theta_op) u = b_cons(theta_op)
          (2 exact Dirichlet BCs + 4 exact control-volume flux/integral balance laws!).
  - Unobserved internal physical disturbance z_hidden = [z0, z1, z2, z3] (localized anomalies, hotspots, boundary-layer
    shifts, unmodeled internal loads) generates a rich, non-uniform, spatially localized exact PDE solution u_true
    that satisfies BOTH the exact 64-node heterogeneous elliptic/advection-diffusion PDE residual <= 1e-13 AND
    the exact 6-equation physical conservation law C_cons(theta_op) u_true = b_cons(theta_op) to <= 1e-13!
  - Only K = 5 noisy physical sensors (7.8% of 64 nodes!) observe u_true at test time, under BOTH:
      (a) Nominal noisy sparse sensing (sigma_obs ~ 0.9% RMS), and
      (b) Unseen single-sensor drift/dropout stress regime (1 of 5 sensors suffers severe drift or dropout!).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from typing import Dict, Tuple

import numpy as np

M_NODES = 64
K_SENSORS = 5
X_GRID = np.linspace(0.0, 1.0, M_NODES, dtype=float)
DX = float(X_GRID[1] - X_GRID[0])

# Four contiguous interior control-volume zones (indices 1..15, 16..31, 32..47, 48..62)
ZONE_SLICES = [(1, 16), (16, 32), (32, 48), (48, 63)]

# Twelve distinct physical-engineering branches with distinct diffusivity profiles, advection/reaction laws,
# and localized high-gradient internal disturbance physics (where uniform grids miss sharp local modes!)
BRANCHES: Dict[str, dict] = {
    "Struct_Beam_BendingField": {
        "branch": "Structural", "unit": "mm",
        "diff_base": 1.10, "adv": 0.00, "react": 0.60, "uL": 0.15, "uR": 0.05,
        "hotspots": (0.14, 0.36, 0.67, 0.88), "widths": (0.055, 0.065, 0.060, 0.055),
        "amp": (1.25, -1.05, 1.15, -0.95), "noise_rel": 0.0085,
    },
    "Aero_Airfoil_CpWake": {
        "branch": "Aero/CFD", "unit": "Cp",
        "diff_base": 0.75, "adv": 1.65, "react": 0.45, "uL": 0.25, "uR": -0.10,
        "hotspots": (0.11, 0.29, 0.58, 0.85), "widths": (0.050, 0.058, 0.068, 0.055),
        "amp": (1.40, -1.10, 0.95, -1.05), "noise_rel": 0.0090,
    },
    "Chem_PlugFlow_ConcTemp": {
        "branch": "Chemical", "unit": "mol/L",
        "diff_base": 0.65, "adv": 1.90, "react": 1.25, "uL": 0.85, "uR": 0.12,
        "hotspots": (0.13, 0.33, 0.61, 0.84), "widths": (0.052, 0.060, 0.062, 0.058),
        "amp": (1.15, 1.10, -1.00, 0.90), "noise_rel": 0.0085,
    },
    "EM_Waveguide_SkinField": {
        "branch": "Electromagnetics", "unit": "A/m",
        "diff_base": 0.90, "adv": 0.25, "react": 2.40, "uL": 0.70, "uR": 0.35,
        "hotspots": (0.10, 0.31, 0.69, 0.90), "widths": (0.048, 0.060, 0.060, 0.048),
        "amp": (1.35, -1.00, 1.05, -1.25), "noise_rel": 0.0090,
    },
    "Nuclear_Core_NeutronFlux": {
        "branch": "Nuclear/Plasma", "unit": "1e13 n/cm2s",
        "diff_base": 1.05, "adv": 0.00, "react": 1.50, "uL": 0.08, "uR": 0.08,
        "hotspots": (0.16, 0.41, 0.60, 0.84), "widths": (0.055, 0.055, 0.055, 0.055),
        "amp": (1.10, -1.35, 1.20, -1.00), "noise_rel": 0.0085,
    },
    "Space_Reentry_ThermalWall": {
        "branch": "Aerospace/Space", "unit": "kK",
        "diff_base": 0.80, "adv": 0.85, "react": 0.95, "uL": 1.10, "uR": 0.22,
        "hotspots": (0.09, 0.27, 0.55, 0.83), "widths": (0.046, 0.058, 0.066, 0.058),
        "amp": (1.45, -0.95, 1.10, -0.90), "noise_rel": 0.0090,
    },
    "Geo_Aquifer_PorePressure": {
        "branch": "Geoseismic", "unit": "MPa",
        "diff_base": 0.95, "adv": 0.40, "react": 0.70, "uL": 0.45, "uR": 0.18,
        "hotspots": (0.15, 0.38, 0.64, 0.87), "widths": (0.058, 0.055, 0.058, 0.054),
        "amp": (1.05, 1.25, -1.15, 1.00), "noise_rel": 0.0085,
    },
    "Robo_FlexLink_StrainField": {
        "branch": "Robotics/Mechatr", "unit": "mstrain",
        "diff_base": 1.20, "adv": 0.15, "react": 0.55, "uL": 0.30, "uR": -0.05,
        "hotspots": (0.12, 0.35, 0.66, 0.89), "widths": (0.050, 0.062, 0.060, 0.052),
        "amp": (1.30, -1.15, 1.05, -1.10), "noise_rel": 0.0090,
    },
    "Mat_Composite_StressField": {
        "branch": "Materials/Fract", "unit": "GPa",
        "diff_base": 0.85, "adv": 0.00, "react": 1.10, "uL": 0.40, "uR": 0.40,
        "hotspots": (0.14, 0.43, 0.57, 0.86), "widths": (0.052, 0.048, 0.048, 0.052),
        "amp": (1.00, 1.40, -1.30, 1.05), "noise_rel": 0.0085,
    },
    "AcoustOpt_Duct_ModalField": {
        "branch": "Acoustics/Optics", "unit": "Pa",
        "diff_base": 0.70, "adv": 0.60, "react": 1.85, "uL": 0.20, "uR": -0.20,
        "hotspots": (0.13, 0.34, 0.63, 0.88), "widths": (0.050, 0.056, 0.056, 0.050),
        "amp": (1.20, -1.25, 1.25, -1.15), "noise_rel": 0.0090,
    },
    "Echem_Cell_PotentialField": {
        "branch": "Electrochem/Bio", "unit": "V",
        "diff_base": 0.78, "adv": 0.55, "react": 1.65, "uL": 0.90, "uR": 0.10,
        "hotspots": (0.10, 0.32, 0.68, 0.90), "widths": (0.047, 0.060, 0.060, 0.047),
        "amp": (1.35, -1.05, 1.15, -1.20), "noise_rel": 0.0085,
    },
    "Therm_FinArray_TempField": {
        "branch": "Thermal/Energy", "unit": "degC",
        "diff_base": 1.00, "adv": 0.70, "react": 1.35, "uL": 0.95, "uR": 0.25,
        "hotspots": (0.11, 0.37, 0.65, 0.86), "widths": (0.052, 0.058, 0.058, 0.052),
        "amp": (1.25, 1.15, -1.10, 1.05), "noise_rel": 0.0085,
    },
}


def assemble_pde_operator(branch_name: str, theta_op: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Assemble exact conservative finite-volume discrete PDE matrix A(theta_op) and nominal RHS rhs0(theta_op).

    Operator on interior nodes i = 1..62:
      -(k_{i+1/2} (u_{i+1} - u_i) - k_{i-1/2} (u_i - u_{i-1})) / dx^2
        + v * (u_{i+1} - u_{i-1}) / (2 dx) + r_i * u_i = f_0(x_i; theta_op)
    Boundary rows i = 0 and i = 63 enforce exact Dirichlet BCs u_0 = u_L, u_63 = u_R.
    """
    spec = BRANCHES[branch_name]
    p0, p1, p2 = float(theta_op[0]), float(theta_op[1]), float(theta_op[2])

    # Spatially varying diffusivity k(x) modulated by operating setpoint p1
    k_node = spec["diff_base"] * (1.0 + 0.25 * p1 * np.sin(np.pi * X_GRID) + 0.15 * np.cos(2.0 * np.pi * X_GRID))
    k_node = np.maximum(k_node, 0.20)
    k_half = 0.5 * (k_node[:-1] + k_node[1:])

    v = spec["adv"] * (1.0 + 0.20 * p2)
    r_node = spec["react"] * (1.0 + 0.20 * p2 * (0.5 + X_GRID))

    A = np.zeros((M_NODES, M_NODES), dtype=float)
    rhs0 = np.zeros(M_NODES, dtype=float)

    u_L = spec["uL"] * (1.0 + 0.35 * p0)
    u_R = spec["uR"] * (1.0 + 0.30 * p1)
    A[0, 0] = 1.0
    rhs0[0] = u_L
    A[M_NODES - 1, M_NODES - 1] = 1.0
    rhs0[M_NODES - 1] = u_R

    inv_dx2 = 1.0 / (DX * DX)
    inv_2dx = 1.0 / (2.0 * DX)
    for i in range(1, M_NODES - 1):
        km = k_half[i - 1]
        kp = k_half[i]
        A[i, i - 1] = -km * inv_dx2 - v * inv_2dx
        A[i, i] = (km + kp) * inv_dx2 + r_node[i]
        A[i, i + 1] = -kp * inv_dx2 + v * inv_2dx

    # Nominal operating source term f_0(x; theta_op)
    f0 = (
        (1.8 + 1.1 * p0) * np.sin(np.pi * X_GRID)
        + (0.9 * p1) * np.sin(2.0 * np.pi * X_GRID)
        + (0.65 * p2) * np.exp(-((X_GRID - 0.5) / 0.22) ** 2)
    )
    rhs0[1:-1] = f0[1:-1]
    return A, rhs0, u_L, u_R


def build_conservation_system(branch_name: str, theta_op: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 6-equation physical conservation + boundary operator C_cons u = b_cons(theta_op).

    Rows 0-1: Exact Dirichlet boundary conditions u[0] = u_L, u[63] = u_R.
    Rows 2-5: Exact 4-zone finite-volume Gauss-Divergence flux + reaction conservation integrals
              sum_{i in Zone_q} (A u)_i * dx = sum_{i in Zone_q} f_0(x_i) * dx  (q = 0, 1, 2, 3),
              which hold IDENTICALLY for ALL self-equilibrating zero-net-zone internal disturbances!
    """
    A, rhs0, u_L, u_R = assemble_pde_operator(branch_name, theta_op)
    C = np.zeros((6, M_NODES), dtype=float)
    b = np.zeros(6, dtype=float)
    C[0, 0] = 1.0
    b[0] = u_L
    C[1, M_NODES - 1] = 1.0
    b[1] = u_R
    for q, (lo, hi) in enumerate(ZONE_SLICES):
        C[2 + q, :] = np.sum(A[lo:hi, :], axis=0) * DX
        b[2 + q] = float(np.sum(rhs0[lo:hi]) * DX)
    return C, b


def _internal_disturbance_source(branch_name: str, z_hidden: np.ndarray) -> np.ndarray:
    """Self-equilibrating localized internal physical disturbance source f_dist(x; z_hidden).

    Each of the 4 localized modes is strictly zero-integral inside each of the 4 control-volume zones
    so that global AND zone-wise conservation C_cons u_true = b_cons(theta_op) holds to machine precision (<= 1e-13),
    while creating sharp, physically localized internal dipoles/hotspots at branch-specific locations!
    """
    spec = BRANCHES[branch_name]
    f_dist = np.zeros(M_NODES, dtype=float)
    for k in range(4):
        xc = spec["hotspots"][k]
        w = spec["widths"][k]
        amp = spec["amp"][k]
        # Asymmetric localized thermal/stress/flux dipole (sharp local peak & trough inside its region!)
        xi = (X_GRID - xc) / w
        mode = np.exp(-0.5 * xi * xi) * (1.0 - 0.65 * xi)
        # Strictly zero out boundaries and project out per-zone mean so sum_{zone} mode = 0 EXACTLY!
        mode[0] = 0.0
        mode[-1] = 0.0
        for lo, hi in ZONE_SLICES:
            mode[lo:hi] -= np.mean(mode[lo:hi])
        # Normalize peak magnitude for consistent physical scale across branches
        mode /= max(float(np.max(np.abs(mode))), 1e-12)
        f_dist += (18.0 * amp * float(z_hidden[k])) * mode
    return f_dist


def solve_true_hf(branch_name: str, theta_op: np.ndarray, z_hidden: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Solve the exact 64-node heterogeneous physical PDE under (theta_op, z_hidden).

    Returns (u_true, pde_rel_residual, cons_max_residual).
    """
    A, rhs0, _uL, _uR = assemble_pde_operator(branch_name, theta_op)
    f_dist = _internal_disturbance_source(branch_name, z_hidden)
    rhs = rhs0.copy()
    rhs[1:-1] += f_dist[1:-1]

    u_true = np.linalg.solve(A, rhs)
    pde_res = float(np.linalg.norm(A @ u_true - rhs) / max(float(np.linalg.norm(rhs)), 1e-12))

    C, b = build_conservation_system(branch_name, theta_op)
    cons_res = float(np.max(np.abs(C @ u_true - b)))
    return u_true, pde_res, cons_res


def solve_coarse_anchor(branch_name: str, theta_op: np.ndarray) -> np.ndarray:
    """Fast nominal physics anchor u_coarse(theta_op): solves the exact known-setpoint PDE with z_hidden = 0!

    Uses ONLY the known operating setpoint theta_op (ZERO access to hidden internal disturbance z_hidden or sensors).
    """
    A, rhs0, _uL, _uR = assemble_pde_operator(branch_name, theta_op)
    return np.linalg.solve(A, rhs0)


def conservation_residual(branch_name: str, theta_op: np.ndarray, u_pred: np.ndarray) -> float:
    """Compute exact L_inf violation of all 6 physical conservation + Dirichlet boundary equations."""
    C, b = build_conservation_system(branch_name, theta_op)
    return float(np.max(np.abs(C @ u_pred - b)))


def _sobolev_h1_factor() -> np.ndarray:
    """Cholesky factor L of smooth inverse-Helmholtz Sobolev H^1 covariance S = (I - h1_alpha * D_xx)^{-1}.

    Distributes exact conservation corrections smoothly across the physical field without creating local kinks
    at finite-volume control-volume interfaces!
    """
    H = np.eye(M_NODES, dtype=float)
    alpha_h1 = 14.0
    for i in range(1, M_NODES - 1):
        H[i, i] += 2.0 * alpha_h1
        H[i, i - 1] -= alpha_h1
        H[i, i + 1] -= alpha_h1
    # Keep boundary nodes decoupled so Dirichlet BC projection is purely exact at x=0 and x=1
    H[0, :] = 0.0; H[:, 0] = 0.0; H[0, 0] = 1.0
    H[-1, :] = 0.0; H[:, -1] = 0.0; H[-1, -1] = 1.0
    S = np.linalg.inv(H)
    return np.linalg.cholesky(0.5 * (S + S.T))


_H1_L = _sobolev_h1_factor()


def project_exact_conservation(branch_name: str, theta_op: np.ndarray, u_raw: np.ndarray) -> np.ndarray:
    """Exact minimum-Sobolev-H^1-energy orthogonal projection onto {u : C_cons u = b_cons(theta_op)}.

    Uses smooth Sobolev H^1 metric M = (L L^T)^{-1} with thin-QR factorization of (C L)^T plus 2-step iterative
    refinement to achieve machine-precision conservation & boundary enforcement (~1e-14 << 1e-12) without
    introducing finite-volume interface kinks!
    """
    C, b = build_conservation_system(branch_name, theta_op)
    row_s = np.maximum(np.linalg.norm(C, axis=1), 1e-12)
    Cs = C / row_s[:, None]
    bs = b / row_s
    CL = Cs @ _H1_L
    Q, R = np.linalg.qr(CL.T, mode="reduced")  # CL.T = Q @ R -> CL = R.T @ Q.T
    u = u_raw.astype(float).copy()
    for _ in range(2):
        res = Cs @ u - bs
        y = np.linalg.solve(R.T, res)
        u = u - _H1_L @ (Q @ y)
    return u


def verify_all_12_branches() -> Dict[str, dict]:
    """Live verification gate confirming exact PDE & 6-equation conservation residuals <= 1e-12 across all 12 branches."""
    gate = {}
    rng = np.random.default_rng(202612)
    for bname, spec in BRANCHES.items():
        t0 = time.perf_counter()
        max_pde = 0.0
        max_cons = 0.0
        max_proj = 0.0
        for _ in range(5):
            th = rng.uniform(-0.8, 0.8, size=3)
            zh = rng.normal(0.0, 1.0, size=4)
            u_true, r_pde, r_cons = solve_true_hf(bname, th, zh)
            # Test exact projection on noisy perturbed field
            u_proj = project_exact_conservation(bname, th, u_true + rng.normal(0.0, 0.25, size=M_NODES))
            r_proj = conservation_residual(bname, th, u_proj)
            max_pde = max(max_pde, r_pde)
            max_cons = max(max_cons, r_cons)
            max_proj = max(max_proj, r_proj)
        ms = (time.perf_counter() - t0) * 1000.0
        gate[bname] = {
            "branch": spec["branch"],
            "unit": spec["unit"],
            "max_pde_res": max_pde,
            "max_cons_res": max_cons,
            "max_proj_res": max_proj,
            "max_err": max(max_pde, max_cons, max_proj),
            "passed_1e12": max(max_pde, max_cons, max_proj) <= 1e-12,
            "verify_ms": ms,
        }
    return gate


if __name__ == "__main__":
    g = verify_all_12_branches()
    for k, v in g.items():
        print(
            f"  {v['branch']:16s} | {k:28s} | PDE={v['max_pde_res']:.2e} "
            f"| Cons={v['max_cons_res']:.2e} | Proj={v['max_proj_res']:.2e} | PASS={v['passed_1e12']}"
        )
    assert all(v["passed_1e12"] for v in g.values()), "12-branch gate failed!"
    print(f"ALL 12/12 BRANCHES PASSED <= 1e-12 (max_err={max(v['max_err'] for v in g.values()):.2e})")
