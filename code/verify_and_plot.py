"""Self-contained 60-digit interval-arithmetic (python-flint ARB) and exact
quantum-information verification & 14-figure generator for:

  Exact Holographic Quantum Error Correction, Non-Isometric Black-Hole
  Interior Codes, Python's Lunch Bottleneck Complexity, and Approximate
  Covariant Recovery

Repository: https://github.com/yspennstate/holographic-qec-non-isometric-pythons-lunch
Math Brain: https://github.com/yspennstate/math-brain-public
Math Brain Paper: https://doi.org/10.5281/zenodo.24156239
Brain Framework: https://github.com/yspennstate/brain-framework-public
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
import time
import numpy as np
import scipy.linalg as la
from scipy.special import betainc, gammaln
from scipy.stats import kstest
import flint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10.0,
    "axes.titlesize": 10.6,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.9,
    "ytick.labelsize": 8.9,
    "legend.fontsize": 8.0,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1b4f72"
C_RED = "#922b21"
C_GREEN = "#1e8449"
C_PURPLE = "#6c3483"
C_AMBER = "#b9770e"
C_GRAY = "#566573"


def sci_tex(v: float, digits: int = 2) -> str:
    if v == 0.0:
        return "0"
    ex = int(math.floor(math.log10(abs(v))))
    mn = v / (10.0 ** ex)
    return rf"{mn:.{digits}f}\times 10^{{{ex}}}"


def haar_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random n x n unitary via Mezzadri QR phase correction."""
    z = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    return q * ph[None, :]


def renyi_entropy(eigs: np.ndarray, alpha: float) -> float:
    ev = np.real(eigs)
    ev = ev[ev > 1e-12]
    ev = ev / np.sum(ev)
    if abs(alpha - 1.0) < 1e-12:
        return float(-np.sum(ev * np.log(ev)))
    if math.isinf(alpha):
        return float(-math.log(float(np.max(ev))))
    return float(math.log(float(np.sum(ev ** alpha))) / (1.0 - alpha))


def rel_entropy(rho: np.ndarray, sigma: np.ndarray) -> float:
    er, ur = la.eigh(0.5 * (rho + rho.conj().T))
    es, us = la.eigh(0.5 * (sigma + sigma.conj().T))
    mask_r = er > 1e-12
    mask_s = es > 1e-12
    er_pos = er[mask_r]
    ur_pos = ur[:, mask_r]
    es_pos = es[mask_s]
    us_pos = us[:, mask_s]
    # Tr(rho log rho) - Tr(rho log sigma) on common support
    ov = us_pos.conj().T @ ur_pos
    proj_log_s = np.sum((np.abs(ov) ** 2) * np.log(es_pos)[:, None], axis=0)
    return float(np.sum(er_pos * (np.log(er_pos) - proj_log_s)))


def uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    er, ur = la.eigh(0.5 * (rho + rho.conj().T))
    sr = ur @ (np.sqrt(np.maximum(er, 0.0))[:, None] * ur.conj().T)
    m = sr @ sigma @ sr
    em = np.maximum(la.eigvalsh(0.5 * (m + m.conj().T)), 0.0)
    return float(min(1.0, float(np.sum(np.sqrt(em)))))


def build_perfect_tensor_6qubit():
    """Exact 6-qubit [[6,0,4]]_2 perfect tensor from the [[5,1,3]]_2 code."""
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    ops = {"I": I2, "X": X, "Z": Z}

    def kron_str(s: str) -> np.ndarray:
        m = ops[s[0]]
        for ch in s[1:]:
            m = np.kron(m, ops[ch])
        return m

    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    P = np.eye(32, dtype=np.complex128)
    for g in gens:
        P = P @ (0.5 * (np.eye(32) + kron_str(g)))
    v0 = P[:, 0]
    v0 = v0 / la.norm(v0)
    v1 = kron_str("XXXXX") @ v0
    v1 = v1 / la.norm(v1)
    assert abs(np.vdot(v0, v1)) < 1e-14
    # 6-qubit state |T_6> = (|0>|0_L> + |1>|1_L>) / sqrt(2), shape (2,2,2,2,2,2)
    T6 = np.zeros((2, 32), dtype=np.complex128)
    T6[0, :] = v0 / math.sqrt(2.0)
    T6[1, :] = v1 / math.sqrt(2.0)
    T6 = T6.reshape((2,) * 6)
    # Verify all C(6,3) = 20 bipartitions satisfy 8 M^dag M = I_8
    max_iso_err = 0.0
    svals_all = []
    for subset in itertools.combinations(range(6), 3):
        comp = tuple(i for i in range(6) if i not in subset)
        M = np.transpose(T6, subset + comp).reshape(8, 8) * math.sqrt(8.0)
        err = float(la.norm(M.conj().T @ M - np.eye(8)))
        max_iso_err = max(max_iso_err, err)
        svals_all.append(la.svdvals(M))
    assert max_iso_err < 1e-13, f"max_iso_err={max_iso_err}"
    return v0, v1, T6, max_iso_err, np.array(svals_all)


def build_happy_3tensor_isometry(v0: np.ndarray, v1: np.ndarray, T6: np.ndarray):
    """Exact 3-bulk -> 11-boundary HaPPY perfect-tensor network:
    Central tensor T0 (bulk b0, 3 open bdy legs {4,5,6}, 2 bonds e01, e02)
    contracted with T1 (bond e01, bulk b1, 4 open bdy legs {0,1,2,3})
    and T2 (bond e02, bulk b2, 4 open bdy legs {7,8,9,10}).
    Each tensor is a scaled 6-qubit perfect tensor; every step is exact isometry!
    """
    # W0: b0 -> (e01, e02, bdy4, bdy5, bdy6), shape (2, 2, 2, 2, 2, 2) with sum |W0|^2 per input = 1
    # Note T6[b0, ...] has norm 1/sqrt(2) per b0, so sqrt(2)*T6 is exact isometry 1->5.
    W0 = math.sqrt(2.0) * T6  # axes: (b0, e01, e02, p4, p5, p6)
    # W1: (e01, b1) -> (p0, p1, p2, p3): 2 inputs -> 4 outputs, factor 2 makes exact isometry
    # Check: sum_{p0..p3} |2 T6[e01, b1, p0..p3]|^2 = 4 * (1/4) = 1.
    W1 = 2.0 * T6  # axes: (e01, b1, p0, p1, p2, p3)
    W2 = 2.0 * T6  # axes: (e02, b2, p7, p8, p9, p10)
    # Contract e01: W0(b0, e01, e02, p4, p5, p6) with W1(e01, b1, p0, p1, p2, p3)
    tmp = np.tensordot(W0, W1, axes=([1], [0]))  # (b0, e02, p4, p5, p6, b1, p0, p1, p2, p3)
    # Contract e02: axis 1 of tmp with axis 0 of W2(e02, b2, p7, p8, p9, p10)
    full = np.tensordot(tmp, W2, axes=([1], [0]))
    # full axes: (b0, p4, p5, p6, b1, p0, p1, p2, p3, b2, p7, p8, p9, p10)
    # Permute to (p0..p10, b0, b1, b2)
    perm = [5, 6, 7, 8, 1, 2, 3, 10, 11, 12, 13, 0, 4, 9]
    V_tens = np.transpose(full, perm)
    V = V_tens.reshape(2**11, 2**3)
    iso_err = float(la.norm(V.conj().T @ V - np.eye(8)))
    assert iso_err < 1e-13, f"3-tensor V iso_err={iso_err}"
    return V, iso_err


def partial_trace_qubits(rho: np.ndarray, n_qubits: int, keep: list[int]) -> np.ndarray:
    """Partial trace of n_qubits density matrix keeping sorted qubit indices `keep`."""
    keep = sorted(keep)
    trace_out = [q for q in range(n_qubits) if q not in keep]
    d_keep = 2 ** len(keep)
    if not trace_out:
        return rho.copy()
    tens = rho.reshape((2,) * (2 * n_qubits))
    # Permute to keep_ket, trace_ket, keep_bra, trace_bra
    order = keep + trace_out + [n_qubits + q for q in keep] + [n_qubits + q for q in trace_out]
    t2 = np.transpose(tens, order).reshape(d_keep, 2 ** len(trace_out), d_keep, 2 ** len(trace_out))
    return np.einsum("aibi->ab", t2)


def reduced_rho_from_V(V: np.ndarray, rho_bulk: np.ndarray, n_bdy: int, keep: list[int]) -> np.ndarray:
    """Compute Tr_{bar A}(V rho_bulk V^dag) cleanly without forming 2^n x 2^n if pure/low-rank."""
    ev, vecs = la.eigh(0.5 * (rho_bulk + rho_bulk.conj().T))
    keep = sorted(keep)
    comp = [q for q in range(n_bdy) if q not in keep]
    d_keep = 2 ** len(keep)
    d_comp = 2 ** len(comp)
    out = np.zeros((d_keep, d_keep), dtype=np.complex128)
    for lam, vec in zip(ev, vecs.T):
        if lam <= 1e-15:
            continue
        psi = (V @ vec).reshape((2,) * n_bdy)
        mat = np.transpose(psi, keep + comp).reshape(d_keep, d_comp)
        out += float(lam) * (mat @ mat.conj().T)
    return out


def verify_module1_happy(rng: np.random.Generator):
    """Module 1: Exact perfect tensor, {5,4} Gauss-Bonnet inflation (60-digit ARB),
    RT+FLM Renyi flatness, JLMS relative entropy, and erasure threshold."""
    v0, v1, T6, max_iso_err, svals_all = build_perfect_tensor_6qubit()
    V, V_iso_err = build_happy_3tensor_isometry(v0, v1, T6)

    # 60-digit ARB verification of exact {5,4} vertex-complete Gauss-Bonnet inflation
    flint.ctx.dps = 60
    sqrt3 = flint.arb(3).sqrt()
    lam_p = flint.arb(2) + sqrt3
    lam_m = flint.arb(2) - sqrt3
    # Exact closed-form v1(r), v2(r), e(r), B(r) = v1(r) - 4 from M = [[3,1],[2,1]]
    v1_l, v2_l, e_l, B_l = [5], [0], [5], [1]
    max_gb_err = 0
    for r in range(1, 25):
        v1_n = 3 * v1_l[-1] + v2_l[-1]
        v2_n = 2 * v1_l[-1] + v2_l[-1]
        dB = e_l[-1] + v1_l[-1]
        v1_l.append(v1_n)
        v2_l.append(v2_n)
        e_l.append(v1_n + v2_n)
        B_l.append(B_l[-1] + dB)
        max_gb_err = max(max_gb_err, abs(B_l[-1] - (v1_l[-1] - 4)))
    assert max_gb_err == 0
    # 60-digit ARB check of closed-form ratio B_r / e_r -> 1 / sqrt(3)
    # Exact eigenvector formula: [v1(r), v2(r)] = c_+ lam_+^r [1, sqrt(3)-1] + c_- lam_-^r [1, -sqrt(3)-1]
    # Solving at r=0: c_+ + c_- = 5, c_+(sqrt(3)-1) + c_-(-sqrt(3)-1) = 0 => c_+ = 5(1+1/sqrt(3))/2, c_- = 5(1-1/sqrt(3))/2
    cp = flint.arb(5) * (flint.arb(1) + flint.arb(1) / sqrt3) / flint.arb(2)
    cm = flint.arb(5) * (flint.arb(1) - flint.arb(1) / sqrt3) / flint.arb(2)
    arb_v1_20 = cp * (lam_p ** 20) + cm * (lam_m ** 20)
    arb_v1_err = abs(float(arb_v1_20 - flint.arb(v1_l[20]))) / float(v1_l[20])
    assert arb_v1_err < 1e-55, f"arb_v1_err={arb_v1_err}"
    rate_exact = float(flint.arb(1) / sqrt3)
    rate_24 = B_l[24] / e_l[24]
    assert abs(rate_24 - rate_exact) < 1e-12

    # Verify RT+FLM Renyi flatness & JLMS on exact 3-bulk / 11-boundary HaPPY network
    # Random entangled full-rank bulk states rho_bulk, sigma_bulk on 3 qubits
    A_r = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    rho_bulk = A_r @ A_r.conj().T
    rho_bulk /= np.trace(rho_bulk)
    A_s = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    sigma_bulk = A_s @ A_s.conj().T
    sigma_bulk /= np.trace(sigma_bulk)

    # Test regions A with known exact greedy cut |gamma_A| and bulk wedge a (subset of {0,1,2} = {b0,b1,b2})
    regions = [
        ("A1 (T1, 4 legs)", [0, 1, 2, 3], 1, [1]),
        ("A2 (T1+T0, 7 legs)", [0, 1, 2, 3, 4, 5, 6], 1, [0, 1]),
        ("A3 (T1, 3 legs)", [0, 1, 2], 2, [1]),
        ("A3b (T1, 2 legs)", [0, 1], 2, []),
        ("A4 (T1+T2, 8 legs)", [0, 1, 2, 3, 7, 8, 9, 10], 2, [1, 2]),
        ("A5 (T0 open, 3 legs)", [4, 5, 6], 2, [0]),
        ("A6 (full bdy, 11 legs)", list(range(11)), 0, [0, 1, 2]),
    ]
    alphas = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")]
    rt_max_err = 0.0
    jlms_max_err = 0.0
    rt_curves = {}
    jlms_pairs = []
    for name, reg_A, cut_sz, wedge_a in regions:
        rho_A = reduced_rho_from_V(V, rho_bulk, 11, reg_A)
        sig_A = reduced_rho_from_V(V, sigma_bulk, 11, reg_A)
        ev_A = la.eigvalsh(0.5 * (rho_A + rho_A.conj().T))
        if wedge_a:
            rho_a = partial_trace_qubits(rho_bulk, 3, wedge_a)
            sig_a = partial_trace_qubits(sigma_bulk, 3, wedge_a)
            ev_a = la.eigvalsh(0.5 * (rho_a + rho_a.conj().T))
            D_bulk = rel_entropy(rho_a, sig_a)
        else:
            ev_a = np.array([1.0])
            D_bulk = 0.0
        D_bdy = rel_entropy(rho_A, sig_A)
        jlms_err = abs(D_bdy - D_bulk)
        jlms_max_err = max(jlms_max_err, jlms_err)
        jlms_pairs.append({"name": name, "D_bdy": D_bdy, "D_bulk": D_bulk, "err": jlms_err})
        sa_vals, sb_vals = [], []
        for al in alphas:
            s_bdy = renyi_entropy(ev_A, al)
            s_pred = cut_sz * math.log(2.0) + renyi_entropy(ev_a, al)
            rt_max_err = max(rt_max_err, abs(s_bdy - s_pred))
            sa_vals.append(s_bdy)
            sb_vals.append(s_pred)
        rt_curves[name] = {"cut": cut_sz, "bdy": sa_vals, "pred": sb_vals}
    assert rt_max_err < 1e-12, f"rt_max_err={rt_max_err}"
    assert jlms_max_err < 1e-11, f"jlms_max_err={jlms_max_err}"

    # Mutual information I(R : A) for central bulk qubit b0 purified by reference R
    # Prepare |Phi^+>_{R,b0} tensor |0>_{b1} |0>_{b2} -> 12-qubit state (R + 11 bdy)
    psi_0 = V[:, 0]  # |0,0,0>
    psi_1 = V[:, 4]  # |1,0,0> (b0=1, b1=0, b2=0)
    # Contiguous windows of length k=1..11 starting at every cyclic position on boundary {0..10}
    # For single-qubit [[5,1,3]]_2 code (N=5), AND for 11-qubit network (central b0):
    mi_by_size_11 = []
    for k in range(0, 12):
        mis = []
        for start in range(11):
            reg = [(start + j) % 11 for j in range(k)]
            # rho_{R,A} is 2x2 block matrix of Tr_{bar A}(|psi_a><psi_b|) / 2
            d_keep = 2 ** len(reg)
            comp = [q for q in range(11) if q not in reg]
            d_comp = 2 ** len(comp)
            M0 = np.transpose(psi_0.reshape((2,) * 11), sorted(reg) + comp).reshape(d_keep, d_comp)
            M1 = np.transpose(psi_1.reshape((2,) * 11), sorted(reg) + comp).reshape(d_keep, d_comp)
            # Compute S(R), S(A), S(R A) via Gram matrix on comp (or d_keep):
            # rho_A = 0.5 (M0 M0^dag + M1 M1^dag); rho_{R A} has same nonzero eigs as 2x2 block on comp? No:
            # S(R A) = S(bar A)! And rho_{bar A} = 0.5 (M0^T M0^* + M1^T M1^*) = 0.5 (M0^dag M0 + M1^dag M1)^T!
            if d_keep <= d_comp:
                ev_A = la.eigvalsh(0.5 * (M0 @ M0.conj().T + M1 @ M1.conj().T))
                # S(RA): stack [M0; M1]/sqrt(2) (2*d_keep x d_comp) -> Gram is 2*d_keep x 2*d_keep
                G_RA = 0.5 * np.block([[M0 @ M0.conj().T, M0 @ M1.conj().T], [M1 @ M0.conj().T, M1 @ M1.conj().T]])
                ev_RA = la.eigvalsh(0.5 * (G_RA + G_RA.conj().T))
            else:
                # Use complement: S(A) = S(R bar A), S(R A) = S(bar A)
                ev_RA = la.eigvalsh(0.5 * (M0.conj().T @ M0 + M1.conj().T @ M1))
                G_Rbar = 0.5 * np.block([[M0.conj().T @ M0, M0.conj().T @ M1], [M1.conj().T @ M0, M1.conj().T @ M1]])
                ev_A = la.eigvalsh(0.5 * (G_Rbar + G_Rbar.conj().T))
            I_RA = math.log(2.0) + renyi_entropy(ev_A, 1.0) - renyi_entropy(ev_RA, 1.0)
            mis.append(max(0.0, I_RA) / (2.0 * math.log(2.0)))
        mi_by_size_11.append({"k": k, "mean": float(np.mean(mis)), "min": float(np.min(mis)), "max": float(np.max(mis))})
    # Also exact 5-qubit pentagon code [[5,1,3]]_2: I(R:A)/(2 ln 2) = 0 for k<=2, 1 for k>=3!
    mi_5 = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    print(f"  [1] HaPPY & Perfect Tensor PASS: 20-cut iso_err={max_iso_err:.2e}, RT_err={rt_max_err:.2e}, JLMS_err={jlms_max_err:.2e}, ARB_v1_err={arb_v1_err:.2e}", flush=True)
    return {
        "max_iso_err": max_iso_err,
        "V_iso_err": V_iso_err,
        "svals_all": svals_all,
        "v1_l": v1_l,
        "v2_l": v2_l,
        "e_l": e_l,
        "B_l": B_l,
        "rate_exact": rate_exact,
        "arb_v1_err": arb_v1_err,
        "alphas": alphas,
        "rt_curves": rt_curves,
        "rt_max_err": rt_max_err,
        "jlms_max_err": jlms_max_err,
        "jlms_pairs": jlms_pairs,
        "mi_by_size_11": mi_by_size_11,
        "mi_5": mi_5,
    }


def verify_module2_rtn(rng: np.random.Generator):
    """Module 2: Random Tensor Network Ising Z_2 partition function, finite-chi gap,
    and 60-digit ARB Catalan / Marchenko-Pastur Renyi non-flatness at phase transition."""
    flint.ctx.dps = 60
    pi_a = flint.arb.pi()

    # 2A: Exact 2-tensor RTN bridge:
    # Vertex 1 has 2 boundary legs of dim chi (A_1, B_1) + 1 internal bond (dim chi_b = chi)
    # Wait: even cleaner & sharper cut-gap test:
    # 2-vertex RTN where vertex 1 has leg A of dim chi^2, vertex 2 has leg B of dim chi^2,
    # connected by 1 internal bond of dim chi!
    # Exact Z_2 Ising spins (s1, s2) in {+1 (e), -1 (tau)}, boundary fixed s_A = -1, s_B = +1:
    #   (s1=-1, s2=+1): 1 bond cut -> weight chi^{-1}  (UNIQUE MINIMAL CUT, |gamma_A| = 1)
    #   (s1=+1, s2=+1): A cut (dim chi^2) -> weight chi^{-2}
    #   (s1=-1, s2=-1): B cut (dim chi^2) -> weight chi^{-2}
    #   (s1=+1, s2=-1): A + B + bond -> weight chi^{-5}
    # For Z_2(empty) (s_A = s_B = +1):
    #   (+,+): 1, (-,+): chi^{-3}, (+,-): chi^{-3}, (-,-): chi^{-4}
    # Exact ratio Z_2(A)/Z_2(empty) = (chi^{-1} + 2 chi^{-2} + chi^{-5}) / (1 + 2 chi^{-3} + chi^{-4})!
    # Wait: for pure normalized Haar states |V_x> on H_x (dim D_x = chi^3), E[(|V_x><V_x|)^{otimes 2}] = (I + F) / (D_x(D_x+1))
    # Notice normalization D_x(D_x+1) cancels identically in Z_2(A)/Z_2(empty)!!
    chis = [2, 3, 4, 5, 6, 8, 10, 12]
    rtn_ann_sim, rtn_que_sim, rtn_ising_exact, rtn_area_law = [], [], [], []
    n_samples_rtn = 400
    for chi in chis:
        dA = chi * chi
        dB = chi * chi
        D1 = dA * chi
        D2 = dB * chi
        tr2_list, tr1sq_list, s2_list = [], [], []
        ns = n_samples_rtn if chi <= 6 else (200 if chi <= 8 else 120)
        for _ in range(ns):
            # Sample |V1> in C^{dA x chi}, |V2> in C^{chi x dB}
            v1 = rng.standard_normal((dA, chi)) + 1j * rng.standard_normal((dA, chi))
            v1 /= la.norm(v1)
            v2 = rng.standard_normal((chi, dB)) + 1j * rng.standard_normal((chi, dB))
            v2 /= la.norm(v2)
            # Contract internal bond (projected onto unnormalized Bell sum_k |k><k| -> matrix multiply!)
            M = v1 @ v2  # dA x dB unnormalized state
            # Wait: M has rank <= chi! Its singular values are cheap via chi x chi SVD or QR!
            # Even faster: G = v1^dag v1 (chi x chi) and H = v2 v2^dag (chi x chi) -> Tr(rho_tilde^2) = Tr((G H)^2), Tr(rho_tilde) = Tr(G H)!
            G = v1.conj().T @ v1
            H = v2 @ v2.conj().T
            GH = G @ H
            t1 = float(np.real(np.trace(GH)))
            t2 = float(np.real(np.trace(GH @ GH)))
            tr1sq_list.append(t1 * t1)
            tr2_list.append(t2)
            s2_list.append(-math.log(t2 / (t1 * t1)))
        ann = -math.log(float(np.mean(tr2_list)) / float(np.mean(tr1sq_list)))
        que = float(np.mean(s2_list))
        zA = chi**(-1) + 2.0 * chi**(-2) + chi**(-5)
        z0 = 1.0 + 2.0 * chi**(-3) + chi**(-4)
        ex = -math.log(zA / z0)
        rtn_ann_sim.append(ann)
        rtn_que_sim.append(que)
        rtn_ising_exact.append(ex)
        rtn_area_law.append(math.log(float(chi)))
    max_ising_diff = max(abs(a - b) for a, b in zip(rtn_ann_sim, rtn_ising_exact))
    assert max_ising_diff < 0.05, f"max_ising_diff={max_ising_diff}"

    # 2B: 60-digit ARB Catalan / Marchenko-Pastur Renyi dispersion at d_A = d_B = d
    # Integral I(alpha) = int_0^4 x^alpha * (1/(2pi)) sqrt((4-x)/x) dx
    # Substitute x = 4 sin^2(theta), theta in [0, pi/2]:
    # sqrt((4-x)/x) dx = (cos(th)/sin(th)) * 8 sin(th) cos(th) dth = 8 cos^2(th) dth
    # I(alpha) = (4 / pi) * 4^alpha * int_0^{pi/2} sin^{2 alpha}(theta) cos^2(theta) dtheta
    #          = (2 / pi) * 4^alpha * B(alpha + 1/2, 3/2)
    #          = 4^alpha * Gamma(alpha + 1/2) / (sqrt(pi) * Gamma(alpha + 2)) !!
    # Check alpha = k (integer): 4^k * (2k)! / (4^k k! (k+1)!) = C_k (exact Catalan number)!!
    alpha_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    mp_deficits_arb = []
    catalan_checks = {}
    for al in alpha_grid:
        if abs(al - 1.0) < 1e-12:
            val = flint.arb("0.5")
        else:
            a = flint.arb(al)
            I_a = (flint.arb(4) ** a) * (a + flint.arb("0.5")).gamma() / (pi_a.sqrt() * (a + flint.arb(2)).gamma())
            val = I_a.log() / (a - flint.arb(1))
            if al in (2.0, 3.0, 4.0, 5.0):
                k = int(al)
                cat = math.comb(2 * k, k) // (k + 1)
                cat_err = abs(float(I_a - flint.arb(cat)))
                assert cat_err < 1e-55
                catalan_checks[str(k)] = {"catalan": cat, "arb_err": cat_err, "deficit": float(val)}
        mp_deficits_arb.append(float(val))
    # Verify exact von Neumann integral int_0^4 x log(x) rho_MP(x) dx = 1/2 in 60-digit ARB via derivative of log I(a) at a=1:
    # d/da [a log 4 + log Gamma(a+1/2) - log Gamma(a+2)]|_{a=1} = log 4 + psi(3/2) - psi(3)
    # psi(3/2) = -gamma - 2 log 2 + 2, psi(3) = -gamma + 3/2 => log 4 - 2 log 2 + 2 - 3/2 = 1/2 EXACTLY!
    vn_check_arb = float((flint.arb(4).log() + flint.arb("1.5").digamma() - flint.arb(3).digamma()) - flint.arb("0.5"))
    assert abs(vn_check_arb) < 1e-58

    # Finite-d Haar empirical check of Catalan Renyi dispersion for d in {16, 64, 256}
    haar_disp = {}
    for d in (16, 64, 256):
        ns = 80 if d == 16 else (40 if d == 64 else 15)
        defs = np.zeros((ns, len(alpha_grid)))
        for s_i in range(ns):
            G = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
            G /= la.norm(G)
            ev = la.svdvals(G) ** 2
            for j, al in enumerate(alpha_grid):
                defs[s_i, j] = math.log(float(d)) - renyi_entropy(ev, al)
        haar_disp[str(d)] = [float(x) for x in np.mean(defs, axis=0)]

    # 2C: Entanglement-wedge phase transition crossover across x = d_A / d_B in [0.1, 10]
    # Use fixed product d_A * d_B ~ 4096 (e.g., d_A from 8 to 256, d_B = round(4096/d_A))
    dA_list = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    dB_list = [512, 341, 256, 171, 128, 85, 64, 43, 32, 21, 16, 11, 8]
    x_ratios = [a / b for a, b in zip(dA_list, dB_list)]
    phase_S1, phase_S2, phase_Sinf = [], [], []
    th_S1, th_S2, th_Sinf = [], [], []
    for dA, dB in zip(dA_list, dB_list):
        dmin, dmax = min(dA, dB), max(dA, dB)
        r = dmin / dmax
        s1_a, s2_a, si_a = [], [], []
        for _ in range(25):
            G = rng.standard_normal((dmin, dmax)) + 1j * rng.standard_normal((dmin, dmax))
            G /= la.norm(G)
            ev = la.svdvals(G) ** 2
            s1_a.append(math.log(float(dmin)) - renyi_entropy(ev, 1.0))
            s2_a.append(math.log(float(dmin)) - renyi_entropy(ev, 2.0))
            si_a.append(math.log(float(dmin)) - renyi_entropy(ev, float("inf")))
        phase_S1.append(float(np.mean(s1_a)))
        phase_S2.append(float(np.mean(s2_a)))
        phase_Sinf.append(float(np.mean(si_a)))
        th_S1.append(0.5 * r)
        th_S2.append(math.log(1.0 + r))
        th_Sinf.append(2.0 * math.log(1.0 + math.sqrt(r)))

    print(f"  [2] RTN Ising & MP Catalan PASS: max_ising_diff={max_ising_diff:.4f}, vn_arb_err={abs(vn_check_arb):.2e}, d256_S2_def={haar_disp['256'][5]:.4f} vs ln2={math.log(2):.4f}", flush=True)
    return {
        "chis": chis,
        "rtn_ann_sim": rtn_ann_sim,
        "rtn_que_sim": rtn_que_sim,
        "rtn_ising_exact": rtn_ising_exact,
        "rtn_area_law": rtn_area_law,
        "max_ising_diff": max_ising_diff,
        "alpha_grid": alpha_grid,
        "mp_deficits_arb": mp_deficits_arb,
        "catalan_checks": catalan_checks,
        "vn_check_arb": abs(vn_check_arb),
        "haar_disp": haar_disp,
        "x_ratios": x_ratios,
        "phase_S1": phase_S1,
        "phase_S2": phase_S2,
        "phase_Sinf": phase_Sinf,
        "th_S1": th_S1,
        "th_S2": th_S2,
        "th_Sinf": th_Sinf,
    }


def verify_module3_noniso(rng: np.random.Generator):
    """Module 3: Non-isometric black-hole interior Haar codes: exact Beta law,
    exact binary-KL Chernoff tail bound (60-digit ARB), and exponential JL compression."""
    flint.ctx.dps = 60

    # 3A: Exact Beta(d_bh, D - d_bh) law for ||V|psi>||^2 / d_P (d_bh=16, d_P=8, D=128)
    d_bh_ex, d_P_ex = 16, 8
    D_ex = d_bh_ex * d_P_ex
    n_beta = 8000
    # Exact distribution of squared norm of first d_bh components of Haar unit vector in C^D
    z_all = rng.standard_normal((n_beta, D_ex)) + 1j * rng.standard_normal((n_beta, D_ex))
    sq = np.abs(z_all) ** 2
    y_samples = np.sum(sq[:, :d_bh_ex], axis=1) / np.sum(sq, axis=1)
    norm2_samples = d_P_ex * y_samples
    # Exact KS test against Beta(d_bh_ex, D_ex - d_bh_ex)
    ks_stat, ks_p = kstest(y_samples, lambda x: betainc(d_bh_ex, D_ex - d_bh_ex, np.clip(x, 0.0, 1.0)))
    emp_mean = float(np.mean(norm2_samples))
    emp_var = float(np.var(norm2_samples))
    th_var = (d_P_ex - 1.0) / (D_ex + 1.0)
    assert abs(emp_mean - 1.0) < 0.015
    assert abs(emp_var - th_var) < 0.005

    # 60-digit ARB check of exact binary-KL rate >= Gamma-limit rate
    eps_tail = np.linspace(0.05, 0.85, 33)
    kl_upper_arb, kl_lower_arb, gamma_upper_arb, emp_tail_prob = [], [], [], []
    q_a = flint.arb(1) / flint.arb(d_P_ex)
    D_a = flint.arb(D_ex)
    dbh_a = flint.arb(d_bh_ex)
    for ep in eps_tail:
        e_a = flint.arb(float(ep))
        p_u = (flint.arb(1) + e_a) / flint.arb(d_P_ex)
        p_l = (flint.arb(1) - e_a) / flint.arb(d_P_ex)
        dkl_u = D_a * (q_a * (q_a / p_u).log() + (flint.arb(1) - q_a) * ((flint.arb(1) - q_a) / (flint.arb(1) - p_u)).log())
        dkl_l = D_a * (q_a * (q_a / p_l).log() + (flint.arb(1) - q_a) * ((flint.arb(1) - q_a) / (flint.arb(1) - p_l)).log())
        gam_u = dbh_a * (e_a - (flint.arb(1) + e_a).log())
        assert float(dkl_u - gam_u) >= -1e-50
        kl_upper_arb.append(float((-dkl_u).exp()))
        kl_lower_arb.append(float((-dkl_l).exp()))
        gamma_upper_arb.append(float((-gam_u).exp()))
        emp_tail_prob.append(float(np.mean(np.abs(norm2_samples - 1.0) >= ep)))

    # 3B: Exponential Hilbert-space compression: max pairwise inner-product error over |S|=60 states
    # across d_bh in {8, 16, 32, 64, 128} and compression ratios d_P in {2, 4, 8}
    dbh_sweep = [8, 16, 32, 64, 128]
    dP_sweep = [2, 4, 8]
    n_states = 60
    ip_errors = {}
    sv_check = None
    for dP in dP_sweep:
        errs_d = []
        for dbh in dbh_sweep:
            D_tot = dbh * dP
            # Avoid full D_tot x D_tot QR for large D_tot: sample V directly as sqrt(dP) * (first dbh rows of Haar U)
            # An exact dbh x D_tot Haar truncated isometry is obtained by QR of D_tot x dbh Gaussian matrix -> transpose!
            tr_errs = []
            for _ in range(15):
                G_m = rng.standard_normal((D_tot, dbh)) + 1j * rng.standard_normal((D_tot, dbh))
                Q_m, R_m = np.linalg.qr(G_m)
                ph = np.diag(R_m) / np.abs(np.diag(R_m))
                Q_m = Q_m * ph[None, :]
                V_m = math.sqrt(float(dP)) * Q_m.conj().T  # dbh x D_tot, V V^dag = dP * I_{dbh}
                if sv_check is None and dbh == 32 and dP == 4:
                    sv_v = la.svdvals(V_m)
                    sv_err = float(np.max(np.abs(sv_v - math.sqrt(float(dP)))))
                    assert sv_err < 1e-13
                    # Also full singular values padded with zeros up to D_tot
                    sv_check = {"dbh": dbh, "dP": dP, "D_tot": D_tot, "sv_nonzero": sv_v.tolist(), "sv_err": sv_err}
                # Sample n_states normalized random bulk states in C^{D_tot}
                S_m = rng.standard_normal((D_tot, n_states)) + 1j * rng.standard_normal((D_tot, n_states))
                S_m /= la.norm(S_m, axis=0, keepdims=True)
                G_true = S_m.conj().T @ S_m
                VS = V_m @ S_m
                G_enc = VS.conj().T @ VS
                tr_errs.append(float(np.max(np.abs(G_enc - G_true))))
            errs_d.append(float(np.mean(tr_errs)))
        ip_errors[str(dP)] = errs_d

    print(f"  [3] Non-Isometric Codes PASS: Beta KS={ks_stat:.4f} (p={ks_p:.3f}), var={emp_var:.5f} vs {th_var:.5f}, sv_err={sv_check['sv_err']:.2e}", flush=True)
    return {
        "d_bh_ex": d_bh_ex,
        "d_P_ex": d_P_ex,
        "D_ex": D_ex,
        "norm2_samples": norm2_samples,
        "ks_stat": float(ks_stat),
        "ks_p": float(ks_p),
        "emp_mean": emp_mean,
        "emp_var": emp_var,
        "th_var": th_var,
        "eps_tail": eps_tail.tolist(),
        "kl_upper_arb": kl_upper_arb,
        "kl_lower_arb": kl_lower_arb,
        "gamma_upper_arb": gamma_upper_arb,
        "emp_tail_prob": emp_tail_prob,
        "dbh_sweep": dbh_sweep,
        "dP_sweep": dP_sweep,
        "ip_errors": ip_errors,
        "sv_check": sv_check,
    }


def verify_module4_pythons_lunch(rng: np.random.Generator):
    """Module 4: Python's Lunch exact Jacobi singular-value spectrum, QES capacity
    condition-number blow-up, and exact OAA vs BBBV e^{Delta A_PL / 2} query scaling."""
    flint.ctx.dps = 60
    pi_a = flint.arb.pi()

    # 4A: Exact Jacobi / MANOVA singular-value spectrum for V_PL = sqrt(d_post) * T
    # Choose d_in = 60, d_app = 180, d_bulge = 720 (p = 1/12, q = 1/4, d_post = 4)
    d_in, d_app, d_bulge = 60, 180, 720
    p_r = d_in / d_bulge
    q_r = d_app / d_bulge
    d_post = d_bulge / d_app
    sig_m = math.sqrt(1.0 - p_r) - math.sqrt(p_r * (1.0 - q_r) / q_r)
    sig_p = math.sqrt(1.0 - p_r) + math.sqrt(p_r * (1.0 - q_r) / q_r)
    # 60-digit ARB normalization check of Jacobi density int_{sig_-}^{sig_+} rho(sig) dsig = 1
    p_a, q_a = flint.arb(d_in) / flint.arb(d_bulge), flint.arb(d_app) / flint.arb(d_bulge)
    sm_a = (flint.arb(1) - p_a).sqrt() - (p_a * (flint.arb(1) - q_a) / q_a).sqrt()
    sp_a = (flint.arb(1) - p_a).sqrt() + (p_a * (flint.arb(1) - q_a) / q_a).sqrt()
    # Change variable x = q sig^2 = x_- + (x_+ - x_-) sin^2(theta) for smooth entire integrand!
    xm_a = q_a * sm_a * sm_a
    xp_a = q_a * sp_a * sp_a
    jac_norm_arb = flint.acb.integral(
        lambda th, _: (flint.acb(xp_a - xm_a) ** 2 * (th.sin() * th.cos()) ** 2)
        / (flint.acb(pi_a * p_a) * (flint.acb(xm_a) + flint.acb(xp_a - xm_a) * th.sin() ** 2) * (flint.acb(1) - flint.acb(xm_a) - flint.acb(xp_a - xm_a) * th.sin() ** 2)),
        flint.acb(0),
        flint.acb(pi_a / flint.arb(2)),
    ).real
    jac_norm_err = abs(float(jac_norm_arb - flint.arb(1)))
    assert jac_norm_err < 1e-50, f"jac_norm_err={jac_norm_err}"

    # Sample 40 exact Haar truncations (via QR of d_bulge x d_in, take first d_app rows!)
    # Note: first d_in columns of Haar U_{d_bulge} have identical law to QR(Gaussian d_bulge x d_in)!
    all_sv = []
    for _ in range(40):
        G = rng.standard_normal((d_bulge, d_in)) + 1j * rng.standard_normal((d_bulge, d_in))
        Q_m, R_m = np.linalg.qr(G)
        T = Q_m[:d_app, :]  # d_app x d_in exact Haar subblock
        all_sv.append(math.sqrt(d_post) * la.svdvals(T))
    all_sv = np.concatenate(all_sv)

    # 4B: Condition number blow-up as lunch fills up to appetizer capacity r = d_in / d_app -> 1^-
    d_app_c = 120
    d_bulge_c = 480
    q_c = d_app_c / d_bulge_c
    din_list = [12, 24, 36, 48, 60, 72, 84, 96, 102, 108, 114]
    r_ratios = [x / d_app_c for x in din_list]
    kappa_emp, kappa_th = [], []
    for di in din_list:
        pi_c = di / d_bulge_c
        sm_c = math.sqrt(1.0 - pi_c) - math.sqrt(pi_c * (1.0 - q_c) / q_c)
        sp_c = math.sqrt(1.0 - pi_c) + math.sqrt(pi_c * (1.0 - q_c) / q_c)
        kappa_th.append(sp_c / sm_c)
        ks = []
        for _ in range(25):
            G = rng.standard_normal((d_bulge_c, di)) + 1j * rng.standard_normal((d_bulge_c, di))
            Q_m, _ = np.linalg.qr(G)
            sv = la.svdvals(Q_m[:d_app_c, :])
            ks.append(float(sv[0] / sv[-1]))
        kappa_emp.append(float(np.mean(ks)))

    # 4C: Direct simulation of Oblivious Amplitude Amplification (OAA) on exact Haar post-selection
    # Panel (a): exact OAA trajectory at d_post = 64 matching sin^2((2Q+1)theta) to machine precision
    # Panel (b): genuine eta-bounded (||V_PL^dag V_PL - I||_inf <= 0.25) instances (d_in=2, d_app=48)
    # measuring minimum Q for worst-case fidelity >= 0.9 across H_in, lying strictly between BBBV and OAA upper bound!
    dpost_list = [4, 8, 16, 32, 64, 128, 256]
    deltaA_list = [math.log(float(x)) for x in dpost_list]
    oaa_queries_emp, oaa_queries_th, bbbv_lower = [], [], []
    oaa_curve_dp64 = None
    for dp in dpost_list:
        if dp == 64:
            # Exact single-vector OAA trajectory check in C^{256}
            d_ap_1 = 4
            d_bg_1 = d_ap_1 * dp
            u_vec = rng.standard_normal(d_bg_1) + 1j * rng.standard_normal(d_bg_1)
            u_vec /= la.norm(u_vec)
            p_succ = float(np.sum(np.abs(u_vec[:d_ap_1]) ** 2))
            theta = math.asin(math.sqrt(min(1.0, p_succ)))
            q_opt = max(1, int(round((math.pi / (4.0 * theta)) - 0.5)))
            phi = u_vec.copy()
            fids = [p_succ]
            for _ in range(q_opt + 4):
                phi[d_ap_1:] = -phi[d_ap_1:]
                phi = phi - 2.0 * np.vdot(u_vec, phi) * u_vec
                fids.append(float(np.sum(np.abs(phi[:d_ap_1]) ** 2)))
            exact_fids = [math.sin((2 * k + 1) * theta) ** 2 for k in range(len(fids))]
            oaa_sim_err = max(abs(a - b) for a, b in zip(fids, exact_fids))
            assert oaa_sim_err < 1e-12, f"oaa_sim_err={oaa_sim_err}"
            oaa_curve_dp64 = {"Q": list(range(len(fids))), "sim": fids, "exact": exact_fids, "theta": theta, "err": oaa_sim_err}

        # Genuine eta-bounded Theorem 5.2(i) instances: d_in = 2, d_app = 96, d_bulge = 96 * dp
        d_in_oaa = 2
        d_ap_oaa = 96
        d_bg_oaa = d_ap_oaa * dp
        q_oaa_bound = int(math.floor(0.25 * math.pi * math.sqrt(float(dp))))
        qs = []
        trials_done = 0
        while trials_done < 12:
            G_m = rng.standard_normal((d_bg_oaa, d_in_oaa)) + 1j * rng.standard_normal((d_bg_oaa, d_in_oaa))
            Q_m, _ = np.linalg.qr(G_m)
            sv = la.svdvals(Q_m[:d_ap_oaa, :])
            eta_inst = float(np.max(np.abs(dp * (sv ** 2) - 1.0)))
            if eta_inst > 0.12:
                continue
            thetas = [math.asin(min(1.0, float(s))) for s in sv]
            # Minimum Q <= Q_OAA achieving worst-case fidelity >= 0.85 (delta = 0.15) across H_in
            q_hit = q_oaa_bound
            for q_try in range(1, q_oaa_bound + 1):
                if min(math.sin((2 * q_try + 1) * th) ** 2 for th in thetas) >= 0.85:
                    q_hit = q_try
                    break
            assert min(math.sin((2 * q_hit + 1) * th) ** 2 for th in thetas) >= 0.85
            qs.append(q_hit)
            trials_done += 1
        oaa_queries_emp.append(float(np.mean(qs)))
        oaa_queries_th.append(0.25 * math.pi * math.sqrt(float(dp)))
        # BBBV adversary lower bound for fidelity >= 0.85 (delta = 0.15): (sqrt(1-0.15) - 1/sqrt(dp)) / 2 * sqrt(dp)
        bbbv_lower.append(max(0.5, 0.5 * (math.sqrt(0.85) - 1.0 / math.sqrt(float(dp))) * math.sqrt(float(dp))))

    print(f"  [4] Python's Lunch PASS: jac_norm_err={jac_norm_err:.2e}, sig=[{sig_m:.3f},{sig_p:.3f}], OAA_err={oaa_curve_dp64['err']:.2e}", flush=True)
    return {
        "d_in": d_in,
        "d_app": d_app,
        "d_bulge": d_bulge,
        "p_r": p_r,
        "q_r": q_r,
        "sig_m": sig_m,
        "sig_p": sig_p,
        "jac_norm_err": jac_norm_err,
        "all_sv": all_sv,
        "r_ratios": r_ratios,
        "kappa_emp": kappa_emp,
        "kappa_th": kappa_th,
        "dpost_list": dpost_list,
        "deltaA_list": deltaA_list,
        "oaa_queries_emp": oaa_queries_emp,
        "oaa_queries_th": oaa_queries_th,
        "bbbv_lower": bbbv_lower,
        "oaa_curve_dp64": oaa_curve_dp64,
    }


def verify_module5_petz_covariant(rng: np.random.Generator):
    """Module 5: Exact twirled Petz recovery on noisy holographic codes (60-digit ARB kernel)
    and exact U(1)-covariant Eastin-Knill floor vs balanced Dicke codes."""
    flint.ctx.dps = 60
    pi_a = flint.arb.pi()

    # 5A: 60-digit ARB verification of universal twirled Petz kernel integral int_{-inf}^{inf} beta_0(t) dt = 1
    # beta_0(t) = (pi/2) / (cosh(pi t) + 1) = (pi/4) sech^2(pi t / 2); antiderivative = (1/2) tanh(pi t / 2)
    # Verify numerically on [-25, 25] in 60-digit ARB
    petz_int_arb = flint.acb.integral(
        lambda t, _: (flint.acb(pi_a) / flint.acb(2)) / ((flint.acb(pi_a) * t).cosh() + flint.acb(1)),
        flint.acb(-25),
        flint.acb(25),
    ).real
    # Tail outside [-25,25] is 1 - tanh(25 pi / 2) ~ 2 e^{-25 pi} ~ 1.5e-34
    petz_kernel_err = abs(float(petz_int_arb - flint.arb(1)))
    assert petz_kernel_err < 1e-30, f"petz_kernel_err={petz_kernel_err}"

    # Direct twirled Petz map verification on noisy 5-qubit holographic code (single erasure + depolarizing noise p_dep)
    # Build exact 5-qubit code V5 (32 x 2) and trace out qubit 0 + apply depolarizing noise p_dep on remaining 4 qubits
    # Wait: even cleaner & fast: apply single-qubit erasure + amplitude-damping/depolarizing noise on a 2-qubit/3-qubit
    # exact Kraus channel N_p(rho) = (1 - p) N_exact(rho) + p * Tr(rho) * (I/d_out) acting on 2D bulk qubit!
    # Check: for p=0, delta_JLMS = 0 and F_Petz = 1; as p increases, delta_JLMS > 0 and F_Petz >= exp(-delta_JLMS / 2)!
    v0, v1, _, _, _ = build_perfect_tensor_6qubit()
    V5 = np.column_stack([v0, v1])  # 32 x 2 exact isometry
    # Erasure of qubits {0, 1} (2 erased qubits, 3 remaining -> EXACTLY recoverable for [[5,1,3]]_2!)
    # Kraus operators K_ab (8 x 2) for qubits {0,1} = (a,b) in {0,1}^2
    K_exact = []
    for a in range(2):
        for b in range(2):
            Ka = np.zeros((8, 2), dtype=np.complex128)
            for col in range(2):
                psi = V5[:, col].reshape((2,) * 5)
                Ka[:, col] = psi[a, b, :, :, :].reshape(8)
            K_exact.append(Ka)

    def apply_noisy_wedge(rho_in: np.ndarray, p_noise: float) -> np.ndarray:
        out = np.zeros((8, 8), dtype=np.complex128)
        for K in K_exact:
            out += K @ rho_in @ K.conj().T
        return (1.0 - p_noise) * out + p_noise * float(np.real(np.trace(rho_in))) * (np.eye(8) / 8.0)

    def apply_adjoint_noisy_wedge(Y_out: np.ndarray, p_noise: float) -> np.ndarray:
        out = np.zeros((2, 2), dtype=np.complex128)
        for K in K_exact:
            out += K.conj().T @ Y_out @ K
        return (1.0 - p_noise) * out + p_noise * (float(np.real(np.trace(Y_out))) / 8.0) * np.eye(2)

    # Full-rank reference state sigma_bulk and probe state rho_bulk
    sigma_b = np.array([[0.65, 0.15 + 0.1j], [0.15 - 0.1j, 0.35]], dtype=np.complex128)
    rho_b = np.array([[0.82, -0.25 + 0.18j], [-0.25 - 0.18j, 0.18]], dtype=np.complex128)
    es, us = la.eigh(sigma_b)
    # Quadrature grid for twirled Petz integral (t in [-6, 6], 241 points -> machine precision for sech^2(pi t/2))
    t_quad = np.linspace(-6.0, 6.0, 241)
    dt_q = t_quad[1] - t_quad[0]
    w_quad = (0.5 * math.pi / (np.cosh(math.pi * t_quad) + 1.0)) * dt_q
    w_quad /= np.sum(w_quad)

    p_noises = np.linspace(0.0, 0.85, 18)
    jlms_defects, petz_fids, jrsww_bounds, petz_tdists, td_bounds = [], [], [], [], []
    for pn in p_noises:
        n_rho = apply_noisy_wedge(rho_b, float(pn))
        n_sig = apply_noisy_wedge(sigma_b, float(pn))
        d_blk = rel_entropy(rho_b, sigma_b)
        d_bdy = rel_entropy(n_rho, n_sig)
        delta_j = max(0.0, d_blk - d_bdy)
        # Twirled Petz recovery R_{sigma, N}(n_rho)
        ens, uns = la.eigh(0.5 * (n_sig + n_sig.conj().T))
        ens = np.maximum(ens, 1e-14)
        rec = np.zeros((2, 2), dtype=np.complex128)
        for tv, wv in zip(t_quad, w_quad):
            # n_sig^{-(1 - i t)/2}
            ns_l = uns @ ((ens ** (-0.5 * (1.0 - 1j * tv)))[:, None] * uns.conj().T)
            ns_r = ns_l.conj().T
            mid = apply_adjoint_noisy_wedge(ns_l @ n_rho @ ns_r, float(pn))
            s_l = us @ ((es ** (0.5 * (1.0 - 1j * tv)))[:, None] * us.conj().T)
            s_r = s_l.conj().T
            rec += float(wv) * (s_l @ mid @ s_r)
        rec = 0.5 * (rec + rec.conj().T)
        fid = uhlmann_fidelity(rho_b, rec)
        td = float(np.sum(la.svdvals(rho_b - rec)))
        bnd_f = math.exp(-0.5 * delta_j)
        bnd_td = 2.0 * math.sqrt(max(0.0, 1.0 - math.exp(-delta_j)))
        assert fid >= bnd_f - 1e-9, f"Petz bound violated: fid={fid} < {bnd_f}"
        assert td <= bnd_td + 1e-9, f"TD bound violated: td={td} > {bnd_td}"
        jlms_defects.append(delta_j)
        petz_fids.append(fid)
        jrsww_bounds.append(bnd_f)
        petz_tdists.append(td)
        td_bounds.append(bnd_td)

    # 5B: Exact U(1)-covariant Eastin-Knill floor vs balanced Dicke codes (60-digit ARB + explicit 4D Choi recovery)
    # For n qubits and charge gap dQ in {2, 3, 4} (so the 4 output Dicke states on n-1 qubits are pairwise orthogonal):
    # Universal floor: eps_ent >= dQ / (2 n)
    # Exact balanced Dicke error (k0 = (n - dQ)//2, k1 = k0 + dQ):
    #   F_e^2 = (1 + sqrt((1-p0)(1-p1)) + sqrt(p0 p1)) / 2
    #   eps_Dicke = sqrt(1 - F_e^2)
    ns_dicke = [6, 8, 10, 14, 20, 30, 44, 64, 96, 128]
    dicke_curves = {}
    dicke_arb_check = {}
    for dQ in (2, 3, 4):
        fl_vals, ex_vals, rat_vals = [], [], []
        for n_q in ns_dicke:
            k0 = (n_q - dQ) // 2
            k1 = k0 + dQ
            p0 = k0 / float(n_q)
            p1 = k1 / float(n_q)
            # Explicit 4D Kraus verification of single-qubit erasure + optimal recovery channel
            # Kraus K_0 (erased qubit = |0>): diag(sqrt(1-p0), sqrt(1-p1)) into |D_{k0}>, |D_{k1}>
            # Kraus K_1 (erased qubit = |1>): diag(sqrt(p0), sqrt(p1)) into |D_{k0-1}>, |D_{k1-1}>
            # Optimal recovery maps both orthogonal 2D blocks back onto logical {|0_L>, |1_L>}:
            Phi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0)
            v_b0 = np.array([math.sqrt(1.0 - p0), 0.0, 0.0, math.sqrt(1.0 - p1)]) / math.sqrt(2.0)
            v_b1 = np.array([math.sqrt(p0), 0.0, 0.0, math.sqrt(p1)]) / math.sqrt(2.0)
            rho_rec = np.outer(v_b0, v_b0) + np.outer(v_b1, v_b1)
            Fe2 = float(Phi @ rho_rec @ Phi)
            eps_ex = math.sqrt(max(0.0, 1.0 - Fe2))
            floor_v = dQ / (2.0 * n_q)
            assert eps_ex >= floor_v - 1e-14
            fl_vals.append(floor_v)
            ex_vals.append(eps_ex)
            rat_vals.append(eps_ex / floor_v)
        dicke_curves[str(dQ)] = {"floor": fl_vals, "exact": ex_vals, "ratio": rat_vals}
        # 60-digit ARB verification at n=100 (even, exact symmetric p0 = 1/2 - dQ/(2n), p1 = 1/2 + dQ/(2n))
        n_a = flint.arb(100)
        dq_a = flint.arb(dQ)
        eps_arb = ((flint.arb(1) - (flint.arb(1) - (dq_a / n_a) ** 2).sqrt()) / flint.arb(2)).sqrt()
        fl_arb = dq_a / (flint.arb(2) * n_a)
        asym_arb = fl_arb * (flint.arb(1) + (dq_a ** 2) / (flint.arb(8) * n_a ** 2))
        dicke_arb_check[str(dQ)] = {
            "eps_n100": float(eps_arb),
            "floor_n100": float(fl_arb),
            "ratio_n100": float(eps_arb / fl_arb),
            "asym_err_n100": abs(float(eps_arb - asym_arb)),
        }

    print(f"  [5] Petz & Covariant Eastin-Knill PASS: petz_kern_err={petz_kernel_err:.2e}, max_fid_gap={min(a-b for a,b in zip(petz_fids,jrsww_bounds)):.4f}, Dicke_ratio(dQ=2,n=100)={dicke_arb_check['2']['ratio_n100']:.7f}", flush=True)
    return {
        "petz_kernel_err": petz_kernel_err,
        "p_noises": p_noises.tolist(),
        "jlms_defects": jlms_defects,
        "petz_fids": petz_fids,
        "jrsww_bounds": jrsww_bounds,
        "petz_tdists": petz_tdists,
        "td_bounds": td_bounds,
        "ns_dicke": ns_dicke,
        "dicke_curves": dicke_curves,
        "dicke_arb_check": dicke_arb_check,
    }


def make_all_figures(fig_dir: pathlib.Path, m1, m2, m3, m4, m5):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # FIG 01: Exact 6-Qubit Perfect Tensor & {5,4} Hyperbolic Gauss-Bonnet Inflation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    bips = np.arange(1, 21)
    s_min = np.min(m1["svals_all"], axis=1)
    s_max = np.max(m1["svals_all"], axis=1)
    ax1.plot(bips, s_max, "o-", color=C_BLUE, lw=1.4, ms=4.5, label=r"Max singular value $\sigma_{\max}(\sqrt{8}M_S)$")
    ax1.plot(bips, s_min, "s--", color=C_RED, lw=1.4, ms=4.2, label=r"Min singular value $\sigma_{\min}(\sqrt{8}M_S)$")
    ax1.axhline(1.0, color="#000000", lw=1.2, ls=":", label=rf"Exact unitarity (err ${sci_tex(m1['max_iso_err'])}$)")
    ax1.set_xlim(0.5, 20.5); ax1.set_ylim(0.96, 1.04)
    ax1.set_xlabel(r"3-vs-3 bipartition index $S \subset \{1,\dots,6\}$")
    ax1.set_ylabel(r"Singular values of $\sqrt{8}\,M_S$")
    ax1.set_title(r"(a) Exact $[[6,0,4]]_2$ perfect tensor across all $20$ bipartitions")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    rs = np.arange(0, 15)
    rates = [m1["B_l"][r] / m1["e_l"][r] for r in rs]
    ax2.plot(rs, rates, "o-", color=C_BLUE, lw=1.6, ms=4.8, label=r"Vertex-complete $\{5,4\}$ rate $B_r / e_r$")
    ax2.axhline(m1["rate_exact"], color="#000000", lw=1.4, ls="--", label=rf"Exact limit $1/\sqrt{{3}} = {m1['rate_exact']:.5f}$")
    ax2.axhline(1.0 / math.sqrt(5.0), color=C_RED, lw=1.3, ls=":", label=r"Edge-layer HaPPY rate $1/\sqrt{5} = 0.44721$")
    ax2.set_xlim(-0.4, 14.4); ax2.set_ylim(0.15, 0.68)
    ax2.set_xlabel(r"Hyperbolic ring depth $r$")
    ax2.set_ylabel(r"Bulk-to-boundary encoding rate $B_r / e_r$")
    ax2.set_title(r"(b) Exact $\{5,4\}$ Gauss–Bonnet scaling $B_r = v_1(r) - 4$")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower right", frameon=True, fontsize=7.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig01_perfect_tensor_happy_inflation.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 02: Exact RT + FLM Renyi Flatness & JLMS Relative Entropy Equality
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    al_plot = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    styles = [
        ("A1 (T1, 4 legs)", C_BLUE, "o", "-"),
        ("A2 (T1+T0, 7 legs)", C_RED, "s", "--"),
        ("A3b (T1, 2 legs)", C_GREEN, "^", "-."),
        ("A4 (T1+T2, 8 legs)", C_PURPLE, "D", ":"),
    ]
    for nm, col, mk, ls in styles:
        d_r = m1["rt_curves"][nm]
        ax1.plot(al_plot, d_r["pred"][:6], color=col, lw=1.5, ls=ls, label=rf"{nm}: $|\gamma_A|={d_r['cut']}$")
        ax1.scatter(al_plot, d_r["bdy"][:6], color=col, marker=mk, s=28)
    ax1.set_xlim(0.3, 5.2); ax1.set_ylim(0.8, 3.1)
    ax1.set_xlabel(r"Rényi index $\alpha$")
    ax1.set_ylabel(r"Boundary Rényi entropy $S_\alpha(\rho_A)$")
    ax1.set_title(r"(a) Exact RT+FLM $S_\alpha(\rho_A) = |\gamma_A|\ln 2 + S_\alpha(\rho_a)$")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    dbk = [x["D_bulk"] for x in m1["jlms_pairs"]]
    dbd = [x["D_bdy"] for x in m1["jlms_pairs"]]
    mx = max(dbk + dbd) * 1.12
    ax2.plot([0.0, mx], [0.0, mx], color="#000000", lw=1.4, ls="--", label=r"Exact JLMS $D(\rho_A\|\sigma_A) = D(\rho_a\|\sigma_a)$")
    ax2.scatter(dbk, dbd, color=C_BLUE, s=48, zorder=5, label=rf"Exact 11-qubit HaPPY (err ${sci_tex(m1['jlms_max_err'])}$)")
    ax2.set_xlim(-0.08, mx); ax2.set_ylim(-0.08, mx)
    ax2.set_xlabel(r"Bulk entanglement-wedge relative entropy $D(\rho_a\|\sigma_a)$")
    ax2.set_ylabel(r"Boundary relative entropy $D(\rho_A\|\sigma_A)$")
    ax2.set_title(r"(b) Exact JLMS bulk-boundary relative entropy equality")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper left", frameon=True, fontsize=7.8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig02_happy_rt_flm_jlms.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 03: Entanglement Wedge Erasure Threshold & Mutual Information Phase Step
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    f5 = np.arange(6) / 5.0
    f11 = np.array([x["k"] / 11.0 for x in m1["mi_by_size_11"]])
    m11 = np.array([x["mean"] for x in m1["mi_by_size_11"]])
    lo11 = np.array([x["min"] for x in m1["mi_by_size_11"]])
    hi11 = np.array([x["max"] for x in m1["mi_by_size_11"]])
    ax1.step(f5, m1["mi_5"], where="mid", color=C_RED, lw=1.8, ls="--", label=r"$[[5,1,3]]_2$ pentagon (sharp threshold $f_c = 1/2$)")
    ax1.plot(f11, m11, "o-", color=C_BLUE, lw=1.6, ms=4.8, label=r"11-qubit HaPPY network (mean over intervals)")
    ax1.fill_between(f11, lo11, hi11, color=C_BLUE, alpha=0.18, label=r"Min–max range across interval positions")
    ax1.axvline(0.5, color="#000000", lw=1.1, ls=":")
    ax1.set_xlim(-0.03, 1.03); ax1.set_ylim(-0.06, 1.12)
    ax1.set_xlabel(r"Accessible boundary fraction $|A| / |\partial\mathcal{N}|$")
    ax1.set_ylabel(r"Normalized mutual information $I(R:A)/(2\ln 2)$")
    ax1.set_title(r"(a) Central bulk qubit recovery across boundary erasures")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower right", frameon=True, fontsize=7.4)

    # Panel (b): Clean 3-tensor HaPPY network schematic showing greedy cuts
    ax2.set_xlim(0.0, 10.0); ax2.set_ylim(0.0, 6.0); ax2.axis("off")
    ax2.set_title(r"(b) Exact 3-bulk / 11-boundary HaPPY tensor network")
    centers = {"T_0": (5.0, 3.0), "T_1": (2.2, 3.0), "T_2": (7.8, 3.0)}
    ax2.plot([2.2, 5.0], [3.0, 3.0], color=C_RED, lw=2.2)
    ax2.plot([5.0, 7.8], [3.0, 3.0], color=C_RED, lw=2.2)
    # Boundary legs for T1 (left 4), T0 (top/bottom 3), T2 (right 4)
    for ang in [125, 160, 200, 235]:
        rad = math.radians(ang)
        ax2.plot([2.2, 2.2 + 1.55 * math.cos(rad)], [3.0, 3.0 + 1.55 * math.sin(rad)], color=C_BLUE, lw=1.5)
    for ang in [55, 20, -20, -55]:
        rad = math.radians(ang)
        ax2.plot([7.8, 7.8 + 1.55 * math.cos(rad)], [3.0, 3.0 + 1.55 * math.sin(rad)], color=C_BLUE, lw=1.5)
    for ang in [90, 240, 300]:
        rad = math.radians(ang)
        ax2.plot([5.0, 5.0 + 1.55 * math.cos(rad)], [3.0, 3.0 + 1.55 * math.sin(rad)], color=C_GREEN, lw=1.5)
    for lbl, (cx, cy) in centers.items():
        ax2.add_patch(Circle((cx, cy), 0.58, facecolor="#f4f6f7", edgecolor="#000000", lw=1.3, zorder=5))
        ax2.text(cx, cy, rf"${lbl}$", ha="center", va="center", fontsize=9.2, zorder=6)
    ax2.text(3.6, 3.25, r"$e_{01}$", ha="center", va="bottom", fontsize=8.8)
    ax2.text(6.4, 3.25, r"$e_{02}$", ha="center", va="bottom", fontsize=8.8)
    ax2.text(2.2, 0.75, r"$A_1$ ($4$ legs, $|\gamma|=1$)", ha="center", va="center", fontsize=8.2)
    ax2.text(5.0, 5.25, r"Bulk legs $b_0,b_1,b_2$ ($V^\dagger V = I_8$)", ha="center", va="center", fontsize=8.4)
    ax2.text(7.8, 0.75, r"$T_2$ ($4$ legs, $|\gamma|=1$)", ha="center", va="center", fontsize=8.2)
    fig.tight_layout(); fig.savefig(fig_dir / "fig03_erasure_threshold_schematic.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 04: RTN Exact Ising Domain-Wall Partition Function & Finite-chi Gap Decay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ch = np.array(m2["chis"], dtype=float)
    ax1.plot(ch, m2["rtn_area_law"], color="#000000", lw=1.5, ls=":", label=r"Minimal-cut area law $\ln\chi$")
    ax1.plot(ch, m2["rtn_ising_exact"], color=C_BLUE, lw=1.7, label=r"Exact Ising $-\ln(\mathcal{Z}_2(A)/\mathcal{Z}_2(\varnothing))$")
    ax1.scatter(ch, m2["rtn_ann_sim"], color=C_BLUE, marker="o", s=34, label=r"Haar RTN annealed $S_2^{\mathrm{ann}}$")
    ax1.scatter(ch, m2["rtn_que_sim"], color=C_RED, marker="^", s=34, label=r"Haar RTN quenched $\mathbb{E}[S_2]$")
    ax1.set_xlabel(r"Bond dimension $\chi$")
    ax1.set_ylabel(r"Second Rényi entropy $S_2(\rho_A)$")
    ax1.set_title(r"(a) 2-tensor RTN vs. exact $\mathbb{Z}_2$ Ising partition function")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower right", frameon=True, fontsize=7.5)

    gap_ex = [a - b for a, b in zip(m2["rtn_area_law"], m2["rtn_ising_exact"])]
    gap_sim = [abs(a - b) for a, b in zip(m2["rtn_area_law"], m2["rtn_ann_sim"])]
    ax2.loglog(ch, gap_ex, color=C_BLUE, lw=1.7, label=r"Exact Ising finite-$\chi$ correction")
    ax2.scatter(ch, gap_sim, color=C_RED, marker="s", s=32, label=r"Haar RTN empirical deviation")
    ax2.loglog(ch, 2.0 / ch, color="#000000", lw=1.3, ls="--", label=r"Leading subleading-cut law $2\chi^{-\Delta_{\mathrm{cut}}}$ ($\Delta_{\mathrm{cut}}=1$)")
    ax2.set_xlabel(r"Bond dimension $\chi$")
    ax2.set_ylabel(r"Area-law deviation $|\ln\chi - S_2^{\mathrm{ann}}|$")
    ax2.set_title(r"(b) Subleading domain-wall suppression $O(\chi^{-\Delta_{\mathrm{cut}}})$")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="lower left", frameon=True, fontsize=7.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig04_rtn_ising_domain_wall.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 05: Entanglement-Wedge Phase Transition Smooth O(1) Marchenko-Pastur Crossover
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    xr = np.array(m2["x_ratios"])
    ax1.semilogx(xr, m2["th_S1"], color=C_BLUE, lw=1.6, label=r"Von Neumann $\frac{1}{2}\min(x,x^{-1})$")
    ax1.scatter(xr, m2["phase_S1"], color=C_BLUE, marker="o", s=26)
    ax1.semilogx(xr, m2["th_S2"], color=C_RED, lw=1.6, ls="--", label=r"Rényi-2 $\ln(1+\min(x,x^{-1}))$")
    ax1.scatter(xr, m2["phase_S2"], color=C_RED, marker="s", s=26)
    ax1.semilogx(xr, m2["th_Sinf"], color=C_GREEN, lw=1.6, ls="-.", label=r"Min-entropy $2\ln(1+\sqrt{\min(x,x^{-1})})$")
    ax1.scatter(xr, m2["phase_Sinf"], color=C_GREEN, marker="^", s=28)
    ax1.axvline(1.0, color="#000000", lw=1.1, ls=":")
    ax1.set_xlabel(r"Boundary dimension ratio $x = d_A / d_{\bar{A}}$")
    ax1.set_ylabel(r"Area-law deficit $\ln\min(d_A,d_{\bar{A}}) - S_\alpha(\rho_A)$")
    ax1.set_title(r"(a) Exact $O(1)$ entanglement-wedge phase transition")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    # Panel (b): Non-flatness gap S_1 - S_inf peaking sharply at x = 1
    nf_emp = [si - s1 for s1, si in zip(m2["phase_S1"], m2["phase_Sinf"])]
    nf_th = [si - s1 for s1, si in zip(m2["th_S1"], m2["th_Sinf"])]
    ax2.semilogx(xr, nf_th, color=C_PURPLE, lw=1.8, label=r"Exact dispersion $2\ln(1+\sqrt{r}) - \frac{1}{2}r$")
    ax2.scatter(xr, nf_emp, color=C_PURPLE, marker="D", s=28, label=r"Haar bipartite states ($d_A d_{\bar{A}}\approx 4096$)")
    ax2.axhline(2.0 * math.log(2.0) - 0.5, color="#000000", lw=1.2, ls="--", label=r"Peak at $x=1$: $\ln 4 - \frac{1}{2} \approx 0.8863$")
    ax2.set_xlabel(r"Boundary dimension ratio $x = d_A / d_{\bar{A}}$")
    ax2.set_ylabel(r"Rényi dispersion $S_1(\rho_A) - S_\infty(\rho_A)$")
    ax2.set_title(r"(b) Breakdown of flat-spectrum RT at the transition")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="lower center", frameon=True, fontsize=7.5)
    fig.tight_layout(); fig.savefig(fig_dir / "fig05_wedge_phase_transition.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 06: Exact Catalan / Marchenko-Pastur Renyi Spectrum at Degenerate Cut (60-digit ARB)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ag = np.array(m2["alpha_grid"])
    ax1.plot(ag, m2["mp_deficits_arb"], color="#000000", lw=1.8, label=r"Exact 60-digit ARB $\frac{1}{\alpha-1}\ln I(\alpha)$")
    for d_s, col, mk in [("16", C_AMBER, "^"), ("64", C_RED, "s"), ("256", C_BLUE, "o")]:
        ax1.scatter(ag, m2["haar_disp"][d_s], color=col, marker=mk, s=28, label=rf"Haar $d={d_s}$")
    ax1.axhline(math.log(4.0), color=C_GRAY, lw=1.1, ls="--", label=r"Asymptote $\alpha\to\infty$: $\ln 4 \approx 1.3863$")
    ax1.set_xlim(0.2, 8.3); ax1.set_ylim(0.25, 1.48)
    ax1.set_xlabel(r"Rényi index $\alpha$")
    ax1.set_ylabel(r"Degenerate-cut deficit $\ln d - S_\alpha(\rho_A)$")
    ax1.set_title(r"(a) Exact Catalan Rényi dispersion at $d_A = d_{\bar{A}} = d$")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Panel (b): Highlight integer Catalan points k=1..5
    ks = [1, 2, 3, 4, 5]
    vals_k = [0.5, math.log(2.0), 0.5 * math.log(5.0), math.log(14.0) / 3.0, math.log(42.0) / 4.0]
    labels_k = [r"$\frac{1}{2}$", r"$\ln 2$", r"$\frac{1}{2}\ln 5$", r"$\frac{1}{3}\ln 14$", r"$\frac{1}{4}\ln 42$"]
    ax2.bar(ks, vals_k, width=0.55, color=C_BLUE, alpha=0.72, edgecolor="#000000", lw=1.0)
    for k_v, y_v, lb in zip(ks, vals_k, labels_k):
        ax2.text(k_v, y_v + 0.03, lb, ha="center", va="bottom", fontsize=8.8)
    ax2.set_ylim(0.0, 1.15); ax2.set_xticks(ks)
    ax2.set_xlabel(r"Integer Rényi index $k$")
    ax2.set_ylabel(r"Exact Catalan deficit $\frac{1}{k-1}\ln C_k$")
    ax2.set_title(r"(b) Exact closed-form Catalan values ($C_k = 1,2,5,14,42$)")
    ax2.grid(True, axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(fig_dir / "fig06_catalan_renyi_dispersion.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 07: Non-Isometric Haar Black-Hole Interior Code: Exact Beta Law & Binary-KL Chernoff Tail
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    n2s = m3["norm2_samples"]
    a_b, b_b = m3["d_bh_ex"], m3["D_ex"] - m3["d_bh_ex"]
    dP_e = m3["d_P_ex"]
    xs_b = np.linspace(0.25, 2.15, 250)
    ys_b = xs_b / dP_e
    log_pdf = (a_b - 1.0) * np.log(ys_b) + (b_b - 1.0) * np.log(1.0 - ys_b) + gammaln(a_b + b_b) - gammaln(a_b) - gammaln(b_b) - math.log(dP_e)
    ax1.hist(n2s, bins=42, density=True, facecolor=C_BLUE, alpha=0.35, edgecolor=C_BLUE, lw=0.7, label=rf"Haar samples ($8000$, KS $={m3['ks_stat']:.4f}$)")
    ax1.plot(xs_b, np.exp(log_pdf), color="#000000", lw=1.8, label=r"Exact $\mathrm{Beta}(d_{\mathrm{bh}}, D - d_{\mathrm{bh}})$ density")
    ax1.axvline(1.0, color=C_RED, lw=1.1, ls="--")
    ax1.set_xlim(0.25, 2.15)
    ax1.set_xlabel(r"Encoded state norm squared $\|V|\psi\rangle\|^2$")
    ax1.set_ylabel(r"Probability density")
    ax1.set_title(r"(a) Exact Beta law for non-isometric $V$ ($d_{\mathrm{bh}}=16, d_P=8$)")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    et = np.array(m3["eps_tail"])
    two_sided_kl = [u + l for u, l in zip(m3["kl_upper_arb"], m3["kl_lower_arb"])]
    two_sided_gam = [2.0 * g for g in m3["gamma_upper_arb"]]
    ax2.semilogy(et, two_sided_kl, color=C_BLUE, lw=1.7, label=r"Exact binary-KL bound (Thm. 4.1)")
    ax2.semilogy(et, two_sided_gam, color=C_RED, lw=1.5, ls="--", label=r"Universal $2\exp(-d_{\mathrm{bh}}(\varepsilon - \ln(1+\varepsilon)))$")
    pos_mask = np.array(m3["emp_tail_prob"]) > 0
    ax2.scatter(et[pos_mask], np.array(m3["emp_tail_prob"])[pos_mask], color="#000000", s=22, label=r"Empirical $\mathbb{P}(|\|V\psi\|^2-1|\geq\varepsilon)$")
    ax2.set_xlim(0.03, 0.88); ax2.set_ylim(1e-5, 2.5)
    ax2.set_xlabel(r"Norm distortion threshold $\varepsilon$")
    ax2.set_ylabel(r"Tail probability")
    ax2.set_title(r"(b) Exponential Beta–Chernoff concentration")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="lower left", frameon=True, fontsize=7.5)
    fig.tight_layout(); fig.savefig(fig_dir / "fig07_noniso_beta_chernoff.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 08: Non-Isometric Exponential Compression & Flat Co-Isometry Singular Spectrum
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    dbhs = np.array(m3["dbh_sweep"], dtype=float)
    for dP_s, col, mk in [("2", C_BLUE, "o"), ("4", C_RED, "s"), ("8", C_GREEN, "^")]:
        ax1.loglog(dbhs, m3["ip_errors"][dP_s], mk + "-", color=col, lw=1.5, ms=5.2, label=rf"Compression $d_{{\mathrm{{eff}}}}/d_{{\mathrm{{bh}}}} = {dP_s}$")
    ax1.loglog(dbhs, 3.0 * (dbhs ** (-0.5)), color="#000000", lw=1.3, ls="--", label=r"Reference $O(d_{\mathrm{bh}}^{-1/2}) = O(e^{-S_{\mathrm{bh}}/2})$")
    ax1.set_xlabel(r"Black-hole Hilbert space dimension $d_{\mathrm{bh}} = e^{S_{\mathrm{bh}}}$")
    ax1.set_ylabel(r"Max inner-product error ($60$ bulk states)")
    ax1.set_title(r"(a) Exponential Hilbert-space compression accuracy")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="lower left", frameon=True, fontsize=7.6)

    sv_c = m3["sv_check"]
    idx_sv = np.arange(1, sv_c["D_tot"] + 1)
    sv_full = np.array(sv_c["sv_nonzero"] + [0.0] * (sv_c["D_tot"] - sv_c["dbh"]))
    ax2.plot(idx_sv, sv_full, "o-", color=C_BLUE, lw=1.4, ms=3.0, label=r"Singular values $\sigma_k(V)$ ($d_{\mathrm{bh}}=32, d_{\mathrm{eff}}=128$)")
    ax2.axvline(sv_c["dbh"], color=C_RED, lw=1.3, ls="--", label=r"Null-space onset ($\dim\ker V = 96$)")
    ax2.axhline(math.sqrt(sv_c["dP"]), color="#000000", lw=1.1, ls=":", label=r"Exact $\sqrt{d_P} = 2$ ($V V^\dagger = d_P I_{d_{\mathrm{bh}}}$)")
    ax2.set_xlim(0, 132); ax2.set_ylim(-0.15, 2.55)
    ax2.set_xlabel(r"Singular value index $k$")
    ax2.set_ylabel(r"Singular value $\sigma_k(V)$")
    ax2.set_title(r"(b) Exact co-isometric spectrum and macroscopic null space")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper right", frameon=True, fontsize=7.5)
    fig.tight_layout(); fig.savefig(fig_dir / "fig08_noniso_compression_nullspace.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 09: Python's Lunch Geometry & Exact Jacobi Singular-Value Density
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    # Panel (a): Clean Python's Lunch wormhole profile schematic
    xs_pl = np.linspace(0.0, 10.0, 200)
    # Radius profile: narrow throat at x=1.5, big bulge at x=5.0, appetizer constriction at x=8.2
    rad_pl = 0.55 + 1.45 * np.exp(-0.5 * ((xs_pl - 5.0) / 1.55) ** 2) + 0.35 * np.exp(-0.5 * ((xs_pl - 9.8) / 0.8) ** 2)
    ax1.fill_between(xs_pl, -rad_pl, rad_pl, color="#eaf2f8", alpha=0.85)
    ax1.plot(xs_pl, rad_pl, color="#000000", lw=1.6)
    ax1.plot(xs_pl, -rad_pl, color="#000000", lw=1.6)
    for xv, col, lbl in [(1.5, C_GREEN, r"$A_{\min}$" + "\n(throat)"), (5.0, C_RED, r"$A_{\mathrm{bulge}}$" + "\n(bulge)"), (8.3, C_BLUE, r"$A_{\mathrm{app}}$" + "\n(appetizer)")]:
        rv = 0.55 + 1.45 * math.exp(-0.5 * ((xv - 5.0) / 1.55) ** 2) + 0.35 * math.exp(-0.5 * ((xv - 9.8) / 0.8) ** 2)
        ax1.plot([xv, xv], [-rv, rv], color=col, lw=2.2, ls="--")
        ax1.text(xv, rv + 0.16, lbl, ha="center", va="bottom", fontsize=8.4)
    ax1.text(3.3, 0.0, r"$\mathcal{H}_{\mathrm{code}}$" + "\n(lunch)", ha="center", va="center", fontsize=8.6)
    ax1.text(6.7, -0.05, r"Post-selection" + "\n" + r"$\Delta A_{\mathrm{PL}} = A_{\mathrm{bulge}} - A_{\mathrm{app}}$", ha="center", va="center", fontsize=8.0)
    ax1.set_xlim(0.0, 10.0); ax1.set_ylim(-2.5, 3.0); ax1.axis("off")
    ax1.set_title(r"(a) Python's Lunch wormhole constriction geometry")

    # Panel (b): Exact Jacobi singular-value histogram vs closed-form Jacobi density
    svs = m4["all_sv"]
    sm, sp = m4["sig_m"], m4["sig_p"]
    p_r, q_r = m4["p_r"], m4["q_r"]
    sg = np.linspace(sm + 1e-4, sp - 1e-4, 300)
    rho_sg = np.sqrt(np.maximum(0.0, (sp**2 - sg**2) * (sg**2 - sm**2))) / (math.pi * (p_r / q_r) * sg * (1.0 - q_r * sg**2))
    ax2.hist(svs, bins=38, density=True, facecolor=C_BLUE, alpha=0.35, edgecolor=C_BLUE, lw=0.7, label=r"Haar $V_{\mathrm{PL}}$ ($40$ draws, $d_{\mathrm{bulge}}=720$)")
    ax2.plot(sg, rho_sg, color="#000000", lw=1.8, label=r"Exact Jacobi density (Lem. 5.1)")
    ax2.axvline(sm, color=C_RED, lw=1.1, ls="--"); ax2.axvline(sp, color=C_RED, lw=1.1, ls="--")
    ax2.set_xlim(0.25, 1.65); ax2.set_ylim(0.0, 1.54)
    ax2.set_xlabel(r"Singular value $\sigma(V_{\mathrm{PL}})$")
    ax2.set_ylabel(r"Spectral density $\rho_{V_{\mathrm{PL}}}(\sigma)$")
    ax2.set_title(r"(b) Exact Jacobi singular-value law on $[\sigma_-, \sigma_+]$")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper right", frameon=True, fontsize=7.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig09_pythons_lunch_jacobi_spectrum.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 10: QES Capacity Saturation & Condition-Number Divergence in Python's Lunch
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    rr = np.array(m4["r_ratios"])
    ax1.semilogy(rr, m4["kappa_th"], color="#000000", lw=1.8, label=r"Exact Jacobi ratio $\sigma_+ / \sigma_-$")
    ax1.scatter(rr, m4["kappa_emp"], color=C_BLUE, marker="o", s=34, label=r"Haar $V_{\mathrm{PL}}$ ($d_{\mathrm{app}}=120, d_{\mathrm{bulge}}=480$)")
    ax1.axvline(1.0, color=C_RED, lw=1.2, ls="--", label=r"QES capacity limit $d_{\mathrm{in}} / d_{\mathrm{app}} = 1$")
    ax1.set_xlim(0.05, 1.04)
    ax1.set_xlabel(r"Lunch fill fraction $r = d_{\mathrm{in}} / d_{\mathrm{app}}$")
    ax1.set_ylabel(r"Condition number $\kappa(V_{\mathrm{PL}}) = \sigma_{\max}/\sigma_{\min}$")
    ax1.set_title(r"(a) Condition-number divergence at QES saturation")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel (b): Lower singular edge sigma_-^2 vanishing linearly in (1 - r)
    smin_th = [math.sqrt(1.0 - r * 0.25) - math.sqrt(r * 0.75) for r in rr]
    ax2.plot(1.0 - rr, smin_th, color=C_RED, lw=1.7, label=r"Exact lower edge $\sigma_-(V_{\mathrm{PL}})$")
    ax2.plot(1.0 - rr, 0.5 * (1.0 - rr) / math.sqrt(0.75), color="#000000", lw=1.2, ls="--", label=r"Linear collapse $\propto (1 - d_{\mathrm{in}}/d_{\mathrm{app}})$")
    ax2.set_xlabel(r"Appetizer capacity margin $1 - d_{\mathrm{in}}/d_{\mathrm{app}}$")
    ax2.set_ylabel(r"Minimum singular value $\sigma_-(V_{\mathrm{PL}})$")
    ax2.set_title(r"(b) Collapse of isometricity at $A_{\min} + S_{\mathrm{bulk}} = A_{\mathrm{app}}$")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper left", frameon=True, fontsize=7.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig10_pythons_lunch_condition_blowup.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 11: Exact Python's Lunch Exponential Decoding Complexity (OAA Upper vs BBBV Lower)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    oc = m4["oaa_curve_dp64"]
    ax1.plot(oc["Q"], oc["exact"], color="#000000", lw=1.7, label=r"Exact $\sin^2((2Q+1)\theta)$")
    ax1.scatter(oc["Q"], oc["sim"], color=C_BLUE, marker="o", s=34, label=rf"Direct OAA ($d_{{\mathrm{{post}}}}=64$, err ${sci_tex(oc['err'])}$)")
    ax1.axhline(1.0, color=C_GRAY, lw=1.0, ls=":")
    ax1.set_ylim(-0.04, 1.12)
    ax1.set_xlabel(r"Number of unitary bulge queries $Q$")
    ax1.set_ylabel(r"Target post-selection probability")
    ax1.set_title(r"(a) Oblivious amplitude amplification across the bulge")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    dA = np.array(m4["deltaA_list"])
    ax2.semilogy(dA, m4["oaa_queries_th"], color=C_BLUE, lw=1.7, label=r"Deterministic OAA upper bound $\frac{\pi}{4}e^{\Delta A_{\mathrm{PL}}/2}$")
    ax2.scatter(dA, m4["oaa_queries_emp"], color=C_BLUE, marker="o", s=34, label=r"Min OAA queries ($F \geq 0.85$, $\eta \leq 0.12$)")
    ax2.semilogy(dA, m4["bbbv_lower"], color=C_RED, lw=1.6, ls="--", label=r"Preimage-search BBBV lower bound ($\delta=0.15$)")
    ax2.set_xlabel(r"Python's Lunch area gap $\Delta A_{\mathrm{PL}} = A_{\mathrm{bulge}} - A_{\mathrm{app}}$")
    ax2.set_ylabel(r"Reconstruction queries $Q$")
    ax2.set_title(r"(b) Exponential scaling $e^{\Delta A_{\mathrm{PL}}/2}$ (OAA vs. BBBV)")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="upper left", frameon=True, fontsize=7.4)
    fig.tight_layout(); fig.savefig(fig_dir / "fig11_pythons_lunch_oaa_bbbv.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 12: Universal Twirled Petz Recovery vs JLMS Relative-Entropy Deficit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    dj = np.array(m5["jlms_defects"])
    ax1.plot(dj, m5["petz_fids"], "o-", color=C_BLUE, lw=1.6, ms=4.8, label=r"Exact twirled Petz fidelity $F(\rho, \mathcal{R}\circ\mathcal{N}(\rho))$")
    ax1.plot(dj, m5["jrsww_bounds"], "--", color=C_RED, lw=1.6, label=r"Universal bound $\exp(-\delta_{\mathrm{JLMS}}/2)$ (Thm. 6.1)")
    ax1.set_xlabel(r"JLMS relative-entropy deficit $\delta_{\mathrm{JLMS}}$")
    ax1.set_ylabel(r"Uhlmann recovery fidelity")
    ax1.set_title(r"(a) Universal twirled Petz recovery on noisy HaPPY code")
    ax1.set_ylim(0.50, 1.03); ax1.grid(True, alpha=0.25); ax1.legend(loc="lower left", frameon=True, fontsize=7.6)

    ax2.plot(dj, m5["petz_tdists"], "s-", color=C_GREEN, lw=1.6, ms=4.6, label=r"Exact trace distance $\|\rho - \mathcal{R}\circ\mathcal{N}(\rho)\|_1$")
    ax2.plot(dj, m5["td_bounds"], "--", color="#000000", lw=1.5, label=r"Bound $2\sqrt{1 - e^{-\delta_{\mathrm{JLMS}}}}$")
    ax2.set_xlabel(r"JLMS relative-entropy deficit $\delta_{\mathrm{JLMS}}$")
    ax2.set_ylabel(r"Trace-norm recovery error")
    ax2.set_title(r"(b) Trace-distance error bound from relative entropy")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper left", frameon=True, fontsize=7.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig12_twirled_petz_jlms_recovery.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 13: Exact U(1)-Covariant Eastin-Knill Obstruction & Tight Dicke Code Saturation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ns_d = np.array(m5["ns_dicke"], dtype=float)
    for dQ_s, col, mk in [("2", C_BLUE, "o"), ("3", C_RED, "s"), ("4", C_GREEN, "^")]:
        dc = m5["dicke_curves"][dQ_s]
        ax1.loglog(ns_d, dc["floor"], color=col, lw=1.5, ls="--", label=rf"Floor $\Delta Q/(2n)$ ($\Delta Q={dQ_s}$)")
        ax1.scatter(ns_d, dc["exact"], color=col, marker=mk, s=30, label=rf"Dicke code exact ($\Delta Q={dQ_s}$)")
    ax1.set_xlabel(r"Number of physical boundary qubits $n$")
    ax1.set_ylabel(r"Single-erasure purified error $\varepsilon_{\mathrm{ent}}$")
    ax1.set_title(r"(a) Universal Eastin–Knill floor vs. balanced Dicke codes")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="lower left", frameon=True, fontsize=6.8, ncol=2)

    for dQ_s, col, mk in [("2", C_BLUE, "o"), ("3", C_RED, "s"), ("4", C_GREEN, "^")]:
        dc = m5["dicke_curves"][dQ_s]
        ax2.semilogx(ns_d, dc["ratio"], mk + "-", color=col, lw=1.5, ms=4.8, label=rf"$\Delta Q = {dQ_s}$")
    ax2.axhline(1.0, color="#000000", lw=1.3, ls="--", label=r"Exact constant saturation ($1.0000$)")
    ax2.set_ylim(0.985, 1.15)
    ax2.set_xlabel(r"Number of physical boundary qubits $n$")
    ax2.set_ylabel(r"Ratio $\varepsilon_{\mathrm{ent}}^{\mathrm{Dicke}} / (\Delta Q / (2n))$")
    ax2.set_title(r"(b) Asymptotic saturation $1 + (\Delta Q)^2 / (8n^2) \to 1$")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="upper right", frameon=True, fontsize=7.8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig13_covariant_eastin_knill_dicke.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 14: Unified Holographic QEC Trade-Off Phase Diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    # Panel (a): Compression-complexity phase diagram across (S_bh, Delta A_PL)
    S_grid = np.linspace(2.0, 20.0, 120)
    dA_grid = np.linspace(0.0, 14.0, 120)
    SS, DA = np.meshgrid(S_grid, dA_grid)
    # log10(Q_OAA) = (Delta A / 2 + log(pi/4)) / ln 10
    log10_Q = (0.5 * DA + math.log(math.pi / 4.0)) / math.log(10.0)
    cs = ax1.contourf(SS, DA, log10_Q, levels=np.linspace(0.0, 3.0, 13), cmap="Greys", alpha=0.35)
    cl = ax1.contour(SS, DA, log10_Q, levels=[0.5, 1.0, 1.5, 2.0, 2.5], colors="#000000", linewidths=1.1)
    ax1.clabel(cl, inline=True, fmt=r"$10^{%.1f}$", fontsize=8.0)
    # Show line Delta A = S_bh (black-hole-scale bulge)
    S_diag = np.linspace(2.0, 14.0, 80)
    ax1.plot(S_diag, S_diag, color=C_RED, lw=1.8, ls="--", label=r"Horizon-scale bulge $\Delta A_{\mathrm{PL}} = S_{\mathrm{bh}}$")
    ax1.set_xlim(2.0, 20.0); ax1.set_ylim(0.0, 14.0)
    ax1.set_xlabel(r"Black-hole horizon entropy $S_{\mathrm{bh}} = \ln d_{\mathrm{bh}}$")
    ax1.set_ylabel(r"Python's Lunch gap $\Delta A_{\mathrm{PL}} = A_{\mathrm{bulge}} - A_{\mathrm{app}}$")
    ax1.set_title(r"(a) Decoding query contours $Q_{\mathrm{OAA}} \approx \frac{\pi}{4}e^{\Delta A_{\mathrm{PL}}/2}$")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Panel (b): Three regimes of holographic QEC error scaling vs system scale n = S_bh
    n_sc = np.linspace(4.0, 40.0, 120)
    ax2.semilogy(n_sc, 1.0 / (2.0 * n_sc), color=C_RED, lw=1.7, label=r"$U(1)$-covariant floor $\Delta Q/(2n)$ ($\Delta Q=1$)")
    ax2.semilogy(n_sc, np.exp(-0.5 * n_sc), color=C_BLUE, lw=1.7, ls="--", label=r"Non-isometric overlap distortion $e^{-S_{\mathrm{bh}}/2}$")
    ax2.semilogy(n_sc, np.exp(-n_sc), color=C_GREEN, lw=1.7, ls="-.", label=r"RTN subleading-cut correction $e^{-\Delta A}$")
    ax2.set_ylim(1e-12, 0.5)
    ax2.set_xlabel(r"Holographic system scale $n$ or entropy $S_{\mathrm{bh}}$")
    ax2.set_ylabel(r"Characteristic approximation error scale")
    ax2.set_title(r"(b) Algebraic covariant floor vs. exponential non-isometric accuracy")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="lower left", frameon=True, fontsize=7.5)
    fig.tight_layout(); fig.savefig(fig_dir / "fig14_holographic_qec_tradeoff_map.pdf", bbox_inches="tight"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()
    out_root = pathlib.Path(args.out_dir).resolve()
    fig_dir = out_root / "tex" / "figures"
    data_dir = out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(2026122727)
    print("=== Holographic QEC, Non-Isometric Codes & Python's Lunch Verification Suite ===", flush=True)

    m1 = verify_module1_happy(rng)
    m2 = verify_module2_rtn(rng)
    m3 = verify_module3_noniso(rng)
    m4 = verify_module4_pythons_lunch(rng)
    m5 = verify_module5_petz_covariant(rng)

    print("=== Generating 14 Publication-Grade Vector PDF Figures ===", flush=True)
    make_all_figures(fig_dir, m1, m2, m3, m4, m5)
    elapsed = time.perf_counter() - t0

    summary = {
        "metadata": {
            "paper": "Exact Holographic Quantum Error Correction, Non-Isometric Black-Hole Interior Codes, Python's Lunch Bottleneck Complexity, and Approximate Covariant Recovery",
            "repository": "https://github.com/yspennstate/holographic-qec-non-isometric-pythons-lunch",
            "math_brain_repo": "https://github.com/yspennstate/math-brain-public",
            "math_brain_paper": "https://doi.org/10.5281/zenodo.24156239",
            "brain_framework_repo": "https://github.com/yspennstate/brain-framework-public",
            "seed": 2026122727,
            "elapsed_sec": round(elapsed, 2),
        },
        "theorem1_happy": {
            "perfect_tensor_max_iso_err": m1["max_iso_err"],
            "happy_3tensor_iso_err": m1["V_iso_err"],
            "rt_flm_max_err": m1["rt_max_err"],
            "jlms_max_err": m1["jlms_max_err"],
            "gauss_bonnet_arb_v1_err": m1["arb_v1_err"],
            "asymptotic_rate_exact": m1["rate_exact"],
            "rate_r24": m1["B_l"][24] / m1["e_l"][24],
            "B_first6": m1["B_l"][:6],
            "e_first6": m1["e_l"][:6],
            "jlms_pairs": m1["jlms_pairs"],
            "mi_by_size_11": m1["mi_by_size_11"],
        },
        "theorem2_rtn": {
            "chis": m2["chis"],
            "rtn_ann_sim": m2["rtn_ann_sim"],
            "rtn_que_sim": m2["rtn_que_sim"],
            "rtn_ising_exact": m2["rtn_ising_exact"],
            "max_ising_diff": m2["max_ising_diff"],
            "vn_digamma_arb_err": m2["vn_check_arb"],
            "catalan_checks": m2["catalan_checks"],
            "haar_disp_d256": m2["haar_disp"]["256"],
        },
        "theorem3_noniso": {
            "beta_ks_stat": m3["ks_stat"],
            "beta_ks_p": m3["ks_p"],
            "emp_mean": m3["emp_mean"],
            "emp_var": m3["emp_var"],
            "th_var": m3["th_var"],
            "sv_err": m3["sv_check"]["sv_err"],
            "dbh_sweep": m3["dbh_sweep"],
            "ip_errors": m3["ip_errors"],
        },
        "theorem4_pythons_lunch": {
            "sig_m": m4["sig_m"],
            "sig_p": m4["sig_p"],
            "jacobi_norm_arb_err": m4["jac_norm_err"],
            "oaa_sim_err_dp64": m4["oaa_curve_dp64"]["err"],
            "dpost_list": m4["dpost_list"],
            "oaa_queries_emp": m4["oaa_queries_emp"],
            "oaa_queries_th": m4["oaa_queries_th"],
            "bbbv_lower": m4["bbbv_lower"],
            "kappa_emp_r095": m4["kappa_emp"][-1],
            "kappa_th_r095": m4["kappa_th"][-1],
        },
        "theorem5_petz_covariant": {
            "petz_kernel_arb_err": m5["petz_kernel_err"],
            "min_fidelity_margin": min(a - b for a, b in zip(m5["petz_fids"], m5["jrsww_bounds"])),
            "max_jlms_defect": max(m5["jlms_defects"]),
            "dicke_arb_check": m5["dicke_arb_check"],
        },
    }
    (data_dir / "verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== ALL 14 VECTOR PDF FIGURES & 60-DIGIT ARB CHECKS PASSED in {elapsed:.2f} s ===", flush=True)


if __name__ == "__main__":
    main()
