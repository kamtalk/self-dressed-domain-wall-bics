"""
make_bic_paper_figures.py
-------------------------
Standalone publication-figure and table generator for the focused BIC paper:
"Self-Dressed Bound States in the Continuum and Suppressed Higgs Radiation
 in Topological Domain Walls"

Generates (vector PDF + 150-dpi PNG previews):
  1. bic_fig1_tower_and_locus.pdf
  2. bic_fig2_locus_and_universality.pdf
  3. bic_fig3_mechanism_schur.pdf
  4. bic_fig4_wavefunction_interference.pdf

Also prints complete, reproducible console tables for all paper numbers:
  - 1st, 2nd, and 3rd BIC zeros at eps = 0.35 (N=2, p=2) + CAP/grid checks
  - BIC locus g_c1*(eps) across eps = 0.20 -> 0.415 and Gamma_H(g_c=1)
  - Universality sweeps for (N=3, p=2, eps=0.50) and (N=2, p=3, eps=0.25)
  - Exact Schur-complement mechanism split & fixed (1/f_r)-normalized overlap
"""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import minimize_scalar
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh, splu
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.8,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
})


# -----------------------------------------------------------------------------
# 1. Core potential, static wall BVP solver, and parity reflection
# -----------------------------------------------------------------------------
def radial_potential_p(s, N, eps, p=2):
    """V_p(s) = [N^2 / (2 p^2 eps^2)] (s^p - 1)^2, normalized to V_p''(1) = N^2/eps^2."""
    pref = N**2 / (p * eps**2)
    s_safe = np.maximum(s, 1e-12)
    if p == 1:
        V = 0.5 * pref * (s_safe - 1.0) ** 2
        dV = pref * (s_safe - 1.0)
        d2V = np.full_like(s_safe, pref, dtype=float)
    else:
        sp = s_safe**p
        V = (pref / (2.0 * p)) * (sp - 1.0) ** 2
        dV = pref * (sp - 1.0) * (s_safe ** (p - 1))
        d2V = pref * ((2 * p - 1) * (s_safe ** (2 * p - 2)) - (p - 1) * (s_safe ** (p - 2)))
    return V, dV, d2V


def solve_static_wall(N, eps, p=2, L=24.0, tol=1e-10, prev_sol=None):
    def ode(u, y):
        s, ds, phi, dphi = y
        s_safe = np.maximum(s, 1e-6)
        _, dV, _ = radial_potential_p(s, N, eps, p=p)
        d2s = (s * dphi**2 + dV) / (N**2)
        d2phi = (np.sin(phi) - 2.0 * s * ds * dphi) / (s_safe**2)
        return np.vstack([ds, d2s, dphi, d2phi])

    def bc(ya, yb):
        return np.array([
            ya[1],               # s'(0) = 0
            ya[2] - np.pi,       # phi(0) = pi
            yb[0] - 1.0,         # s(L) = 1
            yb[2] - 2.0 * np.pi  # phi(L) = 2*pi
        ])

    u_init = np.linspace(0.0, L, 400)
    if prev_sol is not None:
        # Always resample onto a clean 400-node grid to avoid cumulative mesh bloat
        y_init = prev_sol.sol(np.minimum(u_init, prev_sol.x[-1]))
    else:
        sech = 1.0 / np.cosh(u_init)
        s0 = np.clip(1.0 - (4.0 * eps**2 / N**2) * sech**2, 0.25, 1.0)
        ds0 = (8.0 * eps**2 / N**2) * (sech**2) * np.tanh(u_init)
        phi0 = 4.0 * np.arctan(np.exp(u_init))
        dphi0 = 2.0 * sech
        y_init = np.vstack([s0, ds0, phi0, dphi0])

    sol = solve_bvp(ode, bc, u_init, y_init, tol=tol, max_nodes=80000)
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed at N={N}, p={p}, eps={eps}: {sol.message}")
    return sol


def solve_static_continued(N, eps_target, p=2, L=24.0, tol=1e-10, prev_sol=None, prev_eps=None):
    if prev_sol is not None and prev_eps is not None:
        n_steps = max(1, int(np.ceil(abs(eps_target - prev_eps) / 0.04)))
        eps_steps = list(np.linspace(prev_eps, eps_target, n_steps + 1))[1:]
        sol = prev_sol
    elif eps_target <= 0.12:
        return solve_static_wall(N, eps_target, p=p, L=L, tol=tol)
    elif N == 2 and p == 2:
        milestones = [0.10, 0.18, 0.26, 0.34, 0.37, 0.39, 0.40, 0.408, 0.412, 0.415]
        eps_steps = [e for e in milestones if e < eps_target - 1e-9] + [eps_target]
        sol = None
    else:
        n_steps = int(np.ceil((eps_target - 0.10) / 0.06)) + 1
        eps_steps = list(np.linspace(0.10, eps_target, n_steps))
        sol = None

    for i, e in enumerate(eps_steps):
        step_tol = tol if i == len(eps_steps) - 1 else 1e-8
        sol = solve_static_wall(N, float(e), p=p, L=L, tol=step_tol, prev_sol=sol)
    return sol


def eval_full_domain(sol, u_grid):
    L_sol = sol.x[-1]
    u_abs = np.minimum(np.abs(u_grid), L_sol)
    sgn = np.where(u_grid < 0.0, -1.0, 1.0)
    y = sol.sol(u_abs)
    s = y[0]
    ds = sgn * y[1]
    phi = np.where(u_grid < 0.0, 2.0 * np.pi - y[2], y[2])
    dphi = y[3]
    return s, ds, phi, dphi


# -----------------------------------------------------------------------------
# 2. Coupled 2x2 operator, CAP continuation, Schur self-energy, odd phase mode
# -----------------------------------------------------------------------------
def build_blocks(sol, N, eps, p=2, L=24.0, M=601, W0=6.0, L_cap=14.0):
    u_grid = np.linspace(-L, L, M)
    du = u_grid[1] - u_grid[0]
    s, _, phi, dphi = eval_full_domain(sol, u_grid)
    n = M - 2
    u_i, s_i, phi_i, dphi_i = u_grid[1:-1], s[1:-1], phi[1:-1], dphi[1:-1]
    _, _, d2V_i = radial_potential_p(s_i, N, eps, p=p)

    off1 = np.ones(n - 1) / (2.0 * du)
    D1 = sparse.diags([-off1, off1], [-1, 1], format="csr")
    D2 = sparse.diags(
        [np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)],
        [-1, 0, 1], format="csr"
    ) / du**2

    H11 = -(N**2) * D2 + sparse.diags(dphi_i**2 + d2V_i, 0, format="csr")
    s_half2 = 0.5 * (s[:-1] ** 2 + s[1:] ** 2)
    H22 = sparse.diags(
        [-s_half2[1:-1] / du**2,
         (s_half2[:-1] + s_half2[1:]) / du**2 + np.cos(phi_i),
         -s_half2[1:-1] / du**2],
        [-1, 0, 1], format="csr"
    )
    H12 = sparse.diags(2.0 * s_i * dphi_i, 0, format="csr") @ D1

    M11_diag = np.full(n, float(N**2))
    M22_diag = s_i**2
    inv_sqrt_M = sparse.diags(
        np.concatenate([1.0 / np.sqrt(M11_diag), 1.0 / s_i]), 0, format="csr"
    )

    w_cap = np.maximum((np.abs(u_i) - L_cap) / (L - L_cap), 0.0)
    W_cap = W0 * (w_cap**3)
    W_mat = 1j * sparse.diags(np.concatenate([W_cap, W_cap]), 0, format="csr")

    return {
        "u_i": u_i, "du": du, "n": n, "s_i": s_i, "dphi_i": dphi_i,
        "H11": H11, "H22": H22, "H12": H12,
        "M11_diag": M11_diag, "M22_diag": M22_diag,
        "inv_sqrt_M": inv_sqrt_M, "W_cap": W_cap, "W_mat": W_mat,
    }


def pt_guess(N, p, eps):
    ell = 0.5 * (-1.0 + np.sqrt(1.0 + 16.0 * (3 * p - 4) / (N**2)))
    return eps**-2 - ell**2


def uncoupled_higgs_mode(blk, N, eps, p=2):
    A11 = (blk["H11"] / (N**2)).tocsc()
    ev, ec = eigsh(A11, k=2, sigma=pt_guess(N, p, eps), which="LM")
    idx = int(np.argmin(ev))
    v = ec[:, idx].astype(complex)
    v /= np.linalg.norm(v)
    if np.real(v[len(v) // 2]) < 0:
        v = -v
    return float(ev[idx]), v


def even_parity_fraction(vec):
    even = 0.5 * (vec + vec[::-1])
    return float(np.sum(np.abs(even) ** 2) / max(np.sum(np.abs(vec) ** 2), 1e-30))


def track_gc_sweep(sol, N, eps, p=2, g_grid=None, L=24.0, M=601, W0=6.0, L_cap=14.0):
    blk = build_blocks(sol, N, eps, p=p, L=L, M=M, W0=W0, L_cap=L_cap)
    n = blk["n"]
    ev0, v0_r = uncoupled_higgs_mode(blk, N, eps, p=p)
    v_prev = np.concatenate([v0_r, np.zeros(n, dtype=complex)])
    ev_prev = complex(ev0, 0.0)

    results = []
    for g_c in g_grid:
        H_g = sparse.bmat(
            [[blk["H11"], g_c * blk["H12"]],
             [g_c * blk["H12"].T, blk["H22"]]],
            format="csr"
        )
        A_g = (blk["inv_sqrt_M"] @ H_g @ blk["inv_sqrt_M"] - blk["W_mat"]).tocsc()
        ev, ec = eigs(A_g, k=14, sigma=ev_prev, which="LM")

        best_idx, best_score = None, -1.0
        scored = []
        for k in range(len(ev)):
            vk = ec[:, k] / np.linalg.norm(ec[:, k])
            ov = abs(np.vdot(v_prev, vk))
            fr = float(np.sum(np.abs(vk[:n]) ** 2))
            ep_r = even_parity_fraction(vk[:n])
            om = np.sqrt(ev[k])
            if om.real < 0:
                om = -om
            scored.append((ov, k, vk, om, fr, ep_r, ev[k]))
            if ep_r > 0.70 and ov > best_score:
                best_score = ov
                best_idx = k

        scored.sort(key=lambda x: x[0], reverse=True)
        if best_idx is None:
            ov, _, vk, om, fr, ep_r, ev_b = scored[0]
        else:
            for item in scored:
                if item[1] == best_idx:
                    ov, _, vk, om, fr, ep_r, ev_b = item
                    break

        if np.real(vk[n // 2]) < 0:
            vk = -vk
        v_prev = vk
        ev_prev = ev_b
        results.append({
            "g_c": float(g_c),
            "om_r": float(om.real),
            "gam": float(-2.0 * om.imag),
            "ev": ev_b,
            "fr": fr,
            "ep_r": ep_r,
            "ov": float(ov),
            "v_r": vk[:n].copy(),
        })
    return blk, ev0, v0_r, results


def refine_bic_zero(sol, N, eps, g_lo, g_hi, p=2, L=24.0, M=601, W0=6.0, L_cap=14.0):
    def eval_g(g):
        n_lead = max(16, int(np.ceil(g / 0.08)))
        grid = np.concatenate([np.linspace(0.05, max(0.10, g - 0.05), n_lead), np.array([g])])
        _, _, _, rr = track_gc_sweep(sol, N, eps, p=p, g_grid=grid, L=L, M=M, W0=W0, L_cap=L_cap)
        return rr[-1]["gam"], rr[-1]["om_r"], rr[-1]["fr"]

    opt = minimize_scalar(
        lambda g: eval_g(float(g))[0],
        bounds=(g_lo, g_hi),
        method="bounded",
        options={"xatol": 1e-5, "maxiter": 22},
    )
    g_star = float(opt.x)
    gam_star, om_star, fr_star = eval_g(g_star)
    return g_star, gam_star, om_star, fr_star


def schur_self_energy(blk, ev, v_r, N):
    v_n = v_r / np.linalg.norm(v_r)
    rhs = (blk["H12"].T @ (v_n / float(N))).astype(complex)
    G_inv = (
        blk["H22"].astype(complex)
        - sparse.diags(ev * blk["M22_diag"] + 1j * blk["M22_diag"] * blk["W_cap"], 0, format="csc")
    ).tocsc()
    sol_phi = splu(G_inv).solve(rhs)
    sigma = np.vdot(rhs, sol_phi)
    om_r = np.sqrt(ev).real
    return sigma, float(sigma.imag / om_r)


def compute_odd_phase_mode(sol, om_r, u_max=24.0, n_pts=1201):
    def ode(u, y):
        phi_f, dphi_f = y
        s, ds, phiW, _ = eval_full_domain(sol, np.array([u]))
        s0, ds0, pW0 = s[0], ds[0], phiW[0]
        d2phi_f = ((np.cos(pW0) - om_r**2 * s0**2) * phi_f - 2.0 * s0 * ds0 * dphi_f) / (s0**2)
        return [dphi_f, d2phi_f]

    u_pos = np.linspace(0.0, u_max, n_pts // 2 + 1)
    ivp = solve_ivp(ode, (0.0, u_max), [0.0, 1.0], t_eval=u_pos, rtol=1e-10, atol=1e-12)
    phi_pos, dphi_pos = ivp.y[0], ivp.y[1]
    k0 = np.sqrt(max(om_r**2 - 1.0, 1e-12))
    amp = np.sqrt(phi_pos[-1] ** 2 + (dphi_pos[-1] / k0) ** 2)
    phi_pos /= amp
    dphi_pos /= amp
    u_full = np.concatenate([-u_pos[:0:-1], u_pos])
    phi_full = np.concatenate([-phi_pos[:0:-1], phi_pos])
    dphi_full = np.concatenate([dphi_pos[:0:-1], dphi_pos])
    return u_full, phi_full, dphi_full, k0


def align_phase_shoulder(vec):
    i_pk = int(np.argmax(np.abs(vec)))
    return vec * np.exp(-1j * np.angle(vec[i_pk]))


def gamma_H_rigid_fgr(eps):
    om0 = np.sqrt(eps**-2 - 1.0)
    k0 = np.sqrt(om0**2 - 1.0)
    return (4.0 * np.pi**2 / 9.0) * k0 * om0 / (np.sinh(0.5 * np.pi * k0) ** 2)


def save_both(fig, stem):
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}_preview.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {stem}.pdf (+ {stem}_preview.png)")


# -----------------------------------------------------------------------------
# 3. Main driver: compute all data, print tables, generate 4 vector figures
# -----------------------------------------------------------------------------
def main():
    print("=" * 84)
    print("GENERATING BIC PAPER FIGURES & VERIFIED CONSOLE TABLES")
    print("=" * 84)

    # ---- A. Extended sweep at eps = 0.35 (N=2, p=2) up to g_c = 3.60 ----
    print("\n[1/5] Extended tower sweep at eps = 0.35 (N=2, p=2, g_c in [0.05, 3.60])...")
    sol35 = solve_static_continued(2, 0.35, p=2, L=24.0)
    g_ext = np.concatenate([
        np.array([0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]),
        np.linspace(1.05, 3.60, 52),
    ])
    blk35, ev0_35, v0_35, r_ext = track_gc_sweep(sol35, 2, 0.35, p=2, g_grid=g_ext, L=24.0, M=601, W0=6.0, L_cap=14.0)

    g1_star, gam1, om1, fr1 = refine_bic_zero(sol35, 2, 0.35, 1.24, 1.31)
    g2_star, gam2, om2, fr2 = refine_bic_zero(sol35, 2, 0.35, 2.31, 2.40)
    g3_star, gam3, om3, fr3 = refine_bic_zero(sol35, 2, 0.35, 3.28, 3.44)
    print(f"  1st BIC: g_c1* = {g1_star:.6f}, Om_r = {om1:.6f}, Gamma = {gam1:.3e}, f_r = {fr1:.4f}")
    print(f"  2nd BIC: g_c2* = {g2_star:.6f}, Om_r = {om2:.6f}, Gamma = {gam2:.3e}, f_r = {fr2:.4f}")
    print(f"  3rd BIC: g_c3* = {g3_star:.6f}, Om_r = {om3:.6f}, Gamma = {gam3:.3e}, f_r = {fr3:.4f}")
    print(f"  Spacings: g2*-g1* = {g2_star - g1_star:.4f}, g3*-g2* = {g3_star - g2_star:.4f}")

    # Multi-eps linear comparison (eps = 0.25, 0.30, 0.35)
    g_multi = np.concatenate([
        np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]),
        np.linspace(1.05, 2.00, 20),
    ])
    runs_eps = {}
    sol_prev, eps_prev = None, None
    for eps in (0.25, 0.30, 0.35):
        sol_e = solve_static_continued(2, eps, p=2, L=24.0, prev_sol=sol_prev, prev_eps=eps_prev)
        sol_prev, eps_prev = sol_e, eps
        _, _, _, re_m = track_gc_sweep(sol_e, 2, eps, p=2, g_grid=g_multi, L=24.0, M=601, W0=6.0, L_cap=14.0)
        runs_eps[eps] = re_m

    # ---- Figure 1: Tower + multi-eps turnover ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axes[0]
    ax.semilogy([r["g_c"] for r in r_ext], [max(r["gam"], 1e-8) for r in r_ext],
                "o-", ms=2.8, color="#1f77b4", label=r"CAP width $\Gamma_H(g_c)$")
    ax.axvline(1.0, color="k", ls="--", lw=1.0, label=r"Physical $g_c = 1$")
    for gk, col, nm in [(g1_star, "#d62728", "1st"), (g2_star, "#9467bd", "2nd"), (g3_star, "#2ca02c", "3rd")]:
        ax.axvline(gk, color=col, ls=":", lw=1.2, label=rf"{nm} BIC ($g_c^*={gk:.3f}$)")
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"Decay width $\Gamma_H(g_c)$")
    ax.set_title(r"(a) Parametric tower of BICs ($\epsilon=0.35,\,N=2,\,p=2$)")
    ax.set_xlim(0.0, 3.65)
    ax.set_ylim(2e-7, 0.05)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    for eps, col in [(0.25, "#1f77b4"), (0.30, "#ff7f0e"), (0.35, "#2ca02c")]:
        rr = runs_eps[eps]
        ax.plot([r["g_c"] for r in rr], [r["gam"] for r in rr], "o-", ms=3.0, color=col, label=rf"$\epsilon={eps:.2f}$")
    ax.axvline(1.0, color="k", ls="--", lw=1.0, label=r"Physical $g_c = 1$")
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"Decay width $\Gamma_H(g_c)$")
    ax.set_title(r"(b) Non-monotonic turnover across $\epsilon$ ($N=2,\,p=2$)")
    ax.set_xlim(0.0, 2.02)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_both(fig, "bic_fig1_tower_and_locus")

    # ---- B. BIC locus g_c1*(eps) & Universality across (N, p) ----
    print("\n[2/5] Computing BIC locus g_c1*(eps) and universality sweeps...")
    eps_vals = [0.20, 0.25, 0.30, 0.35, 0.38, 0.40, 0.41, 0.415]
    locus_rows = []
    print(f"  {'eps':>6s} | {'g_c1*':>9s} | {'Om_H*':>8s} | {'Gam(g*)':>10s} | {'Gam(g=1)':>10s} | {'Gam_FGR':>10s} | {'FGR/CAP':>7s} | {'f_r*':>6s}")
    print("  " + "-" * 84)
    sol_chain, eps_chain = None, None
    for e in eps_vals:
        sol_e = solve_static_continued(2, e, p=2, L=24.0, prev_sol=sol_chain, prev_eps=eps_chain)
        sol_chain, eps_chain = sol_e, e
        g_scan = np.concatenate([np.linspace(0.05, 1.00, 12), np.linspace(1.05, 1.75, 15)])
        _, _, _, re_s = track_gc_sweep(sol_e, 2, e, p=2, g_grid=g_scan, L=24.0, M=601, W0=6.0, L_cap=14.0)
        g_at_1 = min(re_s, key=lambda r: abs(r["g_c"] - 1.0))["gam"]
        gams_s = np.array([r["gam"] for r in re_s])
        gs_s = np.array([r["g_c"] for r in re_s])
        i_pk = int(np.argmax(gams_s))
        g_approx = float(gs_s[i_pk + int(np.argmin(gams_s[i_pk:]))])
        gs_st, gm_st, om_st, fr_st = refine_bic_zero(sol_e, 2, e, max(0.80, g_approx - 0.12), min(1.75, g_approx + 0.12))
        gfgr = gamma_H_rigid_fgr(e)
        locus_rows.append((e, gs_st, om_st, gm_st, g_at_1, gfgr, fr_st))
        print(f"  {e:6.3f} | {gs_st:9.5f} | {om_st:8.5f} | {gm_st:10.3e} | {g_at_1:10.6f} | {gfgr:10.3e} | {gfgr/g_at_1:6.2f}x | {fr_st:6.4f}")

    # Universality across (N, p)
    g_univ = np.concatenate([
        np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]),
        np.linspace(1.05, 2.20, 24),
    ])
    univ_configs = [
        (2, 2, 0.35, r"$N=2,\,p=2,\,\epsilon=0.35$", "#1f77b4", "o"),
        (3, 2, 0.50, r"$N=3,\,p=2,\,\epsilon=0.50$", "#ff7f0e", "s"),
        (2, 3, 0.25, r"$N=2,\,p=3,\,\epsilon=0.25$", "#2ca02c", "^"),
    ]
    univ_data = []
    for N_u, p_u, e_u, lbl, col, mk in univ_configs:
        sol_u = solve_static_continued(N_u, e_u, p=p_u, L=24.0)
        _, _, _, ru = track_gc_sweep(sol_u, N_u, e_u, p=p_u, g_grid=g_univ, L=24.0, M=601, W0=6.0, L_cap=14.0)
        gams_u = np.array([r["gam"] for r in ru])
        gs_u = np.array([r["g_c"] for r in ru])
        i_pk = int(np.argmax(gams_u))
        i_mn = i_pk + int(np.argmin(gams_u[i_pk:]))
        print(f"  Universality ({N_u}, p={p_u}, eps={e_u:.2f}): peak g_c={gs_u[i_pk]:.2f} ({gams_u[i_pk]:.6f}) -> min g_c={gs_u[i_mn]:.2f} ({gams_u[i_mn]:.6f})")
        univ_data.append((gs_u, gams_u, lbl, col, mk))

    # ---- Figure 2: Locus + Universality ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axes[0]
    es_l = [r[0] for r in locus_rows]
    gs_l = [r[1] for r in locus_rows]
    g1_l = [r[4] for r in locus_rows]
    l1, = ax.plot(es_l, gs_l, "s-", ms=5.0, color="#d95f02", label=r"1st BIC locus $g_{c,1}^*(\epsilon)$")
    ax.axhline(1.0, color="k", ls="--", lw=0.9, label=r"Physical $g_c = 1$")
    ax.axvline(0.4215, color="#d62728", ls=":", lw=1.1, label=r"Fold $\epsilon_c = 0.4215$")
    ax.set_xlabel(r"$\epsilon = m_\theta / m_r$")
    ax.set_ylabel(r"BIC coupling $g_{c,1}^*(\epsilon)$", color="#b04a00")
    ax.set_ylim(0.95, 1.48)
    ax.set_title(r"(a) BIC locus & physical width approaching the fold")
    ax.grid(alpha=0.25)

    ax_r = ax.twinx()
    l2, = ax_r.plot(es_l, np.array(g1_l) * 1e3, "o--", ms=3.8, color="#1f77b4", label=r"$\Gamma_H(g_c=1)\times 10^3$")
    ax_r.set_ylabel(r"$\Gamma_H(g_c=1)\;(\times 10^{-3})$", color="#1f77b4")
    ax_r.tick_params(axis="y", colors="#1f77b4")
    ax_r.set_ylim(0.0, 14.0)
    lines = [l1, l2]
    ax.legend(lines + [plt.Line2D([], [], color="k", ls="--", lw=0.9),
                       plt.Line2D([], [], color="#d62728", ls=":", lw=1.1)],
              [l1.get_label(), l2.get_label(), r"Physical $g_c=1$", r"Fold $\epsilon_c=0.4215$"],
              loc="center left", fontsize=7.4, frameon=True, framealpha=0.92)

    ax = axes[1]
    for gs_u, gams_u, lbl, col, mk in univ_data:
        ax.semilogy(gs_u, np.maximum(gams_u / np.max(gams_u), 1e-4), marker=mk, ms=3.4, ls="-", color=col, label=lbl)
    ax.axvline(1.0, color="k", ls="--", lw=0.9, label=r"Physical $g_c = 1$")
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"Normalized width $\Gamma_H(g_c) / \Gamma_{\max}$")
    ax.set_title(r"(b) Universality across $(N,\,p)$")
    ax.set_xlim(0.0, 2.22)
    ax.set_ylim(5e-4, 2.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    save_both(fig, "bic_fig2_locus_and_universality")

    # ---- C. Exact Schur mechanism split & fixed (1/f_r) single-channel overlap ----
    print("\n[3/5] Computing Schur-complement split & fixed single-channel overlap (eps=0.35)...")
    g_mech = np.array([
        0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
        1.05, 1.10, 1.15, 1.20, 1.25, g1_star, 1.30, 1.35, 1.40, 1.50, 1.60, 1.75,
        1.90, 2.00, 2.15, 2.25, g2_star, 2.45, 2.60
    ])
    g_mech = np.sort(np.unique(g_mech))
    blk_m, _, v0_m, r_m = track_gc_sweep(sol35, 2, 0.35, p=2, g_grid=g_mech, L=24.0, M=601, W0=6.0, L_cap=14.0)
    u_i, du = blk_m["u_i"], blk_m["du"]
    W_kern = 2.0 * blk_m["s_i"] * blk_m["dphi_i"]

    bare_g2, dressed_g2, ov_g2 = [], [], []
    print(f"  {'g_c':>7s} | {'Om_r':>7s} | {'f_r':>5s} | {'CAP/g^2':>9s} | {'Bare/g^2':>9s} | {'Dressed':>9s} | {'Overlap/g^2':>11s} | {'|<v0|vr>|^2':>11s}")
    print("  " + "-" * 86)
    for r in r_m:
        sig_b, gb = schur_self_energy(blk_m, r["ev"], v0_m, 2)
        _, gd = schur_self_energy(blk_m, r["ev"], r["v_r"], 2)
        u_p, _, dphi_p, k0 = compute_odd_phase_mode(sol35, r["om_r"], u_max=24.0, n_pts=1201)
        dphi_interp = np.interp(u_i, u_p, dphi_p)
        vr_unit = r["v_r"] / np.linalg.norm(r["v_r"])
        xi_unit = align_phase_shoulder((vr_unit / np.sqrt(du)) / 2.0)
        J_u = np.trapezoid(xi_unit * W_kern * dphi_interp, u_i)
        g2_ov = float((abs(J_u) ** 2) / (2.0 * r["om_r"] * k0))

        bare_g2.append(gb)
        dressed_g2.append(gd)
        ov_g2.append(g2_ov)
        if any(abs(r["g_c"] - t) < 1e-4 for t in [0.05, 0.30, 0.60, 1.00, 1.20, g1_star, 1.35, 1.75, g2_star]):
            ov0 = float(abs(np.vdot(v0_m, vr_unit)) ** 2)
            print(
                f"  {r['g_c']:7.4f} | {r['om_r']:7.4f} | {r['fr']:5.3f} | "
                f"{r['gam']/r['g_c']**2:9.6f} | {gb:9.6f} | {gd:9.6f} | {g2_ov:11.6f} | {ov0:11.4f}"
            )

    # ---- Figure 3: Schur mechanism split + Re(Om) & f_r ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axes[0]
    gs_m = [r["g_c"] for r in r_m]
    ax.semilogy(gs_m, [max(r["gam"] / r["g_c"]**2, 1e-7) for r in r_m], "o-", ms=3.5, color="#2ca02c", label=r"Exact CAP $\Gamma_H/g_c^2$")
    ax.semilogy(gs_m, np.maximum(bare_g2, 1e-7), "s--", ms=3.0, color="#d62728", label=r"Bare $\xi_H^{(0)}$ at $\Omega_H(g_c)$")
    ax.semilogy(gs_m, np.maximum(dressed_g2, 1e-7), "k:", lw=1.7, label=r"Dressed $\xi_H(g_c)$ Schur")
    ax.semilogy(gs_m, np.maximum(ov_g2, 1e-7), "^", ms=3.5, color="#9467bd", alpha=0.85, label=r"Unit-norm $|J|^2/(2\Omega_H k_0)$")
    ax.axvline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"Reduced width $\Gamma_H / g_c^2$")
    ax.set_title(r"(a) Schur mechanism split ($\epsilon=0.35,\,N=2,\,p=2$)")
    ax.set_ylim(2e-6, 0.35)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    l_om, = ax.plot(gs_m, [r["om_r"] - 1.0 / 0.35 for r in r_m], "o-", ms=3.2, color="#1f77b4", label=r"$\mathrm{Re}\,\Omega_H - \epsilon^{-1}$")
    ax.axvline(1.0, color="k", ls="--", lw=0.9)
    ax.axvline(g1_star, color="#d62728", ls=":", lw=1.0)
    ax.axvline(g2_star, color="#9467bd", ls=":", lw=1.0)
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"$\mathrm{Re}\,\Omega_H(g_c) - \epsilon^{-1}$", color="#1f77b4")
    ax.tick_params(axis="y", colors="#1f77b4")
    ax.set_title(r"(b) Threshold approach & self-localization at BICs")
    ax.grid(alpha=0.25)

    ax_f = ax.twinx()
    l_fr, = ax_f.plot(gs_m, [r["fr"] for r in r_m], "s--", ms=3.0, color="#d95f02", label=r"Radial fraction $f_r$")
    ax_f.set_ylabel(r"Radial norm fraction $f_r$", color="#d95f02")
    ax_f.tick_params(axis="y", colors="#d95f02")
    ax_f.set_ylim(0.50, 1.03)
    ax.legend([l_om, l_fr], [l_om.get_label(), l_fr.get_label()], loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    plt.tight_layout()
    save_both(fig, "bic_fig3_mechanism_schur")

    # ---- D. Real-space wavefunctions & destructive interference ----
    print("\n[4/5] Computing unit-norm wavefunctions & signed overlap integrands...")
    sel_list = [
        (0.05, "#1f77b4", "0.05"),
        (0.60, "#ff7f0e", "0.60"),
        (1.00, "#2ca02c", "1.00"),
        (g1_star, "#d62728", f"{g1_star:.3f}*"),
        (1.75, "#9467bd", "1.75"),
    ]
    print(f"  {'g_c':>7s} | {'Re(J)':>10s} | {'Im(J)':>10s} | {'|J|':>9s} | {'Gam_pred':>10s} | {'Gam_CAP':>10s} | {'err%':>6s}")
    print("  " + "-" * 74)
    wfn_data = {}
    for g_sel, col, lbl in sel_list:
        rm = min(r_m, key=lambda r: abs(r["g_c"] - g_sel))
        u_p, _, dphi_p, k0 = compute_odd_phase_mode(sol35, rm["om_r"], u_max=24.0, n_pts=1201)
        dphi_interp = np.interp(u_i, u_p, dphi_p)
        vr_unit = rm["v_r"] / np.linalg.norm(rm["v_r"])
        xi_unit = align_phase_shoulder((vr_unit / np.sqrt(du)) / 2.0)
        integ = xi_unit * W_kern * dphi_interp
        J_val = np.trapezoid(integ, u_i)
        gam_p = (rm["g_c"] ** 2) * (abs(J_val) ** 2) / (2.0 * rm["om_r"] * k0)
        err_pct = 100.0 * abs(gam_p - rm["gam"]) / max(rm["gam"], 1e-12)
        wfn_data[g_sel] = (xi_unit.real, integ.real, J_val, rm["gam"], col, lbl)
        err_str = f"{err_pct:5.1f}%" if rm["gam"] > 1e-6 else "   ---"
        print(f"  {rm['g_c']:7.4f} | {J_val.real:+10.5f} | {J_val.imag:+10.5f} | {abs(J_val):9.5f} | {gam_p:10.6f} | {rm['gam']:10.6f} | {err_str}")

    # ---- Figure 4: Wavefunction reshaping + core-vs-shoulder cancellation ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axes[0]
    mask_w = np.abs(u_i) <= 7.0
    for g_sel in [0.05, 1.00, g1_star, 1.75]:
        xi_re, _, _, gm, col, lbl = wfn_data[g_sel]
        ax.plot(u_i[mask_w], xi_re[mask_w], color=col, lw=1.6, label=rf"$g_c={lbl}$ ($\Gamma={gm:.4f}$)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"$\mathrm{Re}\,\xi_H(u)$ (unit-norm, shoulder-aligned)")
    ax.set_title(r"(a) Repulsive-core reshaping of radial mode ($\epsilon=0.35$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    ax = axes[1]
    mask_i = np.abs(u_i) <= 4.5
    for g_sel in [0.05, 0.60, g1_star, 1.75]:
        _, integ_re, J_val, _, col, lbl = wfn_data[g_sel]
        ax.plot(u_i[mask_i], integ_re[mask_i], color=col, lw=1.6, label=rf"$g_c={lbl}$ ($|J|={abs(J_val):.3f}$)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"$\mathrm{Re}[\xi_H(u)\,2s_W\phi_W'\,\partial_u\varphi_{k_0}^{\mathrm{odd}}(u)]$")
    ax.set_title(r"(b) Core-vs-shoulder destructive interference ($\epsilon=0.35$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_both(fig, "bic_fig4_wavefunction_interference")

    # ---- E. Grid & CAP convergence table at g_c = 1.00, g_c1*, g_c2*, g_c3* ----
    print("\n[5/5] Grid & CAP absorber convergence table at eps = 0.35 (N=2, p=2)...")
    for g_chk, tag in [
        (1.00, "physical g_c=1"),
        (g1_star, "1st BIC"),
        (g2_star, "2nd BIC"),
        (g3_star, "3rd BIC"),
    ]:
        print(f"  -- {tag} (g_c = {g_chk:.6f}) --")
        for W0_c, L_c, M_c in [
            (4.0, 24.0, 601),
            (6.0, 24.0, 601),
            (10.0, 24.0, 601),
            (6.0, 24.0, 901),
            (6.0, 30.0, 901),
        ]:
            n_lead = max(18, int(np.ceil(g_chk / 0.08)))
            grid_c = np.concatenate([np.linspace(0.05, g_chk - 0.05, n_lead), np.array([g_chk])])
            _, _, _, rc = track_gc_sweep(sol35, 2, 0.35, p=2, g_grid=grid_c, L=L_c, M=M_c, W0=W0_c, L_cap=L_c - 10.0)
            last = rc[-1]
            print(f"     W0={W0_c:4.1f}, L={L_c:4.0f}, M={M_c}: Om_r={last['om_r']:.6f}, Gamma={last['gam']:.3e}, f_r={last['fr']:.4f}")

    # Refined check of 3rd BIC on larger box L=32 (evanescent radial tail clearance)
    sol35_big = solve_static_continued(2, 0.35, p=2, L=32.0)
    g3_big, gam3_big, om3_big, fr3_big = refine_bic_zero(sol35_big, 2, 0.35, 3.25, 3.45, L=32.0, M=751, W0=6.0, L_cap=22.0)
    print(f"\n  Refined 3rd BIC on larger box (L=32, L_cap=22, M=751):")
    print(f"     g_c3* = {g3_big:.6f}, Om_r = {om3_big:.6f}, Gamma = {gam3_big:.3e}, f_r = {fr3_big:.4f}")

    print("\nDone! All 4 publication PDFs and preview PNGs generated.")


if __name__ == "__main__":
    main()