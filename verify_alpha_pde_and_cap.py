"""
verify_alpha_pde_and_cap.py
---------------------------
Resolves the alpha* = 1.3312151050 vs alpha_CAP(M=601) = 1.33439 gap:
  1. Demonstrates O(du^2) convergence of alpha_CAP(M) -> alpha* across M = 301..1201.
  2. Runs the unmodified nonlinear RK4 PDE directly at the exact CAP-free root
     alpha* = 1.3312151050 (at both M_pde = 801 and refined M_pde = 1201).
  3. Regenerates bic_fig7_physical_metric_pde.pdf (PDF only).
"""

import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib as mpl
import matplotlib.pyplot as plt

from verify_physical_metric_bic import (
    solve_static_alpha,
    cap_higgs_alpha,
    run_pde_alpha,
    extract_envelope_and_gamma,
)

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.8,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
})


def main():
    N, eps = 2, 0.30
    alpha_exact = 1.3312151050

    print("=" * 84)
    print("CHECK 1: O(du^2) CONVERGENCE OF alpha_CAP(M) -> alpha* = 1.3312151050")
    print("=" * 84)
    M_list = [301, 451, 601, 901, 1201]
    L_box = 24.0
    dus, errs = [], []
    for M_g in M_list:
        du_g = 2.0 * L_box / (M_g - 1)
        def obj(a):
            sa = solve_static_alpha(N, eps, float(a), L=L_box, tol=1e-9)
            return cap_higgs_alpha(sa, N, eps, float(a), L=L_box, M=M_g, W0=6.0, L_cap=14.0)[1]
        opt = minimize_scalar(obj, bounds=(1.329, 1.352), method="bounded", options={"xatol": 1e-6, "maxiter": 22})
        a_m = float(opt.x)
        err = abs(a_m - alpha_exact)
        dus.append(du_g)
        errs.append(err)
        print(f"  M={M_g:4d} (du={du_g:.4f}): alpha_CAP={a_m:.8f} | |alpha_CAP - alpha*|={err:.2e} | Gamma={opt.fun:.2e}")
    slope, _ = np.polyfit(np.log(dus), np.log(errs), 1)
    print(f"  => Fitted convergence order: |alpha_CAP - alpha*| ~ du^{slope:.2f} (expected 2.00)")

    print("\n" + "=" * 84)
    print("CHECK 2: NONLINEAR PDE DIRECTLY AT EXACT CAP-FREE ROOT alpha* = 1.3312151050")
    print("=" * 84)
    test_alphas = [
        (0.85, "#d62728", r"$\alpha = 0.85$ (peak)"),
        (1.00, "#1f77b4", r"$\alpha = 1.00$ (flat $O(2)$)"),
        (alpha_exact, "#2ca02c", rf"$\alpha^* = {alpha_exact:.4f}$ (BIC)"),
        (1.45, "#9467bd", r"$\alpha = 1.45$ (rebound)"),
    ]
    traces = []
    sol_prev = None
    for a_v, col, lbl in test_alphas:
        sol_v = solve_static_alpha(N, eps, a_v, L=24.0, tol=1e-10, prev_sol=sol_prev)
        sol_prev = sol_v
        om_c, gam_c, fr_c = cap_higgs_alpha(sol_v, N, eps, a_v)
        t_a, ds_a, _ = run_pde_alpha(sol_v, N, eps, a_v, L_pde=40.0, M_pde=801, dt=0.025, T_end=320.0, amp_s=0.002, sponge_on=True)
        env_a, gam_p = extract_envelope_and_gamma(t_a, ds_a, om_c, half_bw=0.14, t_min=80.0, t_max=280.0)
        print(f"  alpha={a_v:10.6f} (M_pde=801):  Om_CAP={om_c:.5f}, Gam_CAP={gam_c:.3e}, Gam_PDE={gam_p:+.3e}")
        traces.append((a_v, col, lbl, t_a, env_a, gam_c, gam_p))

    # Refined M_pde = 1201 check right at alpha* = 1.3312151050
    sol_ex = solve_static_alpha(N, eps, alpha_exact, L=24.0, tol=1e-10)
    om_ex, _, _ = cap_higgs_alpha(sol_ex, N, eps, alpha_exact, M=901)
    t_r, ds_r, _ = run_pde_alpha(sol_ex, N, eps, alpha_exact, L_pde=40.0, M_pde=1201, dt=0.016, T_end=260.0, amp_s=0.002, sponge_on=True)
    _, gam_p_ref = extract_envelope_and_gamma(t_r, ds_r, om_ex, half_bw=0.14, t_min=70.0, t_max=230.0)
    print(f"  alpha={alpha_exact:10.6f} (M_pde=1201): Gam_PDE={gam_p_ref:+.3e} (du_pde=0.0667)")

    # Regenerate clean bic_fig7_physical_metric_pde.pdf with PDE evaluated right at alpha*!
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axes[0]
    a_scan = np.linspace(0.25, 1.48, 26)
    a_c, g_c_arr = [], []
    sp = None
    for av in a_scan:
        try:
            sp = solve_static_alpha(N, eps, float(av), L=24.0, tol=1e-9, prev_sol=sp)
            _, gv, _ = cap_higgs_alpha(sp, N, eps, float(av))
            a_c.append(float(av)); g_c_arr.append(gv)
        except Exception:
            break
    ax.semilogy(a_c, np.maximum(g_c_arr, 1e-7), "k-", lw=1.4, label=r"CAP width ($M=601,\,g_c \equiv 1$)")
    for a_v, col, lbl, _, _, _, gam_p in traces:
        ax.semilogy(a_v, max(abs(gam_p), 2e-7), "o", ms=6.8, color=col, zorder=5, label=rf"PDE $\alpha={a_v:.3f}$")
    ax.axvline(1.0, color="gray", ls="--", lw=0.9)
    ax.axvline(alpha_exact, color="#2ca02c", ls=":", lw=1.2, label=rf"CAP-free $\alpha^*={alpha_exact:.4f}$")
    ax.set_xlabel(r"Physical metric exponent $\alpha$ in $f(s)=s^\alpha$")
    ax.set_ylabel(r"Higgs decay width $\Gamma_H(\alpha)$")
    ax.set_title(r"(a) Exact physical BIC ($N=2, p=2, \epsilon=0.30, g_c \equiv 1$)")
    ax.set_ylim(1e-7, 8e-3)
    ax.legend(fontsize=7.0, loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    sel_t = (traces[0][3] >= 75.0) & (traces[0][3] <= 290.0)
    for a_v, col, lbl, t_a, env_a, _, gam_p in traces:
        e_norm = env_a / env_a[np.argmin(np.abs(t_a - 80.0))]
        ax.semilogy(t_a[sel_t], e_norm[sel_t], color=col, lw=1.7, label=rf"{lbl} ($\Gamma_{{\mathrm{{PDE}}}}={gam_p:.1e}$)")
    ax.set_xlabel(r"Dimensionless time $\tau = m_\theta v t$")
    ax.set_ylabel(r"Normalized Higgs envelope $|\delta s_{\mathrm{env}}(\tau)|$")
    ax.set_title(r"(b) Real-time nonlinear PDE ring-down ($g_c \equiv 1$)")
    ax.set_ylim(0.65, 1.08)
    ax.legend(fontsize=7.0, loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    plt.savefig("bic_fig7_physical_metric_pde.pdf")
    plt.close(fig)
    print("\nSaved: bic_fig7_physical_metric_pde.pdf")


if __name__ == "__main__":
    main()