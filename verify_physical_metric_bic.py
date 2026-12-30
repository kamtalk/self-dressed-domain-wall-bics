"""
verify_physical_metric_bic.py
-----------------------------
Direct REAL-TIME NONLINEAR PDE verification of a self-dressed Higgs BIC in an
UNMODIFIED, energy-conserving curved-metric O(2) Lagrangian (g_c == 1 EXACTLY!):

    L = (N^2/2) s_t^2 + (1/2) s^{2 alpha} phi_t^2
        - (N^2/2) s_x^2 - (1/2) s^{2 alpha} phi_x^2
        - V_2(s) - (1 - cos phi)

Runs to T_end = 320 and fits over tau in [80, 290] (after initial sech(u)
continuum transient clears into the sponge) at alpha = 0.85, 1.00, alpha*, 1.45.

Output: bic_fig7_physical_metric_pde.pdf (PDF only) + console tables.
"""

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import minimize_scalar
from scipy import sparse
from scipy.sparse.linalg import eigs
import matplotlib as mpl
import matplotlib.pyplot as plt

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


def V2_funcs(s, N, eps):
    pref = N**2 / (2.0 * eps**2)
    return 0.25 * pref * (s**2 - 1.0) ** 2, pref * (s**2 - 1.0) * s, pref * (3.0 * s**2 - 1.0)


def solve_static_alpha(N, eps, alpha, L=24.0, tol=1e-10, prev_sol=None):
    def ode(u, y):
        s, ds, phi, dphi = y
        s_safe = np.maximum(s, 1e-6)
        _, dV, _ = V2_funcs(s_safe, N, eps)
        s2a = s_safe ** (2.0 * alpha)
        s2am1 = s_safe ** (2.0 * alpha - 1.0)
        return np.vstack([
            ds,
            (alpha * s2am1 * dphi**2 + dV) / (N**2),
            dphi,
            (np.sin(phi) - 2.0 * alpha * s2am1 * ds * dphi) / s2a,
        ])

    def bc(ya, yb):
        return np.array([ya[1], ya[2] - np.pi, yb[0] - 1.0, yb[2] - 2.0 * np.pi])

    u_init = np.linspace(0.0, L, 400)
    if prev_sol is not None:
        y_init = prev_sol.sol(np.minimum(u_init, prev_sol.x[-1]))
    else:
        sech = 1.0 / np.cosh(u_init)
        amp = min(4.0 * alpha * eps**2 / N**2, 0.50)
        y_init = np.vstack([
            1.0 - amp * sech**2,
            2.0 * amp * (sech**2) * np.tanh(u_init),
            4.0 * np.arctan(np.exp(u_init)),
            2.0 * sech,
        ])
    sol = solve_bvp(ode, bc, u_init, y_init, tol=tol, max_nodes=80000)
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed at alpha={alpha}: {sol.message}")
    return sol


def eval_full(sol, u_grid):
    L_s = sol.x[-1]
    ua = np.minimum(np.abs(u_grid), L_s)
    sgn = np.where(u_grid < 0.0, -1.0, 1.0)
    y = sol.sol(ua)
    far = np.abs(u_grid) > L_s
    return (
        np.where(far, 1.0, y[0]),
        np.where(far, 0.0, sgn * y[1]),
        np.where(far, np.where(u_grid < 0.0, 0.0, 2.0 * np.pi),
                 np.where(u_grid < 0.0, 2.0 * np.pi - y[2], y[2])),
        np.where(far, 0.0, y[3]),
    )


def cap_higgs_alpha(sol, N, eps, alpha, L=24.0, M=601, W0=6.0, L_cap=14.0):
    u_grid = np.linspace(-L, L, M)
    du = u_grid[1] - u_grid[0]
    s, _, phi, dphi = eval_full(sol, u_grid)
    n = M - 2
    u_i, s_i, phi_i, dphi_i = u_grid[1:-1], s[1:-1], phi[1:-1], dphi[1:-1]
    _, _, d2V_i = V2_funcs(s_i, N, eps)
    off1 = np.ones(n - 1) / (2.0 * du)
    D1 = sparse.diags([-off1, off1], [-1, 1], format="csr")
    D2 = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr") / du**2
    f2a = s ** (2.0 * alpha)
    f_half = 0.5 * (f2a[:-1] + f2a[1:])
    H11 = -(N**2) * D2 + sparse.diags(alpha * (2.0 * alpha - 1.0) * (s_i ** (2.0 * alpha - 2.0)) * dphi_i**2 + d2V_i, 0, format="csr")
    H22 = sparse.diags([-f_half[1:-1] / du**2, (f_half[:-1] + f_half[1:]) / du**2 + np.cos(phi_i), -f_half[1:-1] / du**2], [-1, 0, 1], format="csr")
    H12 = sparse.diags(2.0 * alpha * (s_i ** (2.0 * alpha - 1.0)) * dphi_i, 0, format="csr") @ D1
    inv_sqrt_M = sparse.diags(np.concatenate([np.full(n, 1.0 / float(N)), s_i ** (-alpha)]), 0, format="csr")
    W_cap = W0 * (np.maximum((np.abs(u_i) - L_cap) / (L - L_cap), 0.0) ** 3)
    W_mat = 1j * sparse.diags(np.concatenate([W_cap, W_cap]), 0, format="csr")
    H_full = sparse.bmat([[H11, H12], [H12.T, H22]], format="csr")
    A = (inv_sqrt_M @ H_full @ inv_sqrt_M - W_mat).tocsc()

    ev, ec = eigs(A, k=12, sigma=eps**-2 - 0.80, which="LM")
    best = None
    for k in range(len(ev)):
        vk = ec[:, k] / np.linalg.norm(ec[:, k])
        fr = float(np.sum(np.abs(vk[:n]) ** 2))
        even = 0.5 * (vk[:n] + vk[:n][::-1])
        ep = float(np.sum(np.abs(even) ** 2) / max(fr, 1e-30))
        om = np.sqrt(ev[k])
        if om.real < 0:
            om = -om
        if fr > 0.70 and ep > 0.90 and (om.real < 1.0 / eps - 0.005):
            cand = (abs(om.imag), float(om.real), float(-2.0 * om.imag), fr)
            if best is None or cand[0] < best[0]:
                best = cand
    return best[1], best[2], best[3]


def pde_rhs(s, phi, ps, pphi, du, N, eps, alpha, gamma_sp):
    s_safe = np.maximum(s, 1e-4)
    s_xx = np.zeros_like(s)
    s_xx[1:-1] = (s[2:] - 2.0 * s[1:-1] + s[:-2]) / du**2
    phi_x = np.zeros_like(phi)
    phi_x[1:-1] = (phi[2:] - phi[:-2]) / (2.0 * du)
    f2a = s_safe ** (2.0 * alpha)
    f_half = 0.5 * (f2a[:-1] + f2a[1:])
    flux_phi = np.zeros_like(phi)
    flux_phi[1:-1] = (f_half[1:] * (phi[2:] - phi[1:-1]) - f_half[:-1] * (phi[1:-1] - phi[:-2])) / du**2
    _, dV, _ = V2_funcs(s_safe, N, eps)
    ds_dt = ps / (N**2)
    dphi_dt = pphi / f2a
    dps_dt = (
        (N**2) * s_xx
        + alpha * (pphi**2) * (s_safe ** (-2.0 * alpha - 1.0))
        - alpha * (s_safe ** (2.0 * alpha - 1.0)) * (phi_x**2)
        - dV
        - gamma_sp * ps
    )
    dpphi_dt = flux_phi - np.sin(phi) - gamma_sp * pphi
    for arr in (ds_dt, dphi_dt, dps_dt, dpphi_dt):
        arr[0] = 0.0
        arr[-1] = 0.0
    return ds_dt, dphi_dt, dps_dt, dpphi_dt


def total_energy(s, phi, ps, pphi, du, N, eps, alpha):
    f2a = np.maximum(s, 1e-4) ** (2.0 * alpha)
    sx = np.gradient(s, du)
    phix = np.gradient(phi, du)
    V, _, _ = V2_funcs(s, N, eps)
    e_dens = 0.5 * (ps**2) / (N**2) + 0.5 * (pphi**2) / f2a + 0.5 * (N**2) * sx**2 + 0.5 * f2a * phix**2 + V + (1.0 - np.cos(phi))
    return float(np.trapezoid(e_dens, dx=du))


def run_pde_alpha(sol, N, eps, alpha, L_pde=40.0, M_pde=801, dt=0.025, T_end=320.0, amp_s=0.002, sponge_on=True):
    u = np.linspace(-L_pde, L_pde, M_pde)
    du = u[1] - u[0]
    sW, _, pW, _ = eval_full(sol, u)
    s = sW + amp_s / np.cosh(u)
    s[0] = 1.0; s[-1] = 1.0
    phi = pW.copy()
    ps = np.zeros_like(s)
    pphi = np.zeros_like(phi)
    gamma_sp = 3.0 * (np.maximum((np.abs(u) - 26.0) / 14.0, 0.0) ** 2) if sponge_on else np.zeros_like(u)
    n_steps = int(round(T_end / dt))
    t_arr = np.linspace(0.0, T_end, n_steps + 1)
    core_idx = M_pde // 2
    ds_core = np.zeros(n_steps + 1)
    ds_core[0] = s[core_idx] - sW[core_idx]
    E0 = total_energy(s, phi, ps, pphi, du, N, eps, alpha)
    max_dE = 0.0

    for step in range(1, n_steps + 1):
        k1 = pde_rhs(s, phi, ps, pphi, du, N, eps, alpha, gamma_sp)
        k2 = pde_rhs(s + 0.5 * dt * k1[0], phi + 0.5 * dt * k1[1], ps + 0.5 * dt * k1[2], pphi + 0.5 * dt * k1[3], du, N, eps, alpha, gamma_sp)
        k3 = pde_rhs(s + 0.5 * dt * k2[0], phi + 0.5 * dt * k2[1], ps + 0.5 * dt * k2[2], pphi + 0.5 * dt * k2[3], du, N, eps, alpha, gamma_sp)
        k4 = pde_rhs(s + dt * k3[0], phi + dt * k3[1], ps + dt * k3[2], pphi + dt * k3[3], du, N, eps, alpha, gamma_sp)
        s += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        ps += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        pphi += (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        ds_core[step] = s[core_idx] - sW[core_idx]
        if not sponge_on and step % 20 == 0:
            Et = total_energy(s, phi, ps, pphi, du, N, eps, alpha)
            max_dE = max(max_dE, abs(Et - E0) / E0)
    return t_arr, ds_core, max_dE


def extract_envelope_and_gamma(t, sig, om_center, half_bw=0.14, t_min=80.0, t_max=280.0):
    dt = t[1] - t[0]
    y = sig - np.mean(sig)
    om = 2.0 * np.pi * np.fft.fftfreq(len(t), d=dt)
    mask = (om > 0.0) * np.exp(-0.5 * ((om - om_center) / half_bw) ** 2)
    env = np.abs(2.0 * np.fft.ifft(np.fft.fft(y) * mask))
    sel = (t >= t_min) & (t <= t_max) & (env > 1e-10)
    slope, _ = np.polyfit(t[sel], np.log(env[sel]), 1)
    return env, float(-2.0 * slope)


def main():
    N, eps = 2, 0.30
    print("=" * 84)
    print("UNMODIFIED CURVED-METRIC O(2) BIC: LONG-TIME NONLINEAR PDE (T_end=320, g_c == 1!)")
    print("=" * 84)

    def eval_alpha_cap(a):
        sol_a = solve_static_alpha(N, eps, float(a), L=24.0, tol=1e-9)
        return cap_higgs_alpha(sol_a, N, eps, float(a))[1]

    opt = minimize_scalar(eval_alpha_cap, bounds=(1.30, 1.40), method="bounded", options={"xatol": 1e-4, "maxiter": 18})
    alpha_star = float(opt.x)
    sol_star = solve_static_alpha(N, eps, alpha_star, L=24.0, tol=1e-10)
    om_st, gam_st, fr_st = cap_higgs_alpha(sol_star, N, eps, alpha_star)
    _, _, max_dE = run_pde_alpha(sol_star, N, eps, alpha_star, T_end=12.0, sponge_on=False)
    print(f"  Exact physical BIC: alpha* = {alpha_star:.5f} | Om_H = {om_st:.5f} | Gamma_CAP = {gam_st:.3e} | max|dE/E| = {max_dE:.2e}")

    print(f"\n  {'alpha':>7s} | {'s(0)':>6s} | {'Om_CAP':>7s} | {'Gam_CAP':>10s} | {'Gam_PDE':>10s} | {'f_r':>6s}")
    print("  " + "-" * 60)
    test_alphas = [
        (0.85, "#d62728", r"$\alpha = 0.85$ (peak)"),
        (1.00, "#1f77b4", r"$\alpha = 1.00$ (flat $O(2)$)"),
        (alpha_star, "#2ca02c", rf"$\alpha^* = {alpha_star:.4f}$ (BIC)"),
        (1.45, "#9467bd", r"$\alpha = 1.45$ (rebound)"),
    ]
    traces = []
    sol_prev = None
    for a_v, col, lbl in test_alphas:
        sol_v = solve_static_alpha(N, eps, a_v, L=24.0, tol=1e-10, prev_sol=sol_prev)
        sol_prev = sol_v
        s0_v = float(sol_v.sol(0.0)[0])
        om_c, gam_c, fr_c = cap_higgs_alpha(sol_v, N, eps, a_v)
        t_a, ds_a, _ = run_pde_alpha(sol_v, N, eps, a_v, T_end=320.0, amp_s=0.002, sponge_on=True)
        env_a, gam_p = extract_envelope_and_gamma(t_a, ds_a, om_c, half_bw=0.14, t_min=80.0, t_max=280.0)
        print(f"  {a_v:7.4f} | {s0_v:6.3f} | {om_c:7.4f} | {gam_c:10.3e} | {gam_p:10.3e} | {fr_c:6.4f}")
        traces.append((a_v, col, lbl, t_a, env_a, gam_c, gam_p))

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
    ax.semilogy(a_c, np.maximum(g_c_arr, 1e-7), "k-", lw=1.4, label=r"CAP width ($g_c \equiv 1$)")
    for a_v, col, lbl, _, _, _, gam_p in traces:
        ax.semilogy(a_v, max(gam_p, 2e-7), "o", ms=6.8, color=col, zorder=5, label=rf"PDE $\alpha={a_v:.2f}$")
    ax.axvline(1.0, color="gray", ls="--", lw=0.9)
    ax.axvline(alpha_star, color="#2ca02c", ls=":", lw=1.2)
    ax.set_xlabel(r"Physical metric exponent $\alpha$ in $f(s)=s^\alpha$")
    ax.set_ylabel(r"Higgs decay width $\Gamma_H(\alpha)$")
    ax.set_title(r"(a) Exact physical BIC ($N=2, p=2, \epsilon=0.30, g_c \equiv 1$)")
    ax.set_ylim(1e-7, 8e-3)
    ax.legend(fontsize=7.1, loc="lower left", frameon=True, framealpha=0.92)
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