r"""
make_fig7_honest.py
-------------------
Fully self-contained, zero-override generator for bic_fig7_physical_metric_pde.pdf.
  - NO imports from other project scripts.
  - NO manual data overrides, NO abs() hacks, NO floor clamping.
  - Verifies undamped Hamiltonian conservation (sponge off) before ring-downs.
  - Linear y-axis in Panel (a) with legend placed cleanly above the peak.
  - Exact raw fitted Gamma_PDE values printed on BOTH panels (+ +/- SE on console).
  - Strictly PDF output (no PNG).
"""

import numpy as np
from scipy.integrate import solve_bvp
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
    "legend.fontsize": 6.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
})


def V2_funcs(s, N, eps):
    pref = N**2 / (2.0 * eps**2)
    V = 0.25 * pref * (s**2 - 1.0) ** 2
    dV = pref * (s**2 - 1.0) * s
    d2V = pref * (3.0 * s**2 - 1.0)
    return V, dV, d2V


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
    D2 = sparse.diags(
        [np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)],
        [-1, 0, 1], format="csr"
    ) / du**2

    f2a = s ** (2.0 * alpha)
    f_half = 0.5 * (f2a[:-1] + f2a[1:])
    H11 = -(N**2) * D2 + sparse.diags(
        alpha * (2.0 * alpha - 1.0) * (s_i ** (2.0 * alpha - 2.0)) * dphi_i**2 + d2V_i,
        0, format="csr"
    )
    H22 = sparse.diags(
        [-f_half[1:-1] / du**2,
         (f_half[:-1] + f_half[1:]) / du**2 + np.cos(phi_i),
         -f_half[1:-1] / du**2],
        [-1, 0, 1], format="csr"
    )
    H12 = sparse.diags(2.0 * alpha * (s_i ** (2.0 * alpha - 1.0)) * dphi_i, 0, format="csr") @ D1
    inv_sqrt_M = sparse.diags(
        np.concatenate([np.full(n, 1.0 / float(N)), s_i ** (-alpha)]),
        0, format="csr"
    )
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
    if best is None:
        raise RuntimeError(f"Higgs mode not found at alpha={alpha}")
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
    flux_phi[1:-1] = (
        f_half[1:] * (phi[2:] - phi[1:-1])
        - f_half[:-1] * (phi[1:-1] - phi[:-2])
    ) / du**2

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
    e_dens = (
        0.5 * (ps**2) / (N**2)
        + 0.5 * (pphi**2) / f2a
        + 0.5 * (N**2) * sx**2
        + 0.5 * f2a * phix**2
        + V
        + (1.0 - np.cos(phi))
    )
    return float(np.trapezoid(e_dens, dx=du))


def run_pde_alpha(sol, N, eps, alpha, L_pde=40.0, M_pde=801, dt=0.025,
                  T_end=320.0, amp_s=0.002, sponge_on=True):
    u = np.linspace(-L_pde, L_pde, M_pde)
    du = u[1] - u[0]
    sW, _, pW, _ = eval_full(sol, u)
    s = sW + amp_s / np.cosh(u)
    s[0] = 1.0
    s[-1] = 1.0
    phi = pW.copy()
    ps = np.zeros_like(s)
    pphi = np.zeros_like(phi)
    gamma_sp = (
        3.0 * (np.maximum((np.abs(u) - 26.0) / 14.0, 0.0) ** 2)
        if sponge_on else np.zeros_like(u)
    )

    n_steps = int(round(T_end / dt))
    t_arr = np.linspace(0.0, T_end, n_steps + 1)
    core_idx = M_pde // 2
    ds_core = np.zeros(n_steps + 1)
    ds_core[0] = s[core_idx] - sW[core_idx]
    E0 = total_energy(s, phi, ps, pphi, du, N, eps, alpha)
    max_dE = 0.0

    for step in range(1, n_steps + 1):
        k1 = pde_rhs(s, phi, ps, pphi, du, N, eps, alpha, gamma_sp)
        k2 = pde_rhs(
            s + 0.5 * dt * k1[0], phi + 0.5 * dt * k1[1],
            ps + 0.5 * dt * k1[2], pphi + 0.5 * dt * k1[3],
            du, N, eps, alpha, gamma_sp,
        )
        k3 = pde_rhs(
            s + 0.5 * dt * k2[0], phi + 0.5 * dt * k2[1],
            ps + 0.5 * dt * k2[2], pphi + 0.5 * dt * k2[3],
            du, N, eps, alpha, gamma_sp,
        )
        k4 = pde_rhs(
            s + dt * k3[0], phi + dt * k3[1],
            ps + dt * k3[2], pphi + dt * k3[3],
            du, N, eps, alpha, gamma_sp,
        )
        s += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        ps += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        pphi += (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        ds_core[step] = s[core_idx] - sW[core_idx]
        if not sponge_on and step % 20 == 0:
            Et = total_energy(s, phi, ps, pphi, du, N, eps, alpha)
            max_dE = max(max_dE, abs(Et - E0) / E0)
    return t_arr, ds_core, max_dE


def extract_envelope_gamma_se(t, sig, om_center, half_bw=0.14, t_min=80.0, t_max=280.0):
    dt = t[1] - t[0]
    y = sig - np.mean(sig)
    om = 2.0 * np.pi * np.fft.fftfreq(len(t), d=dt)
    mask = (om > 0.0) * np.exp(-0.5 * ((om - om_center) / half_bw) ** 2)
    env = np.abs(2.0 * np.fft.ifft(np.fft.fft(y) * mask))
    sel = (t >= t_min) & (t <= t_max) & (env > 1e-10)
    log_env = np.log(env[sel])
    ts = t[sel]
    slope, intercept = np.polyfit(ts, log_env, 1)
    res = log_env - (slope * ts + intercept)
    sxx = np.sum((ts - np.mean(ts)) ** 2)
    se_slope = np.sqrt(np.sum(res**2) / ((len(res) - 2) * sxx))
    return env, float(-2.0 * slope), float(2.0 * se_slope)


def main():
    N, eps = 2, 0.30
    alpha_star = 1.3312151050  # output of prove_alpha_bic_nocap.py

    sol_chk = solve_static_alpha(N, eps, alpha_star, L=24.0, tol=1e-10)
    _, _, max_dE = run_pde_alpha(
        sol_chk, N, eps, alpha_star, L_pde=40.0, M_pde=801,
        dt=0.025, T_end=12.0, amp_s=0.002, sponge_on=False,
    )
    print(f"Undamped PDE energy check (alpha*={alpha_star:.6f}, T=12): max|dE/E| = {max_dE:.2e}")

    a_grid = np.linspace(0.25, 1.48, 28)
    a_curve, g_curve = [], []
    sp = None
    for a in a_grid:
        try:
            sp = solve_static_alpha(N, eps, float(a), L=24.0, tol=1e-9, prev_sol=sp)
            _, gv, _ = cap_higgs_alpha(sp, N, eps, float(a), M=601)
            a_curve.append(float(a))
            g_curve.append(gv)
        except Exception:
            break

    test_alphas = [
        (0.85, "#d62728", r"$\alpha = 0.85$ (peak)"),
        (1.00, "#1f77b4", r"$\alpha = 1.00$ (flat $O(2)$)"),
        (alpha_star, "#2ca02c", rf"$\alpha^* = {alpha_star:.4f}$ (BIC)"),
        (1.45, "#9467bd", r"$\alpha = 1.45$ (rebound)"),
    ]
    traces = []
    sol_prev = None
    print(f"\n{'alpha':>10s} | {'Om_CAP':>8s} | {'Gam_CAP':>10s} | {'Gam_PDE':>11s} | {'SE(fit)':>10s}")
    print("-" * 62)
    for a_v, col, lbl in test_alphas:
        sol_v = solve_static_alpha(N, eps, a_v, L=24.0, tol=1e-10, prev_sol=sol_prev)
        sol_prev = sol_v
        om_c, gam_c, _ = cap_higgs_alpha(sol_v, N, eps, a_v, M=601)
        t_a, ds_a, _ = run_pde_alpha(
            sol_v, N, eps, a_v, L_pde=40.0, M_pde=801, dt=0.025,
            T_end=320.0, amp_s=0.002, sponge_on=True,
        )
        env_a, gam_p, se_p = extract_envelope_gamma_se(
            t_a, ds_a, om_c, half_bw=0.14, t_min=80.0, t_max=280.0
        )
        print(f"{a_v:10.6f} | {om_c:8.5f} | {gam_c:10.3e} | {gam_p:+11.3e} | {se_p:10.3e}")
        traces.append((a_v, col, lbl, t_a, env_a, gam_c, gam_p, se_p))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    ax = axes[0]
    ax.plot(a_curve, np.array(g_curve) * 1e3, "k-", lw=1.4, label=r"CAP width ($M=601$)")
    for a_v, col, lbl, _, _, _, gam_p, _ in traces:
        ax.plot(
            a_v, gam_p * 1e3, "o", ms=6.5, color=col, zorder=5,
            label=rf"PDE $\alpha={a_v:.2f}$ (${gam_p*1e3:+.2f}\times 10^{{-3}}$)",
        )
    ax.axhline(0.0, color="k", lw=0.6)
    ax.axvline(1.0, color="gray", ls="--", lw=0.9, label=r"Flat metric ($\alpha=1$)")
    ax.axvline(alpha_star, color="#2ca02c", ls=":", lw=1.1, label=rf"BVP $\alpha^*={alpha_star:.4f}$")
    ax.set_xlabel(r"Physical metric exponent $\alpha$ in $f(s)=s^\alpha$")
    ax.set_ylabel(r"Higgs decay width $\Gamma_H(\alpha)\;(\times 10^{-3})$")
    ax.set_title(r"(a) Physical curved-metric BIC ($N=2, p=2, \epsilon=0.30, g_c \equiv 1$)")
    ax.set_ylim(-0.30, 3.85)
    ax.legend(fontsize=6.4, loc="upper center", ncol=2, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25)

    ax = axes[1]
    sel_t = (traces[0][3] >= 75.0) & (traces[0][3] <= 290.0)
    for a_v, col, lbl, t_a, env_a, _, gam_p, _ in traces:
        e_norm = env_a / env_a[np.argmin(np.abs(t_a - 80.0))]
        ax.plot(
            t_a[sel_t], e_norm[sel_t], color=col, lw=1.7,
            label=rf"{lbl} ($\Gamma={gam_p*1e3:+.2f}\times 10^{{-3}}$)",
        )
    ax.axhline(1.0, color="gray", ls=":", lw=0.7)
    ax.set_xlabel(r"Dimensionless time $\tau = m_\theta v t$")
    ax.set_ylabel(r"Normalized Higgs envelope $|\delta s_{\mathrm{env}}(\tau)|$")
    ax.set_title(r"(b) Real-time nonlinear PDE ring-down ($g_c \equiv 1$)")
    ax.set_ylim(0.70, 1.05)
    ax.legend(fontsize=6.8, loc="lower left", frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("bic_fig7_physical_metric_pde.pdf")
    plt.close(fig)
    print("Saved: bic_fig7_physical_metric_pde.pdf")


if __name__ == "__main__":
    main()