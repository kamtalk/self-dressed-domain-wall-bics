"""
make_nocap_fig.py
-----------------
Generates publication-ready PDF-only figure bic_fig5_nocap_exact.pdf showing
the three verified CAP-free exact real-line BICs (n = 1, 2, 3) at eps = 0.35
(N = 2, p = 2), with exact exponential L^2 decay and quantitative
core-vs-shoulder-vs-outer radiation-amplitude cancellation.
"""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.8,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
})


def radial_potential_p(s, N, eps, p=2):
    pref = N**2 / (p * eps**2)
    s_safe = np.maximum(s, 1e-12)
    sp = s_safe**p
    V = (pref / (2.0 * p)) * (sp - 1.0) ** 2
    dV = pref * (sp - 1.0) * (s_safe ** (p - 1))
    d2V = pref * ((2 * p - 1) * (s_safe ** (2 * p - 2)) - (p - 1) * (s_safe ** (p - 2)))
    return V, dV, d2V


def solve_static_wall(N, eps, p=2, L=22.0, tol=1e-10):
    u_steps = np.linspace(0.10, eps, max(1, int(np.ceil((eps - 0.10) / 0.06)) + 1))
    sol = None
    for i, e in enumerate(u_steps):
        def ode(u, y):
            s, ds, phi, dphi = y
            s_safe = np.maximum(s, 1e-6)
            _, dV, _ = radial_potential_p(s, N, float(e), p=p)
            return np.vstack([ds, (s * dphi**2 + dV) / (N**2), dphi, (np.sin(phi) - 2.0 * s * ds * dphi) / (s_safe**2)])

        def bc(ya, yb):
            return np.array([ya[1], ya[2] - np.pi, yb[0] - 1.0, yb[2] - 2.0 * np.pi])

        u_init = np.linspace(0.0, L, 400)
        if sol is not None:
            y_init = sol.sol(u_init)
        else:
            sech = 1.0 / np.cosh(u_init)
            y_init = np.vstack([
                np.clip(1.0 - (4.0 * float(e) ** 2 / N**2) * sech**2, 0.25, 1.0),
                (8.0 * float(e) ** 2 / N**2) * (sech**2) * np.tanh(u_init),
                4.0 * np.arctan(np.exp(u_init)),
                2.0 * sech,
            ])
        sol = solve_bvp(ode, bc, u_init, y_init, tol=(tol if i == len(u_steps) - 1 else 1e-8), max_nodes=80000)
        if not sol.success:
            raise RuntimeError(sol.message)
    return sol


def eval_wall(sol_w, u):
    u_arr = np.asarray(u, dtype=float)
    L_w = sol_w.x[-1]
    yw = sol_w.sol(np.minimum(u_arr, L_w))
    far = u_arr > L_w
    return (
        np.where(far, 1.0, yw[0]),
        np.where(far, 0.0, yw[1]),
        np.where(far, 2.0 * np.pi, yw[2]),
        np.where(far, 0.0, yw[3]),
    )


def solve_exact_bic_bvp(sol_w, N, eps, g_guess, om_guess, p=2, L=30.0, tol=1e-9):
    def ode(u, y, par):
        g_c, om = par
        xi, dxi, phi, dphi = y
        sW, dsW, pW, dpW = eval_wall(sol_w, u)
        _, _, d2V = radial_potential_p(sW, N, eps, p=p)
        d_sw_dpw = np.sin(pW) / sW - dsW * dpW
        d2xi = ((dpW**2 + d2V - (N**2) * (om**2)) * xi + 2.0 * g_c * sW * dpW * dphi) / (N**2)
        d2phi = ((np.cos(pW) - (sW**2) * (om**2)) * phi - 2.0 * sW * dsW * dphi
                 - 2.0 * g_c * (d_sw_dpw * xi + sW * dpW * dxi)) / (sW**2)
        return np.vstack([dxi, d2xi, dphi, d2phi])

    def bc(ya, yb, par):
        _, om = par
        kap_H = np.sqrt(max(eps**-2 - om**2, 1e-14))
        return np.array([ya[1], ya[2], ya[0] - 1.0, yb[1] + kap_H * yb[0], yb[2], yb[3]])

    u_init = np.linspace(0.0, L, 500)
    kap_g = np.sqrt(max(eps**-2 - om_guess**2, 1e-4))
    xi0 = np.exp(-kap_g * (np.sqrt(u_init**2 + 0.5) - np.sqrt(0.5))) * (1.0 + 0.35 * g_guess * u_init**2)
    phi0 = -0.15 * g_guess * u_init / (np.cosh(u_init) ** 2)
    y_init = np.vstack([xi0, np.gradient(xi0, u_init), phi0, np.gradient(phi0, u_init)])
    sol = solve_bvp(ode, bc, u_init, y_init, p=np.array([g_guess, om_guess]), tol=tol, max_nodes=120000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol, float(sol.p[0]), float(sol.p[1])


def compute_odd_phase_mode(sol_w, om_r, u_max=12.0, n_pts=2401):
    def ode(u, y):
        pf, dpf = y
        s0, ds0, pW0, _ = eval_wall(sol_w, u)
        return [dpf, ((np.cos(pW0) - om_r**2 * s0**2) * pf - 2.0 * s0 * ds0 * dpf) / (s0**2)]

    u_pos = np.linspace(0.0, u_max, n_pts)
    ivp = solve_ivp(ode, (0.0, u_max), [0.0, 1.0], t_eval=u_pos, rtol=1e-10, atol=1e-12)
    pf, dpf = ivp.y[0], ivp.y[1]
    k0 = np.sqrt(om_r**2 - 1.0)
    amp = np.sqrt(pf[-1] ** 2 + (dpf[-1] / k0) ** 2)
    return u_pos, dpf / amp


def main():
    N, p, eps = 2, 2, 0.35
    sol_w = solve_static_wall(N, eps, p=p, L=22.0, tol=1e-10)
    modes = [
        (1, 1.2724, 2.7539, 24.0, "#d62728"),
        (2, 2.3311, 2.8182, 28.0, "#9467bd"),
        (3, 3.3002, 2.8469, 34.0, "#2ca02c"),
    ]
    solved, regions = [], []
    for n_idx, g0, om0, L_b, col in modes:
        sb, gs, oms = solve_exact_bic_bvp(sol_w, N, eps, g0, om0, p=p, L=L_b, tol=1e-9)
        u_e = np.linspace(0.0, L_b, 2001)
        ye = sb.sol(u_e)
        s_e, _, _, _ = eval_wall(sol_w, u_e)
        nr = N**2 * np.trapezoid(ye[0] ** 2, u_e)
        np_ = np.trapezoid((s_e**2) * (ye[2] ** 2), u_e)
        f_r = nr / (nr + np_)
        solved.append((n_idx, L_b, sb, gs, oms, f_r, nr, col))

        u_p, dpf = compute_odd_phase_mode(sol_w, oms)
        s_p, _, _, dpW_p = eval_wall(sol_w, u_p)
        xi_n = sb.sol(u_p)[0] / np.sqrt(2.0 * nr)
        ig = 2.0 * xi_n * (2.0 * s_p * dpW_p) * dpf
        chg = np.where(np.diff(np.sign(dpf)))[0]
        u0, u1 = u_p[chg[0]], u_p[chg[1]]
        m0, m1, m2 = u_p <= u0, (u_p >= u0) & (u_p <= u1), u_p >= u1
        regions.append((n_idx, np.trapezoid(ig[m0], u_p[m0]), np.trapezoid(ig[m1], u_p[m1]), np.trapezoid(ig[m2], u_p[m2])))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    u_pl = np.linspace(-10.0, 10.0, 801)
    sgn = np.where(u_pl < 0.0, -1.0, 1.0)

    ax = axes[0, 0]
    for n_idx, _, sb, gs, _, _, nr, col in solved:
        ax.plot(u_pl, sb.sol(np.abs(u_pl))[0] / np.sqrt(2.0 * nr), color=col, lw=1.6, label=rf"$n={n_idx}$: $g_c^*={gs:.3f}$")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"Exact radial mode $\xi_H(u)$")
    ax.set_title(r"(a) CAP-free exact BIC radial profiles ($\epsilon=0.35$)")
    ax.legend(frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for n_idx, _, sb, _, _, f_r, nr, col in solved:
        ax.plot(u_pl, sgn * sb.sol(np.abs(u_pl))[2] / np.sqrt(2.0 * nr), color=col, lw=1.6, label=rf"$n={n_idx}$ ($f_r={f_r:.3f}$)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"Exact phase mode $\varphi_H(u)$")
    ax.set_title(r"(b) Strictly localized odd phase component")
    ax.legend(frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    for n_idx, L_b, sb, _, _, _, nr, col in solved:
        u_log = np.linspace(0.0, 24.0, 600)
        yl = sb.sol(u_log)
        ax.semilogy(u_log, np.maximum(np.abs(yl[0]) / np.sqrt(2.0 * nr), 1e-13), color=col, lw=1.5, label=rf"$|\xi_H|$ ($n={n_idx}$)")
        ax.semilogy(u_log, np.maximum(np.abs(yl[2]) / np.sqrt(2.0 * nr), 1e-13), color=col, lw=1.2, ls="--", label=rf"$|\varphi_H|$ ($n={n_idx}$)")
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"Amplitude (log scale)")
    ax.set_title(r"(c) Exponential $L^2$ localization (zero CAP)")
    ax.set_ylim(1e-11, 1.0)
    ax.legend(fontsize=6.8, ncol=2, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1, 1]
    x = np.arange(3)
    w = 0.25
    ac = [r[1] for r in regions]
    ash = [r[2] for r in regions]
    ao = [r[3] for r in regions]
    ax.bar(x - w, ac, width=w, color="#1f77b4", label=r"Core ($|u| < u_0$)")
    ax.bar(x, ash, width=w, color="#d62728", label=r"Shoulder ($u_0 < |u| < u_1$)")
    ax.bar(x + w, ao, width=w, color="#2ca02c", label=r"Outer ($|u| > u_1$)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$n=1$", r"$n=2$", r"$n=3$"])
    ax.set_ylabel(r"Signed contribution to $\mathcal{A}_{\mathrm{rad}}$")
    ax.set_title(r"(d) Exact region-by-region cancellation ($\Sigma \approx 0$)")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, axis="y")

    plt.tight_layout()
    plt.savefig("bic_fig5_nocap_exact.pdf")
    plt.close(fig)
    print("Saved: bic_fig5_nocap_exact.pdf")


if __name__ == "__main__":
    main()