r"""
prove_exact_bic_nocap.py
------------------------
CAP-free real-line-limit proof that the Higgs radiation zeros (n = 1, 2, 3)
are genuine square-integrable bound states in the continuum (BICs) of the
full coupled 2x2 fluctuation operator (N = 2, p = 2, eps = 0.35).

Solves the purely real 4th-order coupled ODE on u in [0, L]:
    -N^2 xi'' + [(phi_W')^2 + V_p''(s_W) - N^2 Om^2] xi + 2 g_c s_W phi_W' phi' = 0
    -(s_W^2 phi')' + [cos(phi_W) - s_W^2 Om^2] phi - 2 g_c (s_W phi_W' xi)' = 0
with 6 BCs for 4 ODE states + 2 unknown real parameters (g_c*, Om*):
    u = 0: xi'(0) = 0 (even), phi(0) = 0 (odd), xi(0) = 1 (normalization)
    u = L: xi'(L) + sqrt(eps^-2 - Om^2) xi(L) = 0 (exact decaying radial tail)
           phi(L) = 0, phi'(L) = 0 (asymptotic zero-radiation truncation)

Reproduces Table 1 (|A_rad|, f_r for n=1-3) and Table 3 (core/shoulder/outer
breakdown for n=1-3). Saves PDF only (prove_exact_bic_nocap.pdf).
"""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "savefig.bbox": "tight",
})


def radial_potential_p(s, N, eps, p=2):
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


def solve_static_wall(N, eps, p=2, L=22.0, tol=1e-10):
    u_steps = np.linspace(0.10, eps, max(1, int(np.ceil((eps - 0.10) / 0.06)) + 1)) if eps > 0.12 else [eps]
    sol = None
    for i, e in enumerate(u_steps):
        def ode(u, y):
            s, ds, phi, dphi = y
            s_safe = np.maximum(s, 1e-6)
            _, dV, _ = radial_potential_p(s, N, float(e), p=p)
            d2s = (s * dphi**2 + dV) / (N**2)
            d2phi = (np.sin(phi) - 2.0 * s * ds * dphi) / (s_safe**2)
            return np.vstack([ds, d2s, dphi, d2phi])

        def bc(ya, yb):
            return np.array([ya[1], ya[2] - np.pi, yb[0] - 1.0, yb[2] - 2.0 * np.pi])

        u_init = np.linspace(0.0, L, 400)
        if sol is not None:
            y_init = sol.sol(u_init)
        else:
            sech = 1.0 / np.cosh(u_init)
            s0 = np.clip(1.0 - (4.0 * float(e) ** 2 / N**2) * sech**2, 0.25, 1.0)
            ds0 = (8.0 * float(e) ** 2 / N**2) * (sech**2) * np.tanh(u_init)
            phi0 = 4.0 * np.arctan(np.exp(u_init))
            dphi0 = 2.0 * sech
            y_init = np.vstack([s0, ds0, phi0, dphi0])

        step_tol = tol if i == len(u_steps) - 1 else 1e-8
        sol = solve_bvp(ode, bc, u_init, y_init, tol=step_tol, max_nodes=80000)
        if not sol.success:
            raise RuntimeError(f"Static BVP failed at eps={e}: {sol.message}")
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


def solve_exact_bic_bvp(sol_w, N, eps, g_guess, om_guess, p=2, L=24.0, tol=1e-9, prev_bic=None):
    def ode(u, y, par):
        g_c, om = par
        xi, dxi, phi, dphi = y
        sW, dsW, pW, dpW = eval_wall(sol_w, u)
        _, _, d2V = radial_potential_p(sW, N, eps, p=p)
        d_sw_dpw = np.sin(pW) / sW - dsW * dpW
        d2xi = ((dpW**2 + d2V - (N**2) * (om**2)) * xi + 2.0 * g_c * sW * dpW * dphi) / (N**2)
        d2phi = (
            (np.cos(pW) - (sW**2) * (om**2)) * phi
            - 2.0 * sW * dsW * dphi
            - 2.0 * g_c * (d_sw_dpw * xi + sW * dpW * dxi)
        ) / (sW**2)
        return np.vstack([dxi, d2xi, dphi, d2phi])

    def bc(ya, yb, par):
        _, om = par
        kap_H = np.sqrt(max(eps**-2 - om**2, 1e-14))
        return np.array([
            ya[1],                      # xi'(0) = 0  (even radial)
            ya[2],                      # phi(0) = 0  (odd phase)
            ya[0] - 1.0,                # xi(0) = 1   (normalization)
            yb[1] + kap_H * yb[0],      # exact decaying radial tail
            yb[2],                      # zero phase wave: phi(L) = 0
            yb[3],                      # zero phase slope: phi'(L) = 0
        ])

    u_init = np.linspace(0.0, L, 500)
    if prev_bic is not None:
        y_init = prev_bic.sol(np.minimum(u_init, prev_bic.x[-1]))
        p_init = prev_bic.p
    else:
        kap_g = np.sqrt(max(eps**-2 - om_guess**2, 1e-4))
        xi0 = np.exp(-kap_g * (np.sqrt(u_init**2 + 0.5) - np.sqrt(0.5))) * (1.0 + 0.35 * g_guess * u_init**2)
        dxi0 = np.gradient(xi0, u_init)
        phi0 = -0.15 * g_guess * u_init / (np.cosh(u_init) ** 2)
        dphi0 = np.gradient(phi0, u_init)
        y_init = np.vstack([xi0, dxi0, phi0, dphi0])
        p_init = np.array([g_guess, om_guess])

    sol = solve_bvp(ode, bc, u_init, y_init, p=p_init, tol=tol, max_nodes=120000)
    if not sol.success:
        raise RuntimeError(f"BIC BVP failed at g_guess={g_guess}: {sol.message}")
    return sol, float(sol.p[0]), float(sol.p[1])


def compute_odd_phase_mode(sol_w, om_r, u_max=24.0, n_pts=2401):
    def ode(u, y):
        pf, dpf = y
        s0, ds0, pW0, _ = eval_wall(sol_w, u)
        d2pf = ((np.cos(pW0) - om_r**2 * s0**2) * pf - 2.0 * s0 * ds0 * dpf) / (s0**2)
        return [dpf, d2pf]

    u_pos = np.linspace(0.0, u_max, n_pts)
    ivp = solve_ivp(ode, (0.0, u_max), [0.0, 1.0], t_eval=u_pos, rtol=1e-10, atol=1e-12)
    pf, dpf = ivp.y[0], ivp.y[1]
    k0 = np.sqrt(om_r**2 - 1.0)
    amp = np.sqrt(pf[-1] ** 2 + (dpf[-1] / k0) ** 2)
    return u_pos, pf / amp, dpf / amp, k0


def main():
    N, p, eps = 2, 2, 0.35
    sol_w = solve_static_wall(N, eps, p=p, L=22.0, tol=1e-10)

    print("=" * 98)
    print("CAP-FREE REAL-LINE BIC PROOF (N=2, p=2, eps=0.35, threshold = 2.857143)")
    print("=" * 98)

    guesses = [
        (1, 1.28, 2.754, 24.0),
        (2, 2.35, 2.819, 28.0),
        (3, 3.37, 2.848, 34.0),
    ]
    exact_bics = []
    print(f"{'n':>2s} | {'L':>4s} | {'g_c*':>11s} | {'Om*':>11s} | {'eps^-1-Om*':>10s} | {'|xi(L)|/max':>11s} | {'A_rad':>10s} | {'f_r':>6s}")
    print("-" * 86)

    for n_idx, g0, om0, L_b in guesses:
        sb, gs, oms = solve_exact_bic_bvp(sol_w, N, eps, g0, om0, p=p, L=L_b, tol=1e-9)
        u_e = np.linspace(0.0, L_b, 2001)
        ye = sb.sol(u_e)
        xi_e, phi_e = ye[0], ye[2]
        norm_r = N**2 * np.trapezoid(xi_e**2, u_e)
        s_e, _, _, _ = eval_wall(sol_w, u_e)
        norm_p = np.trapezoid((s_e**2) * (phi_e**2), u_e)
        f_r = norm_r / (norm_r + norm_p)

        u_p, _, dpf, _ = compute_odd_phase_mode(sol_w, oms, u_max=min(L_b, 22.0), n_pts=2001)
        s_p, _, _, dpW_p = eval_wall(sol_w, u_p)
        xi_n = sb.sol(u_p)[0] / np.sqrt(2.0 * norm_r)
        integ = 2.0 * xi_n * (2.0 * s_p * dpW_p) * dpf
        A_rad = np.trapezoid(integ, u_p)

        rel_xi = abs(xi_e[-1]) / np.max(np.abs(xi_e))
        print(
            f"{n_idx:2d} | {L_b:4.0f} | {gs:11.8f} | {oms:11.8f} | "
            f"{eps**-1 - oms:10.6f} | {rel_xi:11.2e} | {A_rad:+10.2e} | {f_r:6.4f}"
        )
        exact_bics.append((n_idx, L_b, sb, gs, oms, f_r, A_rad, norm_r))

    print("\n--- CAP-free domain-size convergence (L = 18, 24, 30, 34) ---")
    for n_idx, _, sb0, gs0, oms0, _, _, _ in exact_bics:
        print(f"  BIC n={n_idx}:")
        for L_chk in (18.0, 24.0, 30.0, 34.0):
            sc, gsc, omsc = solve_exact_bic_bvp(sol_w, N, eps, gs0, oms0, p=p, L=L_chk, tol=1e-9, prev_bic=sb0)
            print(f"    L={L_chk:4.0f}: g_c* = {gsc:.9f}, Om* = {omsc:.9f}, |phi'(L)| = {abs(sc.sol(L_chk)[3]):.2e}")

    print("\n--- Quantitative core vs shoulder vs outer signed integral breakdown (Table 3) ---")
    for n_idx, _, sb, gs, oms, _, _, norm_r in exact_bics:
        u_p, _, dpf, _ = compute_odd_phase_mode(sol_w, oms, u_max=12.0, n_pts=2401)
        s_p, _, _, dpW_p = eval_wall(sol_w, u_p)
        xi_n = sb.sol(u_p)[0] / np.sqrt(2.0 * norm_r)
        ig = 2.0 * xi_n * (2.0 * s_p * dpW_p) * dpf
        sgn_chg = np.where(np.diff(np.sign(dpf)))[0]
        u0, u1 = u_p[sgn_chg[0]], u_p[sgn_chg[1]]
        m_core, m_sh, m_out = u_p <= u0, (u_p >= u0) & (u_p <= u1), u_p >= u1
        A_core = np.trapezoid(ig[m_core], u_p[m_core])
        A_sh = np.trapezoid(ig[m_sh], u_p[m_sh])
        A_out = np.trapezoid(ig[m_out], u_p[m_out])
        print(
            f"  n={n_idx} (g_c*={gs:.6f}, u0={u0:.3f}, u1={u1:.3f}): "
            f"A_core={A_core:+.5f}, A_shoulder={A_sh:+.5f}, A_outer={A_out:+.5f} => sum={A_core+A_sh+A_out:+.2e}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    cols = ["#d62728", "#9467bd", "#2ca02c"]
    u_pl = np.linspace(-10.0, 10.0, 801)
    sgn = np.where(u_pl < 0.0, -1.0, 1.0)

    ax = axes[0]
    for (n_idx, _, sb, gs, _, _, _, norm_r), col in zip(exact_bics, cols):
        ax.plot(u_pl, sb.sol(np.abs(u_pl))[0] / np.sqrt(2.0 * norm_r), color=col, lw=1.5, label=rf"$n={n_idx}$: $g_c^*={gs:.3f}$")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"Exact radial mode $\xi_H(u)$")
    ax.set_title(r"(a) CAP-free BIC radial profiles ($\epsilon=0.35$)")
    ax.legend(fontsize=8.0)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for (n_idx, _, sb, _, _, f_r, _, norm_r), col in zip(exact_bics, cols):
        ax.plot(u_pl, sgn * sb.sol(np.abs(u_pl))[2] / np.sqrt(2.0 * norm_r), color=col, lw=1.5, label=rf"$n={n_idx}$ ($f_r={f_r:.3f}$)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"Exact phase mode $\varphi_H(u)$")
    ax.set_title(r"(b) Localized odd phase component")
    ax.legend(fontsize=8.0)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("prove_exact_bic_nocap.pdf")
    plt.close(fig)
    print("\nSaved: prove_exact_bic_nocap.pdf")


if __name__ == "__main__":
    main()