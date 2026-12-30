"""
verify_bic_convergence_suite.py
-------------------------------
Standalone referee-level convergence suite verifying:
  1. O(du^2) convergence of finite-difference CAP zeros g_{c,n}^CAP(M) directly
     onto the exact CAP-free real-line BVP zeros g_{c,n}* (n = 1, 2).
  2. Non-circular proof of exponential L^2 localization: measures INTERIOR
     decay slopes of |xi_H(u)| and |phi_H(u)| (well inside u < L) and compares
     against exact asymptotic exponents kappa_H and (1 + kappa_H).
  3. Independent 4th-order-FD residual norm ||(H - Om^2 M) psi|| / ||Om^2 M psi||.
  4. BVP solver tolerance & static-wall box sensitivity (L_w, tol).

Outputs: bic_fig6_cap_bvp_convergence.pdf (PDF only) + console tables.
"""

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import minimize_scalar
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh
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
            return np.vstack([
                ds,
                (s * dphi**2 + dV) / (N**2),
                dphi,
                (np.sin(phi) - 2.0 * s * ds * dphi) / (s_safe**2),
            ])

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


def eval_wall_pos(sol_w, u):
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


def eval_wall_full(sol_w, u_grid):
    u_abs = np.abs(u_grid)
    sgn = np.where(u_grid < 0.0, -1.0, 1.0)
    s, ds, pW, dpW = eval_wall_pos(sol_w, u_abs)
    return s, sgn * ds, np.where(u_grid < 0.0, 2.0 * np.pi - pW, pW), dpW


def solve_exact_bic_bvp(sol_w, N, eps, g_guess, om_guess, p=2, L=28.0, tol=1e-10):
    def ode(u, y, par):
        g_c, om = par
        xi, dxi, phi, dphi = y
        sW, dsW, pW, dpW = eval_wall_pos(sol_w, u)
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


def cap_gamma_at(sol_w, N, eps, g_target, om_guess, p=2, L=24.0, M=601, W0=6.0, L_cap=14.0):
    u_grid = np.linspace(-L, L, M)
    du = u_grid[1] - u_grid[0]
    s, _, phi, dphi = eval_wall_full(sol_w, u_grid)
    n = M - 2
    u_i, s_i, phi_i, dphi_i = u_grid[1:-1], s[1:-1], phi[1:-1], dphi[1:-1]
    _, _, d2V_i = radial_potential_p(s_i, N, eps, p=p)
    off1 = np.ones(n - 1) / (2.0 * du)
    D1 = sparse.diags([-off1, off1], [-1, 1], format="csr")
    D2 = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr") / du**2
    H11 = -(N**2) * D2 + sparse.diags(dphi_i**2 + d2V_i, 0, format="csr")
    s_half2 = 0.5 * (s[:-1] ** 2 + s[1:] ** 2)
    H22 = sparse.diags([-s_half2[1:-1] / du**2, (s_half2[:-1] + s_half2[1:]) / du**2 + np.cos(phi_i), -s_half2[1:-1] / du**2], [-1, 0, 1], format="csr")
    H12 = sparse.diags(2.0 * s_i * dphi_i, 0, format="csr") @ D1
    inv_sqrt_M = sparse.diags(np.concatenate([np.full(n, 1.0 / float(N)), 1.0 / s_i]), 0, format="csr")
    W_cap = W0 * (np.maximum((np.abs(u_i) - L_cap) / (L - L_cap), 0.0) ** 3)
    W_mat = 1j * sparse.diags(np.concatenate([W_cap, W_cap]), 0, format="csr")
    H_g = sparse.bmat([[H11, g_target * H12], [g_target * H12.T, H22]], format="csr")
    A_g = (inv_sqrt_M @ H_g @ inv_sqrt_M - W_mat).tocsc()
    ev, ec = eigs(A_g, k=8, sigma=om_guess**2, which="LM")
    best = None
    for k in range(len(ev)):
        vk = ec[:, k] / np.linalg.norm(ec[:, k])
        fr = float(np.sum(np.abs(vk[:n]) ** 2))
        even = 0.5 * (vk[:n] + vk[:n][::-1])
        ep = float(np.sum(np.abs(even) ** 2) / max(fr, 1e-30))
        if fr > 0.75 and ep > 0.90:
            om = np.sqrt(ev[k])
            if om.real < 0:
                om = -om
            cand = (abs(om.real - om_guess), float(om.real), float(-2.0 * om.imag))
            if best is None or cand[0] < best[0]:
                best = cand
    return best[1], best[2]


def find_cap_zero_M(sol_w, N, eps, g_exact, om_exact, M, L=24.0, W0=6.0, L_cap=14.0, span=0.06):
    # Narrow bracket around g_exact (CAP zero is slightly above exact continuum zero)
    res = minimize_scalar(
        lambda g: cap_gamma_at(sol_w, N, eps, float(g), om_exact, L=L, M=M, W0=W0, L_cap=L_cap)[1],
        bounds=(g_exact - 0.005, g_exact + span),
        method="bounded",
        options={"xatol": 1e-6, "maxiter": 25},
    )
    g_c_m = float(res.x)
    om_m, gam_m = cap_gamma_at(sol_w, N, eps, g_c_m, om_exact, L=L, M=M, W0=W0, L_cap=L_cap)
    return g_c_m, om_m, gam_m


def fd4_first_deriv(f, du):
    d = np.zeros_like(f)
    d[2:-2] = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) / (12.0 * du)
    return d


def fd4_second_deriv(f, du):
    d = np.zeros_like(f)
    d[2:-2] = (-f[4:] + 16.0 * f[3:-1] - 30.0 * f[2:-2] + 16.0 * f[1:-3] - f[:-4]) / (12.0 * du**2)
    return d


def main():
    N, p, eps = 2, 2, 0.35
    sol_w = solve_static_wall(N, eps, p=p, L=22.0, tol=1e-10)

    # 1. Tolerance & wall-domain sensitivity of exact CAP-free BVP
    print("=" * 84)
    print("CHECK 1: BVP TOLERANCE & STATIC-WALL DOMAIN SENSITIVITY (N=2, p=2, eps=0.35)")
    print("=" * 84)
    exact_refs = {}
    for n_idx, g0, om0, L_b in [(1, 1.2724, 2.7539, 26.0), (2, 2.3311, 2.8182, 30.0), (3, 3.3002, 2.8469, 34.0)]:
        print(f"  -- BIC n = {n_idx} (L = {L_b:.0f}) --")
        for L_w, tol_w, tol_b in [(18.0, 1e-9, 1e-8), (22.0, 1e-10, 1e-9), (22.0, 1e-10, 1e-10), (26.0, 1e-10, 1e-10)]:
            sw = solve_static_wall(N, eps, p=p, L=L_w, tol=tol_w)
            sb, gs, oms = solve_exact_bic_bvp(sw, N, eps, g0, om0, p=p, L=L_b, tol=tol_b)
            print(f"     L_w={L_w:4.0f}, tol_w={tol_w:.0e}, tol_b={tol_b:.0e} => g_c* = {gs:.10f}, Om* = {oms:.10f}")
            if L_w == 22.0 and tol_b == 1e-10:
                exact_refs[n_idx] = (sb, gs, oms, L_b)

    # 2. Non-circular interior exponential decay slopes + independent 4th-order FD residual
    print("\n" + "=" * 84)
    print("CHECK 2: INTERIOR L^2 DECAY SLOPES & INDEPENDENT 4TH-ORDER FD RESIDUALS")
    print("=" * 84)
    for n_idx in (1, 2, 3):
        sb, gs, oms, L_b = exact_refs[n_idx]
        kap_H = np.sqrt(eps**-2 - oms**2)
        u_fit_r = np.linspace(8.0, min(L_b - 4.0, 22.0), 300)
        u_fit_p = np.linspace(5.0, 12.0, 200)
        xi_f = np.abs(sb.sol(u_fit_r)[0])
        ph_f = np.abs(sb.sol(u_fit_p)[2])
        slope_r = -np.polyfit(u_fit_r, np.log(xi_f), 1)[0]
        slope_p = -np.polyfit(u_fit_p, np.log(ph_f), 1)[0]

        # Independent 4th-order FD residual on [-16, 16] with 3201 points
        u_res = np.linspace(-16.0, 16.0, 3201)
        du = u_res[1] - u_res[0]
        sW, dsW, pW, dpW = eval_wall_full(sol_w, u_res)
        _, _, d2V = radial_potential_p(sW, N, eps, p=p)
        sgn = np.where(u_res < 0.0, -1.0, 1.0)
        y_res = sb.sol(np.abs(u_res))
        xi_v = y_res[0]
        phi_v = sgn * y_res[2]
        d_xi2 = fd4_second_deriv(xi_v, du)
        d_phi1 = fd4_first_deriv(phi_v, du)
        flux_p = fd4_first_deriv(sW**2 * fd4_first_deriv(phi_v, du), du)
        coup_p = fd4_first_deriv(sW * dpW * xi_v, du)
        R1 = -(N**2) * d_xi2 + (dpW**2 + d2V) * xi_v + 2.0 * gs * sW * dpW * d_phi1 - (N**2) * oms**2 * xi_v
        R2 = -flux_p + np.cos(pW) * phi_v - 2.0 * gs * coup_p - (sW**2) * oms**2 * phi_v
        sl = slice(10, -10)
        rhs_norm = np.sqrt(np.sum((N**2 * oms**2 * xi_v[sl]) ** 2 + (sW[sl] ** 2 * oms**2 * phi_v[sl]) ** 2))
        rel_res = np.sqrt(np.sum(R1[sl] ** 2 + R2[sl] ** 2)) / rhs_norm
        print(
            f"  n={n_idx}: kap_xi={slope_r:.4f} (exact {kap_H:.4f}) | "
            f"kap_phi={slope_p:.4f} (source 1+kap={1.0+kap_H:.4f}) | rel_FD4_res={rel_res:.2e}"
        )

    # 3. O(du^2) convergence of CAP zeros g_{c,n}^CAP(M) -> exact BVP g_{c,n}*
    print("\n" + "=" * 84)
    print("CHECK 3: O(du^2) CONVERGENCE OF CAP ZEROS -> EXACT CONTINUUM BVP ZEROS")
    print("=" * 84)
    M_list = [301, 451, 601, 901, 1201, 1501]
    L_cap_box = 24.0
    conv_data = {}
    for n_idx, span in [(1, 0.03), (2, 0.14)]:
        _, g_ex, om_ex, _ = exact_refs[n_idx]
        dus, errs = [], []
        print(f"  -- BIC n = {n_idx} (exact g_c* = {g_ex:.9f}) --")
        for M_g in M_list:
            du_g = 2.0 * L_cap_box / (M_g - 1)
            g_m, om_m, gam_m = find_cap_zero_M(sol_w, N, eps, g_ex, om_ex, M_g, L=L_cap_box, W0=6.0, L_cap=14.0, span=span)
            err = abs(g_m - g_ex)
            dus.append(du_g)
            errs.append(err)
            print(f"     M={M_g:4d} (du={du_g:.4f}): g_c^CAP={g_m:.8f} | |g_CAP - g*|={err:.2e} | Gamma={gam_m:.2e}")
        p_slope, _ = np.polyfit(np.log(dus), np.log(errs), 1)
        print(f"     => Fitted convergence order: |g_CAP - g*| ~ du^{p_slope:.2f} (expected 2.00)")
        conv_data[n_idx] = (np.array(dus), np.array(errs), p_slope)

    # 2-panel publication PDF (PDF ONLY — no PNG!)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    ax = axes[0]
    for n_idx, col, mk, lbl in [(1, "#d62728", "o", "1st BIC ($n=1$)"), (2, "#9467bd", "s", "2nd BIC ($n=2$)")]:
        dus, errs, p_sl = conv_data[n_idx]
        ax.loglog(dus, errs, marker=mk, ms=4.8, color=col, ls="-", label=rf"{lbl}: slope $= {p_sl:.2f}$")
    du_ref = np.array([0.03, 0.16])
    ax.loglog(du_ref, 0.55 * du_ref**2, "k--", lw=1.1, label=r"Reference $\propto \Delta u^2$")
    ax.set_xlabel(r"CAP grid spacing $\Delta u$")
    ax.set_ylabel(r"$|g_{c,n}^{\mathrm{CAP}}(\Delta u) - g_{c,n}^*|$")
    ax.set_title(r"(a) Continuum convergence: CAP $\to$ exact BVP")
    ax.legend(frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    u_d = np.linspace(2.0, 16.0, 400)
    for n_idx, col in [(1, "#d62728"), (2, "#9467bd")]:
        sb, _, oms, _ = exact_refs[n_idx]
        kap_H = np.sqrt(eps**-2 - oms**2)
        yl = sb.sol(u_d)
        nr = np.max(np.abs(yl[0]))
        ax.semilogy(u_d, np.abs(yl[0]) / nr, color=col, lw=1.6, label=rf"$|\xi_H|$ ($n={n_idx}$, $\kappa_H={kap_H:.2f}$)")
        ax.semilogy(u_d, np.maximum(np.abs(yl[2]) / nr, 1e-13), color=col, lw=1.3, ls="--", label=rf"$|\varphi_H|$ ($n={n_idx}$, $1+\kappa_H={1+kap_H:.2f}$)")
    ax.set_xlabel(r"$u = m_\theta x$ (interior, $u < L$)")
    ax.set_ylabel(r"Normalized amplitude (log scale)")
    ax.set_title(r"(b) Interior exponential decay slopes ($\epsilon=0.35$)")
    ax.set_ylim(1e-12, 2.0)
    ax.legend(fontsize=7.1, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    plt.savefig("bic_fig6_cap_bvp_convergence.pdf")
    plt.close(fig)
    print("\nSaved: bic_fig6_cap_bvp_convergence.pdf")


if __name__ == "__main__":
    main()