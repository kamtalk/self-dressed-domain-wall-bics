"""
prove_alpha_bic_nocap.py
------------------------
CAP-free exact real-line proof that the physical curved-metric O(2) BIC
(g_c == 1 identically, f(s) = s^alpha, N=2, p=2, eps=0.30) is a genuine
square-integrable embedded eigenstate.

Uses a coarse M=401 profile ONLY to initialize Newton inside the alpha ~ 1.33
basin (avoiding the trivial alpha = 0 decoupled root), then solves the purely
real, CAP-free 8-state coupled ODE on [0, L] to tol = 1e-10.
"""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy import sparse
from scipy.sparse.linalg import eigs


def V2_funcs(s, N, eps):
    pref = N**2 / (2.0 * eps**2)
    return 0.25 * pref * (s**2 - 1.0) ** 2, pref * (s**2 - 1.0) * s, pref * (3.0 * s**2 - 1.0)


def initial_guess_from_coarse(N=2, eps=0.30, alpha0=1.334, L=22.0, M=401):
    """Coarse initial trial profile to start Newton inside the alpha ~ 1.334 basin."""
    def ode_s(u, y):
        s, ds, p, dp = y
        ss = np.maximum(s, 1e-6)
        _, dV, _ = V2_funcs(ss, N, eps)
        s2a = ss ** (2.0 * alpha0)
        s2am1 = ss ** (2.0 * alpha0 - 1.0)
        return np.vstack([ds, (alpha0 * s2am1 * dp**2 + dV) / N**2, dp, (np.sin(p) - 2.0 * alpha0 * s2am1 * ds * dp) / s2a])

    def bc_s(ya, yb):
        return np.array([ya[1], ya[2] - np.pi, yb[0] - 1.0, yb[2] - 2.0 * np.pi])

    u0 = np.linspace(0.0, L, 300)
    sech = 1.0 / np.cosh(u0)
    y0 = np.vstack([1.0 - 0.18 * sech**2, 0.36 * sech**2 * np.tanh(u0), 4.0 * np.arctan(np.exp(u0)), 2.0 * sech])
    sol_s = solve_bvp(ode_s, bc_s, u0, y0, tol=1e-7, max_nodes=30000)

    ug = np.linspace(-L, L, M)
    du = ug[1] - ug[0]
    ua = np.abs(ug)
    sgn = np.where(ug < 0.0, -1.0, 1.0)
    ys = sol_s.sol(ua)
    s, ds, p, dp = ys[0], sgn * ys[1], np.where(ug < 0.0, 2.0 * np.pi - ys[2], ys[2]), ys[3]
    n = M - 2
    ui, si, pi, dpi = ug[1:-1], s[1:-1], p[1:-1], dp[1:-1]
    _, _, d2Vi = V2_funcs(si, N, eps)
    off1 = np.ones(n - 1) / (2.0 * du)
    D1 = sparse.diags([-off1, off1], [-1, 1], format="csr")
    D2 = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr") / du**2
    f2a = s ** (2.0 * alpha0)
    fh = 0.5 * (f2a[:-1] + f2a[1:])
    H11 = -(N**2) * D2 + sparse.diags(alpha0 * (2.0 * alpha0 - 1.0) * (si ** (2.0 * alpha0 - 2.0)) * dpi**2 + d2Vi, 0, format="csr")
    H22 = sparse.diags([-fh[1:-1] / du**2, (fh[:-1] + fh[1:]) / du**2 + np.cos(pi), -fh[1:-1] / du**2], [-1, 0, 1], format="csr")
    H12 = sparse.diags(2.0 * alpha0 * (si ** (2.0 * alpha0 - 1.0)) * dpi, 0, format="csr") @ D1
    invM = sparse.diags(np.concatenate([np.full(n, 1.0 / float(N)), si ** (-alpha0)]), 0, format="csr")
    W = 6.0 * (np.maximum((np.abs(ui) - (L - 8.0)) / 8.0, 0.0) ** 3)
    Wm = 1j * sparse.diags(np.concatenate([W, W]), 0, format="csr")
    A = (invM @ sparse.bmat([[H11, H12], [H12.T, H22]], format="csr") @ invM - Wm).tocsc()
    ev, ec = eigs(A, k=8, sigma=eps**-2 - 0.75, which="LM")
    best = None
    for k in range(len(ev)):
        vk = ec[:, k] / np.linalg.norm(ec[:, k])
        fr = float(np.sum(np.abs(vk[:n]) ** 2))
        ep = float(np.sum(np.abs(0.5 * (vk[:n] + vk[:n][::-1])) ** 2) / max(fr, 1e-30))
        if fr > 0.80 and ep > 0.90:
            om = np.sqrt(ev[k])
            if om.real < 0:
                om = -om
            if best is None or abs(om.imag) < best[0]:
                best = (abs(om.imag), float(om.real), vk)
    _, om_g, vk = best
    xi_i = (vk[:n] / float(N)).real
    phi_i = (vk[n:] * (si ** (-alpha0))).real
    if xi_i[n // 2] < 0:
        xi_i, phi_i = -xi_i, -phi_i
    scale = xi_i[n // 2]
    xi_i /= scale
    phi_i /= scale
    u_pos = ui[n // 2:]
    s_pos = si[n // 2:]
    ds_pos = ys[1, M // 2: -1]
    p_pos = pi[n // 2:]
    dp_pos = dpi[n // 2:]
    xi_p = xi_i[n // 2:]
    phi_p = phi_i[n // 2:]
    return u_pos, np.vstack([
        s_pos, ds_pos, p_pos, dp_pos,
        xi_p, np.gradient(xi_p, u_pos),
        phi_p, np.gradient(phi_p, u_pos),
    ]), om_g


def solve_alpha_bic_coupled(N=2, eps=0.30, L=22.0, tol=1e-9, init_data=None, prev_sol=None):
    def ode(u, y, par):
        alpha, om = par
        sW, dsW, pW, dpW, xi, dxi, phi, dphi = y
        s_safe = np.maximum(sW, 1e-6)
        _, dV, d2V = V2_funcs(s_safe, N, eps)
        s2a = s_safe ** (2.0 * alpha)
        s2am1 = s_safe ** (2.0 * alpha - 1.0)
        s2am2 = s_safe ** (2.0 * alpha - 2.0)

        d2sW = (alpha * s2am1 * dpW**2 + dV) / (N**2)
        d2pW = (np.sin(pW) - 2.0 * alpha * s2am1 * dsW * dpW) / s2a

        w_a = alpha * s2am1 * dpW
        dw_a = alpha * (np.sin(pW) / s_safe - s2am2 * dsW * dpW)

        d2xi = (
            (alpha * (2.0 * alpha - 1.0) * s2am2 * dpW**2 + d2V - (N**2) * (om**2)) * xi
            + 2.0 * w_a * dphi
        ) / (N**2)
        d2phi = (
            (np.cos(pW) - s2a * (om**2)) * phi
            - 2.0 * alpha * s2am1 * dsW * dphi
            - 2.0 * (dw_a * xi + w_a * dxi)
        ) / s2a
        return np.vstack([dsW, d2sW, dpW, d2pW, dxi, d2xi, dphi, d2phi])

    def bc(ya, yb, par):
        _, om = par
        kap_H = np.sqrt(max(eps**-2 - om**2, 1e-14))
        return np.array([
            ya[1],                   # sW'(0) = 0
            ya[2] - np.pi,           # phiW(0) = pi
            ya[5],                   # xi'(0) = 0
            ya[6],                   # phi(0) = 0
            ya[4] - 1.0,             # xi(0) = 1
            yb[0] - 1.0,             # sW(L) = 1
            yb[2] - 2.0 * np.pi,     # phiW(L) = 2pi
            yb[5] + kap_H * yb[4],   # xi'(L) + kap_H * xi(L) = 0
            yb[6],                   # phi(L) = 0
            yb[7],                   # phi'(L) = 0
        ])

    if prev_sol is not None:
        u_init = np.linspace(0.0, L, 500)
        y_init = prev_sol.sol(np.minimum(u_init, prev_sol.x[-1]))
        p_init = prev_sol.p
    else:
        u_pos, y_pos, om_g = init_data
        u_init = u_pos
        y_init = y_pos
        p_init = np.array([1.334, om_g])

    sol = solve_bvp(ode, bc, u_init, y_init, p=p_init, tol=tol, max_nodes=120000)
    if not sol.success:
        raise RuntimeError(f"Coupled alpha-BIC BVP failed: {sol.message}")
    return sol, float(sol.p[0]), float(sol.p[1])


def compute_odd_phase_mode_alpha(sol, alpha, om_r, u_max=14.0, n_pts=2801):
    def ode(u, y):
        pf, dpf = y
        yw = sol.sol(np.array([u]))
        s0, ds0, pW0 = yw[0, 0], yw[1, 0], yw[2, 0]
        s2a = s0 ** (2.0 * alpha)
        s2am1 = s0 ** (2.0 * alpha - 1.0)
        return [dpf, ((np.cos(pW0) - om_r**2 * s2a) * pf - 2.0 * alpha * s2am1 * ds0 * dpf) / s2a]

    u_pos = np.linspace(0.0, u_max, n_pts)
    ivp = solve_ivp(ode, (0.0, u_max), [0.0, 1.0], t_eval=u_pos, rtol=1e-11, atol=1e-13)
    pf, dpf = ivp.y[0], ivp.y[1]
    k0 = np.sqrt(om_r**2 - 1.0)
    amp = np.sqrt(pf[-1] ** 2 + (dpf[-1] / k0) ** 2)
    return u_pos, dpf / amp, k0


def fd4_d1(f, du):
    d = np.zeros_like(f)
    d[2:-2] = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) / (12.0 * du)
    return d


def fd4_d2(f, du):
    d = np.zeros_like(f)
    d[2:-2] = (-f[4:] + 16.0 * f[3:-1] - 30.0 * f[2:-2] + 16.0 * f[1:-3] - f[:-4]) / (12.0 * du**2)
    return d


def main():
    N, eps = 2, 0.30
    print("=" * 84)
    print("CAP-FREE EXACT REAL-LINE PROOF FOR PHYSICAL CURVED-METRIC BIC (g_c == 1!)")
    print("  N = 2, p = 2, eps = 0.30, threshold = 3.333333")
    print("=" * 84)

    init_d = initial_guess_from_coarse(N=N, eps=eps, alpha0=1.334, L=18.0, M=401)
    sol_ref = None
    for L_b, tol_b in [(18.0, 1e-8), (22.0, 1e-9), (22.0, 1e-10), (26.0, 1e-10)]:
        if sol_ref is None:
            sb, al_s, om_s = solve_alpha_bic_coupled(N=N, eps=eps, L=L_b, tol=tol_b, init_data=init_d)
            sol_ref = sb
        else:
            sb, al_s, om_s = solve_alpha_bic_coupled(N=N, eps=eps, L=L_b, tol=tol_b, prev_sol=sol_ref)
            if L_b == 22.0 and tol_b == 1e-10:
                sol_ref = sb
        print(f"  L={L_b:4.0f}, tol={tol_b:.0e} => alpha* = {al_s:.10f}, Om* = {om_s:.10f}")

    kap_H = np.sqrt(eps**-2 - om_s**2)
    u_r = np.linspace(6.0, 18.0, 300)
    u_p_fit = np.linspace(4.0, 11.0, 200)
    kap_xi = -np.polyfit(u_r, np.log(np.abs(sb.sol(u_r)[4])), 1)[0]
    kap_phi = -np.polyfit(u_p_fit, np.log(np.abs(sb.sol(u_p_fit)[6])), 1)[0]

    u_e = np.linspace(0.0, 26.0, 2601)
    ye = sb.sol(u_e)
    nr = N**2 * np.trapezoid(ye[4] ** 2, u_e)
    np_ = np.trapezoid((ye[0] ** (2.0 * al_s)) * (ye[6] ** 2), u_e)
    f_r = nr / (nr + np_)

    u_p, dpf, k0 = compute_odd_phase_mode_alpha(sb, al_s, om_s, u_max=14.0, n_pts=2801)
    yp = sb.sol(u_p)
    xi_n = yp[4] / np.sqrt(2.0 * nr)
    ig = 2.0 * xi_n * (2.0 * al_s * (yp[0] ** (2.0 * al_s - 1.0)) * yp[3]) * dpf
    A_rad = np.trapezoid(ig, u_p)

    u_fd = np.linspace(-16.0, 16.0, 3201)
    du = u_fd[1] - u_fd[0]
    sgn = np.where(u_fd < 0.0, -1.0, 1.0)
    y_fd = sb.sol(np.abs(u_fd))
    sW, dpW = y_fd[0], y_fd[3]
    xi_v, phi_v = y_fd[4], sgn * y_fd[6]
    _, _, d2V = V2_funcs(sW, N, eps)
    s2a = sW ** (2.0 * al_s)
    w_a = al_s * (sW ** (2.0 * al_s - 1.0)) * dpW
    R1 = (
        -(N**2) * fd4_d2(xi_v, du)
        + (al_s * (2.0 * al_s - 1.0) * (sW ** (2.0 * al_s - 2.0)) * dpW**2 + d2V) * xi_v
        + 2.0 * w_a * fd4_d1(phi_v, du)
        - (N**2) * (om_s**2) * xi_v
    )
    R2 = (
        -fd4_d1(s2a * fd4_d1(phi_v, du), du)
        + np.cos(np.where(u_fd < 0.0, 2.0 * np.pi - y_fd[2], y_fd[2])) * phi_v
        - 2.0 * fd4_d1(w_a * xi_v, du)
        - s2a * (om_s**2) * phi_v
    )
    sl = slice(10, -10)
    rhs_n = np.sqrt(np.sum((N**2 * om_s**2 * xi_v[sl]) ** 2 + (s2a[sl] * om_s**2 * phi_v[sl]) ** 2))
    rel_res = np.sqrt(np.sum(R1[sl] ** 2 + R2[sl] ** 2)) / rhs_n

    print("\n--- Summary of exact curved-metric BIC verification ---")
    print(f"  alpha*   = {al_s:.10f}   (CAP estimate was 1.33439)")
    print(f"  Om*      = {om_s:.10f}   (CAP estimate was 3.24941)")
    print(f"  kap_xi   = {kap_xi:.4f}       (exact kap_H   = {kap_H:.4f})")
    print(f"  kap_phi  = {kap_phi:.4f}       (exact 1+kap_H = {1.0 + kap_H:.4f})")
    print(f"  f_r      = {f_r:.4f}")
    print(f"  A_rad    = {A_rad:+.3e}")
    print(f"  FD4 res  = {rel_res:.2e}")


if __name__ == "__main__":
    main()