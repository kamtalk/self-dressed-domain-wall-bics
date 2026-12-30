r"""
prove_bic4_strictly_bound.py
----------------------------
Ironclad, strictly-bound CAP-free test for the 4th BIC near g_c ~ 4.24
(eps = 0.35, N = 2, p = 2, threshold = 2.857143).

Parameterizes Om = sqrt(eps^-2 - exp(2 * log_kap)) so kappa_H > 0 ALWAYS
(cannot jump to an above-threshold box state). Saves PDF only (prove_bic4_nocap.pdf).
"""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "savefig.bbox": "tight",
})


def V2_funcs(s, N, eps):
    pref = N**2 / (2.0 * eps**2)
    return 0.25 * pref * (s**2 - 1.0) ** 2, pref * (s**2 - 1.0) * s, pref * (3.0 * s**2 - 1.0)


def solve_static_wall(N, eps, L_w=22.0, tol=1e-10):
    steps = np.linspace(0.10, eps, max(1, int(np.ceil((eps - 0.10) / 0.06)) + 1))
    sol = None
    for i, e in enumerate(steps):
        def ode(u, y):
            s, ds, p, dp = y
            ss = np.maximum(s, 1e-6)
            _, dV, _ = V2_funcs(ss, N, float(e))
            return np.vstack([ds, (ss * dp**2 + dV) / N**2, dp, (np.sin(p) - 2.0 * ss * ds * dp) / ss**2])

        def bc(ya, yb):
            return np.array([ya[1], ya[2] - np.pi, yb[0] - 1.0, yb[2] - 2.0 * np.pi])

        u0 = np.linspace(0.0, L_w, 400)
        if sol is not None:
            y0 = sol.sol(u0)
        else:
            sech = 1.0 / np.cosh(u0)
            y0 = np.vstack([
                np.clip(1.0 - (4.0 * float(e) ** 2 / N**2) * sech**2, 0.25, 1.0),
                (8.0 * float(e) ** 2 / N**2) * (sech**2) * np.tanh(u0),
                4.0 * np.arctan(np.exp(u0)),
                2.0 * sech,
            ])
        sol = solve_bvp(ode, bc, u0, y0, tol=(tol if i == len(steps) - 1 else 1e-8), max_nodes=80000)
        if not sol.success:
            raise RuntimeError(sol.message)
    return sol


def eval_wall_pos(sol_w, u):
    ua = np.asarray(u, dtype=float)
    L_w = sol_w.x[-1]
    yw = sol_w.sol(np.minimum(ua, L_w))
    far = ua > L_w
    return (
        np.where(far, 1.0, yw[0]),
        np.where(far, 0.0, yw[1]),
        np.where(far, 2.0 * np.pi, yw[2]),
        np.where(far, 0.0, yw[3]),
    )


def eval_wall_full(sol_w, u_grid):
    sgn = np.where(u_grid < 0.0, -1.0, 1.0)
    s, ds, p, dp = eval_wall_pos(sol_w, np.abs(u_grid))
    return s, sgn * ds, np.where(u_grid < 0.0, 2.0 * np.pi - p, p), dp


def get_cap_scan_and_seed(sol_w, N, eps, g_seed=4.20, L=85.0, L_cap=65.0, M=1001, W0=6.0):
    ug = np.linspace(-L, L, M)
    du = ug[1] - ug[0]
    s, _, p, dp = eval_wall_full(sol_w, ug)
    n = M - 2
    ui, si, pi, dpi = ug[1:-1], s[1:-1], p[1:-1], dp[1:-1]
    _, _, d2Vi = V2_funcs(si, N, eps)
    off1 = np.ones(n - 1) / (2.0 * du)
    D1 = sparse.diags([-off1, off1], [-1, 1], format="csr")
    D2 = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr") / du**2
    H11 = -(N**2) * D2 + sparse.diags(dpi**2 + d2Vi, 0, format="csr")
    sh2 = 0.5 * (s[:-1] ** 2 + s[1:] ** 2)
    H22 = sparse.diags([-sh2[1:-1] / du**2, (sh2[:-1] + sh2[1:]) / du**2 + np.cos(pi), -sh2[1:-1] / du**2], [-1, 0, 1], format="csr")
    H12 = sparse.diags(2.0 * si * dpi, 0, format="csr") @ D1
    invM = sparse.diags(np.concatenate([np.full(n, 1.0 / float(N)), 1.0 / si]), 0, format="csr")
    W = W0 * (np.maximum((np.abs(ui) - L_cap) / (L - L_cap), 0.0) ** 3)
    Wm = 1j * sparse.diags(np.concatenate([W, W]), 0, format="csr")

    ev0, ec0 = eigsh((H11 / N**2).tocsc(), k=2, sigma=eps**-2 - 1.0, which="LM")
    i0 = int(np.argmin(ev0))
    v0 = ec0[:, i0].astype(complex)
    v0 /= np.linalg.norm(v0)
    v_prev = np.concatenate([v0, np.zeros(n, dtype=complex)])
    ev_prev = complex(float(ev0[i0]), 0.0)

    g_seq = np.linspace(0.05, 4.45, 89)
    seed = None
    best_min = None
    for gc in g_seq:
        A = (invM @ sparse.bmat([[H11, gc * H12], [gc * H12.T, H22]], format="csr") @ invM - Wm).tocsc()
        ev, ec = eigs(A, k=20, sigma=ev_prev, which="LM")
        best = None
        for k in range(len(ev)):
            vk = ec[:, k] / np.linalg.norm(ec[:, k])
            fr = float(np.sum(np.abs(vk[:n]) ** 2))
            ep = float(np.sum(np.abs(0.5 * (vk[:n] + vk[:n][::-1])) ** 2) / max(fr, 1e-30))
            ov = abs(np.vdot(v_prev, vk))
            om = np.sqrt(ev[k])
            if om.real < 0:
                om = -om
            if ep > 0.70 and fr > 0.15 and (best is None or ov > best[0]):
                best = (ov, vk, om, ev[k], fr)
        _, v_prev, om, ev_prev, fr = best
        om_r, gam = float(om.real), float(-2.0 * om.imag)
        if gc >= 4.00:
            if best_min is None or gam < best_min[1]:
                best_min = (float(gc), gam, om_r, fr)
        if abs(gc - g_seed) < 0.026:
            vr = v_prev[:n] / float(N)
            vp = v_prev[n:] / si
            mid = n // 2
            rot = np.exp(-1j * np.angle(vr[mid]))
            xi_i = (vr * rot).real
            phi_i = (vp * rot).real
            sc = xi_i[mid]
            xi_i /= sc
            phi_i /= sc
            seed = (ui[mid:], xi_i[mid:], phi_i[mid:], om_r, float(gc))
    return seed, best_min


def solve_bic4_strict(sol_w, N, eps, L_b, tol=1e-9, seed=None, prev_sol=None):
    def ode(u, y, par):
        g_c, log_kap = par
        kap_H = np.exp(np.clip(log_kap, -20.0, 2.0))
        om_sq = eps**-2 - kap_H**2
        xi, dxi, phi, dphi = y
        sW, dsW, pW, dpW = eval_wall_pos(sol_w, u)
        _, _, d2V = V2_funcs(sW, N, eps)
        d_sw_dpw = np.sin(pW) / sW - dsW * dpW
        d2xi = ((dpW**2 + d2V - (N**2) * om_sq) * xi + 2.0 * g_c * sW * dpW * dphi) / (N**2)
        d2phi = (
            (np.cos(pW) - (sW**2) * om_sq) * phi
            - 2.0 * sW * dsW * dphi
            - 2.0 * g_c * (d_sw_dpw * xi + sW * dpW * dxi)
        ) / (sW**2)
        return np.vstack([dxi, d2xi, dphi, d2phi])

    def bc(ya, yb, par):
        kap_H = np.exp(np.clip(par[1], -20.0, 2.0))
        return np.array([
            ya[1],                    # xi'(0) = 0
            ya[2],                    # phi(0) = 0
            ya[0] - 1.0,              # xi(0) = 1.0
            yb[1] + kap_H * yb[0],    # exact radial decaying tail
            yb[2],                    # phi(L) = 0
            yb[3],                    # phi'(L) = 0
        ])

    if prev_sol is not None:
        u_init = np.linspace(0.0, L_b, 800)
        y_init = np.zeros((4, len(u_init)))
        L_p = prev_sol.x[-1]
        kap_p = np.exp(prev_sol.p[1])
        inside = u_init <= L_p
        y_init[:, inside] = prev_sol.sol(u_init[inside])
        if np.any(~inside):
            u_ext = u_init[~inside] - L_p
            y_end = prev_sol.sol(L_p)
            y_init[0, ~inside] = y_end[0] * np.exp(-kap_p * u_ext)
            y_init[1, ~inside] = -kap_p * y_init[0, ~inside]
        p_init = prev_sol.p
    else:
        u_pos, xi_p, phi_p, om_g, g_g = seed
        kap_g = np.sqrt(max(eps**-2 - om_g**2, 1e-6))
        m = u_pos <= L_b
        u_init = u_pos[m]
        y_init = np.vstack([
            xi_p[m], np.gradient(xi_p[m], u_init),
            phi_p[m], np.gradient(phi_p[m], u_init),
        ])
        p_init = np.array([g_g, np.log(kap_g)])

    sol = solve_bvp(ode, bc, u_init, y_init, p=p_init, tol=tol, max_nodes=160000)
    if not sol.success:
        raise RuntimeError(sol.message)
    kap_f = float(np.exp(sol.p[1]))
    om_f = float(np.sqrt(eps**-2 - kap_f**2))
    return sol, float(sol.p[0]), om_f, kap_f


def compute_odd_phase_mode(sol_w, om_r, u_max=16.0, n_pts=3201):
    def ode(u, y):
        pf, dpf = y
        s0, ds0, pW0, _ = eval_wall_pos(sol_w, u)
        return [dpf, ((np.cos(pW0) - om_r**2 * s0**2) * pf - 2.0 * s0 * ds0 * dpf) / (s0**2)]

    u_pos = np.linspace(0.0, u_max, n_pts)
    ivp = solve_ivp(ode, (0.0, u_max), [0.0, 1.0], t_eval=u_pos, rtol=1e-11, atol=1e-13)
    pf, dpf = ivp.y[0], ivp.y[1]
    k0 = np.sqrt(max(om_r**2 - 1.0, 1e-12))
    amp = np.sqrt(pf[-1] ** 2 + (dpf[-1] / k0) ** 2)
    return u_pos, dpf / amp


def fd4_d1(f, du):
    d = np.zeros_like(f)
    d[2:-2] = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) / (12.0 * du)
    return d


def fd4_d2(f, du):
    d = np.zeros_like(f)
    d[2:-2] = (-f[4:] + 16.0 * f[3:-1] - 30.0 * f[2:-2] + 16.0 * f[1:-3] - f[:-4]) / (12.0 * du**2)
    return d


def main():
    N, eps = 2, 0.35
    thresh = 1.0 / eps
    print("=" * 84)
    print("STRICTLY-BOUND (kap_H > 0 ALWAYS) CAP-FREE TEST FOR 4TH BIC (N=2, p=2, eps=0.35)")
    print(f"  Higgs threshold eps^-1 = {thresh:.8f}")
    print("=" * 84)

    sol_w = solve_static_wall(N, eps, L_w=22.0, tol=1e-10)

    print("\n--- Quick CAP grid shift check for 4th minimum ---")
    for L_c, M_c in [(85.0, 1001), (85.0, 1401)]:
        du_c = 2.0 * L_c / (M_c - 1)
        seed, bmin = get_cap_scan_and_seed(sol_w, N, eps, g_seed=4.20, L=L_c, L_cap=65.0, M=M_c, W0=6.0)
        print(f"  L={L_c:.0f}, M={M_c} (du={du_c:.4f}): min g_c={bmin[0]:.2f}, Om={bmin[2]:.6f}, bind={thresh-bmin[2]:+.2e}, Gam={bmin[1]:.3e}, f_r={bmin[3]:.4f}")

    print("\n--- Strictly-bound CAP-free BVP domain-size convergence ---")
    prev_b = None
    final = None
    for L_b, tol_b in [(60.0, 1e-8), (90.0, 1e-9), (120.0, 1e-9), (150.0, 1e-9)]:
        try:
            sb, g4, om4, kap4 = solve_bic4_strict(sol_w, N, eps, L_b, tol=tol_b, seed=(seed if prev_b is None else None), prev_sol=prev_b)
            prev_b = sb
            bind = thresh - om4
            print(f"  L={L_b:5.0f}, tol={tol_b:.0e} => g_c4*={g4:.9f}, Om_4*={om4:.9f}, bind={bind:+.4e}, kap_H={kap4:.6f} (tail={1/kap4:.1f})")
            final = (L_b, sb, g4, om4, kap4)
        except Exception as err:
            print(f"  L={L_b:5.0f}, tol={tol_b:.0e} => FAILED: {err}")
            break

    if final is None:
        return

    L_f, sb, g4, om4, kap_H = final
    bind = thresh - om4
    u_e = np.linspace(0.0, L_f, 4001)
    ye = sb.sol(u_e)
    s_e, _, _, _ = eval_wall_pos(sol_w, u_e)
    nr = N**2 * np.trapezoid(ye[0] ** 2, u_e)
    nr_tail = N**2 * (ye[0, -1] ** 2) / (2.0 * kap_H)
    np_ = np.trapezoid((s_e**2) * (ye[2] ** 2), u_e)
    f_r = (nr + nr_tail) / (nr + nr_tail + np_)

    u_r = np.linspace(25.0, min(L_f - 15.0, 110.0), 400)
    u_pf = np.linspace(6.0, 15.0, 200)
    kap_xi = -np.polyfit(u_r, np.log(np.abs(sb.sol(u_r)[0])), 1)[0]
    kap_phi = -np.polyfit(u_pf, np.log(np.abs(sb.sol(u_pf)[2])), 1)[0]

    u_p, dpf = compute_odd_phase_mode(sol_w, om4, u_max=16.0, n_pts=3201)
    s_p, _, _, dpW_p = eval_wall_pos(sol_w, u_p)
    xi_n = sb.sol(u_p)[0] / np.sqrt(2.0 * (nr + nr_tail))
    ig = 2.0 * xi_n * (2.0 * s_p * dpW_p) * dpf
    A_rad = np.trapezoid(ig, u_p)
    chg = np.where(np.diff(np.sign(dpf)))[0]
    u0, u1 = u_p[chg[0]], u_p[chg[1]]
    m0, m1, m2 = u_p <= u0, (u_p >= u0) & (u_p <= u1), u_p >= u1
    Ac, As, Ao = np.trapezoid(ig[m0], u_p[m0]), np.trapezoid(ig[m1], u_p[m1]), np.trapezoid(ig[m2], u_p[m2])

    u_fd = np.linspace(-25.0, 25.0, 5001)
    du = u_fd[1] - u_fd[0]
    sW, _, pW, dpW = eval_wall_full(sol_w, u_fd)
    _, _, d2V = V2_funcs(sW, N, eps)
    sgn = np.where(u_fd < 0.0, -1.0, 1.0)
    yf = sb.sol(np.abs(u_fd))
    xi_v, phi_v = yf[0], sgn * yf[2]
    R1 = -(N**2) * fd4_d2(xi_v, du) + (dpW**2 + d2V) * xi_v + 2.0 * g4 * sW * dpW * fd4_d1(phi_v, du) - (N**2) * (om4**2) * xi_v
    R2 = -fd4_d1(sW**2 * fd4_d1(phi_v, du), du) + np.cos(pW) * phi_v - 2.0 * g4 * fd4_d1(sW * dpW * xi_v, du) - (sW**2) * (om4**2) * phi_v
    sl = slice(10, -10)
    rhs_n = np.sqrt(np.sum((N**2 * om4**2 * xi_v[sl]) ** 2 + (sW[sl] ** 2 * om4**2 * phi_v[sl]) ** 2))
    rel_res = np.sqrt(np.sum(R1[sl] ** 2 + R2[sl] ** 2)) / rhs_n

    print("\n--- EXACT 4TH BIC VERIFICATION SUMMARY ---")
    print(f"  g_c4*    = {g4:.9f}")
    print(f"  Om_4*    = {om4:.9f}   (bind = {bind:+.4e}, tail len = {1/kap_H:.2f})")
    print(f"  kap_xi   = {kap_xi:.5f}       (exact kap_H   = {kap_H:.5f})")
    print(f"  kap_phi  = {kap_phi:.5f}       (exact 1+kap_H = {1.0 + kap_H:.5f})")
    print(f"  f_r      = {f_r:.5f}")
    print(f"  A_rad    = {A_rad:+.3e}   (core={Ac:+.4f}, shld={As:+.4f}, out={Ao:+.4f}, sum={Ac+As+Ao:+.2e})")
    print(f"  FD4 res  = {rel_res:.2e}")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    u_pl = np.linspace(-35.0, 35.0, 1401)
    sgn_p = np.where(u_pl < 0.0, -1.0, 1.0)
    norm_s = np.sqrt(2.0 * (nr + nr_tail))
    yp = sb.sol(np.abs(u_pl))

    ax = axes[0]
    ax.plot(u_pl, yp[0] / norm_s, color="#1f77b4", lw=1.6, label=rf"$\xi_H(u)$ ($g_{{c,4}}^*={g4:.4f}$)")
    ax.plot(u_pl, sgn_p * yp[2] / norm_s, color="#d62728", lw=1.4, label=rf"$\varphi_H(u)$ ($f_r={f_r:.4f}$)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"$u = m_\theta x$")
    ax.set_ylabel(r"Normalized amplitude")
    ax.set_title(r"(a) Exact CAP-free $n=4$ BIC profile ($\epsilon=0.35$)")
    ax.legend(fontsize=7.6, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    ax = axes[1]
    u_log = np.linspace(0.0, min(L_f - 10.0, 110.0), 800)
    yl = sb.sol(u_log)
    ax.semilogy(u_log, np.abs(yl[0]) / norm_s, color="#1f77b4", lw=1.6, label=rf"$|\xi_H|$ (exact $\kappa_H={kap_H:.4f}$)")
    ax.semilogy(u_log, np.abs(yl[2]) / norm_s, color="#d62728", lw=1.4, ls="--", label=rf"$|\varphi_H|$ (exact $1+\kappa_H={1+kap_H:.4f}$)")
    ax.set_xlabel(r"$u = m_\theta x$ (interior, $u < L$)")
    ax.set_ylabel(r"Amplitude (log scale)")
    ax.set_title(r"(b) Exponential $L^2$ localization of $n=4$ BIC")
    ax.set_ylim(1e-12, 0.5)
    ax.legend(fontsize=7.4, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    plt.savefig("prove_bic4_nocap.pdf")
    plt.close(fig)
    print("\nSaved: prove_bic4_nocap.pdf")


if __name__ == "__main__":
    main()